# Hand Sort

A five-fingered hand simulated in MuJoCo that sorts objects by colour, built to produce demonstration data for training an **ACT** (Action Chunking with Transformers) imitation-learning policy.

The hand picks up a **red cube**, a **blue ball** and a **yellow star** from random positions and places each one in the lane of its colour.

![python](https://img.shields.io/badge/python-3.10-blue)
![mujoco](https://img.shields.io/badge/sim-MuJoCo-orange)
![pytorch](https://img.shields.io/badge/policy-ACT%20(PyTorch)-red)
![status](https://img.shields.io/badge/ACT-79%25%20success-yellowgreen)

<p align="center">
  <img src="images/mujoco%20environment.png" alt="The hand in the MuJoCo viewer, carrying the blue ball toward the lanes, with the yellow star and red cube on the table" width="800">
  <br>
  <em>The scripted expert carrying the blue ball to its lane (<code>python scripted_policy.py --view</code>)</em>
</p>

---

## Status

| Stage | State |
|---|---|
| Scene: hand, objects, lanes, cameras | ✅ Done |
| Gym-style environment wrapper | ✅ Done |
| Scripted expert policy | ✅ Done (92–98% success) |
| Demo recorder (ACT HDF5 format) | ✅ Done |
| Episode replay / inspection | ✅ Done |
| Demonstration dataset (150 episodes) | ✅ Recorded ([details](hand_sort/data/hand_sort/README.md)) |
| ACT training (CPU, frozen ResNet18, optional layer3 fine-tune) | ✅ Done |
| Evaluating ACT in the environment | ✅ 79% full success on 70 unseen layouts ([results](#act-results)) |
| Improving ACT toward expert level | ⏳ Next |
| Friction-only grasping (no adhesion) | ⏳ Planned |

### Scripted expert reliability

`python scripted_policy.py --test 50`, with adhesion on:

| Seeds | All three sorted | Red cube | Blue ball | Yellow star |
|---|---|---|---|---|
| 0–49 | **46 / 50** | 48 | 50 | 48 |
| 50–99 | **49 / 50** | 50 | 49 | 50 |

Failed episodes are discarded when recording, so the dataset contains only successful demonstrations.

### ACT results

ACT trained on scripted demonstrations on a laptop CPU, then run in `HandSortEnv` from camera images and robot state only. Evaluated on 20 object layouts never seen in training (seeds 1000–1019), 750-step horizon, temporal ensembling.

| Model | Demos (train / val) | Image features | Training steps | All three sorted | Red cube | Blue ball | Yellow star | Median reach error |
|---|---|---|---|---|---|---|---|---|
| ACT, layer4 | 45 / 5 | 6×8 per camera | 4,000 | 4/20 (20%) | 10/20 | 7/20 | 5/20 | 5.4 cm |
| ACT, layer3 | 45 / 5 | 12×16 overhead, 6×8 hand | 16,000 | 9/20 (45%) | 13/20 | 17/20 | 12/20 | 2.8 cm |
| **ACT, layer3 + crop** | **140 / 10** | 12×16 overhead (cropped to the work area), 6×8 hand | 28,000 | **14/20 (70%)** | **15/20** | **19/20** | **17/20** | **1.1 cm** |
| ACT, layer3 + crop, overhead layer3 fine-tuned | 140 / 10 | as above, overhead layer3 trained | +9,000 (from the row above) | 14/20 (70%) | 16/20 | 17/20 | 19/20 | 0.9 cm |
| Scripted expert (reference) | – | true object poses | – | 92–98% | | | | |

*Reach error: distance from the grasp point to the nearest object at the moment the hand closes (15–18 grasps on seeds 1000–1004).*

Each step targeted the main failure of the one before:

1. **layer4 → layer3.** The first model used ResNet18's final feature map, where each cell covers about 10 cm of table. It had learned the whole motion sequence, including retrying a missed grasp, but kept closing the hand several centimetres from the object. The higher-resolution layer3 map halved the reach error. (The layer4 run was stopped early, so part of that gap is also training time.)
2. **3× the data + crop.** 100 more demonstrations, and the overhead image cropped to the spawn area and lanes, so each feature cell covers ~4 cm instead of ~6 cm. Reach error fell to about 1 cm and the success rate went from 45% to 70%. Both changes were made together, so the gain can't be split between them.
3. **Fine-tuned layer3.** Starting from the 70% model, ResNet18's layer3 was trained for the overhead camera (from cached layer2 features, on the CPU). Validation loss fell 15% and the mean reach error went from 2.0 cm to 1.2 cm, but full success stayed at 14/20. The two models fail on mostly different seeds, so 20 seeds are too few to separate them.

**On 70 seeds** (the 20 above plus 1020–1069), the fine-tuned model sorts all three objects in **55/70 (79%)** against 50/70 (71%). It wins on 15 of the 25 seeds where the two disagree (sign test p ≈ 0.42), so the gain is likely but not yet established. Most of it is the yellow star, picked last: 66/70 against 58/70.

| Model | All 70 seeds | Red cube | Blue ball | Yellow star |
|---|---|---|---|---|
| layer3 + crop | 50/70 (71%) | 56/70 | 67/70 | 58/70 |
| **+ overhead layer3 fine-tuned** | **55/70 (79%)** | **61/70** | 65/70 | **66/70** |

The red cube is still the most common failure (9 of 70 seeds for the fine-tuned model).

---

## How it works

```
┌──────────────────┐   true object poses  ┌──────────────────┐   actions   ┌──────────────┐
│ ScriptedSorter   │ ◄─────────────────── │   HandSortEnv    │ ◄────────── │ ACT policy   │
│ (expert, cheats) │ ───────────────────► │   (MuJoCo)       │ ──────────► │ (images only)│
└──────────────────┘   actions            └──────────────────┘   images    └──────────────┘
         │                                         │
         └────────────── record_demos.py ──────────┘──► data/hand_sort/episode_*.hdf5
```

1. **The environment** (`hand_sort_env.py`) wraps the MuJoCo scene. Each reset spawns the three objects at random, well-separated positions with random yaw.
2. **The scripted expert** (`scripted_policy.py`) reads each object's true position and plans *reach → lower → grasp → lift → carry → lower → release → retreat*. Objects are always handled in the same order: cube, ball, star.
3. **The recorder** (`record_demos.py`) runs the expert, records camera images, robot state and actions, and saves the successful episodes.
4. **ACT** learns to imitate the expert from the two camera images and the 5-number robot state. It never sees object positions.

### ACT on a CPU

The ACT implementation (`act_model.py`) follows the original paper with changes so it trains on a laptop CPU (about 5 hours for 30,000 steps on 150 episodes):

- **Frozen backbone, cached features.** ResNet18 (ImageNet weights) is not fine-tuned. Its layer3 feature maps are computed once for the whole dataset (`act_features.py`), so training only runs the transformer. An optional second stage (`act_features.py --finetune-top`, `train_act.py --init`) caches the overhead camera at layer2 instead and trains layer3 on top; see [ACT_README.md](hand_sort/ACT_README.md).
- **Resolution where it matters.** The overhead image is cropped to the work area and keeps the full 12×16 layer3 map, since the objects are only ~10 px wide there. The hand camera is pooled to 6×8.
- **Smaller model.** 4.1 M parameters: d_model 192, 3 encoder and 3 decoder layers, 50-step action chunks (2 s), CVAE latent of 32, KL weight 10.
- **Faster dropout.** PyTorch's CPU dropout sampling took two thirds of the forward pass, so it is replaced by a cheaper mask and dropped inside the feed-forward and attention blocks.

At test time the CVAE latent is zero and overlapping chunk predictions are blended with ACT's temporal ensembling.

For a step-by-step explanation of the model, the training loop and the results, see **[How ACT is trained](hand_sort/ACT_README.md)**.

### Action and observation spaces

| | Shape | Contents |
|---|---|---|
| **Action** | `(5,)` | Absolute targets `[base_x, base_y, base_z, base_yaw, grip]`. `grip` runs from 0 (open) to 1 (closed) and drives every finger and the thumb together (a grip synergy). Each finger still stops on its own at contact. |
| `qpos` | `(5,)` | Same layout as the action, with grip as the measured closure |
| `qpos_full` / `qvel_full` | `(26,)` | Every hand joint, for later work beyond the single grip value |
| `images/top` | `(240, 320, 3)` | Fixed overhead camera |
| `images/hand_cam` | `(240, 320, 3)` | Camera mounted on the forearm |

### Grasp assist (adhesion)

The palm and fingertips carry MuJoCo `adhesion` actuators, a gentle suction that makes grasping reliable while the rest of the pipeline is built:

- **Palm adhesion** switches on as soon as the hand starts closing (grip > 0.05). Waiting longer lets the closing fingers tilt the palm off round objects.
- **Fingertip adhesion** ramps up over the second half of the grip range (grip > 0.5).
- Opening the hand fully always releases the object.

Pass `--no-adhesion` to any script to turn it off.

---

## Getting started

### Install

```bash
pip install mujoco numpy h5py matplotlib
# for ACT
pip install torch torchvision
```

On macOS, launch anything that opens the viewer with `mjpython` instead of `python`.

### Run

All commands are run from the `hand_sort/` folder:

```bash
cd hand_sort

# Look at the scene
python -m mujoco.viewer --mjcf=hand_sort.xml

# Watch the expert sort, one seed after another
python scripted_policy.py --view

# Headless success rate
python scripted_policy.py --test 50

# Record a small trial and check what ACT will see
python record_demos.py --episodes 3 --out data/quick_test
python replay_episode.py data/quick_test/episode_0.hdf5 --images

# Record the real dataset (-> data/hand_sort/): 50 episodes, then 100 more on new seeds
python record_demos.py --episodes 50
python record_demos.py --episodes 100 --seed 55 --start-index 50
```

### Train and evaluate ACT

```bash
# 1. Cache ResNet18 layer3 features for every frame (150 episodes: ~75 min, ~12 GB)
python act_features.py

# 2. Train (~5 h on a 4-thread CPU) -> checkpoints/act/{best,last}.pt
python train_act.py --steps 30000 --threads 4

# 3. Success rate on 20 unseen layouts -> checkpoints/act/eval_best.md
python eval_act.py --episodes 20

# Watch the trained policy
python eval_act.py --view
```

`train_act.py --resume` continues from `last.pt`.

### VS Code

`.vscode/launch.json` provides ready-made run configurations:

| Configuration | Command |
|---|---|
| Policy: view | `scripted_policy.py --view` |
| Policy: test 20 / test 50 | `scripted_policy.py --test N` |
| Policy: test 50 (no adhesion) | `scripted_policy.py --test 50 --no-adhesion` |
| Record demos: 50 | `record_demos.py --episodes 50` |
| Replay episode | `replay_episode.py <path>` (asks for the path) |

---

## Dataset format

Each successful episode is saved as `data/<name>/episode_<i>.hdf5`, in the layout used by the original ACT code:

```
/action                        (T, 5)        float32
/observations/qpos             (T, 5)        float32
/observations/qpos_full        (T, 26)       float32
/observations/qvel_full        (T, 26)       float32
/observations/images/top       (T, H, W, 3)  uint8   (gzip)
/observations/images/hand_cam  (T, H, W, 3)  uint8   (gzip)
attrs: sim, fps, seed, adhesion, action_names
```

An episode lasts about 25 s, which is roughly 640 steps at 25 fps.

---

## Project structure

```
.
├── .vscode/
│   └── launch.json          # VS Code run configurations
├── images/
│   └── mujoco environment.png  # README screenshot
└── hand_sort/
    ├── hand_sort.xml        # MuJoCo scene: hand on a 4-DoF base, 3 objects, 3 lanes, 2 cameras
    ├── hand_sort_env.py     # Environment: reset(), step(action), observations, success check
    ├── scripted_policy.py   # Scripted expert + headless test / viewer CLI
    ├── record_demos.py      # Records successful expert episodes to HDF5
    ├── replay_episode.py    # Replays an episode in the viewer, or shows its camera frames
    ├── summarize_demos.py   # Turns a recorded dataset into markdown tables (RESULTS.md)
    ├── ACT_README.md        # How ACT is trained, explained step by step
    ├── act_model.py         # ACT: frozen ResNet18 backbone, CVAE, transformer, normaliser
    ├── act_features.py      # Caches backbone features for the whole dataset
    ├── train_act.py         # Trains ACT on the cached features
    ├── eval_act.py          # Runs a checkpoint in HandSortEnv and writes a results table
    ├── checkpoints/         # Training logs and eval tables (.pt files are git-ignored)
    ├── data/hand_sort/      # Dataset README + RESULTS.md (.hdf5 files and feature caches are git-ignored)
    └── README.md            # Detailed notes and tuning knobs
```

### World layout

| | x (m) | y (m) |
|---|---|---|
| Object spawn area | −0.12 … 0.12 | −0.20 … 0.20 |
| Red lane | 0.25 … 0.45 | −0.15 ± 0.05 |
| Blue lane | 0.25 … 0.45 | 0.00 ± 0.05 |
| Yellow lane | 0.25 … 0.45 | 0.15 ± 0.05 |

---

## Development notes

The first version of the expert sorted all three objects in only 26% of episodes, and the blue ball failed half the time. Tracing the grasp step by step showed two problems:

1. **The ball was never really grasped.** As the fingers closed they hit the floor and tilted the palm up off the ball before adhesion turned on. The fingers then swept the ball back under the wrist. Most "successful" ball episodes were the ball sticking to the wrist and landing on the edge of its lane by chance.
2. **After a proper release, the ball rolled out of its lane.** It was dropped from 1.2 cm up, and the opening fingers flicked it forward.

| Fix | Where |
|---|---|
| Palm adhesion switches on as soon as the hand starts closing | `hand_sort_env.py` |
| `press` raised from 0.004 to 0.010 m; the ball is pressed into the floor before release | `scripted_policy.py` |
| Ball rolling friction raised from 0.002 to 0.01 | `hand_sort.xml` |

---

## Roadmap

- [x] Record the full demonstration dataset (150 episodes, 93% expert success while recording)
- [x] Train ACT (standalone PyTorch, CPU, frozen ResNet18 layer3 features)
- [x] Evaluate the trained policy back in `HandSortEnv` (70% full success on unseen layouts)
- [x] More demonstrations and a cropped overhead view (45% → 70%)
- [x] Fine-tune ResNet18's layer3 on CPU from cached layer2 features (reach error 2.0 → 1.2 cm mean, success unchanged at 70%)
- [x] Evaluate on 70 seeds (fine-tuned 79% vs 71%; not yet statistically significant)
- [ ] Close the rest of the gap to the expert: recovery demonstrations, or a longer horizon for retries
- [ ] Replace adhesion with a pure friction grasp (`--no-adhesion`)
- [ ] Fix the remaining edge cases: cubes stopping just short of the lane edge, and a star knocked out of place before its turn
