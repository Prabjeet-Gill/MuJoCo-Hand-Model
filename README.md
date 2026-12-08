# Hand Sort

A five-fingered hand simulated in MuJoCo that sorts objects by colour, built to produce demonstration data for training an **ACT** (Action Chunking with Transformers) imitation-learning policy.

The hand picks up a **red cube**, a **blue ball** and a **yellow star** from random positions and places each one in the lane of its colour.

![python](https://img.shields.io/badge/python-3.10-blue)
![mujoco](https://img.shields.io/badge/sim-MuJoCo-orange)
![status](https://img.shields.io/badge/status-data%20collection-yellow)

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
| Demonstration dataset (50 episodes) | ✅ Recorded ([details](hand_sort/data/hand_sort/README.md)) |
| ACT training | ⏳ Next |
| Evaluating ACT in the environment | ⏳ Planned |
| Friction-only grasping (no adhesion) | ⏳ Planned |

### Scripted expert reliability

`python scripted_policy.py --test 50`, with adhesion on:

| Seeds | All three sorted | Red cube | Blue ball | Yellow star |
|---|---|---|---|---|
| 0–49 | **46 / 50** | 48 | 50 | 48 |
| 50–99 | **49 / 50** | 50 | 49 | 50 |

Failed episodes are discarded when recording, so the dataset contains only successful demonstrations.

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
4. **ACT** learns to imitate the expert from images alone. It never sees object positions.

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

# Record the real dataset (-> data/hand_sort/)
python record_demos.py --episodes 50
```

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
    ├── data/hand_sort/      # Dataset README + RESULTS.md (the 3.4 GB of .hdf5 files are git-ignored)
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

- [x] Record the full demonstration dataset (50 episodes, 91% expert success while recording)
- [ ] Train ACT, via LeRobot (`lerobot-train --policy.type=act`) or a standalone PyTorch implementation
- [ ] Evaluate the trained policy back in `HandSortEnv`
- [ ] Replace adhesion with a pure friction grasp (`--no-adhesion`)
- [ ] Fix the remaining edge cases: cubes stopping just short of the lane edge, and a star knocked out of place before its turn
