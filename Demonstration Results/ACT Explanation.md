# How ACT is Trained in this Project

This explains how the ACT (**Action Chunking with Transformers**) policy learns to sort the objects, from the recorded demonstrations to the trained model running in the simulator.

ACT learns by **imitation**. It studies 140 expert demonstrations and is trained to predict what the expert did next, given what the cameras saw and where the hand was. It is never told where the objects are and gets no reward, only the camera images and the robot's state.

| File | Role |
|---|---|
| `act_model.py` | The model: frozen ResNet18 backbone, CVAE encoder, transformer, normaliser |
| `act_features.py` | Runs the backbone once over the whole dataset and caches the features |
| `train_act.py` | Training loop |
| `eval_act.py` | Runs a trained checkpoint in `HandSortEnv` and measures success |

---

## 1. What it learns from

Each of the ~89,000 training frames gives one example:

| Input | Target |
|---|---|
| Overhead camera image | The expert's **next 50 actions** (2 seconds at 25 fps) |
| Hand camera image | |
| Robot state: `x, y, z, yaw, grip` | |

Predicting a whole 2-second **chunk** instead of a single action is the key idea in ACT. A single-step policy makes small errors that build up and push it into situations it never saw. Planning 2 seconds at a time makes the motion smooth and much less prone to that drift.

The 150 recorded episodes are split into **140 for training** and **10 held out for validation**, which are used to check that the model generalises rather than memorises. (The earlier runs in [Results](#6-results) used the first 50 episodes, split 45 / 5.)

---

## 2. Turning images into features (done once, before training)

```
overhead image 240×320 ──► crop to work area 162×216 ──► resize 192×256 ──► ResNet18 (frozen) ──► 256 × 12×16
hand-cam image 240×320 ─────────────────────────────────► resize 192×256 ──► ResNet18 (frozen) ──► 256 × 12×16 ──► pool ──► 256 × 6×8
```

- **ResNet18** is an image network pre-trained on everyday photos (ImageNet). It is **never trained further** here. It just converts each image into a grid of feature vectors, each describing what is in one patch of the image.
- Because it is frozen, `act_features.py` runs it **once** over all ~95,000 frames and saves the results to `data/hand_sort/act_cache_layer3/` (one file per camera, 11.7 GB). Training then never touches raw images, which is what makes training on a CPU possible.
- The features come from ResNet18's **layer3** (a 12×16 grid) instead of the usual final layer4 (6×8, about 10 cm of table per cell). The objects are only ~10 px wide in the overhead camera, and with layer4 the model kept closing the hand several centimetres away from them.
- **Overhead crop.** Much of the overhead frame is floor the hand never visits. It is cropped to the spawn area plus the three lanes (`TOP_CROP` in `act_model.py`) before resizing, so each of the 12×16 cells covers about 4 cm of table instead of about 6 cm. The crop is stored in the model's config, so `eval_act.py` applies the same crop at test time.
- **Hand camera:** averaged down to 6×8, because its view is mostly the hand itself.

---

## 3. The model

```
         ┌──────────── training only ─────────────┐
         │ CVAE encoder: state + true 50 actions  │──► z (a 32-number "style" code)
         └────────────────────────────────────────┘
                                                      │
 [ z ] [ robot state ] [ 192 overhead tokens ] [ 48 hand-cam tokens ]
                          │
              Transformer encoder (3 layers)
       every token attends to every other token
                          │
              Transformer decoder (3 layers)
       50 learned "query" slots, one per future step
                          │
                  50 × [x, y, z, yaw, grip]
```

- **Tokens.** Each feature-grid cell becomes a token, with a positional code saying where it is in the image and which camera it came from. The robot state and `z` are two more tokens: 242 tokens in total.
- **Encoder.** Self-attention lets the model link things, for example "the red blob is at this overhead cell and the hand is here, so the cube is to the left of the hand".
- **Decoder.** 50 learned query vectors each ask "what should action *t+k* be?" and read the answer from the encoded scene.
- **CVAE and `z`.** Demonstrations vary in small ways (timing, slight path differences). During training, a separate encoder looks at the true answer and summarises that variation into `z`, so the main model doesn't have to average conflicting examples into a blur. At test time `z` is set to 0, meaning "the typical way".

Size: 4.1 M trainable parameters (d_model 192, 6 attention heads, feed-forward 768, latent 32).

---

## 4. The training loop (`train_act.py`)

Each of the 20,000 steps:

1. Pick **16 random frames** from the 140 training episodes.
2. Look up their cached image features, the robot state, and the next 50 expert actions. Past the end of an episode, the last action is repeated, which means "hold still".
3. **Normalise** each number by subtracting the dataset mean and dividing by the standard deviation, so x, z and grip are on similar scales. `base_yaw` never changes in the data, so its standard deviation is floored at 0.01 to avoid dividing by zero.
4. Run the model to get 50 predicted actions.
5. Compute the loss:
   - **L1 loss**: the average absolute difference between predicted and expert actions.
   - **plus 10 × KL divergence**: keeps `z` close to a standard bell curve, so `z = 0` at test time is a sensible choice.
6. Backpropagate and update the weights with **AdamW** (learning rate 1e-4, ramped up over the first 500 steps, weight decay 1e-4, gradients clipped at norm 10).

Every 1,000 steps it measures **validation L1** on the 10 held-out episodes (with `z = 0`, as at test time) and saves `checkpoints/act/best.pt` whenever that improves. For the 30,000-step run on 150 episodes:

```
step  1000  0.169   ← roughly knows "move around the table"
step  8000  0.059
step 15000  0.046
step 28000  0.039   ← best: used for evaluation
step 30000  0.042   ← nearly flat, swinging by about ±0.004 between checks
```

With only 45 training episodes, the earlier run stopped improving at step 16,000 (val 0.048 on 5 episodes): training loss kept falling while validation stayed flat, a sign it was memorising those episodes. With 3× the data it kept improving for almost twice as long.

### Making it fit on a CPU

The 30,000-step run took about 5 hours on a laptop CPU (Intel i7-1260P, 4 threads, ~0.62 s per step). Three things made this practical:

| Change | Effect |
|---|---|
| Frozen backbone with cached features | Training runs only the transformer, never ResNet18 |
| Hand camera pooled to 6×8, batch 16 | 2.1 s/step → ~0.7 s/step |
| `FastDropout` (`act_model.py`) instead of PyTorch dropout, and no dropout inside the feed-forward and attention blocks | PyTorch's CPU random sampling for dropout took two thirds of the forward pass |

---

## 5. Running the policy (`eval_act.py`)

At every control step (25 per second of simulated time):

1. Crop the overhead image, then run both camera images through ResNet18, exactly as when the cache was built. This happens live, since new layouts have no cached features.
2. Predict the next 50 actions with `z = 0`.
3. **Temporal ensembling.** Each step is covered by up to 50 overlapping predictions made at different times. These are averaged with exponential weights (`exp(-0.01·i)`, favouring the older predictions), which keeps the motion smooth.

This is why `eval_act.py --view` plays in slow motion: two ResNet passes plus a transformer pass, 25 times per simulated second, on a CPU.

---

## 6. Results

Evaluated on 20 object layouts never seen in training (seeds 1000–1019), with a 750-step horizon:

| Model | Demos (train / val) | Image features | Training steps | All three sorted | Red cube | Blue ball | Yellow star | Median reach error |
|---|---|---|---|---|---|---|---|---|
| ACT, layer4 | 45 / 5 | 6×8 per camera | 4,000 | 4/20 (20%) | 10/20 | 7/20 | 5/20 | 5.4 cm |
| ACT, layer3 | 45 / 5 | 12×16 overhead, 6×8 hand | 16,000 | 9/20 (45%) | 13/20 | 17/20 | 12/20 | 2.8 cm |
| **ACT, layer3 + crop** | **140 / 10** | 12×16 overhead (cropped), 6×8 hand | 28,000 | **14/20 (70%)** | **15/20** | **19/20** | **17/20** | **1.1 cm** |
| ACT, layer3 + crop, overhead layer3 fine-tuned | 140 / 10 | as above, overhead layer3 trained | +9,000 (from the row above) | 14/20 (70%) | 16/20 | 17/20 | 19/20 | 0.9 cm |
| Scripted expert | – | true object poses | – | 92–98% | | | | |

*Reach error: distance from the grasp point to the nearest object at the moment the hand closes (15–18 grasps on seeds 1000–1004). The layer4 run was stopped early, so part of its gap is also training time. The last run added the extra demonstrations and the crop together, so the gain can't be split between them.*

### What still limits it

- **The red cube.** It fails on 4–5 of 20 seeds, more than the other two objects. It is picked first, so a failed cube also costs time for the other two, and its flat faces leave less room for error than the ball does.
- **Evaluation size.** The fine-tuned model reaches more accurately (mean 1.2 cm against 2.0 cm, lower validation loss) but scores the same 14/20, failing on mostly different seeds. On 70 seeds (adding 1020–1069) it leads 55/70 (79%) to 50/70 (71%), mostly from the yellow star (66 against 58). It wins 15 of the 25 seeds where the two disagree, a sign-test p of about 0.42, so the gain is likely but not proven.
- **Expert-only data.** Every demonstration is a clean success, so the policy has few examples of recovering from its own mistakes.

---

## Reproduce

Run from the `hand_sort/` folder after recording the dataset (see the [dataset README](data/hand_sort/README.md)):

```bash
python act_features.py                          # 150 episodes: ~75 min, ~12 GB cache
python train_act.py --steps 30000 --threads 4   # ~5 h on CPU
python eval_act.py --episodes 20                # results table -> checkpoints/act/eval_best.md
python eval_act.py --view                       # watch it in the MuJoCo viewer
```

`train_act.py --resume` continues an interrupted run from `checkpoints/act/last.pt`.

### Fine-tuning the overhead layer3 (optional, CPU)

```bash
python act_features.py --finetune-top --cams top --out data/hand_sort/act_cache_ft   # ~36 min, ~9.4 GB (uint8 layer2)
python train_act.py --cache data/hand_sort/act_cache_ft --init checkpoints/act/best.pt --out checkpoints/act_ft --steps 15000 --lr 5e-5 --backbone-lr 1e-5 --threads 4   # ~4 h
python eval_act.py --ckpt checkpoints/act_ft/best.pt --episodes 20
```

The overhead camera is cached at layer2 (24×32) as 8-bit values; the model has its own trainable copy of layer3 with BatchNorm frozen, and rounds live features to the same 8-bit steps so training and testing match. The hand camera still uses frozen layer3 features. Copy or hard-link `feats_hand_cam.npy` from `act_cache_layer3` into the new cache folder first. `--init` also copies the starting model's normalisers.

## Reference

Zhao, Kumar, Levine, Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (2023), which introduced ACT.
