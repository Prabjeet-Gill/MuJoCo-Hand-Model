# How ACT is trained in this project

This explains how the ACT (**Action Chunking with Transformers**) policy learns to sort the objects, from the recorded demonstrations to the trained model running in the simulator.

ACT learns by **imitation**. It studies the 45 expert demonstrations and is trained to predict what the expert did next, given what the cameras saw and where the hand was. It is never told where the objects are and gets no reward, only the camera images and the robot's state.

| File | Role |
|---|---|
| `act_model.py` | The model: frozen ResNet18 backbone, CVAE encoder, transformer, normaliser |
| `act_features.py` | Runs the backbone once over the whole dataset and caches the features |
| `train_act.py` | Training loop |
| `eval_act.py` | Runs a trained checkpoint in `HandSortEnv` and measures success |

---

## 1. What it learns from

Each of the ~29,000 training frames gives one example:

| Input | Target |
|---|---|
| Overhead camera image | The expert's **next 50 actions** (2 seconds at 25 fps) |
| Hand camera image | |
| Robot state: `x, y, z, yaw, grip` | |

Predicting a whole 2-second **chunk** instead of a single action is the key idea in ACT. A single-step policy makes small errors that build up and push it into situations it never saw. Planning 2 seconds at a time makes the motion smooth and much less prone to that drift.

The 50 recorded episodes are split into **45 for training** and **5 held out for validation**, which are used to check that the model generalises rather than memorises.

---

## 2. Turning images into features (done once, before training)

```
camera image 240×320 ──► resize 192×256 ──► ResNet18 (frozen, ImageNet) ──► 256 × 12×16 feature grid
```

- **ResNet18** is an image network pre-trained on everyday photos (ImageNet). It is **never trained further** here. It just converts each image into a grid of feature vectors, each describing what is in one patch of the image.
- Because it is frozen, `act_features.py` runs it **once** over all ~32,000 frames and saves the results to `data/hand_sort/act_cache_layer3/` (~6 GB). Training then never touches raw images, which is what makes training on a CPU possible.
- The features come from ResNet18's **layer3** (12×16 grid, each cell covering about 5 cm of table in the overhead view) instead of the usual final layer4 (6×8, about 10 cm per cell). The objects are only ~10 px wide in the overhead camera, and with layer4 the model kept closing the hand several centimetres away from them.
- Overhead camera: the full 12×16 grid. Hand camera: averaged down to 6×8, because its view is mostly the hand itself.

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

1. Pick **16 random frames** from the 45 training episodes.
2. Look up their cached image features, the robot state, and the next 50 expert actions. Past the end of an episode, the last action is repeated, which means "hold still".
3. **Normalise** each number by subtracting the dataset mean and dividing by the standard deviation, so x, z and grip are on similar scales. `base_yaw` never changes in the data, so its standard deviation is floored at 0.01 to avoid dividing by zero.
4. Run the model to get 50 predicted actions.
5. Compute the loss:
   - **L1 loss**: the average absolute difference between predicted and expert actions.
   - **plus 10 × KL divergence**: keeps `z` close to a standard bell curve, so `z = 0` at test time is a sensible choice.
6. Backpropagate and update the weights with **AdamW** (learning rate 1e-4, ramped up over the first 500 steps, weight decay 1e-4, gradients clipped at norm 10).

Every 1,000 steps it measures **validation L1** on the 5 held-out episodes (with `z = 0`, as at test time) and saves `checkpoints/act/best.pt` whenever that improves:

```
step  1000  0.160   ← roughly knows "move around the table"
step  7000  0.069
step 16000  0.048   ← best: used for evaluation
step 20000  0.049   ← flat, so more steps wouldn't help
```

After step 16,000 the training loss kept falling slightly while validation stayed flat. The model had started to memorise the 45 episodes rather than generalise.

### Making it fit on a CPU

The run took about 3.5 hours on a laptop CPU (Intel i7-1260P, 4 threads, ~0.63 s per step). Three things made this practical:

| Change | Effect |
|---|---|
| Frozen backbone with cached features | Training runs only the transformer, never ResNet18 |
| Hand camera pooled to 6×8, batch 16 | 2.1 s/step → ~0.7 s/step |
| `FastDropout` (`act_model.py`) instead of PyTorch dropout, and no dropout inside the feed-forward and attention blocks | PyTorch's CPU random sampling for dropout took two thirds of the forward pass |

---

## 5. Running the policy (`eval_act.py`)

At every control step (25 per second of simulated time):

1. Run both camera images through ResNet18. This happens live, since new layouts have no cached features.
2. Predict the next 50 actions with `z = 0`.
3. **Temporal ensembling.** Each step is covered by up to 50 overlapping predictions made at different times. These are averaged with exponential weights (`exp(-0.01·i)`, favouring the older predictions), which keeps the motion smooth.

This is why `eval_act.py --view` plays in slow motion: two ResNet passes plus a transformer pass, 25 times per simulated second, on a CPU.

---

## 6. Results

Evaluated on 20 object layouts never seen in training (seeds 1000–1019), with a 750-step horizon:

| Model | Image features | Training steps | Val L1 | All three sorted | Red cube | Blue ball | Yellow star | Median reach error |
|---|---|---|---|---|---|---|---|---|
| ACT, layer4 | 6×8 per camera | 4,000 | 0.074 | 4/20 (20%) | 10/20 | 7/20 | 5/20 | 5.4 cm |
| **ACT, layer3** | 12×16 overhead, 6×8 hand | 16,000 | **0.048** | **9/20 (45%)** | **13/20** | **17/20** | **12/20** | **2.8 cm** |
| Scripted expert | true object poses | – | – | 92–98% | | | | |

*Reach error: distance from the grasp point to the nearest object at the moment the hand closes (18 grasps on seeds 1000–1004). The layer4 run was stopped early, so part of the gap is also extra training.*

### Why it reaches 45% and not the expert's 95%

- **45 demonstrations is a small dataset.** The original ACT paper used about 50 per task, but with a fine-tuned backbone.
- **Frozen backbone.** ResNet18 was trained to recognise everyday photos, not to find a 3 cm cube precisely. Fine-tuning it on these images would help, but needs a GPU.
- **Reach error of about 3 cm.** That is good enough for the forgiving ball with palm adhesion, but often misses the cube and the star.

---

## Reproduce

Run from the `hand_sort/` folder after recording the dataset (`python record_demos.py --episodes 50`):

```bash
python act_features.py                          # ~30 min, ~6 GB cache
python train_act.py --steps 20000 --threads 4   # ~3.5–4 h on CPU
python eval_act.py --episodes 20                # results table -> checkpoints/act/eval_best.md
python eval_act.py --view                       # watch it in the MuJoCo viewer
```

`train_act.py --resume` continues an interrupted run from `checkpoints/act/last.pt`.

## Reference

Zhao, Kumar, Levine, Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (2023), which introduced ACT.
