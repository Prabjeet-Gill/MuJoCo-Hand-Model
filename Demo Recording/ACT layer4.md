# 02 · First ACT Model: layer4 Features

**What this is.** The first ACT policy, trained on the first 50 demonstrations (45 train / 5 validation) using ResNet18's final feature map (layer4). Each camera image becomes a 6×8 grid of features, so one cell covers roughly 10 cm of table. It was a first check that the pipeline works end to end on a CPU.

**Source files (local):** `hand_sort/checkpoints/act_layer4/` → `train_log.txt`, `eval_step3000.md`, `eval_best.md`, `reach_log.txt`, `config.json`

> The evaluation tables in that folder name `checkpoints/act/...` because the run was moved to `act_layer4/` afterwards.

---

## Training

4.14 M parameters, batch 32, learning rate 1e-4, about 0.5–1.1 s per step.

| Step | Validation L1 |
|---|---|
| 1,000 | 0.152 |
| 2,000 | 0.103 |
| 3,000 | 0.083 |
| **4,000** | **0.074** (best, used below) |

The run was planned for 30,000 steps but stopped at about 4,700 once the evaluations below showed the coarse features were the bottleneck. It was paused and resumed once at step 3,000.

## Evaluation

| Checkpoint | Seeds | All three sorted | Red cube | Blue ball | Yellow star |
|---|---|---|---|---|---|
| Step 3,000 | 1000–1004 | 0/5 | 0/5 | 0/5 | 1/5 |
| **Step 4,000** | **1000–1019** | **4/20 (20%)** | 10/20 | 7/20 | 5/20 |

Successful seeds at step 4,000: 1003, 1004, 1005, 1013.

### Reach Error (seeds 1000–1004)

Distance from the grasp point to the nearest object when the hand closes:

| | |
|---|---|
| Median | **5.4 cm** |
| Mean | 7.3 cm (18 grasps) |
| Repeated grasps | 4 extra attempts across 5 seeds; two misses of more than 20 cm |

## Takeaways

- ACT learned the whole sequence (reach, grasp, carry, release, and even retrying a missed grasp), but **closed the hand several centimetres from the object**.
- The 10 cm feature cells were too coarse for a 3–5 cm object, which led to switching to layer3 (see 03).
- Because the run stopped early, part of its low score is also short training.
