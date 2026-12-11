# 05 · Fine-tuning ResNet18 layer3 on a CPU

**What this is.** Starting from the 70% model (04), ResNet18's layer3 for the **overhead camera** was trained instead of kept frozen, so the image features could adapt to the cube, ball and star. To keep it affordable on a CPU, the overhead images were cached one stage earlier (layer2, stored as 8-bit values) and only layer3 runs during training. The hand camera keeps its frozen features.

**Source files (local):** `hand_sort/checkpoints/act_ft/` → `train_log.txt`, `eval_log.txt`, `eval_best.md`, `reach_log.txt`, `config.json`; cache log `hand_sort/data/hand_sort/features_ft_log.txt`

---

## Setup

| | |
|---|---|
| Starting point | 04's best checkpoint (step 28,000), including its normalisers |
| Trainable parameters | 6.19 M (4.09 M + layer3) |
| Learning rates | 5e-5 for the transformer, 1e-5 for layer3; BatchNorm frozen |
| Steps | 15,000 at about 0.9 s per step (about 3.8 hours) |
| Layer2 cache | 36 min, 9.4 GB |

## Training

| Step | Validation L1 |
|---|---|
| 0 (the 70% model) | 0.0388 |
| 1,000 | 0.0360 |
| 5,000 | 0.0354 |
| **9,000** | **0.0328** (best, used below) |
| 12,000 | 0.0331 |
| 15,000 | 0.0345 |

Same 10 validation episodes as 04, so these are directly comparable: **15% lower** at best.

## Evaluation (seeds 1000–1019)

| | 70% model (04) | **Fine-tuned** |
|---|---|---|
| **All three sorted** | 14/20 (70%) | **14/20 (70%)** |
| Red cube | 15/20 | 16/20 |
| Blue ball | 19/20 | 17/20 |
| Yellow star | 17/20 | 19/20 |
| Failed seeds | 1002, 1007, 1008, 1009, 1010, 1014 | 1002, 1006, 1009, 1011, 1013, 1017 |

### Reach Error (seeds 1000–1004)

| | 70% model (04) | **Fine-tuned** |
|---|---|---|
| Median | 1.1 cm | **0.9 cm** |
| Mean | 2.0 cm | **1.2 cm** |
| Grasps | 16 (one repeated twice) | **15 (no repeats)** |

The fine-tuned model is within 0.2–1.4 cm on the ball and star, but consistently **1.6–2.6 cm** from the red cube.

## Takeaways

- Fine-tuning gave **lower validation loss and tighter, more consistent reaches**.
- The success rate on 20 seeds didn't change, but the two models fail on mostly **different seeds** (only 1002 and 1009 in common). This showed 20 seeds were too few to compare them, which led to the larger test (06).
