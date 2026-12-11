# 04 · ACT with 150 Episodes and a Cropped Overhead View

**What this is.** Two changes over 03, made together: **100 more demonstrations** (140 train / 10 validation) and the **overhead image cropped** to the spawn area and lanes before the backbone, so each layer3 cell covers about 4 cm instead of 6 cm. This became the main "70%" model.

**Source files (local):** `hand_sort/checkpoints/act/` → `train_log.txt`, `eval_best.md`, `reach_log.txt`, `config.json`; feature cache log `hand_sort/data/hand_sort/features_log.txt`

---

## Feature Cache

ResNet18 layer3 features for all 95,453 frames were computed once: **76 min, 11.7 GB**.

## Training

4.09 M parameters, batch 16, learning rate 1e-4, 30,000 steps at about 0.62 s per step (about 5 hours).

| Step | Validation L1 |
|---|---|
| 1,000 | 0.169 |
| 5,000 | 0.078 |
| 10,000 | 0.056 |
| 15,000 | 0.046 |
| 22,000 | 0.040 |
| **28,000** | **0.0388** (best, used below) |
| 30,000 | 0.042 |

Validation L1 uses 10 episodes here instead of 5, so it can't be compared directly with 02 and 03.

## Evaluation (seeds 1000–1019)

| | Result |
|---|---|
| **All three sorted** | **14/20 (70%)** |
| Red cube | 15/20 |
| Blue ball | 19/20 |
| Yellow star | 17/20 |

Failed seeds: 1002, 1007, 1008, 1009, 1010, 1014.

### Reach Error (seeds 1000–1004)

| | layer3, 45 episodes (03) | **layer3 + crop, 150 episodes** |
|---|---|---|
| Median | 2.8 cm | **1.1 cm** |
| Mean | 3.0 cm | **2.0 cm** |
| Grasps | 18 | 16 |

12 of the 16 grasps were within 2 cm; the mean is raised by seed 1002, where the blue ball took three attempts (4.2, 6.1, 6.1 cm).

## Takeaways

- Success rose from **45% to 70%**, and median reach error fell to about **1 cm**.
- The gain can't be split between the extra data and the crop, since both changed at once.
- The **red cube** became the most common failure (5 of 20 seeds).
