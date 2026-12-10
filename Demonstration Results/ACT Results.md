## ACT Results

ACT trained on scripted demonstrations on a laptop CPU, with a frozen ImageNet ResNet18
backbone. Evaluated on 20 object layouts never seen in training (seeds 1000–1019),
750-step horizon, temporal ensembling.

| Model | Demos (train / val) | Image features | Training steps | All three sorted | Red cube | Blue ball | Yellow star | Median reach error |
|---|---|---|---|---|---|---|---|---|
| ACT, layer4 | 45 / 5 | 6×8 per camera | 4,000 | 4/20 (20%) | 10/20 | 7/20 | 5/20 | 5.4 cm |
| ACT, layer3 | 45 / 5 | 12×16 overhead, 6×8 hand | 16,000 | 9/20 (45%) | 13/20 | 17/20 | 12/20 | 2.8 cm |
| **ACT, layer3 + crop** | **140 / 10** | 12×16 overhead (cropped to the work area), 6×8 hand | 28,000 | **14/20 (70%)** | **15/20** | **19/20** | **17/20** | **1.1 cm** |
| ACT, layer3 + crop, overhead layer3 fine-tuned | 140 / 10 | as above, overhead layer3 trained | +9,000 (from the row above) | 14/20 (70%) | 16/20 | 17/20 | 19/20 | 0.9 cm |
| Scripted expert (reference) | – | true object poses | – | 92–98% | | | | |

*Reach error: distance from the grasp point to the nearest object at the moment the
hand closes (15–18 grasps on seeds 1000–1004).*

Notes:
- The layer4 run was stopped at step 4,000 when its coarse features turned out to limit
  precision (each cell covers ~10 cm of table), so part of its gap is training time.
- The third run changed two things at once (3× the demonstrations and the overhead crop),
  so the gain can't be split between them.
- Validation L1 (0.074, 0.048, 0.039) is not comparable across the last run, which used
  10 validation episodes instead of 5.
- Fine-tuning started from the 70% model and trained ResNet18's layer3 for the overhead
  camera (from cached layer2 features, BatchNorm frozen, backbone lr 1e-5). Best of 15,000
  steps was step 9,000. On the same validation episodes, L1 fell from 0.0388 to 0.0328 and
  the mean reach error from 2.0 cm to 1.2 cm, with no repeated grasps on seeds 1000–1004.
  The success rate stayed at 14/20, but the failing seeds changed (only 1002 and 1009 fail
  for both), so 20 seeds are too few to tell the two models apart.

### Larger evaluation: 70 seeds

The two layer3 + crop models were also run on 50 more unseen layouts (seeds 1020–1069) and
combined with the 20 above:

| Model | Seeds 1000–1019 | Seeds 1020–1069 | **All 70** | Red cube | Blue ball | Yellow star |
|---|---|---|---|---|---|---|
| layer3 + crop | 14/20 | 36/50 | **50/70 (71%)** | 56/70 | 67/70 | 58/70 |
| + overhead layer3 fine-tuned | 14/20 | 41/50 | **55/70 (79%)** | 61/70 | 65/70 | 66/70 |

The models disagree on 25 seeds: the fine-tuned one wins 15, the other wins 10. A paired
sign test on those gives p ≈ 0.42, so the 8-point gain is likely but not yet
statistically established. The clearest change is the yellow star (58 → 66 of 70), the
last object picked, which fits a tighter reach leaving more time in the 750-step horizon.

Per-seed tables: `act_ft/eval_50.md`, `act/eval_50.md`, `act_ft/eval_best.md`, `act/eval_best.md`, `act_layer3_45ep/eval_best.md`, `act_layer4/eval_best.md`.
