# 03 · ACT with layer3 Features (45 episodes)

**What this is.** Same 45 / 5 demonstrations as 02, but using ResNet18's earlier layer3 feature map. The overhead camera keeps the full 12×16 grid (about 6 cm per cell); the hand camera is pooled down to 6×8. This tested whether finer image features fix the reach error.

**Source files (local):** `hand_sort/checkpoints/act_layer3_45ep/` → `train_log.txt`, `eval_best.md`, `reach_log.txt`, `config.json`

> The evaluation table in that folder names `checkpoints/act/best.pt` because the run was moved to `act_layer3_45ep/` afterwards.

---

## Training

4.09 M parameters, batch 16, learning rate 1e-4, 20,000 steps at about 0.6–0.8 s per step.

| Step | Validation L1 |
|---|---|
| 1,000 | 0.160 |
| 5,000 | 0.093 |
| 10,000 | 0.060 |
| 13,000 | 0.050 |
| **16,000** | **0.0475** (best, used below) |
| 20,000 | 0.049 |

Validation loss levelled off after about 15,000 steps.

## Evaluation (seeds 1000–1019)

| | Result |
|---|---|
| **All three sorted** | **9/20 (45%)** |
| Red cube | 13/20 |
| Blue ball | 17/20 |
| Yellow star | 12/20 |

Failed seeds: 1001, 1003, 1004, 1007, 1008, 1010, 1011, 1013, 1014, 1015, 1018.

### Reach Error (seeds 1000–1004)

| | layer4 (02) | **layer3** |
|---|---|---|
| Median | 5.4 cm | **2.8 cm** |
| Mean | 7.3 cm | **3.0 cm** |
| Grasps | 18 | 18 |

## Takeaways

- Finer features **roughly halved the reach error** and more than doubled the success rate (20% → 45%).
- Reaches were still often 3–5 cm off, and most failures were on the red cube (7 seeds) and the star (8 seeds), with repeated grasps on both.
- With only 45 training episodes, the model was likely short of data, which led to recording 100 more (see 04).
