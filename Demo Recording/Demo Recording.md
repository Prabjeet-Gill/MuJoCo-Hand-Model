# 01 · Demonstration Recording

**What this is.** Before any learning, the scripted expert was run on random layouts and every successful episode was saved as a training demonstration. The expert reads the objects' true positions, so this stage tests the expert and the recorder, not ACT. Its success rate is the reference level for the learned policy.

**Source files (local):** `hand_sort/data/hand_sort/RESULTS.md`, `record_log.txt`, `record_log_2.txt`

---

## Results

| Run | Episodes saved | Seeds | Saved / attempts | Time |
|---|---|---|---|---|
| 1 | `episode_0` – `episode_49` | 0–54 | 50 / 55 (91%) | ~34 min |
| 2 | `episode_50` – `episode_149` | 55–161 | 100 / 107 (93%) | ~70 min |
| **Total** | **150** | **0–161** | **150 / 162 (93%)** | |

| Metric | Value |
|---|---|
| Steps per episode | mean 636, min 578, max 694 |
| Episode length | mean 25.5 s (23.1–27.8 s) at 25 fps |
| Total | 95,453 steps (63.6 min of motion) |
| Cameras | `top` and `hand_cam`, 320×240 RGB |
| Dataset size | 10.0 GB (66.8 MB per episode) |

### Where the Expert Failed

12 of 162 seeds were not saved because an object didn't reach its lane:

| Object not sorted | Seeds | Count |
|---|---|---|
| Red cube | 0, 41, 108, 125, 141, 148 | 6 |
| Blue ball | 53, 127, 128 | 3 |
| Yellow star | 14, 21, 139 | 3 |

## Takeaways

- The expert sorts all three objects about **93%** of the time, which is the ceiling a perfect imitation could reach.
- The **red cube** is the expert's hardest object too, which matches where ACT later fails most.
- Only successes were kept, so the dataset contains no recovery from mistakes.
