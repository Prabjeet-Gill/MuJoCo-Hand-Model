# Interim Results

These files record every stage of testing, in the order it happened. Each one starts with a short intro on what was tested and why, then its results and what was learned. All ACT evaluations use layouts never seen in training (seeds 1000 and up), a 750-step limit and temporal ensembling.

| # | File | What it tests | Headline |
|---|---|---|---|
| 01 | [Demo Recording](01%20Demo%20Recording.md) | Scripted expert recording the 150 training demonstrations | Expert 150/162 (93%) |
| 02 | [ACT layer4](02%20ACT%20layer4.md) | First ACT model, coarse 6×8 features, 45 episodes | 4/20 (20%), reach 5.4 cm |
| 03 | [ACT layer3, 45 episodes](03%20ACT%20layer3%2045%20episodes.md) | Finer 12×16 overhead features | 9/20 (45%), reach 2.8 cm |
| 04 | [ACT layer3 + crop, 150 episodes](04%20ACT%20layer3%20crop%20150%20episodes.md) | 3× the data and a cropped overhead view | 14/20 (70%), reach 1.1 cm |
| 05 | [ACT fine-tuned layer3](05%20ACT%20fine-tuned%20layer3.md) | Training the overhead camera's layer3 on a CPU | 14/20 (70%), reach 0.9 cm |
| 06 | [70-seed comparison](06%2070-seed%20comparison.md) | 04 vs 05 on 70 layouts | 50/70 (71%) vs **55/70 (79%)** |

## Progress at a Glance

| Stage | All three sorted | Median reach error | What changed |
|---|---|---|---|
| Scripted expert | 93% | – | Uses true object positions |
| 02 | 20% | 5.4 cm | – |
| 03 | 45% | 2.8 cm | layer4 → layer3 features |
| 04 | 70% | 1.1 cm | 45 → 140 training episodes, overhead crop |
| 05 / 06 | **79%** (70 seeds) | **0.9 cm** | Overhead layer3 fine-tuned |

Reach error is the distance from the grasp point to the nearest object when the hand closes, on seeds 1000–1004.

## See Also

- [ACT Results](../ACT%20Results.md): the combined results table
- [ACT Explanation](../ACT%20Explanation.md): how the model is trained
- [Limitations](../Limitations.md): what these results don't show
- [Demo Dataset](../Demo%20Dataset.md): the dataset itself

The raw files each summary is based on (training logs, per-seed tables, reach logs) are in the local `hand_sort/checkpoints/` and `hand_sort/data/hand_sort/` folders and are listed at the top of each file.
