# 06 · 70-seed Comparison: 70% Model vs Fine-Tuned

**What this is.** Both the 70% model (04) and the fine-tuned model (05) were run on **50 more unseen layouts** (seeds 1020–1069) and combined with the original 20 (1000–1019), to tell apart two models that tied on 20 seeds. The two evaluations ran at the same time (6 threads each, about 150 s per episode).

**Source files (local):** `hand_sort/checkpoints/act/eval_50.md`, `eval_50_log.txt` and `hand_sort/checkpoints/act_ft/eval_50.md`, `eval_50_log.txt`

---

## Results

| Model | Seeds 1000–1019 | Seeds 1020–1069 | **All 70** |
|---|---|---|---|
| 70% model (04) | 14/20 | 36/50 (72%) | **50/70 (71%)** |
| Fine-tuned (05) | 14/20 | 41/50 (82%) | **55/70 (79%)** |

### Per Object, all 70 Seeds

| Model | Red cube | Blue ball | Yellow star |
|---|---|---|---|
| 70% model | 56/70 (80%) | 67/70 (96%) | 58/70 (83%) |
| Fine-tuned | **61/70 (87%)** | 65/70 (93%) | **66/70 (94%)** |

### Seed by Seed

| Outcome | Seeds | Count |
|---|---|---|
| Both succeed | – | 40 |
| Only the fine-tuned model succeeds | 1007, 1008, 1010, 1014, 1026, 1028, 1033, 1036, 1037, 1041, 1044, 1045, 1046, 1052, 1060 | 15 |
| Only the 70% model succeeds | 1006, 1011, 1013, 1017, 1021, 1024, 1031, 1062, 1064, 1068 | 10 |
| Both fail | 1002, 1009, 1030, 1035, 1056 | 5 |

An exact sign test on the 25 seeds where they disagree (15 against 10) gives **p ≈ 0.42**.

## Takeaways

- The fine-tuned model is ahead by **8 points (79% against 71%)**, mostly from the **yellow star** (+8 seeds) and the red cube (+5). The star is picked last, so tighter reaches leave more time for it within the 750-step limit.
- The gain is **likely but not statistically proven**: with p ≈ 0.42, a gap this size could still come from chance. Around 200+ seeds would be needed to settle it.
- 5 seeds defeat both models; these are candidates for studying the remaining failures.
- The fine-tuned model is now the headline result (79%).
