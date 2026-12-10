# Limitations

This project shows that ACT can learn a three-object sorting task from camera images on a laptop CPU, reaching **79% full success on 70 unseen layouts**. This page sets out what that result does *not* show, and where the setup is simpler than a real robot.

For how the model works, see [ACT Explanation](ACT%20Explanation.md). For the full results, see [ACT Results](ACT%20Results.md), and for the dataset, [Demo Dataset](Demo%20Dataset.md).

---

## 1. The task and simulation

| Limitation | What it means |
|---|---|
| **Simulation only** | Everything runs in MuJoCo. No part of the policy has been tested on real hardware, and the images are clean renders with no sensor noise, motion blur or camera calibration error. |
| **No visual variation** | Only the objects' positions and rotations change between episodes. Lighting, colours, table texture and camera positions never change, so the policy may depend on details that a real scene would not keep fixed. |
| **Grasp assist (adhesion)** | The palm and fingertips stick to objects once the hand closes. This makes grasps much more forgiving than friction alone, so the success rate overstates how well the hand actually grasps. |
| **Simplified hand control** | The hand sits on a floating 4-DoF base (x, y, z, yaw), not an arm, so there are no arm joints, reach limits or arm collisions to plan around. One `grip` value closes every finger together. The wrist never rotates (`base_yaw` is always 0). |
| **One fixed task** | Always the same three objects, the same three lanes, and the same order (cube → ball → star). The policy has not been tested on new objects, extra objects, different orders or different lane positions. |
| **Small, well-separated work area** | Objects spawn in a 24 × 40 cm area, kept apart from each other. Cluttered or touching objects are not covered. |
| **Loose success check** | An object counts as sorted when its position is inside its lane's area. How neatly it was placed, or whether it was knocked around on the way, is not measured. |

## 2. The data

- **Expert-only demonstrations.** All 150 episodes come from a scripted expert that knows the true object positions. Each one is a clean success. The policy therefore sees almost no examples of recovering from a missed grasp or a dropped object, which is where most of its failures come from.
- **Only successes were kept.** Recording skipped the 12 seeds (of 162) where the expert failed, so the hardest layouts may be under-represented in training.
- **One behaviour per layout.** The expert always moves the same way for a given layout, so the data has little of the variety that human demonstrations would give.
- **Modest size.** 150 episodes (about 64 minutes of motion). The jump from 50 to 150 demonstrations helped a lot, which suggests the model is still limited by data.

## 3. The model

- **Mostly frozen image backbone.** ResNet18 keeps its ImageNet weights. Only layer3 for the overhead camera was fine-tuned in the best model. The hand camera still uses frozen features averaged down to a 6×8 grid, so it gives only coarse detail.
- **Small model.** 4.1 M trainable parameters (6.2 M with the fine-tuned layer3), much smaller than the original ACT, so it fits CPU training. A larger model was not tried.
- **Reach precision on the red cube.** The fine-tuned model closes the hand about 2 cm from the cube, against under 1 cm for the ball and star. The cube remains the most common failure (9 of 70 seeds).
- **Fixed time limit.** Episodes stop after 750 steps (30 s). A policy that misses a grasp and retries can run out of time, especially on the star, which is picked last.
- **Slower than real time on this CPU.** A 30 s episode takes about 100 s to run, mostly the image backbone and transformer at every step. A real robot at 25 Hz would need a faster CPU, a GPU, or a lighter model.

## 4. The evaluation

- **Same conditions as training.** The test layouts are new random seeds (1000–1069), but drawn from the same spawn area, objects and scene. This measures generalisation to new positions only, not to new scenes.
- **70 layouts is still a small sample.** The fine-tuned model leads 55/70 to 50/70, but a sign test on the 25 seeds where they disagree gives p ≈ 0.42. The gain is likely, but not proven.
- **One training run per setup.** Each configuration was trained once, so the spread between runs with different random starts is unknown. Some of the differences between models may be run-to-run luck.
- **Changes made together.** The jump from 45% to 70% came from adding 100 demonstrations *and* cropping the overhead image at the same time, so the gain can't be split between them. The layer4 model was also stopped early, so its low score partly reflects less training.
- **Reach error from a few seeds.** The reach-error figures come from seeds 1000–1004 only (15–18 grasps per model).
- **Each layout is run once.** The simulation is repeatable, so a seed always gives the same result for the same model. This shows how results vary across layouts, not how a run varies with small disturbances on the same layout.

## 5. Compute and reproducibility

- **CPU only, and slow.** Feature caching takes 35–75 minutes, training takes 4–5 hours, and a 70-layout evaluation takes about 2–3 hours on an i7-1260P. This limited how many ideas could be tried.
- **Large disk use.** The dataset is 10 GB, the layer3 feature cache 11.7 GB and the fine-tuning cache another 9.4 GB. None of these are in git.
- **Re-recording not verified.** Each episode depends only on its seed, so the same commands should give the same data, but this hasn't been checked by recording again. Results may also shift with a different MuJoCo or PyTorch version.
- **Little hyperparameter tuning.** Learning rates, chunk size, KL weight and model size were set once from the ACT paper and CPU limits, not searched.

---

## What would address them

| Limitation | Possible next step |
|---|---|
| Few recovery examples | Record demonstrations that start from the policy's own mistakes (DAgger-style), or add noise to the expert and record its corrections |
| Uncertain comparisons | Evaluate on 200+ layouts, and train each setup with 2–3 random seeds |
| Red cube reach | Fine-tune the hand camera's backbone as well, or keep it at full 12×16 resolution |
| Time limit | Longer horizon, or a faster policy so retries fit in the time |
| Grasp assist | Re-record with `--no-adhesion` and a retuned expert |
| Fixed scene | Randomise lighting, colours, textures and camera positions during recording |
| Real-time speed | Smaller backbone, fewer transformer layers, or running every few steps with action chunks |
