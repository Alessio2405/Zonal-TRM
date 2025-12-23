# Zonal TRM (Baseline + 4 Regions + Coverage/Dropout + Chairman Router)

This is a **minimal, runnable PyTorch reference implementation** of:



1) **Baseline TRM**: inner recursion updates `z` `n_inner` times, then refines `y` once; repeated for `T_outer` passes with **T-1 no-grad** and **1 grad** pass; repeated for `N_sup` supervision steps with detach between steps.

2) **4 parallel regions** ("brain regions") with different hyperparameters:
   - `coverage[r]`: fraction of output positions updated each `y` step
   - `drop[r]`: probability of stochastically skipping the update (stochastic depth)
   - `n_inner[r]`: different inner recursion depths (different "frequencies")

   Training uses **loss on all regions** + a **q-head BCE** that predicts per-region correctness.
   Inference uses **hard-select by q** (argmax).

3) **Chairman router** (optional):
   - Learns soft weights over regions (softmax over a router MLP).
   - Adds optional diversity regularizers (router entropy + region-state cosine diversity).

## How this differs from TRM (the “Zonal TRM” extension)

Standard TRM is a **single trajectory**: one evolving pair `(y, z)` refined over recursion and supervision steps.

This repo adds a **multi-trajectory / multi-timescale** extension:

### 1) Parallel regions (R rollouts in parallel)
Instead of one `(y, z)`, we maintain:
- `(y[r], z[r])` for `r = 0..R-1`

All regions share the same weights (same update network), but each region can have different “diversity knobs”:

- **`coverage[r]`**: only a fraction of output positions are updated when refining `y`
- **`drop[r]`**: stochastic “skip update” probability applied to updates (stochastic depth)
- **`n_inner[r]`**: different inner recursion depths (“different frequencies”)

Intuition: run multiple “what-if” refinement trajectories in parallel with different compute/stochasticity, then pick (or combine) the best result.

### 2) Hard select by `q` (no learned router)
In `--mode zonal_hard`, inference is:
- compute `q[r]` per region
- pick `r* = argmax_r q[r]`
- output `y[r*]`

So it’s “4 diverse solvers, choose the most confident one”.

### 3) Optional “Chairman” router (learned soft selection)
In `--mode chairman`, instead of hard-picking one region, a small router outputs weights `w[r]` (softmax) and merges outputs:
- `y = Σ_r w[r] * y[r]`

### 4) Optional anti-collapse regularizers
Routers can collapse to always choosing one region. This repo optionally includes:
- **router entropy regularization** (encourage non-degenerate weights)
- **latent diversity regularization** (encourage region `z` states to differ)

These additions are experimental and not part of the original TRM paper.
---

## Quick start

```bash
python -m pip install torch
python train.py --mode baseline
python train.py --mode zonal_hard --regions 4
python train.py --mode zonal_hard --regions 4 --coverage 1.0,0.75,0.5,0.25 --drop 0.0,0.05,0.1,0.2 --n_inner_regions 1,2,4,8
python train.py --mode chairman --regions 4 --entropy_reg 0.01 --z_div_reg 0.01
```

---

## Toy task

Default task is a **sequence copy** problem:
- Input: random tokens length `L`
- Target: same tokens (copy)
- Model learns to iteratively refine `y` (logits over tokens)

Replace `trm/tasks.py` with your dataset/task. The model expects:
- `x_tokens`: LongTensor [B, L]
- `target_tokens`: LongTensor [B, L]

---

## Files

- `trm/model.py`: TRM core + zonal variants + router
- `trm/tasks.py`: toy dataset
- `train.py`: training script / CLI

## Credits / Attribution

This repository is an **unofficial research reproduction + extension** inspired by the arXiv paper:

- **“Transformative Recurrent Machines (TRM)”** (arXiv:2510.04871)  
  Source: https://arxiv.org/abs/2510.04871 (PDF: https://arxiv.org/pdf/2510.04871)

The baseline training loop and algorithmic structure implemented here (iterative latent recursion with `T-1` no-grad improvement passes followed by one gradient pass, repeated across supervision steps with detachment) is derived from the TRM paper. All modifications in this repo (multi-region “zonal” parallel rollouts, per-region coverage/dropout diversity, hard selection by a correctness/confidence head `q`, and an optional router/“chairman” with diversity regularization) are **original additions for experimentation** and are not claimed to be part of the original TRM work.

