# Research direction

- Question (one sentence): At a fixed Muon learning rate, how does the best embedding learning rate change with training steps, and does the slope depend on vocabulary?
- One-sentence result: With warmup at 5% of the run the best embedding rate rises with run length (x4.8 at vocabulary 1,024, x7.7 at 4,096 from 25 to 400 steps), the opposite of the global-rate rules; with warmup fixed at 10 steps it stays between 0.06 and 0.12, so the warmup length, not the run length, moves it.
- Findings (numbers, runs, how they were checked):
  1. Warmup 5% of steps: best embedding rate 0.026, 0.060, 0.082, 0.086, 0.124 at 25-400 steps (vocabulary 1,024, slope +0.50, se 0.11) and 0.024, 0.035, 0.082, 0.148, 0.185 (vocabulary 4,096, slope +0.80, se 0.08). All 10 best values are interior to their 9-point grids (runs/summary.json).
  2. Warmup fixed at 10 steps, vocabulary 1,024: 0.095, 0.117, 0.090, 0.086, 0.059 (slope -0.18, se 0.08; half the fall is in the last doubling, so no fall is claimed).
  3. At each run length with two warmups (25, 50, 100, 400 steps), the longer warmup has the larger best rate: 1 vs 10 steps gives 0.026 vs 0.095; 10 vs 20 steps at 400 steps gives 0.059 vs 0.124 (flat optimum there).
  4. Rule costs, anchored at the 200-step best, 8 off-anchor sweeps (runs/rules.json): keep the 200-step value 0.024, tokens^-0.32 0.049, steps^-1/2 0.065, 1/row count 0.120, embedding = Muon rate 0.055. The gaps come from runs under 200 steps; at 400 steps and with fixed warmup every anchored rule averages 0.017 or less.
  5. Pooled best rate against median row count: slope +0.07 (se 0.18, 13 sweeps); the row-count account from the vocabulary pack does not carry across run lengths.
  6. 38 reused runs (200 steps, vocabulary 512-8,192) + 100 new runs on a rented CPU server; two reused cells rerun matched to 0.003.
- Who it is for (one sentence): anyone who tunes per-layer learning rates on short runs, or sets warmup as a share of the run, and then trains longer.
- What is not shown yet: a GPU check, sizes above 449k parameters, a grid of warmup lengths (steps vs share), the fixed-warmup control at vocabulary 4,096, runs past 400 steps, other data, and an Adam-only comparison.
