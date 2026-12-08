# Baselines: rules for moving the embedding learning rate to a new run length

Score on this pack's test: loss above the best run of each sweep when the embedding learning rate is set by the rule. Columns: mean over the 8 sweeps away from the 200-step anchor (vocabularies 1,024 and 4,096, 25-400 steps, warmup 5% of steps), and over the 4 vocabulary-1,024 sweeps with warmup fixed at 10 steps. Every rule except the first starts from each vocabulary's best rate at 200 steps. Computed by analysis/analyze.py into runs/rules.json.

| # | Method or rule | Source | What it predicts | How to score it here | Score (8 sweeps / warmup 10) |
|---|---|---|---|---|---|
| 1 | One rate for every group | Liu et al. 2025 (arXiv:2502.16982) | embedding rate = Muon rate 0.01 at every length | rate 0.01 in every sweep | 0.055 / 0.075 |
| 2 | No step term (muP, embedding-rate theory) | Yang et al. 2022 (arXiv:2203.03466); Hayou and Liu 2025 (arXiv:2506.15025) | rate tuned once is kept for any run length | 200-step best kept | 0.024 / 0.001 |
| 3 | Best rate falls as tokens^-0.32 | Bjorck et al. 2024 (arXiv:2409.19913) | rate x (steps/200)^-0.32 | anchored at 200 steps | 0.049 / 0.002 |
| 4 | Best rate falls as steps^-1/2 (LMO theory, covers Muon) | Shulgin et al. 2026 (arXiv:2603.15958) | rate x (steps/200)^-0.5 | anchored at 200 steps | 0.065 / 0.005 |
| 5 | Equal total movement per embedding row | Yu et al. 2025 (arXiv:2502.01637) | rate proportional to 1/row count, = steps^-1 at fixed vocabulary | anchored at 200 steps | 0.120 / 0.017 |
| | row count^-0.58, fitted on vocabulary sweeps (earlier pack) | embed-lr-vocab-starter | rate x (row count ratio)^-0.58, one anchor at vocabulary 1,024 | anchored at vocabulary 1,024, 200 steps | 0.087 / 0.007 |
| | power law in steps fitted per vocabulary (in-sample) | runs/summary.json | steps^0.50 (1,024), steps^0.80 (4,096) | in-sample | 0.002 / - |
