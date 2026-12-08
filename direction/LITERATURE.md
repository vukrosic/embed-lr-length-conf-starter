# Closest published work

Closest paper: Bjorck et al. 2024 (arXiv 2409.19913, Scaling Optimal LR Across Token Horizons, ICLR 2025): one global learning rate under Adam, fitted against the token count; the best rate falls as tokens grow, also under muP. Every layer shares the rate, so the embedding is not separated.

Also close:
- Hayou and Liu 2025 (arXiv 2506.15025, Optimal Embedding Learning Rate in LLMs: The Effect of Vocabulary Size): embedding-to-hidden rate ratio vs width once the vocabulary is large, Adam, one run length.
- Arxiv 2605.21486 (Quantifying Hyperparameter Transfer and the Importance of Embedding Layer Learning Rate, 2026): under Adam the muP gain comes from a larger embedding rate; studies width transfer, not run length.
- Shulgin et al. 2026: theory for Muon-like optimizers, best rate ~ steps^-1/2, one rate for all layers.
- Yang et al. 2022 muP (2203.03466): embedding rate fixed in width; no run-length rule.
- Kunstner et al. 2024 (2402.19449): rare tokens learn slowly under heavy-tailed frequencies.
- Kalra and Barkeshli 2024 (arXiv 2406.09405, Why Warmup the Learning Rate?, NeurIPS 2024): warmup mainly lets a network tolerate a larger rate; one global rate, no per-layer split. Our warmup control is the per-layer version of their finding.
- Shulgin et al. 2026 full title: Deriving Hyperparameter Scaling Laws via Modern Optimization Theory (arXiv 2603.15958).

Gap this starter takes: hold the Muon rate on the hidden matrices fixed and move only the embedding rate (Adam); measure how its best value moves with the number of steps at two vocabularies (1,024 and 4,096), and test whether the embedding rate falls with steps like the global rate does (Bjorck et al.), or follows how often each embedding row is updated (row count, from the sister vocabulary pack). Nobody separates the embedding rate's run-length trend from the hidden rate's. After the runs, the gap narrowed to: under a proportional warmup the embedding rate rises with run length, and fixing the warmup removes most of that rise (the warmup length, not run length, moves it).

Verdict: PARTLY KNOWN (the global rate falls with tokens under Adam; the embedding rate alone vs run length, at fixed Muon rate, is not measured).
