# Warmup Length Moves the Best Embedding Learning Rate More Than Run Length

## Abstract

How long the warmup lasts moves the best embedding learning rate more than how long the run lasts. Rules for one shared rate say a longer run needs a smaller rate (Bjorck et al., 2024). We test this for the embedding layer alone, with the Muon rate on the hidden matrices held fixed, in small transformers at two vocabularies and run lengths from 25 to 400 steps. With warmup set as a share of the run, the best embedding rate rises with run length instead, 5- to 8-fold over this range, so rules that lower it for longer runs lose more than keeping a rate tuned at 200 steps. With warmup fixed at 10 steps, the best rate changes far less with length, and a longer warmup raises it at every length we tried. A rate tuned on a short run with a proportional warmup is therefore too small for longer runs. Main limit: the fixed-warmup control covers one vocabulary, the optimum is flat at 400 steps, and all models have under 500k parameters and run on CPU.

![](figs/fig1_main.png)

**Figure 1.** With warmup at 5% of the run, the best embedding learning rate rises with run length; with warmup fixed at 10 steps it stays between 0.06 and 0.12. (a) Loss above the best run of each sweep against the embedding learning rate, vocabulary 1,024, Muon rate fixed at 0.01 (dashed); stars mark the best value (parabola refit). Short runs punish a large embedding rate hard. (b) Best embedding rate against training steps. Blue and red: warmup 5% of the steps (1 step at 25 steps, 20 steps at 400). Green squares: vocabulary 1,024 with warmup fixed at 10 steps. Dotted and dashed lines: the tokens^-0.32 rule (Bjorck et al. 2024) and the steps^-1/2 rule (Shulgin et al. 2026), both anchored at the 200-step best. Weakest setting: the fixed-warmup line is at vocabulary 1,024 only, and each best value is uncertain by about a factor of 1.5 because the optimum is flat.

## 1 Introduction

The embedding layer is a table with one row per token. In most small-model recipes Adam trains it with its own learning rate while the hidden matrices use another optimizer, here Muon. When a run is made longer, people lower the learning rate: Bjorck et al. (2024) fit the best rate as falling with the token count, and Shulgin et al. (2026) derive a steps^-1/2 rule for Muon-like optimizers. Both treat one rate shared by every layer. A practitioner who tunes the embedding rate on a short run and then trains longer does not know whether to lower it too.

We hold the Muon rate fixed at 0.01 and sweep only the embedding rate at five run lengths (25-400 steps) and two vocabularies, then repeat every length at vocabulary 1,024 with the warmup fixed at 10 steps. We find:

1. **Under a proportional warmup the best embedding rate rises with run length.** At vocabulary 1,024 it grows from 0.026 to 0.12 between 25 and 400 steps (fitted slope steps^0.50); at vocabulary 4,096 from 0.024 to 0.18 (steps^0.80). Every best value is inside its swept range (Section 3.1).
2. **Rules that lower the embedding rate for longer runs cost loss in short runs.** Away from the 200-step anchor, the tokens^-0.32 and steps^-1/2 rules cost 0.049 and 0.065 loss on average, keeping the 200-step value costs 0.024, and most of each gap comes from runs shorter than 200 steps (Section 3.2).
3. **Warmup length, not run length, moves the best rate.** With warmup fixed at 10 steps the best rate stays between 0.06 and 0.12 from 25 to 400 steps. At every run length with two warmups, the longer warmup has the larger best rate (Section 3.3).
4. **Row counts explain the vocabulary trend but not the run-length trend.** At a fixed run length, rarer rows want a larger rate; across run lengths under a proportional warmup, rows seen more often want a larger rate, so row count alone does not set the best rate once the run length changes (Section 3.4).

Who it is for: anyone who tunes per-layer learning rates on short runs, and anyone who sets warmup as a share of the run.

## 2 Setup

**Model and optimizers.** A decoder-only transformer with RMSNorm, rotary position embeddings, QK-norm, a SwiGLU MLP, no biases and an untied output head; width 48, two layers, two heads. It has 154k parameters at vocabulary 1,024 and 449k at 4,096, of which 56k are outside the embedding and head. Muon (Nesterov momentum 0.95, 5 Newton-Schulz steps, rate 0.01) updates the block matrices; Adam updates the embeddings, the output head (rate 0.01) and the norm gains. Text is FineWeb-Edu with BPE vocabularies of 1,024 and 4,096 tokens. Batch 16, window 64 tokens (1,024 tokens per step). Warmup-stable-decay schedule: linear warmup over 5% of the steps (rounded), then constant, then the last 30% decaying to zero. Validation loss on 32,768 held-out tokens.

**Sweeps.** Each sweep varies only the embedding rate over 7-9 values on a factor-2 grid between 0.0025 and 1.28. Run lengths are 25, 50, 100, 200 and 400 steps, which gives warmups of 1, 2, 5, 10 and 20 steps. The control repeats vocabulary 1,024 at every length with warmup fixed at 10 steps; at 200 steps this is the same run.

**Runs.** 38 reused runs at 200 steps (vocabularies 512-8,192, from an earlier pack on the same code) and 100 new runs on a shared 4-core CPU server, one thread each, 3-58 s per run there. Two reused cells rerun on the server matched to 0.003 loss.

**Best value and cost.** For each sweep we take the lowest-loss rate and refine it with a parabola in log rate through its two neighbours. The cost of a rule is the loss at the rule's rate (interpolated in log rate; past the grid edge, the edge slope continued) minus the lowest loss of the sweep. Near the optimum, neighbouring rates differ by up to 0.015 loss without a trend, so each best value is uncertain by about a factor of 1.5.

## 3 Results

| Steps | 1,024 | 4,096 | 1,024, warmup 10 |
|---|---|---|---|
| 25 | 0.026 / 0.046 | 0.024 / 0.029 | 0.095 / 0.104 |
| 50 | 0.060 / 0.052 | 0.035 / 0.053 | 0.117 / 0.090 |
| 100 | 0.082 / 0.048 | 0.082 / 0.109 | 0.090 / 0.064 |
| 200 | 0.086 / 0.053 | 0.148 / 0.090 | 0.086 / 0.053 |
| 400 | 0.124 / 0.026 | 0.185 / 0.079 | 0.059 / 0.043 |

**Table 1.** Columns are vocabularies. Each cell: best embedding learning rate / loss lost by setting the embedding rate equal to the Muon rate (0.01). Warmup is 5% of the steps except in the last column (fixed at 10 steps). Every best value is inside its swept range.

### 3.1 The best embedding rate rises with run length

At vocabulary 1,024 the best rate grows at every doubling from 25 to 400 steps, from 0.026 to 0.12, a power-law slope of 0.50 (standard error 0.11, 5 points). The largest single doubling, 25 to 50 steps, carries about half of the rise. At vocabulary 4,096 it grows at every doubling from 0.024 to 0.18, slope 0.80 (standard error 0.08, 5 points). Short runs are also less forgiving of a large rate: at 25 steps a rate 8 times above the best costs 0.11 loss, at 400 steps 0.045 (Figure 1a).

### 3.2 Rules that lower the rate for longer runs cost loss in short runs

We score five published ways of moving a tuned embedding rate to a new run length (Table 2). Every rule except the first is anchored at each vocabulary's 200-step best, and the costs are averaged over the other 8 sweeps. Rules that lower the rate with length point the wrong way and cost most in the shortest runs, where they push the rate highest: the steps^-1/2 rule costs 0.21 loss at 25 steps and vocabulary 4,096. At 400 steps, and with warmup fixed at 10 steps, every anchored rule costs 0.017 loss or less on average. Setting the embedding rate equal to the Muon rate costs 0.026-0.11 loss in every sweep.

| Rule for the embedding rate | 8 sweeps | Under 200 steps | 400 steps | Warmup 10 steps |
|---|---|---|---|---|
| One rate for every group, = Muon rate (Liu et al. 2025) | 0.055 | 0.056 | 0.052 | 0.075 |
| No step term, keep the 200-step value (muP; Hayou and Liu 2025) | 0.024 | 0.032 | 0.002 | 0.001 |
| Falls as tokens^-0.32 (Bjorck et al. 2024) | 0.049 | 0.064 | 0.005 | 0.002 |
| Falls as steps^-1/2 (Shulgin et al. 2026) | 0.065 | 0.085 | 0.007 | 0.005 |
| Falls as 1/row count, equal movement per row (Yu et al. 2025) | 0.120 | 0.156 | 0.012 | 0.017 |
| Row count^-0.58, fitted on vocabulary sweeps, one anchor | 0.087 | 0.115 | 0.005 | 0.007 |
| Power law in steps fitted here per vocabulary (in-sample) | 0.002 | 0.002 | 0.001 | |

**Table 2.** Cost of each rule, loss above the best run of the sweep. Columns 1-3: vocabularies 1,024 and 4,096 with warmup at 5% of the steps (8 sweeps, 6 of them under 200 steps, 2 at 400 steps). Column 4: vocabulary 1,024 with warmup fixed at 10 steps (4 sweeps).

### 3.3 Warmup length, not run length, moves the best rate

A 25-step run with a 5% warmup warms up for 1 step, so Adam's first updates on the embedding come at the full rate. Repeating vocabulary 1,024 with warmup fixed at 10 steps gives best rates of 0.095, 0.12, 0.090, 0.086 and 0.059 at 25, 50, 100, 200 and 400 steps: a 16-fold longer run moves the best rate by at most a factor of 2, against 4.8 with the proportional warmup. The fitted slope is -0.18 (standard error 0.08), and half of the fall from 50 to 400 steps sits in the last doubling, so we do not claim a fall. Holding the run length and changing only the warmup, the longer warmup has the larger best rate at all four lengths where we have both: 1 against 10 steps at 25 steps (0.026 against 0.095), 2 against 10 at 50 steps, 5 against 10 at 100 steps, and 10 against 20 at 400 steps (0.059 against 0.124) (Figure 2a). The longer warmup itself costs loss in the shortest run (5.67 against 5.57 at 25 steps), so a low embedding rate is the right choice for a 1-step warmup; it just does not carry to longer runs. This matches Kalra and Barkeshli (2024), who found that warmup mainly lets a network tolerate a larger rate. Weakest point: at 400 steps each sweep varies by under 0.015 loss over rates 0.04-0.16, so that pair rests on a flat optimum.

![](figs/fig2_warmup.png)

**Figure 2.** (a) Vocabulary 1,024: best embedding rate against warmup length, one line per run length; the left point of each line is the 5% warmup, the 10-step point is the control (at 400 steps the 5% warmup is the right point). In every pair the longer warmup has the larger best rate. (b) Best embedding rate against the median number of times an embedding row is seen in the run, warmup at 5% of the steps. Across run lengths the rate rises with the row count; the row count^-0.58 line fitted on vocabulary sweeps at 200 steps points the other way.

### 3.4 Row counts do not explain the run-length trend

An earlier pack on the same code found that, at a fixed run length, the best embedding rate rises with vocabulary roughly as the median row count to the power -0.58: a rarely seen row wants a larger step. If the row count set the rate, a longer run, which shows every row more often, would want a smaller rate. Under the proportional warmup it wants a larger one (Figure 2b). Pooled over vocabularies and lengths, the slope of log best rate against log median row count is 0.07 (standard error 0.18, 13 sweeps), so the row count alone does not predict the best rate across run lengths, and the row-count rule fitted across vocabularies costs 0.087 loss when carried across lengths (Table 2).

## 4 Related work

Bjorck et al. (2024) is the closest paper: they fit how the best learning rate falls with the token horizon for Adam-trained language models, with one rate for every layer, also under muP. We separate the embedding rate and find that at small scale its trend with run length depends on how warmup is set. Shulgin et al. (2026) derive a best rate proportional to steps^-1/2 for optimizers built on a linear minimization oracle, which include Muon. Hayou and Liu (2025) derive how the embedding rate should scale with width when the vocabulary is large; a 2026 study of hyperparameter transfer (arXiv 2605.21486) finds that most of muP's benefit under Adam comes from a larger embedding rate. Kalra and Barkeshli (2024) show that warmup mainly lets a network tolerate a larger rate, and Liu et al. (2020) tie Adam's need for warmup to the variance of its early updates. Yang et al. (2022) set embedding rates by width with muP. Muon (Jordan et al. 2024; Liu et al. 2025) is the hidden-layer optimizer here.

## 5 Limits and open questions

Models have 154k-449k parameters and two layers; all runs are single CPU runs, and there is no GPU check. Runs last 25-400 steps; the 400-step runs took 27-58 s each on one CPU thread, while the reproduce grid runs take 3-8 s. The fixed-warmup control is at vocabulary 1,024 only and uses one warmup length; a grid of warmup lengths at each run length would say whether the best rate follows the warmup steps or the warmup share. The Muon rate and the head rate were fixed at 0.01, so the optimizer split was not varied, and there is no Adam-only comparison. The optimum is flat, so single best values scatter by about a factor of 1.5. Open questions are in direction/IDEAS.md.

## References

- Bjorck, J., Benhaim, A., Chaudhary, V., Wei, F., and Song, X. Scaling optimal LR across token horizons. ICLR 2025. arXiv:2409.19913.
- Shulgin, E., von Rütte, D., Zhang, T., Ajroldi, N., Schölkopf, B., and Orvieto, A. Deriving hyperparameter scaling laws via modern optimization theory. arXiv:2603.15958, 2026.
- Hayou, S. and Liu, L. Optimal embedding learning rate in LLMs: The effect of vocabulary size. arXiv:2506.15025, 2025.
- Quantifying hyperparameter transfer and the importance of embedding layer learning rate. arXiv:2605.21486, 2026.
- Kalra, D. S. and Barkeshli, M. Why warmup the learning rate? Underlying mechanisms and improvements. NeurIPS 2024. arXiv:2406.09405.
- Liu, L., Jiang, H., He, P., Chen, W., Liu, X., Gao, J., and Han, J. On the variance of the adaptive learning rate and beyond. ICLR 2020. arXiv:1908.03265.
- Yang, G., Hu, E. J., Babuschkin, I., Sidor, S., Liu, X., Farhi, D., Ryder, N., Pachocki, J., Chen, W., and Gao, J. Tensor Programs V: Tuning large neural networks via zero-shot hyperparameter transfer. arXiv:2203.03466, 2022.
- Yu, D., Cohen, E., Ghazi, B., Huang, Y., Kamath, P., Kumar, R., Liu, D., and Zhang, C. Scaling embedding layers in language models. arXiv:2502.01637, 2025.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024. https://kellerjordan.github.io/posts/muon/
- Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., et al. Muon is scalable for LLM training. arXiv:2502.16982, 2025.
- Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., and Wolf, T. The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557, 2024.
