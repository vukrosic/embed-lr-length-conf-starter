<!-- starter-top:start -->
# Warmup Length Moves the Best Embedding Learning Rate More Than Run Length

**Paper starter** · LLM training: learning rate, Muon, schedules · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** At a fixed Muon learning rate, how does the best embedding learning rate change with training steps, and does the slope depend on vocabulary?

**Result:** With warmup at 5% of the run the best embedding rate rises with run length (x4.8 at vocabulary 1,024, x7.7 at 4,096 from 25 to 400 steps), the opposite of the global-rate rules; with warmup fixed at 10 steps it stays between 0.06 and 0.12, so the warmup length, not the run length, moves it.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/embed-lr-length-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/embed-lr-length-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/embed-lr-length-conf-starter
cd embed-lr-length-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each run below takes 3-60 s on one CPU core (25-400 steps, vocabulary 1,024 or 4,096). Base command (add the flags listed):

    python3 testbed/train.py --data data/fineweb_v1024 --d 48 --layers 2 --heads 2 --seq 64 --batch 16 --lr 0.01 --head_lr 0.01 --sched wsd --decay 0.3 --eval_tokens 32768 --out runs/new.jsonl

**Warmup steps or warmup share?** At --steps 100 and 400, sweep --emb_lr 0.01-0.32 at --warmup_steps 2, 5, 10, 20, 40. If the best rate depends only on warmup steps, the curves line up on a steps axis; if on the share, on a share axis. This decides how to transfer a tuned rate.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Warmup Length Moves the Best Embedding Learning Rate More Than Run Length".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
Paper starter with environment, code, experiments and direction by Vuk Rosić.

Finding: with the Muon rate fixed and warmup at 5% of the run, the best embedding learning rate rises 5- to 8-fold from 25 to 400 steps, the opposite of rules that lower the rate for longer runs; with warmup fixed at 10 steps it stays between 0.06 and 0.12 at every length, so the warmup length moves it, not the run length. Paper: PAPER.pdf (source PAPER.md). Rerun the main comparison: reproduce.sh (12 runs of 3-8 s).

## What is inside

| Path | What it is |
|---|---|
| testbed/ | Decoder-only transformer (RMSNorm, RoPE, QK-norm, SwiGLU, no biases, untied head), Muon on block matrices and Adam on embeddings, norms and head, WSD / cosine / constant schedules with warmup as a share or a fixed number of steps. Each run appends one JSON row. |
| data/ | FineWeb-Edu token files, BPE vocabularies 1,024 and 4,096 (built by testbed/prepare_data, see data/README.md). |
| runs/index_rows | 38 reused 200-step runs (vocabulary 512-8,192) from the embed-lr-vocab pack. |
| runs/new | 100 new runs: embedding-rate sweeps at 25-400 steps for vocabularies 1,024 and 4,096, plus the fixed 10-step warmup control at vocabulary 1,024. |
| runs/summary, runs/rules | Best rate per sweep, fitted slopes, and the cost of each rule. |
| runs/grids/ | The run lists sent to the server and the small runner used there. |
| analysis/ | analyze (best values, fits, rule costs, both figures, the reproduce grid), run_grid and check_repro. |
| baselines/README.md | 5 published rules for moving a learning rate to a new run length and their scores. |
| direction/ | DIRECTION.md, IDEAS.md (open questions with commands), LITERATURE.md (closest papers). |
| PAPER.md | Source of the paper; paper/build_pdf turns it into PAPER.pdf, a two-column ICML preprint, plus the arXiv source package. |
| reproduce.sh | Reruns 12 cells at vocabulary 1,024 (25, 50 and 100 steps, four embedding rates) and checks each loss against the grid file. |

To use it: install requirements-train.txt, run reproduce.sh, then run analysis/analyze to rebuild the tables and figures.

Small scale: 154k-449k parameters (up to 842k in the reused vocabulary-8,192 runs), 25-400 steps (the 400-step runs take 27-58 s on one shared CPU core, the reproduce grid 3-8 s), CPU only, single runs, no GPU check.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
