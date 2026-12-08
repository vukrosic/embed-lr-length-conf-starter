# Open questions

Each run below takes 3-60 s on one CPU core (25-400 steps, vocabulary 1,024 or 4,096). Base command (add the flags listed):

    python3 testbed/train.py --data data/fineweb_v1024 --d 48 --layers 2 --heads 2 --seq 64 --batch 16 --lr 0.01 --head_lr 0.01 --sched wsd --decay 0.3 --eval_tokens 32768 --out runs/new.jsonl

1. **Warmup steps or warmup share?** At --steps 100 and 400, sweep --emb_lr 0.01-0.32 at --warmup_steps 2, 5, 10, 20, 40. If the best rate depends only on warmup steps, the curves line up on a steps axis; if on the share, on a share axis. This decides how to transfer a tuned rate.
2. **Fixed warmup at vocabulary 4,096.** Repeat the control (--warmup_steps 10, --steps 25-400) with --data data/fineweb_v4096. The vocabulary-4,096 rise is steeper (slope 0.80); if it also flattens, claim 3 holds at two vocabularies.
3. **Warm up only the embedding.** Use --warmup_on adam with --warmup_steps 10 at --steps 25 and 50. If the best embedding rate moves as much as with a full warmup, the effect sits in Adam's first embedding updates, not in Muon.
4. **Longer runs.** --steps 800 and 1600 with --warmup_steps 10 (about 1-2 min each on one core). Does the fixed-warmup best rate keep drifting down (slope -0.18 now) toward the tokens^-0.32 rule?
5. **Adam bias correction and beta2.** A 1-step warmup lets Adam's first steps reach the full rate. Sweep --emb_lr at --steps 25 with a lower Adam beta2 (needs a flag) to see whether the low best rate comes from the noisy second-moment estimate (Liu et al. 2020).
6. **Width.** --d 32 and --d 64 at --steps 50 and 400, both warmups. muP and Hayou and Liu predict width terms; does the warmup effect change size with width?
7. **Cosine schedule.** --sched cos at --steps 25-400 with the default warmup. Does a schedule with an early decay give the same rise?
8. **Muon rate.** Repeat the 25- and 400-step sweeps at --lr 0.005 and 0.02. If the best embedding rate tracks the Muon rate, quote it as a ratio.
