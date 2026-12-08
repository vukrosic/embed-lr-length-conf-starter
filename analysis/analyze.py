"""Best embedding learning rate vs training steps at a fixed Muon rate, at vocabularies 1,024 and 4,096.

    python3 analysis/analyze.py

Reads runs/index_rows.jsonl (reused 200-step sweeps) and runs/new.jsonl (new step sweeps, a rented CPU server).
Writes runs/summary.json, runs/rules.json, figs/fig1_main.png, figs/fig2_warmup.png, grid.jsonl.
"""
import json, os, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)
MUON_LR = 0.01
TOK_PER_STEP = 16 * 64
# median row count per training token, from 20M training tokens (embed-lr-vocab pack, token_counts.json, 204,800 tokens)
MED_PER_TOK = {512: 195.3 / 204800, 1024: 87.8 / 204800, 2048: 38.2 / 204800, 4096: 17.6 / 204800, 8192: 7.7 / 204800}
VOCABS = [1024, 4096]
BASE = dict(d=48, layers=2, heads=2, seq=64, batch=16, lr=0.01, head_lr=0.01, sched="wsd", decay=0.3)

curves = collections.defaultdict(dict)   # (vocab, steps) -> {emb_lr: loss}, warmup = 5% of steps
wcurves = collections.defaultdict(dict)  # (vocab, steps) -> {emb_lr: loss}, warmup fixed at 10 steps
secs = {}
src_n = collections.Counter()


def add(k, loss, sec, src):
    if any(k.get(a) != v for a, v in BASE.items()) or loss is None or k.get("pad_vocab", 0):
        return
    v = int(str(k["data"]).rstrip("/").split("_v")[-1])
    ws = k.get("warmup_steps", -1)
    ws = int(round(0.05 * int(k["steps"]))) if ws in (-1, None) else int(ws)
    if k.get("warmup_steps", -1) in (-1, None):
        curves[(v, int(k["steps"]))][float(k["emb_lr"])] = loss
    if ws == 10:
        wcurves[(v, int(k["steps"]))][float(k["emb_lr"])] = loss
    secs[(v, int(k["steps"]), float(k["emb_lr"]))] = sec
    src_n[src] += 1


for l in open(R("runs", "index_rows.jsonl")):
    r = json.loads(l); k = r["knobs"]
    if k.get("steps") == 200 and not r.get("diverged"):
        add(k, r["val_loss"], r.get("wall_s"), "reused")
for l in open(R("runs", "new.jsonl")):
    r = json.loads(l); c = dict(r["config"]); c["data"] = os.path.basename(c["data"])
    if not r.get("diverged"):
        add(c, r["val_loss"], r.get("seconds"), "new")


def best_of(curve):
    """Lowest-loss rate refined by a parabola in log2(rate) through its two neighbours."""
    xs = sorted(curve); ys = [curve[x] for x in xs]; i = int(np.argmin(ys))
    if i in (0, len(xs) - 1):
        return xs[i], ys[i], True
    lx = np.log2(xs[i - 1:i + 2]); a, b, c = np.polyfit(lx, ys[i - 1:i + 2], 2)
    x = -b / (2 * a) if a > 0 else lx[1]
    x = float(np.clip(x, lx[0], lx[2]))
    return 2 ** x, float(np.polyval([a, b, c], x)), False


def loss_at(curve, rate):
    """Loss at a rate, linear in log2(rate) between swept points; outside the grid, the edge value
    plus the edge slope continued (so a rule pointing off the grid is charged, not excused)."""
    xs = np.log2(sorted(curve)); ys = np.array([curve[x] for x in sorted(curve)]); x = np.log2(rate)
    if x < xs[0]:
        return float(ys[0] + max(0.0, (ys[0] - ys[1]) / (xs[1] - xs[0])) * (xs[0] - x))
    if x > xs[-1]:
        return float(ys[-1] + max(0.0, (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])) * (x - xs[-1]))
    return float(np.interp(x, xs, ys))


sweeps = {}
for key, cv in sorted(curves.items()):
    if len(cv) < 5:
        continue
    b, bl, edge = best_of(cv)
    v, s = key
    sweeps[key] = dict(vocab=v, steps=s, n=len(cv), best=b, best_loss=bl, min_loss=min(cv.values()), edge=edge,
                       row_count=MED_PER_TOK[v] * s * TOK_PER_STEP,
                       cost_default=loss_at(cv, MUON_LR) - min(cv.values()))


wsweeps = {}
for key, cv in sorted(wcurves.items()):
    if len(cv) >= 5:
        b, bl, edge = best_of(cv)
        wsweeps[key] = dict(vocab=key[0], steps=key[1], n=len(cv), best=b, best_loss=bl, min_loss=min(cv.values()), edge=edge)


def fit(xs, ys):
    X = np.vstack([np.ones(len(xs)), np.log(xs)]).T; y = np.log(ys)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef; n = len(xs)
    se = float(np.sqrt(res @ res / max(n - 2, 1) / ((np.log(xs) - np.log(xs).mean()) ** 2).sum())) if n > 2 else None
    return dict(intercept=float(coef[0]), slope=float(coef[1]), se=se, n=n)


fits = {}
for v in VOCABS:
    pts = [(s["steps"], s["best"]) for s in sweeps.values() if s["vocab"] == v and not s["edge"]]
    if len(pts) >= 3:
        fits[f"v{v}_all"] = fit(*zip(*pts))
        rise = [(a, b) for a, b in pts if a <= 200]
        if len(rise) >= 3:
            fits[f"v{v}_upto200"] = fit(*zip(*rise))
allpts = [(s["row_count"], s["best"]) for s in sweeps.values() if not s["edge"]]
wp = [(s["steps"], s["best"]) for s in wsweeps.values() if s["vocab"] == 1024 and not s["edge"]]
if len(wp) >= 3:
    fits["v1024_warmup10"] = fit(*zip(*wp))
fits["rowcount_pooled"] = fit(*zip(*allpts)) if len(allpts) >= 3 else None

# ---- rules: each predicts the best rate of every sweep; cost = loss at the rule's rate minus the sweep's lowest loss
anchor = {v: sweeps[(v, 200)]["best"] for v in VOCABS if (v, 200) in sweeps}
a1024 = anchor.get(1024)
def rule_preds(name):
    out = {}
    for (v, s), sw in sweeps.items():
        if v not in anchor:
            continue
        A = anchor[v]
        p = {"emb = Muon rate": MUON_LR,
             "tune at 200 steps, keep": A,
             "token horizon, D^-0.32": A * (s / 200) ** -0.32,
             "steps^-1/2": A * (s / 200) ** -0.5,
             "1/row count": A * (s / 200) ** -1.0,
             "row count^-0.58, one anchor": a1024 * (sw["row_count"] / sweeps[(1024, 200)]["row_count"]) ** -0.58,
             }.get(name)
        if p is None and name.startswith("fitted"):
            f = fits.get(f"v{v}_all")
            p = float(np.exp(f["intercept"]) * s ** f["slope"]) if f else None
        if p is not None:
            out[(v, s)] = p
    return out

RULES = [
    ("emb = Muon rate", "one rate for every group (Liu et al. 2025)", "2502.16982"),
    ("tune at 200 steps, keep", "no step term: muP (Yang et al. 2022), Hayou and Liu 2025", "2506.15025"),
    ("token horizon, D^-0.32", "global rate falls as tokens^-0.32 (Bjorck et al. 2024)", "2409.19913"),
    ("steps^-1/2", "steps^-1/2 (Shulgin et al. 2026); = 1/sqrt(row count) at fixed vocabulary", "2603.15958"),
    ("1/row count", "equal total movement per row, steps^-1 (Yu et al. 2025)", "2502.01637"),
    ("row count^-0.58, one anchor", "row count^-0.58 fitted on vocabulary sweeps (embed-lr-vocab pack), anchored at vocabulary 1,024", None),
    ("fitted per vocabulary (in-sample)", "power law in steps fitted here per vocabulary", None),
]
rules = []
for name, desc, ax in RULES:
    pr = rule_preds(name)
    costs = {f"v{v}_s{s}": loss_at(curves[(v, s)], p) - sweeps[(v, s)]["min_loss"] for (v, s), p in pr.items()}
    off = [c for k, c in costs.items() if int(k.split("_s")[1]) != 200]   # the 200-step sweeps are the anchors
    short = [c for k, c in costs.items() if int(k.split("_s")[1]) < 200]
    long_ = [c for k, c in costs.items() if int(k.split("_s")[1]) > 200]
    # same rule applied to the vocabulary-1,024 sweeps with warmup fixed at 10 steps (anchor: the same 200-step run)
    cw = {}
    if not name.startswith("fitted"):
        for (v, s), sw in wsweeps.items():
            if v != 1024 or s == 200 or (v, s) not in sweeps:
                continue
            p = pr.get((v, s))
            if p is not None:
                cw[f"v{v}_s{s}"] = loss_at(wcurves[(v, s)], p) - sw["min_loss"]
    rules.append(dict(name=name, desc=desc, arxiv=ax, mean_cost=float(np.mean(off)) if off else None,
                      mean_cost_short=float(np.mean(short)) if short else None,
                      mean_cost_long=float(np.mean(long_)) if long_ else None,
                      mean_cost_warmup10=float(np.mean(list(cw.values()))) if cw else None, costs_warmup10=cw, costs=costs,
                      preds={f"v{v}_s{s}": p for (v, s), p in pr.items()}))

summary = dict(n_rows=sum(src_n.values()), n_reused=src_n["reused"], n_new=src_n["new"],
               sweeps={f"v{v}_s{s}": sw for (v, s), sw in sweeps.items()},
               sweeps_warmup10={f"v{v}_s{s}": sw for (v, s), sw in wsweeps.items()}, fits=fits, anchor=anchor,
               max_seconds_new=max((t for (v, s, e), t in secs.items() if t and s != 200), default=None))
json.dump(summary, open(R("runs", "summary.json"), "w"), indent=1)
json.dump(rules, open(R("runs", "rules.json"), "w"), indent=1)

# ---- Figure 1
os.makedirs(R("figs"), exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
steps_all = sorted({s for v, s in sweeps})
cmap = plt.get_cmap("viridis")
a = axs[0]
for i, s in enumerate(steps_all):
    if (1024, s) not in sweeps:
        continue
    cv = curves[(1024, s)]; xs = sorted(cv); m = min(cv.values())
    col = cmap(i / max(len(steps_all) - 1, 1))
    a.plot(xs, [cv[x] - m for x in xs], "-o", ms=3, color=col, label=f"{s} steps")
    sw = sweeps[(1024, s)]
    a.plot([sw["best"]], [max(sw["best_loss"] - m, 0)], "*", ms=11, color=col, mec="k", mew=0.5)
a.axvline(MUON_LR, color="#888", ls="--", lw=1)
a.set_xscale("log"); a.set_ylim(-0.005, 0.2)
a.set_xlabel("embedding learning rate (Muon rate fixed at 0.01, dashed)"); a.set_ylabel("loss above best run of the sweep")
a.set_title("(a) vocabulary 1,024: sweeps at five run lengths", fontsize=9); a.legend(fontsize=7, frameon=False)
a = axs[1]
cols = {1024: "#1f77b4", 4096: "#d62728"}
for v in VOCABS:
    pts = sorted((s, sw["best"], sw["edge"]) for (vv, s), sw in sweeps.items() if vv == v)
    if not pts:
        continue
    a.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=cols[v], lw=1.2)
    for s, b, e in pts:
        a.plot([s], [b], "o", ms=6, color=cols[v] if not e else "white", mec=cols[v], mew=1.5)
    a.plot([], [], "o-", color=cols[v], label=f"vocabulary {v:,}")
    if v in anchor:
        xs = np.array([steps_all[0], steps_all[-1]], float)
        a.plot(xs, anchor[v] * (xs / 200) ** -0.32, ":", color=cols[v], lw=1)
        a.plot(xs, anchor[v] * (xs / 200) ** -0.5, "--", color=cols[v], lw=0.8, alpha=0.6)
wp = sorted((s, sw["best"], sw["edge"]) for (vv, s), sw in wsweeps.items() if vv == 1024)
if len(wp) >= 2:
    a.plot([p[0] for p in wp], [p[1] for p in wp], "s-", color="#2ca02c", ms=5, lw=1.2, label="vocabulary 1,024, warmup fixed at 10 steps")
a.plot([], [], "k:", lw=1, label="tokens$^{-0.32}$ (Bjorck et al. 2024)")
a.plot([], [], "k--", lw=0.8, alpha=0.6, label="steps$^{-1/2}$ (Shulgin et al. 2026)")
a.axhline(MUON_LR, color="#888", ls="--", lw=1)
a.set_xscale("log"); a.set_yscale("log")
a.set_xticks(steps_all); a.set_xticklabels([str(s) for s in steps_all]); a.minorticks_off()
a.set_xlabel("training steps"); a.set_ylabel("best embedding learning rate")
a.set_title("(b) best rate against run length", fontsize=9); a.legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(R("figs", "fig1_main.png"), dpi=150); plt.close(fig)

# ---- Figure 2: (a) short-run sweeps with warmup 5% of steps vs 10 steps, (b) best rate vs median row count
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
a = axs[0]
cm2 = plt.get_cmap("viridis")
for i, s in enumerate(steps_all):
    pts = []
    if (1024, s) in sweeps:
        pts.append((int(round(0.05 * s)), sweeps[(1024, s)]["best"]))
    if (1024, s) in wsweeps and int(round(0.05 * s)) != 10:
        pts.append((10, wsweeps[(1024, s)]["best"]))
    pts.sort()
    col = cm2(i / max(len(steps_all) - 1, 1))
    a.plot([p[0] for p in pts], [p[1] for p in pts], "-o", ms=6, color=col, label=f"{s} steps")
a.axhline(MUON_LR, color="#888", ls="--", lw=1)
a.set_xscale("log"); a.set_yscale("log")
a.set_xticks([1, 2, 5, 10, 20]); a.set_xticklabels(["1", "2", "5", "10", "20"]); a.minorticks_off()
a.set_xlabel("warmup steps"); a.set_ylabel("best embedding learning rate")
a.set_title("(a) vocabulary 1,024: best rate against warmup length", fontsize=9); a.legend(fontsize=7, frameon=False, loc="lower right")
a = axs[1]
for v in VOCABS:
    pts = sorted((sw["row_count"], sw["best"], sw["edge"]) for (vv, s), sw in sweeps.items() if vv == v)
    for rc, b, e in pts:
        a.plot([rc], [b], "o", ms=6, color=cols[v] if not e else "white", mec=cols[v], mew=1.5)
    a.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=cols[v], lw=1, label=f"vocabulary {v:,}")
if a1024:
    xs = np.array([min(s["row_count"] for s in sweeps.values()), max(s["row_count"] for s in sweeps.values())])
    a.plot(xs, a1024 * (xs / sweeps[(1024, 200)]["row_count"]) ** -0.58, "k:", lw=1, label="row count$^{-0.58}$ (vocabulary sweeps)")
a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("median times an embedding row is seen"); a.set_ylabel("best embedding learning rate")
a.set_title("(b) best rate against row count, warmup 5% of steps", fontsize=9); a.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(R("figs", "fig2_warmup.png"), dpi=150); plt.close(fig)

# ---- grid.jsonl: 12 short new runs (vocabulary 1,024, 25-100 steps) with their expected loss
grid = []
for l in open(R("runs", "new.jsonl")):
    r = json.loads(l); c = r["config"]
    if r["vocab"] == 1024 and c["steps"] in (25, 50, 100) and c["emb_lr"] in (0.01, 0.04, 0.16, 0.64):
        grid.append({"tag": r["tag"], "args": {"data": "fineweb_v1024", **{k: c[k] for k in ("d", "layers", "heads", "seq", "batch", "steps", "lr", "emb_lr", "head_lr", "sched", "decay", "eval_tokens")}},
                     "expected_val_loss": r["val_loss"]})
open(R("grid.jsonl"), "w").write("".join(json.dumps(g) + "\n" for g in grid[:12]))

print(f"rows {summary['n_rows']} (reused {src_n['reused']}, new {src_n['new']})")
for (v, s), sw in sorted(sweeps.items()):
    print(f"v{v:5d} s{s:4d} n={sw['n']} best={sw['best']:.4f}{' EDGE' if sw['edge'] else ''} rows={sw['row_count']:7.1f} cost(0.01)={sw['cost_default']:.4f}")
for (v, s), sw in sorted(wsweeps.items()):
    print(f"warmup10 v{v} s{s} n={sw['n']} best={sw['best']:.4f}{' EDGE' if sw['edge'] else ''}")
for k, f in fits.items():
    print(k, f)
for r in rules:
    print(f"{r['name']:38s} off-anchor {r['mean_cost']:.4f}  short {r['mean_cost_short']:.4f}  long {r['mean_cost_long']}  w10 {r['mean_cost_warmup10']}")
