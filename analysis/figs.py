"""Figures 1-2 from runs/new.jsonl.

    python3 analysis/figs.py
"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summary import s, ROOT, TASKS, TRAJ, STEPS, ARMS, FAM

F = os.path.join(ROOT, "figs"); os.makedirs(F, exist_ok=True)
CF = {"dropout": "#0d9488", "weight decay": "#7c3aed", "input noise": "#ca8a04"}
best = lambda arms, ns, st: np.mean([max(s(t, n, a, st) for a in arms) - s(t, n, "none", st) for t in TASKS for n in ns])

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for f, arms in FAM.items():
    ax[0].plot(STEPS, [best(arms, (30,), st) for st in STEPS], "o-", ms=4, color=CF[f], label=f"{f}, 30 trajectories")
    ax[0].plot(STEPS, [best(arms, (100, 300, 1500), st) for st in STEPS], "s--", ms=3.5, color=CF[f], label=f"{f}, 100-1,500")
ax[0].axhline(0, color="grey", lw=0.8); ax[0].set_xticks(STEPS); ax[0].set_ylim(-0.075, 0.22)
ax[0].set_xlabel("training steps"); ax[0].set_ylabel("best strength minus none (success)")
ax[0].set_title("(a) dropout gain grows with training at 30 traj.", fontsize=8.5); ax[0].legend(fontsize=5.5, frameon=False, loc="upper left")
rates = [0, 0.05, 0.1, 0.2, 0.4]; arm = lambda r: "none" if r == 0 else f"do{r}"
for n, c in [(30, "#dc2626"), (100, "#ca8a04"), (300, "#1d4ed8"), (1500, "#7c3aed")]:
    for t, ls in [("push", "-"), ("wind", "--")]:
        ax[1].plot(rates, [s(t, n, arm(r), 6000) for r in rates], ls, marker="o", ms=3, color=c, label=f"{n} traj." if t == "push" else None)
ax[1].set_xlabel("dropout rate (solid push, dashed wind)"); ax[1].set_ylabel("planning success, 6,000 steps"); ax[1].set_ylim(0.0, 1.0)
ax[1].set_title("(b) dropout helps the 30-trajectory models only", fontsize=8.5); ax[1].legend(fontsize=6, frameon=False, ncol=4, loc="lower center")
fig.tight_layout(); fig.savefig(os.path.join(F, "fig1_main.png"), dpi=150); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
x = np.arange(len(ARMS) - 1)
for j, st in enumerate(STEPS):
    for k, (ns, c, lab) in enumerate([((30,), "#dc2626", "30 trajectories"), ((100, 300, 1500), "#1d4ed8", "100-1,500")]):
        v = [np.mean([s(t, n, a, st) - s(t, n, "none", st) for t in TASKS for n in ns]) for a in ARMS[1:]]
        ax[j].bar(x + (k - 0.5) * 0.38, v, 0.38, color=c, label=lab)
    ax[j].axhline(0, color="grey", lw=0.8); ax[j].set_title(f"{st} steps", fontsize=9)
    ax[j].set_xticks(x); ax[j].set_xticklabels(ARMS[1:], rotation=70, fontsize=6.5)
ax[0].set_ylabel("success minus none"); ax[0].legend(fontsize=6.5, frameon=False); ax[0].set_ylim(-0.7, 0.2)
fig.tight_layout(); fig.savefig(os.path.join(F, "fig2_arms.png"), dpi=150); plt.close(fig)
print("figs written")
