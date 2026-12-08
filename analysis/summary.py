"""All numbers in the paper, from runs/new.jsonl. Writes runs/summary.json.

    python3 analysis/summary.py

Success of a cell is the mean over the two test-episode sets (default and -e1) where both
were run (1,500 and 6,000 steps, and the ensembles at 1,500 steps); 3,000-step cells use the default set only.
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = {}
for l in open(os.path.join(ROOT, "runs", "new.jsonl")):
    d = json.loads(l)
    if d["wall_s"] <= 10: D[d["tag"]] = d
TASKS = ("push", "wind"); TRAJ = (30, 100, 300, 1500); STEPS = (1500, 3000, 6000)
ARMS = ["none", "wd0.03", "wd0.1", "wd0.3", "do0.05", "do0.1", "do0.2", "do0.4", "in0.03", "in0.1", "in0.3"]
FAM = {"weight decay": ["wd0.03", "wd0.1", "wd0.3"], "dropout": ["do0.05", "do0.1", "do0.2", "do0.4"], "input noise": ["in0.03", "in0.1", "in0.3"]}


def tag(t, n, a, st, e1=False):
    return f"{t}-t{n}-{a}" + ("" if st == 1500 else f"-st{st}") + ("-e1" if e1 else "")


def s(t, n, a, st, key="success"):
    """value for task t, n trajectories, arm a, st training steps; mean of both episode sets when both exist"""
    v = [D[g][key] for g in (tag(t, n, a, st), tag(t, n, a, st, True)) if g in D]
    return float(np.mean(v))


out = {"runs": len(D), "wall_min": min(d["wall_s"] for d in D.values()), "wall_max": max(d["wall_s"] for d in D.values())}
# 1. each arm minus no regularizer, per training length and data size
out["arm_minus_none"] = {}
for st in STEPS:
    for grp, ns in (("t30", (30,)), ("t100+", (100, 300, 1500))):
        cells = [(t, n) for t in TASKS for n in ns]
        out["arm_minus_none"][f"st{st}-{grp}"] = {a: {"mean": round(float(np.mean([s(t, n, a, st) - s(t, n, "none", st) for t, n in cells])), 3),
            "wins": sum(s(t, n, a, st) > s(t, n, "none", st) for t, n in cells), "of": len(cells)} for a in ARMS[1:]}
# 2. best strength of each family vs none, all 24 cells
out["best_family_vs_none"] = {}
for f, arms in FAM.items():
    r = {}
    for st in STEPS:
        for grp, ns in (("t30", (30,)), ("t100+", (100, 300, 1500))):
            g = [max(s(t, n, a, st) for a in arms) - s(t, n, "none", st) for t in TASKS for n in ns]
            r[f"st{st}-{grp}"] = {"mean": round(float(np.mean(g)), 3), "gain_over_0.05": sum(x > 0.05 for x in g), "of": len(g)}
    out["best_family_vs_none"][f] = r
ba = {}
for st in STEPS:
    for grp, ns in (("t30", (30,)), ("t100+", (100, 300, 1500))):
        g = [max(s(t, n, a, st) for a in ARMS[1:]) - s(t, n, "none", st) for t in TASKS for n in ns]
        ba[f"st{st}-{grp}"] = {"mean": round(float(np.mean(g)), 3), "over_0.05": sum(x > 0.05 for x in g), "of": len(g), "max": round(float(max(g)), 3)}
out["best_of_10_vs_none"] = ba
# 3. strongest settings always hurt
strong = ["wd0.3", "in0.3", "do0.4"]
d = [s(t, n, a, st) - s(t, n, "none", st) for a in strong for t in TASKS for n in TRAJ[1:] for st in STEPS]
out["strong_t100+"] = {"cells": len(d), "lower": sum(x < 0 for x in d), "mean": round(float(np.mean(d)), 3)}
# 4. the overfit corner: 30 trajectories, 6000 steps, dropout
corner = {}
for t in TASKS:
    corner[t] = {a: {"default": D[tag(t, 30, a, 6000)]["success"], "e1": D[tag(t, 30, a, 6000, True)]["success"]} for a in ["none"] + FAM["dropout"]}
out["t30_st6000_dropout"] = corner
out["t30_st6000_dropout_beats_none_both_sets"] = {a: sum(corner[t][a][k] > corner[t]["none"][k] for t in TASKS for k in ("default", "e1")) for a in FAM["dropout"]}
# 5. more steps vs best regularizer
gain_steps = [s(t, n, "none", 6000) - s(t, n, "none", 1500) for t in TASKS for n in TRAJ]
gain_reg = [max(s(t, n, a, 1500) for a in ARMS[1:]) - s(t, n, "none", 1500) for t in TASKS for n in TRAJ]
out["steps_vs_regularizer"] = {"none_st6000_minus_st1500_mean": round(float(np.mean(gain_steps)), 3), "min": round(float(min(gain_steps)), 3),
                               "best_reg_at_st1500_minus_none_mean": round(float(np.mean(gain_reg)), 3)}
# 6. validation error vs planning: dropout's change in val loss and in success
vd = {}
for st in (1500, 6000):
    for grp, ns in (("t30", (30,)), ("t100+", (100, 300, 1500))):
        cells = [(t, n) for t in TASKS for n in ns]
        vd[f"st{st}-{grp}"] = {k: round(float(np.mean([s(t, n, "do0.2", st, k) / s(t, n, "none", st, k) - 1 for t, n in cells])), 3) for k in ("val_loss", "roll_err")}
        vd[f"st{st}-{grp}"]["success_minus_none"] = round(float(np.mean([s(t, n, "do0.2", st) - s(t, n, "none", st) for t, n in cells])), 3)
out["dropout0.2_relative_error_change"] = vd
rank = lambda x: np.argsort(np.argsort(x))
sp = {}
for st in STEPS:
    r = [np.corrcoef(rank([-s(t, n, a, st, k) for a in ARMS]), rank([s(t, n, a, st) for a in ARMS]))[0, 1] for t in TASKS for n in TRAJ for k in ("val_loss",)]
    sp[f"st{st}"] = {"mean": round(float(np.mean(r)), 2), "t30": [round(float(x), 2) for x, (t, n) in zip(r, [(t, n) for t in TASKS for n in TRAJ]) if n == 30]}
out["spearman_low_val_vs_success_across_arms"] = sp
# 7. ensembles
ens = {}
for a, st in (("ens3", 1500), ("ens5", 1500), ("ens3", 3000)):
    g = [s(t, n, a, st) - s(t, n, "none", st) for t in TASKS for n in TRAJ]
    ens[f"{a}-st{st}"] = {"mean": round(float(np.mean(g)), 3), "wins": sum(x > 0 for x in g), "of": len(g), "max": round(float(max(g)), 3)}
out["ensemble_vs_none"] = ens
# 8. episode-set agreement
pairs = [(D[g]["success"], D[g + "-e1"]["success"]) for g in D if not g.endswith("-e1") and g + "-e1" in D]
a, b = np.array(pairs).T
out["episode_set_check"] = {"pairs": len(pairs), "corr": round(float(np.corrcoef(a, b)[0, 1]), 3), "mean_abs_diff": round(float(np.abs(a - b).mean()), 3)}
# 9. Table 1
rows = [("1. none", "none", 1500), ("2. weight decay 0.03", "wd0.03", 1500), ("3. dropout 0.1", "do0.1", 1500), ("4. input noise 0.03", "in0.03", 1500), ("5. ensemble of 3", "ens3", 1500)]
out["table1"] = {name: {f"{t}-t{n}": round(s(t, n, a, st), 3) for t in TASKS for n in (30, 300)} for name, a, st in rows}
out["table1_st6000"] = {a: {f"{t}-t{n}": round(s(t, n, a, 6000), 3) for t in TASKS for n in (30, 300)} for a in ("none", "wd0.03", "do0.1", "do0.2", "in0.03")}
json.dump(out, open(os.path.join(ROOT, "runs", "summary.json"), "w"), indent=1)
if __name__ == "__main__": print(json.dumps(out, indent=1))
