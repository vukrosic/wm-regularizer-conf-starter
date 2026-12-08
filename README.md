<!-- starter-top:start -->
# Dropout Helps World-Model Planning Only With Little Data and Long Training

**Paper starter** · World models for planning · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** When do weight decay, dropout, input noise or ensembles raise the planning success of a learned world model, as data size and training length change?

**Result:** With 100 or more trajectories no regularizer helps and the strongest settings lower success in 54 of 54 cells; with 30 trajectories dropout helps, by +0.05, +0.08 and +0.14 at 1,500, 3,000 and 6,000 steps, while training four times longer adds +0.25.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/wm-regularizer-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/wm-regularizer-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/wm-regularizer-conf-starter
cd wm-regularizer-conf-starter
pip install -r requirements.txt
./reproduce.sh
```

## Your first experiment

Each run takes 2-7 s on one CPU thread. Base command: `python3 testbed/wm.py --task push --traj 30 --steps 6000 --dropout 0.2 --tag NAME --out runs/ideas.jsonl`.

**Where does dropout start to pay?** Run 10, 20, 50 and 70 trajectories at 6,000 steps with dropout 0 and 0.2 (`--traj 10`): find the data size where the gain turns from positive to negative.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Dropout Helps World-Model Planning Only With Little Data and Long Training".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
MLP world models are trained on 30-1,500 logged trajectories of two 2D pushing tasks for 1,500-6,000 steps with weight decay, dropout, input noise or ensembles, then used by a random-shooting planner. With 100 or more trajectories no regularizer is worth using: mild settings tie with none and the strongest settings lower success in 54 of 54 cells. With 30 trajectories dropout helps, and its gain grows with training, from +0.05 at 1,500 steps to +0.14 at 6,000. Training four times longer adds +0.25 success, more than any regularizer. Paper: `PAPER.pdf` (source `PAPER.md`).

Simple one sentence explanation: adding dropout or other regularizers to a planning world model only helps when it has very little data and is trained long enough to overfit, and otherwise just training longer is the better use of compute.

| Path | What it is |
|---|---|
| `testbed/world.py` | Small 2D control tasks in numpy (push and wind are used here), scripted experts, test episodes. |
| `testbed/wm.py` | MLP world model predicting the state change per 5-step action block, with `--wd` (decoupled weight decay), `--dropout`, `--in_noise`, `--ens`, `--traj`, `--steps`; random-shooting MPC; `--ep_set` picks the 96 test episodes. One JSON row per run with success, validation errors and timings. |
| `runs/new.jsonl` | All 512 runs (1.7-7.1 s). `runs/jobs1-4.jsonl` list them: the 1,500-step grid with ensembles, 6,000 steps at 30-300 trajectories, the second episode set at 1,500 steps, and the full 3,000/6,000-step grid. `runs/probe.jsonl` holds early timing probes, not used. |
| `runs/summary.json` | Every number in the paper, written by `analysis/summary.py`. |
| `analysis/` | `run_many.py` (runs a job list two at a time), `summary.py`, `figs.py` (Figures 1-2), `make_grid.py`, `check_repro.py`. |
| `baselines/README.md` | The 5 published regularizers and their scores. |
| `direction/` | `DIRECTION.md`, `IDEAS.md` (next runs with commands), `LITERATURE.md` (closest papers). |
| `reproduce.sh` | Reruns the 12 runs of `grid.jsonl` and checks each success rate and validation error. |

```bash
pip install -r requirements.txt
./reproduce.sh                                    # 12 runs, about 25 s
for i in 1 2 3 4; do python3 analysis/run_many.py runs/jobs$i.jsonl runs/new.jsonl; done   # all 512 runs, about 17 min
python3 analysis/summary.py && python3 analysis/figs.py
python3 paper/build_pdf.py "$PWD"                 # PAPER.md -> PAPER.pdf
```

Small scale: MLP world models of width 128 on 4-number states, up to 36,000 logged transitions, 96 test episodes per setting, one CPU thread per run.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
