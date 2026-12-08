# Open questions

Each run takes 2-7 s on one CPU thread. Base command: `python3 testbed/wm.py --task push --traj 30 --steps 6000 --dropout 0.2 --tag NAME --out runs/ideas.jsonl`.

1. **Where does dropout start to pay?** Run 10, 20, 50 and 70 trajectories at 6,000 steps with dropout 0 and 0.2 (`--traj 10`): find the data size where the gain turns from positive to negative.
2. **Dropout or early stopping?** The 30-trajectory model overfits with longer training. Log success every 1,500 steps of one long run and compare the best stopping point with dropout 0.2 at 6,000 steps.
3. **Dropout plus ensembles.** `--ens 3 --dropout 0.2 --steps 3000` at 30 trajectories: do the two add up?
4. **Longer plans.** `--H 10`: compounding error grows with horizon, which may make regularizers more useful at larger data sizes.
5. **Harder search.** `--planner cem --iters 4`: a planner that searches harder finds more model errors, so regularization may matter more.
6. **Wider models.** `--width 512` overfits sooner; check whether dropout then helps at 100 or 300 trajectories.
