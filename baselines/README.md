# Baselines: 5 published ways to regularize a planning world model

Every row trains `testbed/wm.py` (MLP width 128, half random and half noisy-expert logged trajectories of 24 blocks, Adam 3e-3 with cosine decay, batch 256) and plans with random shooting, 256 plans of horizon 5 blocks, over 96 test episodes (mean of two disjoint test sets). Only the regularizer changes. Success at 1,500 / 6,000 training steps.

| # | Regularizer | Source | push, 30 traj. | push, 300 traj. | wind, 30 traj. | wind, 300 traj. |
|---|---|---|---|---|---|---|
| 1 | None (`--wd 0`) | Nagabandi et al. 2017, arXiv:1708.02596 | 0.141 / 0.250 | 0.672 / 0.958 | 0.115 / 0.245 | 0.359 / 0.661 |
| 2 | Weight decay 0.03 (`--wd 0.03`) | Janner et al. 2019, arXiv:1906.08253 (MBPO) | 0.156 / 0.255 | 0.615 / 0.943 | 0.120 / 0.219 | 0.339 / 0.630 |
| 3 | Dropout 0.1 (`--dropout 0.1`) | Kahn et al. 2017, arXiv:1702.01182 | 0.125 / 0.344 | 0.479 / 0.943 | 0.214 / 0.292 | 0.240 / 0.599 |
| 4 | Input noise 0.03 (`--in_noise 0.03`) | Sanchez-Gonzalez et al. 2020, arXiv:2002.09405 | 0.151 / 0.260 | 0.682 / 0.948 | 0.146 / 0.208 | 0.354 / 0.703 |
| 5 | Ensemble of 3 (`--ens 3`) | Chua et al. 2018, arXiv:1805.12114 (PETS) | 0.188 / - | 0.594 / - | 0.135 / - | 0.396 / - |

Ensembles were run at 1,500 and 3,000 steps only; at 3,000 steps ensembles of 3 score 0.281 / 0.948 / 0.188 / 0.656 in the four columns, against 0.219 / 0.917 / 0.250 / 0.656 for none (+0.018 on average over all 8 cells). The setting this starter recommends: no regularizer with 100 or more trajectories; dropout 0.2 with 30 trajectories and long training (0.427 push and 0.344 wind at 6,000 steps).
