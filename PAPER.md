# Dropout Helps World-Model Planning Only With Little Data and Long Training

## Abstract

World models used for planning are often trained with weight decay, dropout, input noise or ensembles, carried over from supervised learning. Kurutach et al. (2018) report that standard regularization is not enough for model-based policy learning and turn to ensembles. We ask when each regularizer raises planning success. MLP world models are trained on 30-1,500 logged trajectories of two 2D pushing tasks for 1,500-6,000 steps with 10 regularizer settings or ensembles, then used by a random-shooting planner (512 runs of 2-7 s). With 100 or more trajectories, the best of the 10 settings beats no regularization by more than 0.05 success in only 3 of 18 cells, and the strongest settings lower success in 54 of 54 cells (mean -0.39). With 30 trajectories, dropout is the only one of the three regularizers that helps, and its gain grows with training: +0.05, +0.08 and +0.14 at 1,500, 3,000 and 6,000 steps. Weight decay and input noise give no gain there. Training four times longer without any regularizer adds +0.25. Validation loss ranks the regularizers correctly (Spearman 0.76-0.91).

![](figs/fig1_main.png)

**Figure 1.** (a) Success of the best strength of each regularizer minus no regularization, against training steps, for 30 trajectories (solid) and the mean of 100, 300 and 1,500 trajectories (dashed); each point averages push and wind. (b) Planning success against dropout rate at 6,000 steps for each data size, push (solid) and wind (dashed).

## 1 Introduction

A learned dynamics model is only useful to a planner if its predictions hold for the actions the planner tries. Model-based RL papers regularize these models in different ways: Nagabandi et al. (2017) train a plain MLP, MBPO (Janner et al. 2019) adds weight decay, Kahn et al. (2017) use dropout, PETS (Chua et al. 2018) and ME-TRPO (Kurutach et al. 2018) use ensembles, and learned simulators add noise to their inputs (Sanchez-Gonzalez et al. 2020). The choice is rarely tested on its own, and validation loss is the usual guide. Kurutach et al. (2018) find that standard regularization does not stop policy optimization from exploiting model errors.

We test the four regularizer families at 2-4 strengths each across data size and training length, in a testbed where a run takes 2-7 s. Contributions. (1) With 100 or more trajectories, no regularizer is worth using: mild settings tie with none and strong ones cost 0.39 success on average. (2) With 30 trajectories, dropout helps and the gain grows with training length, reaching +0.14 at 6,000 steps on both tasks and both test sets; weight decay and input noise do not help. (3) Longer training matters more than any regularizer, and validation loss is a reliable guide to which regularizer to pick.

## 2 Setup

Tasks (`testbed/world.py`): push, where a dot pushes a disk to a goal on a unit table, and wind, where the disk also drifts around the table's centre. The state has 4 numbers; an action is 2 numbers held for 5 simulator steps (one block); success means the disk ends within 0.06 of the goal. Data: 30, 100, 300 or 1,500 logged trajectories of 24 blocks, half smooth random actions and half a scripted expert with action noise 0.3. Model (`testbed/wm.py`): a 2-layer MLP of width 128 predicting the state change per block, trained with Adam (learning rate 3e-3, cosine decay, batch 256) for 1,500, 3,000 or 6,000 steps. Regularizers: decoupled weight decay 0.03, 0.1 or 0.3 on the weights (`--wd`); dropout 0.05, 0.1, 0.2 or 0.4 after each hidden layer (`--dropout`); Gaussian noise of standard deviation 0.03, 0.1 or 0.3 on the normalised inputs (`--in_noise`); ensembles of 3 or 5 models whose mean prediction is planned with (`--ens`). Validation loss is the one-block error on 200 held-out trajectories of the same mix. Planner: random shooting with 256 plans of horizon 5 blocks, replanning every block, for 14 blocks, over 96 test episodes (standard error about 0.05). Every setting runs on a second disjoint set of 96 test episodes at 1,500 and 6,000 steps, and reported successes average both sets there. In total 512 runs of 1.7-7.1 s, none over 10 s.

## 3 Results

| Regularizer | push, 30 traj. | push, 300 traj. | wind, 30 traj. | wind, 300 traj. |
|---|---|---|---|---|
| 1. None (Nagabandi et al. 2017) | 0.141 / 0.250 | 0.672 / **0.958** | 0.115 / 0.245 | 0.359 / 0.661 |
| 2. Weight decay 0.03 (Janner et al. 2019) | 0.156 / 0.255 | 0.615 / 0.943 | 0.120 / 0.219 | 0.339 / 0.630 |
| 3. Dropout 0.1 (Kahn et al. 2017) | 0.125 / 0.344 | 0.479 / 0.943 | **0.214** / 0.292 | 0.240 / 0.599 |
| 4. Input noise 0.03 (Sanchez-Gonzalez et al. 2020) | 0.151 / 0.260 | **0.682** / 0.948 | 0.146 / 0.208 | 0.354 / **0.703** |
| 5. Ensemble of 3 (Chua et al. 2018) | **0.188** / - | 0.594 / - | 0.135 / - | **0.396** / - |
| Dropout 0.2 | 0.135 / **0.427** | 0.427 / 0.906 | 0.135 / **0.344** | 0.255 / 0.547 |

**Table 1.** Planning success at 1,500 / 6,000 training steps for the five published regularizers and dropout 0.2. Ensembles were run at 1,500 and 3,000 steps only (at 6,000 steps a run would exceed 10 s). Bold marks the best in each column and training length.

### 3.1 With enough data, regularizers only cost

With 100, 300 or 1,500 trajectories (18 cells: 2 tasks x 3 sizes x 3 training lengths), the best of the 10 regularizer settings beats no regularization by more than 0.05 in 3 cells, by at most 0.083; picking the best of 10 after the fact favours this count, since one success rate has a standard error near 0.05. The strongest setting of each family (weight decay 0.3, dropout 0.4, input noise 0.3) lowers success in all 54 of its cells, by 0.39 on average and by 0.66 on average for input noise 0.3 at 6,000 steps. At 1,500 steps every family at its best strength still loses to none on average (-0.03 to -0.06), because the models are undertrained and any regularizer slows fitting further. Ensembles of 3 gain +0.009 at 1,500 steps (5 of 8 cells) and +0.018 at 3,000 steps, at three times the training cost; ensembles of 5 lose 0.012. At 30 trajectories ensembles of 3 help push (0.141 to 0.188, 0.219 to 0.281) but not wind at 3,000 steps (0.250 to 0.188).

### 3.2 With 30 trajectories, dropout helps and its gain grows with training

At 30 trajectories the best dropout rate beats none by +0.049, +0.083 and +0.138 at 1,500, 3,000 and 6,000 steps (Figure 1a), while the best weight decay gives +0.013, -0.005 and -0.010 and the best input noise +0.026, 0.000 and -0.013. At 6,000 steps dropout 0.2 lifts push from 0.25 to 0.43 and wind from 0.25 to 0.34, and every dropout rate beats none in 15 of 16 comparisons across rates, tasks and test sets (Figure 1b). The 30-trajectory model overfits with longer training: its validation loss on wind rises from 0.316 to 0.354 between 1,500 and 6,000 steps, while dropout 0.2 lowers it to 0.200. With 100 or more trajectories the same dropout 0.2 raises validation loss by 62% at 6,000 steps and costs 0.07 success. Dropout is a remedy for overfitting, and only the smallest dataset overfits in this range.

### 3.3 Training length, validation loss and checks

Training four times longer without a regularizer raises success by +0.25 on average over the 8 task-size cells (at least +0.11), against -0.003 for the best regularizer per cell at 1,500 steps. Across the 11 settings within one cell, a lower validation loss predicts higher success: the mean Spearman correlation is 0.77, 0.76 and 0.91 at 1,500, 3,000 and 6,000 steps, with one exception (push, 30 trajectories, 1,500 steps: -0.29). So validation loss is a sound guide for choosing the regularizer in this testbed. On the 208 settings run on both test episode sets, success correlates at 0.975 (mean absolute difference 0.048).

## 4 Related work

Nagabandi et al. (2017) plan with an unregularized MLP model, MBPO (Janner et al. 2019) trains its model ensemble with weight decay, Kahn et al. (2017) use dropout and bootstrapping for uncertainty-aware collision avoidance, and Gal and Ghahramani (2016) interpret dropout as approximate Bayesian inference. PETS (Chua et al. 2018) and ME-TRPO (Kurutach et al. 2018) rely on ensembles, and Kurutach et al. report that standard regularization does not prevent model exploitation. Sanchez-Gonzalez et al. (2020) add noise to the inputs of learned simulators for stable rollouts, and Boney et al. (2019) regularize the planner instead of the model with a denoising autoencoder. Liu et al. (2019) compare regularizers for policy networks in model-free RL. This starter compares regularizers of the dynamics model under one planner across data size and training length, and finds a narrow regime where one of them helps.

## 5 Limits and open questions

Deterministic 2D tasks, MLP models on 4-number states, one random-shooting planner, one run per cell, at most 36,000 logged transitions, and no ensembles at 6,000 steps. Gains of a few hundredths are within one standard error; the dropout result at 30 trajectories holds on both test sets and both tasks. `direction/IDEAS.md` lists next runs: 10 and 20 trajectories to find where dropout starts to pay, dropout combined with ensembles, longer horizons where compounding error grows, and CEM planners that search harder off the data.

## References

- Kurutach, T., Clavera, I., Duan, Y., Tamar, A., and Abbeel, P. Model-ensemble trust-region policy optimization. arXiv:1802.10592, 2018.
- Nagabandi, A., Kahn, G., Fearing, R. S., and Levine, S. Neural network dynamics for model-based deep reinforcement learning with model-free fine-tuning. arXiv:1708.02596, 2017.
- Janner, M., Fu, J., Zhang, M., and Levine, S. When to trust your model: model-based policy optimization. arXiv:1906.08253, 2019.
- Kahn, G., Villaflor, A., Pong, V., Abbeel, P., and Levine, S. Uncertainty-aware reinforcement learning for collision avoidance. arXiv:1702.01182, 2017.
- Sanchez-Gonzalez, A., Godwin, J., Pfaff, T., Ying, R., Leskovec, J., and Battaglia, P. W. Learning to simulate complex physics with graph networks. arXiv:2002.09405, 2020.
- Chua, K., Calandra, R., McAllister, R., and Levine, S. Deep reinforcement learning in a handful of trials using probabilistic dynamics models. arXiv:1805.12114, 2018.
- Gal, Y. and Ghahramani, Z. Dropout as a Bayesian approximation: representing model uncertainty in deep learning. arXiv:1506.02142, 2016.
- Boney, R., Di Palo, N., Berglund, M., Ilin, A., Kannala, J., Rasmus, A., and Valpola, H. Regularizing trajectory optimization with denoising autoencoders. arXiv:1903.11981, 2019.
- Liu, Z., Li, X., Kang, B., and Darrell, T. Regularization matters in policy optimization. arXiv:1910.09191, 2019.

## Appendix A: Every regularizer setting

![](figs/fig2_arms.png)

**Figure 2.** Success of each regularizer setting minus no regularization at 1,500, 3,000 and 6,000 training steps, for 30 trajectories and for the mean of 100, 300 and 1,500 trajectories (both tasks averaged).
