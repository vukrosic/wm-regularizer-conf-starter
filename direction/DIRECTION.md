# Research direction

- Question (one sentence): When do weight decay, dropout, input noise or ensembles raise the planning success of a learned world model, as data size and training length change?
- One-sentence result: With 100 or more trajectories no regularizer helps and the strongest settings lower success in 54 of 54 cells; with 30 trajectories dropout helps, by +0.05, +0.08 and +0.14 at 1,500, 3,000 and 6,000 steps, while training four times longer adds +0.25.
- Findings (numbers, runs, how they were checked): 512 runs of 1.7-7.1 s, none dropped: 10 regularizer settings plus none x 30/100/300/1,500 trajectories x push/wind at 1,500, 3,000 and 6,000 steps, ensembles of 3 and 5 at 1,500 steps and of 3 at 3,000, and a second set of 96 test episodes at 1,500 and 6,000 steps. Dropout 0.2 at 30 trajectories and 6,000 steps beats none on both tasks and both test sets (push 0.25 to 0.43, wind 0.25 to 0.34). Validation loss ranks the 11 settings within a cell with Spearman 0.76-0.91. The two test sets agree at correlation 0.975 over 208 pairs. 12 runs rerun exactly by `reproduce.sh`.
- Who it is for (one sentence): Anyone training a dynamics model for planning who has to decide whether to add a regularizer or train longer.
- What is not shown yet: pixel inputs and latent models, other planners, stochastic tasks, datasets of millions of transitions, ensembles at 6,000 steps.
