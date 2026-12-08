# Closest published work

Closest paper: Kurutach et al. 2018, arXiv id: 1802.10592 (ME-TRPO): reports that standard regularization of the learned dynamics model does not stop policy optimization from exploiting model errors, and uses an ensemble of models instead.

Gap this starter takes: Kurutach et al. state the failure of standard regularization without a sweep, and other model-based papers each fix one regularizer: Nagabandi et al. 2017 (arXiv 1708.02596, none), Janner et al. 2019 (arXiv 1906.08253, MBPO, weight decay), Kahn et al. 2017 (arXiv 1702.01182, dropout), Chua et al. 2018 (arXiv 1805.12114, PETS, ensembles), Sanchez-Gonzalez et al. 2020 (arXiv 2002.09405, input noise). Boney et al. 2019 (arXiv 1903.11981) regularize the planner rather than the model, and Liu et al. 2019 (arXiv 1910.09191) compare regularizers for model-free policy networks. No paper found compares weight decay, dropout, input noise and ensembles for a planning world model across data size and training length.

Verdict: PARTLY KNOWN. That regularization alone is weak for model-based RL is stated; the regime map (no gain at 100+ trajectories, dropout gain growing with training at 30, training length beating every regularizer) is not measured. Search: web search on regularization of dynamics models for model-based RL and planning, plus arXiv API checks of every cited id.
