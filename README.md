# Black-Box Optimisation (BBO) Capstone Project

## 1. Project overview

This project tackles a black-box optimisation challenge: finding the inputs that maximise eight unknown functions, which I can only learn about by querying one point per function per week. There are no equations or gradients, just a few starting observations and my own query results.

The functions mimic real problems where every evaluation is expensive: locating a contamination source, tuning a chemical process, optimising a recipe and tuning ML hyperparameters. The high-level idea is **sample efficiency**: build a model of the unknown function from limited data, then use it to decide where the next experiment is most worth running.

This mirrors real-world ML: hyperparameter tuning, A/B testing and drug discovery all have costly experiments, where guessing well matters more than guessing often. For my work building ML-driven education products, it builds the habit of treating decisions as experiments and documenting why each choice was made.

## 2. Inputs and outputs

**Inputs:** each query is a point in the unit hypercube [0, 1)^d, submitted as a hyphen-separated string with six decimal places, each value starting with `0`.

| Function | Dimensions | Example query |
|---|---|---|
| 1, 2 | 2 | `0.598085-0.600797` |
| 3 | 3 | `0.609471-0.766531-0.380535` |
| 4, 5 | 4 | `0.382739-0.418738-0.413600-0.437804` |
| 6 | 5 | `0.467277-0.342002-0.248053-0.931634-0.013065` |
| 7 | 6 | 6 values |
| 8 | 8 | 8 values |

**Outputs:** one real number per query, returned after the weekly submission is processed. Scales vary widely, from values near 1e-124 (Function 1) to almost 3,000 (Function 5), and some functions are negative by design (Function 6). Starting data came as `.npy` files: 10 to 40 points per function.

## 3. Challenge objectives

- **Goal:** maximise all eight functions. Minimisation problems, such as drug side effects, are already negated so that higher is better.
- **Query budget:** one query per function per week for 13 weeks, so roughly 13 new points per function in total.
- **Response delay:** results arrive only after processing, so all eight queries are chosen without fresh feedback.
- **Unknown structure:** smoothness, noise level, number of peaks and which inputs matter are all unknown. The descriptions only hint at these.
- **Dimensionality:** 2D to 8D. With 40 points in 8D, most of the space is unobserved.

## 4. Technical approach

**Core method: Bayesian optimisation.** For each function I fit a Gaussian Process (GP) with a Matern 5/2 kernel, a separate length-scale per input (ARD) and a noise term. Hyperparameters are refitted by maximum likelihood each round. I score about 50,000 candidates (uniform plus clustered around the best points) and pick the next query with Expected Improvement (EI) or Upper Confidence Bound (UCB).

**Function-specific models:**
- **Function 1** is almost zero everywhere, so the GP is flat. I fit a quadratic to the log of the positive readings, treating them as the tails of a Gaussian plume. Readings have risen from 1e-16 to 6.6e-9 to 1.7e-5.
- **Linear and logistic regression** act as interpretability checks. On Function 8, a linear model explains 91% of the variance and flags x5 and x8 as near-irrelevant.
- **Soft-margin SVMs** (linear and RBF) classify the top 30% of outputs as "high" versus "low". RBF helps on curved surfaces (Function 6: 0.84 vs 0.69 cross-validated accuracy), while linear is enough where the high region is a half-space (Functions 5, 7, 8). I use the SVM as a filter to check queries, not to choose them.

**Exploration vs exploitation:**
- **Round 1:** mostly exploration. I used a higher UCB kappa where the brief mentioned many optima or noise.
- **Round 2:** exploitation wherever Round 1 improved. I used EI with xi = 0.001 and a local search radius of 0.05. This gave new bests on five functions.
- **Round 3:** tighter local search (radius 0.03-0.05), plus targeted tests. For example, I queried F2 at x2 = 0.75 to check the model's claim that x2 hardly matters.

**What makes it distinctive:** each query tests a stated hypothesis, and I compare competing models against real outcomes. On Function 8, I followed a linear model against the GP's advice, and the score dropped (9.91 to 9.86). That told me to trust the GP locally there, while the linear model still beats it on Functions 5 and 7.

*This section will be updated each round.*

## 5. Progress log

| Round | New bests | Notes |
|---|---|---|
| 1 | F1, F4, F5, F6, F8 | F5 jumped from 1,089 to 2,980 at the x3/x4 boundary |
| 2 | F1, F3, F4, F6, F7 | F4 turned positive (+0.70); the linear-model step on F8 failed |
| 3 | F1, F2, F5, F7, F8 | F1 jumped to 0.020; F5 reached 4,440 at the corner (0, 1, 1, 1) |
| 4 | F1, F6, F8 | NN-gradient steps lifted F1 from 0.020 to 0.854 and gave F6 a new best; F5 repeat confirmed no noise |
| 5 | pending | Queries submitted |

## 6. Repository structure

```
bbo-capstone/
├── README.md        # this file
├── bbo_week1.py     # Round 1 query generator
├── bbo_week2.py     # Round 2 query generator
├── bbo_week3.py     # Round 3 query generator
├── bbo_week4.py     # Round 4 query generator
├── bbo_week5.py     # Round 5 query generator
├── nn_week4.py      # NN surrogate ensemble, input gradients, classifier comparison
└── reflections/     # weekly strategy write-ups
```

**Data:** the starting observations are provided by the programme and are not included in this repository. Each script expects them in `data/function_k/initial_inputs.npy` and `initial_outputs.npy`, with my weekly results appended as `new_inputs.npy` and `new_outputs.npy`.

**Run:** `python bbo_week5.py --data data` prints one portal-ready query per function.
