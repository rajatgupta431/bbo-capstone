# Round 3 reflection (Module 14)

## Queries submitted

| Function | Query |
|---|---|
| F1 | `0.598085-0.600797` |
| F2 | `0.705000-0.750000` |
| F3 | `0.609471-0.766531-0.380535` |
| F4 | `0.382739-0.418738-0.413600-0.437804` |
| F5 | `0.000000-0.999999-0.999999-0.999999` |
| F6 | `0.467277-0.342002-0.248053-0.931634-0.013065` |
| F7 | `0.000000-0.261182-0.230792-0.152488-0.397700-0.737249` |
| F8 | `0.124191-0.165121-0.150993-0.037666-0.922242-0.504535-0.092971-0.131423` |

## How my strategy has changed

In Round 1 I explored widely. In Round 2 I exploited wherever a function had improved. This round I rely mostly on model predictions, but only near the current best. Round 2 produced new bests on five functions (F1, F3, F4, F6, F7). F4 went from −0.66 to +0.70, its first positive value. So for six functions this week's query stays within a small radius (σ = 0.03–0.05) of the best point, chosen by Expected Improvement with a small margin (ξ = 0.001).

I do tune hyperparameters. The GP's kernel length-scales and noise level are refitted by maximum likelihood every round. I also use heuristics when the model and the data disagree. Two Round 2 results showed me where those heuristics were right and wrong:

- **F8:** I followed a linear model instead of the GP, stepping several inputs down. The linear model predicted a gain and the GP predicted a small drop. The output fell from 9.91 to 9.86, so the GP was right. This week F8 goes back to GP-guided local search.
- **F2:** I tested the GP's claim that x2 hardly matters by querying x2 = 0.5. The output (0.589) was almost equal to the best (0.611, at x2 = 0.93), which confirms the claim. This week I keep x1 near 0.70 and query x2 = 0.75. That also repeats close to the best point, which gives a rough estimate of the noise.

## Exploration vs exploitation

The balance has shifted towards exploitation, but not fully. For F1, the readings along the diagonal rose from 1e-16 to 6.6e-9 and then to 1.7e-5. A parabola fitted to the log-readings along that line peaks near 0.63, but that fit rests on only three points. So I took a moderate step of 1.5 times the last move, to (0.598, 0.601), rather than jumping to the predicted peak. For F5, lowering x2 from 0.86 to 0.67 dropped the yield from 2980 to 2089. The trend points to x2 = 1, so the query moves to the corner where x2, x3 and x4 are all 1. That is partly exploration, because it is an unsampled boundary.

## What SVMs add

I tested whether a soft-margin SVM can classify high and low regions. I labelled each function's top 30% of outputs as "high", trained linear and RBF SVMs, chose C by grid search (0.1–100), and scored them with 5-fold cross-validation against the majority-class baseline of about 0.68:

| F | Linear CV | RBF CV | Takeaway |
|---|---|---|---|
| 1, 2 | 0.67 | 0.67 | No better than baseline; with 12 points there is nothing to learn |
| 3 | 0.70 | 0.77 | RBF is better, but training accuracy is 1.00 at C = 100, so it is overfitting |
| 4 | 0.73 | 0.79 | The curved (bowl-shaped) surface favours RBF |
| 5 | **0.91** | 0.87 | Almost linearly separable; high yield sits on one side of a plane |
| 6 | 0.69 | **0.84** | Only the RBF kernel finds the high region |
| 7 | **0.84** | 0.78 | Linear weights point clearly to low x1 and low x5 |
| 8 | **0.88** | 0.86 | Linear is enough; x5 and x8 have weights close to zero |

So the answer depends on the function. A kernel SVM helps where the response surface is curved (F4, F6), and a linear SVM is enough where the high region is a half-space (F5, F7, F8).

I used the SVM as a filter, not to pick the query. I checked each proposed query with the RBF SVM's decision function. Every query from F3 to F8 falls on the "high" side (+0.25 to +1.31). F1 and F2 fall on the "low" side, but those SVMs learned nothing, so I ignored them. The SVM's appeal is interpretability: support vectors and the margin show where the boundary sits. For example, the linear weights for F7 (x1: −1.7, x5: −1.9) say plainly which inputs to keep low.

## Limitations as the data grows

- **Overfitting:** the RBF SVM reaches training accuracy of 0.94–1.00 on F3, F4 and F8, with cross-validation 0.1–0.2 lower. On F7, 28 of its 32 points are support vectors, another sign that the boundary is memorising the data.
- **Irrelevant dimensions:** these show up consistently. The GP's length-scales sit at the upper bound (10) for F2's x2, F3's x1 and x2, F7's x3 and x4, and F8's x5 and x8. The linear SVM weights for F8 agree. That effectively cuts F8 from eight dimensions to about six.
- **Gaussian-process limits:** with 22–42 points the GP is still cheap, but its uncertainty is overconfident near the boundaries. That is why I have stopped following it into corners unless the data supports the move, as it does for F5.

## Thinking like a data scientist

This set-up reflects most real projects: limited labels, expensive evaluations and no ground truth. Three habits are forming:

1. Treat each query as an experiment that tests a specific claim, such as "x2 doesn't matter on F2".
2. Compare models against outcomes instead of trusting the most complex one. On F8 the simpler linear model lost, but on F5 and F7 it beat the RBF.
3. Weigh uncertainty before committing, as with the moderate F1 step instead of a jump to the predicted peak.

When knowledge is incomplete, a sequence of small, well-reasoned tests is worth more than one confident guess.

## Results (received after submission)

*Pending.*
