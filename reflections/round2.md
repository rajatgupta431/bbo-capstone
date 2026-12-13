# Round 2 reflection (Module 13)

## Queries submitted

| Function | Query |
|---|---|
| F1 | `0.571280-0.568863` |
| F2 | `0.690714-0.500000` |
| F3 | `0.589471-0.746531-0.400535` |
| F4 | `0.408264-0.417989-0.360550-0.424378` |
| F5 | `0.000000-0.670308-0.999999-0.999999` |
| F6 | `0.519347-0.219980-0.676907-0.885336-0.007259` |
| F7 | `0.006230-0.346836-0.229082-0.183046-0.404117-0.737197` |
| F8 | `0.038119-0.072726-0.078778-0.058946-0.874456-0.483834-0.000000-0.053872` |

## Main change in strategy

Round 1 gave new bests on F1, F4, F5, F6 and F8, while F2 and F3 failed. That result drove the change. Where a function improved, I switched from exploration to exploitation: I lowered the Expected Improvement margin to ξ = 0.001 and searched within a small radius (σ = 0.05) of the new best point. The prompt was the outcome of Round 1, not a change in the acquisition function.

For F3 the model's claim that only x3 matters (length-scale 0.07) was wrong, so I stopped trusting its global picture and searched only locally around the best point.

## Exploration vs exploitation

This week leaned towards exploitation for five functions. The trade-off is that 11 rounds remain, so I'm not locking in too early. F2 and F3 still get diagnostic queries. For F2 the GP pushed x2 to the boundary, but its own length-scale (10) says x2 has little effect, so I queried x2 = 0.5 to test that. For F1 the Gaussian "plume" model fitted to the log-readings held up: the reading rose from about 1e-16 to 6.6e-9. This week's query moves slightly further along the predicted direction.

## Influence of peers

A classmate's post suggested repeating a point on the noisy F2 to measure its noise. My F2 query keeps x1 near 0.69 and changes only x2, which tests the same idea. Their F4 query was close to mine, which gave me more confidence to exploit that region.

## Linear regression assumptions

I fitted ordinary linear regression to each function and checked it with leave-one-out validation:

- **F1** breaks almost every assumption. The response is a narrow peak, not a linear trend, and the outputs span more than 100 orders of magnitude, so the errors are nowhere near normal. The in-sample R² is 0.04, and the leave-one-out R² is negative.
- **F4** shows a subtler problem. All four coefficients are negative, but the best point sits in the interior. A bowl-shaped surface can't be captured by a straight-line fit (R² 0.53).
- **F2 and F3** have few points and noisy outputs. Their leave-one-out R² values are −0.66 and −0.64, which is worse than predicting the mean. That is classic overfitting.

## Is any region linear?

F8 was the surprise. A plain linear model explains 91% of the variance, and 83% on held-out points. x1 (−1.6), x3 (−2.2) and x7 (−1.3) have strong negative effects, while x5 and x6 are close to zero. The GP suggested raising x3 and x7, which goes against that evidence, so this week I followed the linear model and stepped x1–x4 and x7 down by 0.05 from the best point. The linear model predicts a gain of about +0.28 over the current best, and the GP predicts a result of about 9.9 to 10.0. The actual output will show which model to trust.

For logistic regression, I labelled the top 30% of outputs as "high". Only F8 beat the majority-class baseline clearly (78% against 68%, leave-one-out). Elsewhere the high-performing region is a small pocket rather than a half-space, so a linear decision boundary can't separate it. A logistic classifier would work best for a threshold question, such as whether an F8 output exceeds 9.5.

## Interpretability

Looking at individual feature effects changed my F8 query directly, and it flagged x5 and x6 as probably irrelevant. That's useful for reducing an 8-dimensional search. For F5, a linear fit on log(yield) confirms that x3 and x4 drive the output (coefficients +3.1 and +4.4), which explains why the boundary query worked so well. The GP is more flexible, but the linear coefficients explain why a direction is promising, and that is what made me question the GP where it was weakest.

## Results (received after submission)

| F | Output | Previous best |
|---|---|---|
| 1 | 1.7e-5 | 6.6e-9 (new best) |
| 2 | 0.589 | 0.611 |
| 3 | −0.012 | −0.035 (new best) |
| 4 | +0.700 | −0.660 (new best) |
| 5 | 2089 | 2980 |
| 6 | −0.488 | −0.653 (new best) |
| 7 | 1.644 | 1.365 (new best) |
| 8 | 9.857 | 9.913 (the linear step failed; the GP was right) |
