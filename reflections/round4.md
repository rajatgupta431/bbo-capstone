# Round 4 reflection (Module 15)

## Queries submitted

```
F1  0.620000-0.612000
F2  0.720000-0.750000
F3  0.626056-0.843138-0.415948
F4  0.403567-0.424090-0.355926-0.428774
F5  0.000000-0.999999-0.999999-0.999999
F6  0.513145-0.192587-0.648570-0.883801-0.004851
F7  0.000000-0.211758-0.204118-0.139453-0.425050-0.746182
F8  0.164732-0.132984-0.096552-0.086671-0.999999-0.469628-0.132545-0.156272
```

Round 3 gave five new bests: F1 (0.020, up from 1.7e-5), F2 (0.697), F5 (4,440), F7 (1.71) and F8 (9.93). Moves away from the best point failed on F3, F4 and F6.

This week I added a neural-network surrogate: an ensemble of five TensorFlow networks (two hidden layers of 32 tanh units), trained on all the data. I used backpropagation to get the gradient of the predicted output with respect to each input at the current best point.

## Support vectors
I trained an RBF SVM to separate the top 30% of outputs from the rest and looked at the points closest to its boundary. On F2, the best point itself sits almost on the boundary (decision value 0.13), so the high region is a narrow band around x1 = 0.70. On F1, the near-zero negative reading at (0.65, 0.68) is a boundary point, which marks the edge of the plume. Points like these show where the function changes fastest, so a query should stay just inside the boundary rather than cross it.

## Gradients from the neural network
Maximising means following the gradient; the direction that reduces the function is simply its negative. The gradients pointed to clear next steps:
- F2: x1 has a strong gradient (+12), and x2 is about 0. That confirms my earlier test that x2 hardly matters, so this week I change only x1 (0.705 to 0.72).
- F6: x2 (-1.35) and x3 (-1.47) dominate. The GP suggested raising both, but the network says lower them, so I took a small step along the network's gradient.
- F4: last week's move away from the best point dropped the score from 0.70 to 0.43, so I took a very small step (0.01) along the network's gradient to test it.
- F1: the network says increase x1 and decrease x2, rather than keep moving along the diagonal as my log-parabola suggested. I chose (0.620, 0.612) to test that.
The ensemble spread matters: on F7, most gradients (about ±2) had a standard deviation near 1, so I didn't act on them.

## Classification framing
Labelling the top 30% as "good", I compared classifiers with 5-fold cross-validation against a majority-class baseline of about 0.70. The RBF SVM was best on F4 (0.91), F6 (0.96) and F7 (0.90). Logistic regression was best on F8 (0.84), where the good region is close to a half-space. The neural-network classifier won only on F3 (0.78) and F5 (0.90). The trade-off is that a classifier labels untested regions "bad", because it has never seen a good point there. Trusting it strictly would stop exploration. So I use it to reject clearly poor candidates, not to rule out unexplored space.

## Which model to use
The GP remains my main model. Its cross-validated R² beats the network's on F4 (0.96 vs 0.65), F8 (0.97 vs 0.86) and F7 (0.32 vs 0.02). It also gives calibrated uncertainty, which Expected Improvement needs. Linear and logistic models are the most interpretable but miss curved surfaces. The network sits between them: flexible, but unstable with few points. On F1 to F3 (13 to 18 points) its cross-validated R² was negative.

## Steepest gradients
The largest gradients were F2's x1, F6's x2 and x3, and F5's x4 (+3.5 on log-yield). On F8, the largest were x1 (-0.75) and x7 (-0.61), matching my earlier linear model. F5's best point already sits at the corner where x2, x3 and x4 equal 1 and x1 equals 0, so there is no further step available inside the domain. I repeated that corner to check how repeatable the 4,440 result is.

## Was the network worth it?
Partly. It captured non-linear patterns better than the GP on F5 (R² 0.70 vs 0.12, on log scale) and F6 (0.45 vs 0.07), where the GP struggles. Elsewhere it was worse and needed several seeds to be stable. The real value was the gradients: they gave a direction and a reason for each step, which I could check against the GP. That made the extra tuning worthwhile as a second opinion, not as a replacement.

## Results (received after submission)

| F | Output | Previous best |
|---|---|---|
| 1 | 0.854 | 0.020 (new best, after following the NN gradient) |
| 2 | 0.562 | 0.697 |
| 3 | −0.041 | −0.012 |
| 4 | 0.609 | 0.700 |
| 5 | 4440.48 | 4440.48 (identical repeat: no noise) |
| 6 | −0.471 | −0.488 (new best, after following the NN gradient) |
| 7 | 1.493 | 1.706 |
| 8 | 9.934 | 9.932 (new best) |
