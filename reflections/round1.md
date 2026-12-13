# Round 1 reflection (Module 12)

## Queries submitted

| Function | Query |
|---|---|
| F1 | `0.553410-0.547574` |
| F2 | `0.961439-0.917119` |
| F3 | `0.237098-0.105180-0.000040` |
| F4 | `0.433120-0.422188-0.299135-0.410683` |
| F5 | `0.000000-0.856669-0.999999-0.999999` |
| F6 | `0.398918-0.169066-0.806976-0.934105-0.007307` |
| F7 | `0.000000-0.546689-0.046200-0.152646-0.355876-0.799143` |
| F8 | `0.088119-0.122726-0.128778-0.108946-0.874456-0.483834-0.039275-0.053872` |

| Function | Approach | Explore / exploit |
|---|---|---|
| 1 | Log-quadratic "plume" model fitted to the tiny positive readings | Model-guided exploration |
| 2 | GP + Expected Improvement (larger margin for noise) | Mixed |
| 3 | GP + Expected Improvement | Exploration (tests the model's claim) |
| 4 | GP + UCB, candidates near the best points | Exploitation |
| 5 | GP + Expected Improvement | Exploitation along the rising direction |
| 6 | GP + Expected Improvement | Mixed |
| 7 | GP + UCB | Exploitation near the standout point |
| 8 | GP + UCB, candidates near the best points | Local search |

## Method and why

I used Bayesian optimisation. A Gaussian process (GP) with a separate length-scale for each input predicts the output everywhere and estimates its own uncertainty. An acquisition function (Expected Improvement or UCB) then picks the next point. I set the exploration level per function, using the course descriptions: more exploration where the brief mentions many local optima or noise, more exploitation where it says a function has a single peak.

Function 1 needed a different approach. Nine of its ten readings are effectively zero (1e-16 down to 1e-124), so a GP fitted to them is flat. These tiny values still carry information, though. Taking their logarithm and fitting a quadratic is the same as assuming a Gaussian plume around a source, and it places a likely source near (0.55, 0.55). That spot is also an unsampled gap in the centre.

## Exploration vs exploitation

There are 13 rounds in total, so I explored where the model was weak (F1, F3) and exploited where the data clearly pointed somewhere: F4, F5, F7 and F8.

![Function 1 plume model](F1_plume_model.png)
*Function 1: the model's estimated source (orange star), built from the log of the near-zero readings.*

![Function 4 query near best](F4_query_near_best.png)
*Function 4: the query stays in the region of the best points (−4.0, −6.7, −8.0), which share low x4.*

![Function 8 parallel coordinates](F8_parallel.png)
*Function 8: the strongest results mostly have low x1–x4, and the query keeps that pattern.*

## What the data shows

- **F4 and F8 have clear structure.** Their best points share features (low x4 for F4; mostly low x1–x4 for F8), so local search makes sense.
- **F5 is dominated by one result.** 1088.9 is more than double the next best (431.6). The model suggests yield rises with x3 and x4, so the query pushes in that direction.
- **F7 is similar:** one point (1.36) stands well above the rest (0.68 and below).
- **F3's model is doubtful.** It says only x3 matters, with length-scales of 10 for x1 and x2. With 15 points I don't fully trust that, so this query partly tests it.
- **F1 has a mystery reading:** −0.0036 at (0.65, 0.68), next to a positive reading. That may be noise, or a sign of more than one source.

Several queries sit on the edge of the space (0 or 0.999999). That can be real, but it can also be the model extrapolating, so I'll watch whether edge queries pay off.

## Plan for next round

Add the eight results and refit every model. I'll compare each result with the GP's prediction: where the model was right, I'll exploit more; where it was surprised, I'll keep exploring. For F1, if the centre query also reads near zero, I'll switch to searching the largest empty areas. For F5, if the edge query fails, I'll search closer to the best point and try modelling log(yield). For F2, I may repeat a point near the best one to measure the noise.

## Results (received after submission)

| F | Output | Previous best |
|---|---|---|
| 1 | 6.6e-9 | 7.7e-16 (new best) |
| 2 | −0.020 | 0.611 |
| 3 | −0.155 | −0.035 |
| 4 | −0.660 | −4.03 (new best) |
| 5 | 2980 | 1089 (new best) |
| 6 | −0.653 | −0.714 (new best) |
| 7 | 0.853 | 1.365 |
| 8 | 9.913 | 9.598 (new best) |
