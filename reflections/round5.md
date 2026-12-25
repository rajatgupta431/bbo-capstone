# Round 5 reflection (Module 16)

## Queries submitted

```
F1  0.637251-0.601020
F2  0.700191-0.825152
F3  0.647172-0.699613-0.385936
F4  0.412961-0.411888-0.365176-0.419982
F5  0.749100-0.995900-0.998139-0.001444
F6  0.501289-0.153825-0.604556-0.879367-0.004919
F7  0.000000-0.260065-0.250307-0.179028-0.361909-0.730109
F8  0.121618-0.116680-0.142246-0.108574-0.995244-0.460521-0.118202-0.211603
```

Round 4 gave new bests on F1 (0.854, up from 0.020), F6 (-0.471) and F8 (9.934). Repeating F5's corner point returned exactly 4,440.48 again, which shows that function is noise-free.

## Hierarchical feature learning
A CNN learns edges first, then shapes, then objects. My strategy has developed in a similar order. Rounds 1 and 2 learned the coarse structure: which inputs matter at all, from GP length-scales and linear coefficients (for example, x2 barely matters on F2, and x5 and x8 barely matter on F8). Rounds 3 and 4 learned direction, using neural-network gradients. Now I am learning local shape. On F1 I fitted a Gaussian "plume" to the last four readings, and this round's query follows its predicted peak. Each level depends on the one below: local fitting on F1 would have been meaningless before I knew where the signal was.

## Breakthroughs versus incremental gains
AlexNet's leap came from a change in approach (GPUs, ReLU and much more data), not from tuning the old methods harder. My biggest gains came the same way. F1 sat near 1e-16 until I changed the representation, modelling the log of the readings and then following network gradients. It then rose to 0.854 in four rounds. By contrast, F8 has improved steadily but slowly (9.60 to 9.93), which is what tuning within an approach usually gives. The lesson is to watch for functions where steady tuning has stalled, because they may need a different model rather than smaller steps.

## Depth versus efficiency, exploration versus exploitation
A deeper network can fit more but costs more to train and can overfit. A query spent exploring can find a better region but is wasted if it finds nothing. I faced this directly:
- F5: the corner is confirmed and noise-free, so exploiting it again gains nothing. I spent this query exploring a distant region to test whether the function really has only one peak.
- F4: two small steps away from the best point (0.70) have both scored lower (0.43 and 0.61), so the peak appears to be sharp. This round tests the opposite direction from last week's failed step, rather than giving up on the region.

## Building blocks
- Loss: the scale I model matters as much as the model. Log-transforming F1 and F5 turned unusable data into a clear signal, much as choosing the right loss changes what a network learns.
- Gradients: backpropagation through my network ensemble gave a direction for each step. It worked on F1 and F6, both of which reached new bests.
- Weight updates and learning rate: my step size behaves like a learning rate. On F1 I moved only 30% of the way towards the plume model's predicted peak, because that fit rests on four points, and too large a step could overshoot.

## Framework: prototyping or production?
My approach is closer to rapid prototyping, like PyTorch's flexible style. Each week I change models (GP, SVM, neural networks, plume fits) to suit the evidence, and the code changes with them. It is gradually becoming more structured: one script per round, a consistent data format and a GitHub repository with logged queries and results. That would make it easier to rerun and audit, which is what a production approach needs.

## Real-world use cases and benchmarking success
The guest interview showed deep learning applied in sport, where a model is judged by whether it improves real decisions, not just by its accuracy. That changes how I measure my own progress. Instead of one best number, I track how many functions improved each round (five, five, five and three so far). From now on I will also record how close each model's prediction was to the actual result, and whether each query taught me something, as the F5 repeat did. A query that confirms or disproves a hypothesis is useful even when the output is lower.

## Results (received after submission)

*Pending.*
