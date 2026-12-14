# Machine Learning Optimization

## Gradient Descent Variants
Gradient descent updates model parameters iteratively in the opposite direction of the loss gradient. Batch gradient descent computes exact gradients over the entire training dataset per step, yielding stable convergence but high memory and compute cost on large datasets. Stochastic Gradient Descent (SGD) computes noisy gradient updates from a single example or mini-batch, allowing faster iterations and helping escape shallow local minima.

## Adaptive Optimizers: Momentum and Adam
Momentum accelerates SGD along persistent gradient directions by maintaining an exponentially decaying moving average of past gradients (velocity). Adam (Adaptive Moment Estimation) combines both first-moment estimates (momentum of gradients) and second-moment estimates (uncentered variance of squared gradients) with bias correction, adapting per-parameter learning rates automatically.

## Regularization and Generalization
L2 regularization (weight decay) penalizes large parameter magnitudes by adding half the squared L2 norm scaled by lambda to the loss function, shrinking weights smoothly toward zero. L1 regularization adds the absolute sum of weights, encouraging sparsity where irrelevant feature weights become exactly zero. Dropout randomly zeroes a fraction of hidden activations during training to prevent co-adaptation of neurons.
