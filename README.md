# numpy-mlp-from-scratch
# NumPy MLP — Neural Network From Scratch

A lightweight Multilayer Perceptron (MLP) implemented entirely using **NumPy**, without relying on deep-learning frameworks such as PyTorch or TensorFlow.

This project explores the mathematical and computational foundations of neural networks through manual implementation of forward propagation, backpropagation, and gradient-based optimization.

## Features

- Configurable neural network architecture.
- Random weight initialization and zero-initialized biases.
- Sigmoid activation function.
- Matrix-based forward propagation.
- Batched input processing using NumPy vectorization.
- Manual backpropagation using the chain rule.
- Mean Squared Error (MSE) loss.
- Gradient computation for weights and biases.
- Stochastic Gradient Descent (SGD) updates.

## Architecture

The network supports configurable layer dimensions.

Example:

```python
network_shape = [3, 4, 1]
```

For a network with two input features, this produces:

```text
Input Layer (2 neurons)
        |
        v
Hidden Layer 1 (3 neurons)
        |
        v
Hidden Layer 2 (4 neurons)
        |
        v
Output Layer (1 neuron)
```

## Mathematical Foundation

### Forward Propagation

Each layer computes:

\[
Z^{(l)} = W^{(l)}A^{(l-1)}+b^{(l)}
\]

\[
A^{(l)} = \sigma(Z^{(l)})
\]

Where the sigmoid activation function is:

\[
\sigma(x)=\frac{1}{1+e^{-x}}
\]

### Backpropagation

Gradients are propagated backwards using the chain rule.

For the output layer:

\[
\delta^{(L)} =
2(A^{(L)}-Y)\odot\sigma'(Z^{(L)})
\]

For hidden layers:

\[
\delta^{(l)} =
(W^{(l+1)})^T\delta^{(l+1)}
\odot\sigma'(Z^{(l)})
\]

Weight gradients are calculated as:

\[
dW^{(l)} =
\frac{1}{m}\delta^{(l)}(A^{(l-1)})^T
\]

Bias gradients:

\[
db^{(l)} =
\frac{1}{m}\sum_{i=1}^{m}\delta_i^{(l)}
\]

### Optimization

Parameters are updated using Gradient Descent:

\[
W := W-\eta dW
\]

\[
b := b-\eta db
\]

Where \(\eta\) represents the learning rate.

## Batched Processing

Unlike sample-by-sample processing, this implementation supports multiple samples simultaneously.

For example, with four XOR samples:

```python
Xb = X.T
Yb = Y.T

forward(Xb)
backward(Xb, h, Yb)
sgd()
```

The network processes the entire batch through matrix multiplication rather than iterating over individual samples.

This makes use of NumPy's vectorized operations and broadcasting.

## XOR Experiment

The current implementation uses the XOR classification problem as an initial test case.

| Input | Expected Output |
|---|---|
| [0, 0] | 0 |
| [0, 1] | 1 |
| [1, 0] | 1 |
| [1, 1] | 0 |

Example architecture:

```python
network_shape = [3, 4, 1]
epochs = 10000
learning_rate = 0.5
batch_size = 4
```

## Requirements

- Python 3.x
- NumPy

Install NumPy:

```bash
pip install numpy
```

## Current Limitations

- Currently supports sigmoid activation.
- MSE is the implemented loss function.
- SGD-based optimization.
- Gradients are calculated manually.
- No automatic differentiation or computational graph yet.

## Future Development

- [ ] Modular layer abstraction.
- [ ] ReLU and Tanh activation functions.
- [ ] Binary Cross Entropy loss.
- [ ] Mini-batch training with configurable batch sizes.
- [ ] Adam and Momentum optimizers.
- [ ] Gradient checking using finite differences.
- [ ] Computational graph and automatic differentiation.

## Motivation

The objective is to understand neural networks at a mathematical and implementation level by building their underlying mechanisms from scratch.

Rather than relying on high-level deep-learning abstractions, this project focuses on understanding how tensors, matrix operations, gradients, and optimization interact to produce a learning system.

**Built with Python and NumPy.**
