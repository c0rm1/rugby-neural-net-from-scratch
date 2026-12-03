"""A multilayer perceptron written out by hand: forward pass, cross-entropy, backpropagation, mini-batch
gradient descent. One hidden layer of tanh units and a sigmoid output (the probability of a home win)."""
from __future__ import annotations

import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


class MLP:
    def __init__(self, n_in: int, n_hidden: int = 8, seed: int = 0, l2: float = 1e-3):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(1 / n_in), (n_in, n_hidden)); self.b1 = np.zeros(n_hidden)      # Xavier for tanh
        self.W2 = rng.normal(0, np.sqrt(1 / n_hidden), (n_hidden, 1)); self.b2 = np.zeros(1)
        self.l2 = l2

    # ---- the parameters as one flat vector (for the loss landscape) ----
    def get(self):
        return np.concatenate([self.W1.ravel(), self.b1, self.W2.ravel(), self.b2])

    def set(self, theta):
        i = 0
        for name in ("W1", "b1", "W2", "b2"):
            a = getattr(self, name); n = a.size; setattr(self, name, theta[i:i + n].reshape(a.shape)); i += n

    def forward(self, X):
        self.X = X; self.Z1 = X @ self.W1 + self.b1; self.H = np.tanh(self.Z1)
        self.P = sigmoid(self.H @ self.W2 + self.b2).ravel(); return self.P

    def loss(self, X, y):
        p = np.clip(self.forward(X), 1e-9, 1 - 1e-9)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) + self.l2 * ((self.W1 ** 2).sum() + (self.W2 ** 2).sum()) / 2)

    def backward(self, y):
        """Gradients of mean cross-entropy (+ L2). With a sigmoid output, dL/dz2 = p - y."""
        n = len(y)
        dz2 = (self.P - y)[:, None] / n
        gW2 = self.H.T @ dz2 + self.l2 * self.W2; gb2 = dz2.sum(0)
        dH = dz2 @ self.W2.T
        dz1 = dH * (1 - self.H ** 2)                     # tanh' = 1 - tanh^2
        gW1 = self.X.T @ dz1 + self.l2 * self.W1; gb1 = dz1.sum(0)
        return gW1, gb1, gW2, gb2

    def fit(self, X, y, epochs=300, lr=0.1, batch=64, seed=0, X_val=None, y_val=None):
        rng = np.random.default_rng(seed); traj = [self.get().copy()]; hist = []
        for ep in range(epochs):
            order = rng.permutation(len(X))
            for i in range(0, len(X), batch):
                idx = order[i:i + batch]; self.forward(X[idx])
                gW1, gb1, gW2, gb2 = self.backward(y[idx])
                self.W1 -= lr * gW1; self.b1 -= lr * gb1; self.W2 -= lr * gW2; self.b2 -= lr * gb2
            traj.append(self.get().copy())
            hist.append((self.loss(X, y), self.loss(X_val, y_val) if X_val is not None else np.nan))
        return np.array(traj), np.array(hist)


def numeric_grad(model: MLP, X, y, eps=1e-5):
    """Finite differences, to check backprop."""
    th = model.get(); g = np.zeros_like(th)
    for i in range(len(th)):
        t = th.copy(); t[i] += eps; model.set(t); lp = model.loss(X, y)
        t[i] -= 2 * eps; model.set(t); lm = model.loss(X, y); g[i] = (lp - lm) / (2 * eps)
    model.set(th); return g


class Perceptron:
    """Rosenblatt's rule: w += lr * (y - yhat) * x. Converges only if the classes are linearly separable."""
    def __init__(self, n_in):
        self.w = np.zeros(n_in + 1)

    def predict(self, X):
        return (np.c_[np.ones(len(X)), X] @ self.w > 0).astype(float)

    def fit(self, X, y, epochs=50, lr=1.0):
        A = np.c_[np.ones(len(X)), X]
        for _ in range(epochs):
            errors = 0
            for a, t in zip(A, y):
                yhat = float(a @ self.w > 0); self.w += lr * (t - yhat) * a; errors += int(yhat != t)
            if errors == 0:
                return True
        return False
