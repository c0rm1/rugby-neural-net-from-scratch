"""The loss surface around the trained weights, on the plane that best contains the training path
(the top two principal components of theta_t - theta_final, as in Li et al., 2018)."""
import numpy as np


def pca_directions(traj: np.ndarray):
    D = traj - traj[-1]
    _, s, vt = np.linalg.svd(D - D.mean(0), full_matrices=False)
    return vt[0], vt[1], (s[:2] ** 2 / (s ** 2).sum())


def surface(model, X, y, d1, d2, centre, span, n=41):
    a = np.linspace(-span[0], span[0], n); b = np.linspace(-span[1], span[1], n)
    Z = np.zeros((n, n))
    for i, bb in enumerate(b):
        for j, aa in enumerate(a):
            model.set(centre + aa * d1 + bb * d2); Z[i, j] = model.loss(X, y)
    model.set(centre); return a, b, Z


def project(traj, centre, d1, d2):
    D = traj - centre; return D @ d1, D @ d2
