"""Normal-only, orthogonal-coordinate-invariant prototype anomaly head.

This is a research implementation, not a claim of a new clustering algorithm.
Use raw latent covariance: diagonal pre-standardization followed by shrinkage
would in general reintroduce coordinate dependence.
"""
import numpy as np
from analyze import fit_kmeans, squared_distances


class CovariancePrototype:
    def __init__(self, k=3, alpha=.1, radius_correction=False, radius_prior=30.):
        if k < 1 or not 0 < alpha <= 1 or radius_prior < 0:
            raise ValueError("Require k>=1, 0<alpha<=1 and radius_prior>=0")
        self.k, self.alpha = int(k), float(alpha)
        self.radius_correction = bool(radius_correction)
        self.radius_prior = float(radius_prior)

    @staticmethod
    def matrix(value, dimension=None):
        x = np.asarray(value, dtype=float)
        if x.ndim != 2 or len(x) == 0 or not np.isfinite(x).all():
            raise ValueError("Expected a nonempty finite 2-D matrix")
        if dimension is not None and x.shape[1] != dimension:
            raise ValueError("Feature dimensions differ")
        return x

    def fit(self, train_normal, radius_normal=None):
        x = self.matrix(train_normal)
        if len(x) < self.k:
            raise ValueError("Fewer normal observations than prototypes")
        self.mean_ = x.mean(0)
        centered = x-self.mean_
        c = centered.T@centered/len(x)
        tau = float(np.trace(c)/x.shape[1])
        if tau <= 0:
            raise ValueError("All training latent dimensions are constant")
        regularized = (1-self.alpha)*c+self.alpha*tau*np.eye(x.shape[1])
        ev, vec = np.linalg.eigh(regularized)
        self.whitener_ = (vec*(1/np.sqrt(ev)))@vec.T
        z = centered@self.whitener_
        self.centers_ = fit_kmeans(z, self.k, n_init=10, seed=42)
        self.radii_ = np.ones(self.k)
        self.radius_counts_ = None
        if self.radius_correction:
            radius = self.transform(self.matrix(radius_normal, x.shape[1]))
            distances = np.sqrt(squared_distances(radius, self.centers_))
            labels = distances.argmin(1)
            pooled = max(float(np.quantile(distances.min(1), .95)), 1e-8)
            radii, counts = [], []
            for j in range(self.k):
                selected = distances[labels == j, j]
                n = len(selected)
                local = float(np.quantile(selected, .95)) if n else pooled
                weight = n/(n+self.radius_prior) if n+self.radius_prior else 0.
                radii.append(max(weight*local+(1-weight)*pooled, .05*pooled))
                counts.append(n)
            self.radii_ = np.asarray(radii)
            self.radius_counts_ = counts
        return self

    def transform(self, latent):
        return (self.matrix(latent, len(self.mean_))-self.mean_)@self.whitener_

    def score(self, latent):
        distance = np.sqrt(squared_distances(self.transform(latent), self.centers_))
        return (distance/self.radii_).min(1)

    def calibrate(self, calibration_normal, quantile=.95):
        if not 0 < quantile < 1:
            raise ValueError("Quantile must lie strictly between zero and one")
        self.threshold_ = float(np.quantile(self.score(calibration_normal), quantile))
        return self

    def predict(self, latent):
        return self.score(latent) > self.threshold_
