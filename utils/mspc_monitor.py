"""
MSPC (Multivariate Statistical Process Control) Monitor for Nozzle Clogging Detection v2.

Implements Hotelling T² and SPE (Squared Prediction Error) statistics
for multivariate anomaly detection based on a learned normal profile.

Theory:
  - Hotelling T²: Measures distance from process mean in principal component space.
    T² = (x - mu)' S^{-1} (x - mu)
    Control limit: T²_alpha ~ (p(n²-1))/(n(n-p)) * F(p, n-p, alpha)

  - SPE (Q-statistic): Measures residual variation not captured by PCA model.
    SPE = ||x - x_hat||² where x_hat is PCA reconstruction.
    Control limit via weighted chi-squared approximation (Jackson & Mudholkar, 1979).

  - Contribution Plots: Decompose T² and SPE into per-feature contributions
    to identify root cause of anomaly.

References:
  - Kourti & MacGregor (1995), Process analysis, monitoring and diagnosis, using MSPC
  - Jackson & Mudholkar (1979), Control procedures for residuals associated with PCA
"""
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


class MSPCMonitor:
    """Multivariate Statistical Process Control monitor using Hotelling T² and SPE."""

    def __init__(self, n_components: float = 0.95, alpha: float = 0.01):
        """
        Args:
            n_components: PCA variance ratio to retain (0-1) or int for exact components.
            alpha: Significance level for control limits (default 1%).
        """
        self.n_components = n_components
        self.alpha = alpha
        self.scaler = StandardScaler()
        self.pca = None
        self.mu = None
        self.cov_inv = None
        self.n_train = 0
        self.p = 0  # number of features
        self.k = 0  # number of retained PCA components
        self.t2_limit = None
        self.spe_limit = None
        self._fitted = False

    def fit(self, X_normal: np.ndarray):
        """
        Learn normal operating profile from normal (in-control) samples.

        Args:
            X_normal: (n_samples, n_features) array of normal samples.
        """
        n, p = X_normal.shape
        self.n_train = n
        self.p = p

        # Standardize features
        X_scaled = self.scaler.fit_transform(X_normal)
        self.mu = np.mean(X_scaled, axis=0)

        # Full covariance for T² (on all features)
        cov = np.cov(X_scaled, rowvar=False)
        cov += np.eye(p) * 1e-8  # regularize
        self.cov_inv = np.linalg.inv(cov)

        # PCA for SPE
        self.pca = PCA(n_components=self.n_components)
        self.pca.fit(X_scaled)
        self.k = self.pca.n_components_

        # Compute control limits
        self.t2_limit = self._compute_t2_limit()
        self.spe_limit = self._compute_spe_limit(X_scaled)

        self._fitted = True

        return {
            "n_train": n,
            "n_features": p,
            "n_pca_components": self.k,
            "variance_explained": float(np.sum(self.pca.explained_variance_ratio_)),
            "t2_limit": float(self.t2_limit),
            "spe_limit": float(self.spe_limit),
            "alpha": self.alpha,
        }

    def _compute_t2_limit(self) -> float:
        """
        Hotelling T² control limit using F-distribution.
        T²_alpha = p(n-1)(n+1) / (n(n-p)) * F(p, n-p, alpha)
        """
        n, p = self.n_train, self.p
        if n <= p:
            # fallback: use chi-squared when n <= p
            return float(stats.chi2.ppf(1 - self.alpha, df=p))
        f_val = stats.f.ppf(1 - self.alpha, dfn=p, dfd=n - p)
        return float(p * (n - 1) * (n + 1) / (n * (n - p)) * f_val)

    def _compute_spe_limit(self, X_scaled: np.ndarray) -> float:
        """
        SPE control limit via weighted chi-squared approximation.
        Uses Jackson & Mudholkar (1979) method.
        """
        spe_values = self._compute_spe_raw(X_scaled)

        # Weighted chi-squared: match mean and variance
        theta1 = np.mean(spe_values)
        theta2 = np.var(spe_values)

        if theta2 < 1e-10:
            return float(theta1 * 3)

        g = theta2 / (2 * theta1)  # scale
        h = 2 * theta1 ** 2 / theta2  # degrees of freedom

        return float(g * stats.chi2.ppf(1 - self.alpha, df=h))

    def compute_t2(self, X: np.ndarray) -> np.ndarray:
        """
        Compute Hotelling T² statistic for each sample.

        Args:
            X: (n_samples, n_features) raw feature array.
        Returns:
            T² values array of shape (n_samples,).
        """
        X_scaled = self.scaler.transform(X)
        diff = X_scaled - self.mu
        # T² = (x - mu)' S^{-1} (x - mu)
        return np.array([float(d @ self.cov_inv @ d) for d in diff])

    def compute_spe(self, X: np.ndarray) -> np.ndarray:
        """
        Compute SPE (Q-statistic) for each sample.

        Args:
            X: (n_samples, n_features) raw feature array.
        Returns:
            SPE values array of shape (n_samples,).
        """
        X_scaled = self.scaler.transform(X)
        return self._compute_spe_raw(X_scaled)

    def _compute_spe_raw(self, X_scaled: np.ndarray) -> np.ndarray:
        """SPE from already-scaled data."""
        scores = self.pca.transform(X_scaled)
        X_reconstructed = scores @ self.pca.components_ + self.pca.mean_
        residuals = X_scaled - X_reconstructed
        return np.sum(residuals ** 2, axis=1)

    def compute_t2_contributions(self, x: np.ndarray) -> np.ndarray:
        """
        Per-feature contribution to Hotelling T² for a single sample.
        Contribution_j = ((x_j - mu_j) / sigma_j)² * weight_j
        where weight from diagonal of S^{-1}.

        Args:
            x: (n_features,) single raw feature vector.
        Returns:
            (n_features,) contribution values.
        """
        x_scaled = self.scaler.transform(x.reshape(1, -1)).flatten()
        diff = x_scaled - self.mu
        # Contribution using diagonal decomposition
        contributions = diff ** 2 * np.diag(self.cov_inv)
        return contributions

    def compute_spe_contributions(self, x: np.ndarray) -> np.ndarray:
        """
        Per-feature contribution to SPE for a single sample.
        Contribution_j = (x_j - x_hat_j)²

        Args:
            x: (n_features,) single raw feature vector.
        Returns:
            (n_features,) contribution values.
        """
        x_scaled = self.scaler.transform(x.reshape(1, -1))
        scores = self.pca.transform(x_scaled)
        x_reconstructed = scores @ self.pca.components_ + self.pca.mean_
        residuals = (x_scaled - x_reconstructed).flatten()
        return residuals ** 2

    def classify(self, X: np.ndarray) -> dict:
        """
        Classify samples as normal or anomalous using T² and SPE.

        Returns dict with:
            t2_values, spe_values, t2_alarm, spe_alarm, combined_alarm,
            t2_limit, spe_limit
        """
        t2 = self.compute_t2(X)
        spe = self.compute_spe(X)

        t2_alarm = t2 > self.t2_limit
        spe_alarm = spe > self.spe_limit
        combined_alarm = t2_alarm | spe_alarm

        return {
            "t2_values": t2,
            "spe_values": spe,
            "t2_alarm": t2_alarm,
            "spe_alarm": spe_alarm,
            "combined_alarm": combined_alarm,
            "t2_limit": self.t2_limit,
            "spe_limit": self.spe_limit,
        }

    def get_summary(self, X: np.ndarray, labels: np.ndarray | None = None) -> dict:
        """Get summary statistics for a dataset."""
        result = self.classify(X)
        summary = {
            "n_samples": len(X),
            "t2_mean": float(np.mean(result["t2_values"])),
            "t2_max": float(np.max(result["t2_values"])),
            "t2_limit": float(self.t2_limit),
            "t2_alarm_rate": float(np.mean(result["t2_alarm"])),
            "spe_mean": float(np.mean(result["spe_values"])),
            "spe_max": float(np.max(result["spe_values"])),
            "spe_limit": float(self.spe_limit),
            "spe_alarm_rate": float(np.mean(result["spe_alarm"])),
            "combined_alarm_rate": float(np.mean(result["combined_alarm"])),
        }

        if labels is not None:
            # labels: 0=normal, 1=clogged
            clogged_mask = labels == 1
            normal_mask = labels == 0
            alarms = result["combined_alarm"]
            tp = int(np.sum(alarms[clogged_mask]))
            fn = int(np.sum(~alarms[clogged_mask]))
            fp = int(np.sum(alarms[normal_mask]))
            tn = int(np.sum(~alarms[normal_mask]))
            accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-10)
            summary.update({
                "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                "accuracy": round(accuracy, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
            })

        return summary
