"""Anomaly detection models for encrypted network & IoT flow telemetry."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from torch.utils.data import DataLoader, TensorDataset


class FlowAutoencoder(nn.Module):
    """Symmetric deep autoencoder with LayerNorm and GELU for flow metadata."""

    def __init__(self, input_dim: int = 12) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 24),
            nn.LayerNorm(24),
            nn.GELU(),
            nn.Linear(24, 12),
            nn.GELU(),
            nn.Linear(12, 6),
        )
        self.decoder = nn.Sequential(
            nn.Linear(6, 12),
            nn.GELU(),
            nn.Linear(12, 24),
            nn.LayerNorm(24),
            nn.GELU(),
            nn.Linear(24, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(x)
        return self.decoder(latent)


class AutoencoderDetector:
    """Unsupervised anomaly detector backed by `FlowAutoencoder`.

    Trains exclusively on benign flows with AdamW and HuberLoss, then calibrates
    the anomaly threshold at the 95th percentile of benign MSE reconstruction error.
    """

    def __init__(
        self,
        input_dim: int = 12,
        epochs: int = 45,
        batch_size: int = 128,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        threshold_percentile: float = 95.0,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.input_dim = input_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.threshold_percentile = threshold_percentile
        self.seed = seed
        self.device = torch.device(device)

        torch.manual_seed(seed)
        self.model = FlowAutoencoder(input_dim=input_dim).to(self.device)
        self.threshold_: Optional[float] = None

    def fit(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        X_augmented: Optional[np.ndarray] = None,
        denoise_weight: float = 0.8,
        invariance_weight: float = 0.4,
    ) -> "AutoencoderDetector":
        """Train the autoencoder strictly on benign flows (`y == 0` when provided).

        When `X_augmented` is supplied (benign flows with controlled packet-size
        and timing-jitter perturbations), training enforces denoising reconstruction
        to clean benign prototypes alongside latent invariance between clean and
        perturbed bottleneck representations.

        Args:
            X: Clean training flows (or benign-only flows when `y is None`).
            y: Optional binary labels used to filter benign flows (`y == 0`).
            X_augmented: Optional perturbed counterpart to benign training flows
                (or stacked `[X_benign; X_perturbed]` from regularization).
            denoise_weight: Weight on reconstructing clean flows from perturbed inputs.
            invariance_weight: Weight on latent invariance between clean and perturbed flows.
        """
        torch.manual_seed(self.seed)
        self.model = FlowAutoencoder(input_dim=self.input_dim).to(self.device)

        X_benign = X[y == 0] if y is not None else X
        X_tensor = torch.tensor(X_benign, dtype=torch.float32)

        aug_tensor: Optional[torch.Tensor] = None
        if X_augmented is not None:
            X_aug = (
                X_augmented[len(X_benign) :]
                if len(X_augmented) == 2 * len(X_benign)
                else X_augmented
            )
            if len(X_aug) != len(X_benign):
                raise ValueError(
                    "X_augmented must match X_benign length (or 2x stacked length)."
                )
            aug_tensor = torch.tensor(X_aug, dtype=torch.float32)

        generator = torch.Generator().manual_seed(self.seed)
        dataset = (
            TensorDataset(X_tensor, aug_tensor)
            if aug_tensor is not None
            else TensorDataset(X_tensor)
        )
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        criterion = nn.HuberLoss()

        self.model.train()
        for _ in range(self.epochs):
            for batch in loader:
                optimizer.zero_grad()
                if aug_tensor is not None:
                    batch_clean, batch_aug = batch[0].to(self.device), batch[1].to(
                        self.device
                    )
                    z_clean = self.model.encoder(batch_clean)
                    z_aug = self.model.encoder(batch_aug)
                    recon_clean = self.model.decoder(z_clean)
                    recon_aug = self.model.decoder(z_aug)
                    loss = (
                        criterion(recon_clean, batch_clean)
                        + denoise_weight * criterion(recon_aug, batch_clean)
                        + invariance_weight * criterion(z_aug, z_clean.detach())
                    )
                else:
                    batch_x = batch[0].to(self.device)
                    recon = self.model(batch_x)
                    loss = criterion(recon, batch_x)
                loss.backward()
                optimizer.step()

        benign_scores = self.anomaly_score(X_benign)
        self.threshold_ = float(
            np.percentile(benign_scores, self.threshold_percentile)
        )
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Compute per-flow MSE reconstruction error."""
        self.model.eval()
        with torch.no_grad():
            x_tensor = torch.tensor(X, dtype=torch.float32, device=self.device)
            recon = self.model(x_tensor)
            mse = torch.mean((recon - x_tensor) ** 2, dim=1)
        return mse.cpu().numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary anomaly predictions (1 = malicious, 0 = benign)."""
        if self.threshold_ is None:
            raise RuntimeError("AutoencoderDetector must be fitted before predict().")
        scores = self.anomaly_score(X)
        return (scores > self.threshold_).astype(np.int64)


class IsolationForestDetector:
    """Wrapper around scikit-learn IsolationForest trained strictly on benign flows."""

    def __init__(
        self,
        n_estimators: int = 150,
        contamination: float = 0.05,
        random_state: int = 42,
    ) -> None:
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
        )

    def fit(
        self, X: np.ndarray, y: Optional[np.ndarray] = None
    ) -> "IsolationForestDetector":
        """Fit Isolation Forest exclusively on benign flows."""
        X_benign = X[y == 0] if y is not None else X
        self.model.fit(X_benign)
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Return higher scores for more anomalous flows."""
        return -self.model.decision_function(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary anomaly predictions (1 = malicious, 0 = benign)."""
        raw_preds = self.model.predict(X)
        return (raw_preds == -1).astype(np.int64)
