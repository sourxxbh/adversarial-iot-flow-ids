"""Reproducible benchmark evaluating anomaly detectors under protocol-constrained evasion."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from src.adversarial import (
    craft_protocol_constrained_evasion,
    generate_adversarial_benign_regularization,
)
from src.data_loader import load_dataset
from src.model import AutoencoderDetector, IsolationForestDetector


class FlowDetector(Protocol):
    def predict(self, X: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class EvalResult:
    model_name: str
    regime: str
    precision: float
    recall: float
    f1: float
    latency_us: float


def evaluate_regime(
    detector: FlowDetector,
    model_name: str,
    regime: str,
    X_eval: np.ndarray,
    y_true: np.ndarray,
    latency_repeats: int = 25,
) -> EvalResult:
    """Measure Precision, Recall, F1-Score, and per-flow latency (microseconds)."""
    # Warm up execution path before timing
    _ = detector.predict(X_eval[:64])

    start = time.perf_counter()
    preds = None
    for _ in range(latency_repeats):
        preds = detector.predict(X_eval)
    elapsed_us = (time.perf_counter() - start) * 1e6
    latency_us = elapsed_us / (latency_repeats * len(X_eval))

    assert preds is not None
    return EvalResult(
        model_name=model_name,
        regime=regime,
        precision=float(precision_score(y_true, preds, zero_division=0)),
        recall=float(recall_score(y_true, preds, zero_division=0)),
        f1=float(f1_score(y_true, preds, zero_division=0)),
        latency_us=float(latency_us),
    )


def format_markdown_table(results: list[EvalResult]) -> str:
    """Format evaluation results into a clean Markdown benchmark table."""
    lines = [
        "| Model | Regime | Precision | Recall | F1-Score | Latency (us/flow) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| {r.model_name} | {r.regime} | "
            f"{r.precision:.4f} | {r.recall:.4f} | {r.f1:.4f} | {r.latency_us:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    X_train, X_test, y_train, y_test, scaler = load_dataset(seed=42)
    X_train_benign = X_train[y_train == 0]

    # Craft adversarial evasion test set (malicious flows padded + jittered)
    X_test_adv = craft_protocol_constrained_evasion(
        X_test,
        y_test,
        scaler,
        padding_strength=0.65,
        jitter_strength=0.70,
        seed=108,
    )

    # 1. Isolation Forest baseline (trained strictly on clean benign flows)
    iso_detector = IsolationForestDetector(
        n_estimators=150, contamination=0.05, random_state=42
    ).fit(X_train_benign)

    # 2. Deep Autoencoder Base (trained strictly on clean benign flows)
    ae_base = AutoencoderDetector(input_dim=X_train.shape[1], seed=42).fit(
        X_train_benign
    )

    # 3. Deep Autoencoder Hardened (adversarial benign regularization)
    X_train_benign_reg = generate_adversarial_benign_regularization(
        X_train_benign, scaler, noise_scale=0.5, seed=202
    )
    ae_hardened = AutoencoderDetector(input_dim=X_train.shape[1], seed=42).fit(
        X_train_benign, X_augmented=X_train_benign_reg
    )

    regimes = [
        ("Isolation Forest", "Clean Traffic", iso_detector, X_test),
        ("Isolation Forest", "Adversarial Evasion", iso_detector, X_test_adv),
        ("Deep Autoencoder (Base)", "Clean Traffic", ae_base, X_test),
        ("Deep Autoencoder (Base)", "Adversarial Evasion", ae_base, X_test_adv),
        ("Deep Autoencoder (Hardened)", "Clean Traffic", ae_hardened, X_test),
        ("Deep Autoencoder (Hardened)", "Adversarial Evasion", ae_hardened, X_test_adv),
    ]

    results = [
        evaluate_regime(detector, model_name, regime, X_eval, y_test)
        for model_name, regime, detector, X_eval in regimes
    ]

    print(format_markdown_table(results))


if __name__ == "__main__":
    main()
