"""Data loading and synthetic encrypted IoT/HTTPS flow telemetry generation."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

FEATURE_COLUMNS: list[str] = [
    "flow_duration_ms",
    "total_fwd_packets",
    "total_bwd_packets",
    "fwd_pkt_len_mean",
    "fwd_pkt_len_std",
    "bwd_pkt_len_mean",
    "flow_iat_mean_ms",
    "flow_iat_std_ms",
    "syn_flag_ratio",
    "psh_flag_ratio",
    "ack_flag_ratio",
    "dns_query_entropy",
]


def _sample_benign_https(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Simulate benign encrypted HTTPS/TLS web & API flows."""
    fwd_pkts = rng.integers(6, 42, size=n).astype(float)
    bwd_pkts = np.clip(
        np.round(fwd_pkts * rng.uniform(0.7, 1.35, size=n)), 4, 52
    ).astype(float)

    fwd_mean = np.clip(rng.normal(370.0, 105.0, size=n), 110.0, 1150.0)
    fwd_std = np.clip(
        fwd_mean * rng.uniform(0.22, 0.45, size=n) + rng.normal(0.0, 12.0, size=n),
        25.0,
        380.0,
    )
    bwd_mean = np.clip(rng.normal(660.0, 210.0, size=n), 140.0, 1400.0)

    iat_mean = np.clip(np.exp(rng.normal(4.30, 0.55, size=n)), 8.0, 620.0)
    iat_std = np.clip(
        iat_mean * rng.uniform(0.40, 0.85, size=n) + rng.normal(0.0, 6.0, size=n),
        6.0,
        500.0,
    )
    total_pkts = fwd_pkts + bwd_pkts
    duration = np.maximum(
        (total_pkts - 1.0) * iat_mean * rng.uniform(0.85, 1.15, size=n), 5.0
    )

    syn_ratio = np.clip(
        rng.uniform(1.0, 2.0, size=n) / total_pkts + rng.normal(0.0, 0.015, size=n),
        0.02,
        0.24,
    )
    psh_ratio = np.clip(rng.normal(0.43, 0.09, size=n), 0.16, 0.70)
    ack_ratio = np.clip(rng.normal(0.87, 0.07, size=n), 0.58, 0.99)
    dns_entropy = np.clip(rng.normal(2.90, 0.34, size=n), 1.80, 3.85)

    return pd.DataFrame(
        {
            "flow_duration_ms": duration,
            "total_fwd_packets": fwd_pkts,
            "total_bwd_packets": bwd_pkts,
            "fwd_pkt_len_mean": fwd_mean,
            "fwd_pkt_len_std": fwd_std,
            "bwd_pkt_len_mean": bwd_mean,
            "flow_iat_mean_ms": iat_mean,
            "flow_iat_std_ms": iat_std,
            "syn_flag_ratio": syn_ratio,
            "psh_flag_ratio": psh_ratio,
            "ack_flag_ratio": ack_ratio,
            "dns_query_entropy": dns_entropy,
            "label": np.zeros(n, dtype=np.int64),
        }
    )


def _sample_benign_iot(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Simulate benign encrypted IoT telemetry flows (MQTT-over-TLS / CoAP-DTLS)."""
    fwd_pkts = rng.integers(4, 20, size=n).astype(float)
    bwd_pkts = np.clip(
        np.round(fwd_pkts * rng.uniform(0.60, 1.15, size=n)), 2, 22
    ).astype(float)

    fwd_mean = np.clip(rng.normal(230.0, 65.0, size=n), 85.0, 520.0)
    fwd_std = np.clip(rng.normal(55.0, 18.0, size=n), 15.0, 160.0)
    bwd_mean = np.clip(rng.normal(205.0, 65.0, size=n), 68.0, 520.0)

    iat_mean = np.clip(np.exp(rng.normal(4.85, 0.50, size=n)), 14.0, 720.0)
    iat_std = np.clip(
        iat_mean * rng.uniform(0.32, 0.70, size=n) + rng.normal(0.0, 5.0, size=n),
        8.0,
        420.0,
    )
    total_pkts = fwd_pkts + bwd_pkts
    duration = np.maximum(
        (total_pkts - 1.0) * iat_mean * rng.uniform(0.88, 1.12, size=n), 10.0
    )

    syn_ratio = np.clip(
        1.0 / total_pkts + rng.normal(0.0, 0.02, size=n), 0.02, 0.28
    )
    psh_ratio = np.clip(rng.normal(0.49, 0.09, size=n), 0.22, 0.72)
    ack_ratio = np.clip(rng.normal(0.83, 0.09, size=n), 0.50, 0.98)
    dns_entropy = np.clip(rng.normal(2.75, 0.32, size=n), 1.70, 3.70)

    return pd.DataFrame(
        {
            "flow_duration_ms": duration,
            "total_fwd_packets": fwd_pkts,
            "total_bwd_packets": bwd_pkts,
            "fwd_pkt_len_mean": fwd_mean,
            "fwd_pkt_len_std": fwd_std,
            "bwd_pkt_len_mean": bwd_mean,
            "flow_iat_mean_ms": iat_mean,
            "flow_iat_std_ms": iat_std,
            "syn_flag_ratio": syn_ratio,
            "psh_flag_ratio": psh_ratio,
            "ack_flag_ratio": ack_ratio,
            "dns_query_entropy": dns_entropy,
            "label": np.zeros(n, dtype=np.int64),
        }
    )


def _sample_c2_beaconing(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Simulate stealth C2 beaconing: periodic low IAT variance, small fixed payloads."""
    fwd_pkts = rng.integers(6, 18, size=n).astype(float)
    bwd_pkts = rng.integers(3, 8, size=n).astype(float)

    fwd_mean = np.clip(rng.normal(76.0, 12.0, size=n), 54.0, 120.0)
    fwd_std = np.clip(rng.normal(3.8, 1.8, size=n), 0.5, 11.0)
    bwd_mean = np.clip(rng.normal(110.0, 25.0, size=n), 54.0, 180.0)

    iat_mean = np.clip(rng.normal(240.0, 85.0, size=n), 90.0, 480.0)
    iat_std = np.clip(rng.normal(3.2, 1.6, size=n), 0.3, 9.0)
    total_pkts = fwd_pkts + bwd_pkts
    duration = np.maximum(
        (total_pkts - 1.0) * iat_mean * rng.uniform(0.95, 1.05, size=n), 40.0
    )

    syn_ratio = np.clip(
        1.0 / total_pkts + rng.normal(0.0, 0.015, size=n), 0.04, 0.24
    )
    psh_ratio = np.clip(rng.normal(0.62, 0.06, size=n), 0.48, 0.78)
    ack_ratio = np.clip(rng.normal(0.82, 0.06, size=n), 0.66, 0.95)
    dns_entropy = np.clip(rng.normal(3.05, 0.30, size=n), 2.15, 3.75)

    return pd.DataFrame(
        {
            "flow_duration_ms": duration,
            "total_fwd_packets": fwd_pkts,
            "total_bwd_packets": bwd_pkts,
            "fwd_pkt_len_mean": fwd_mean,
            "fwd_pkt_len_std": fwd_std,
            "bwd_pkt_len_mean": bwd_mean,
            "flow_iat_mean_ms": iat_mean,
            "flow_iat_std_ms": iat_std,
            "syn_flag_ratio": syn_ratio,
            "psh_flag_ratio": psh_ratio,
            "ack_flag_ratio": ack_ratio,
            "dns_query_entropy": dns_entropy,
            "label": np.ones(n, dtype=np.int64),
        }
    )


def _sample_syn_floods(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Simulate TCP SYN floods / stealth scans: high SYN ratio, zero backward packets."""
    fwd_pkts = rng.integers(4, 24, size=n).astype(float)
    bwd_pkts = np.zeros(n, dtype=float)

    fwd_mean = np.clip(rng.normal(54.0, 6.0, size=n), 40.0, 72.0)
    fwd_std = np.clip(rng.normal(1.8, 1.1, size=n), 0.0, 5.5)
    bwd_mean = np.zeros(n, dtype=float)

    iat_mean = np.clip(rng.exponential(4.5, size=n) + 0.5, 0.4, 24.0)
    iat_std = np.clip(rng.exponential(2.0, size=n) + 0.2, 0.1, 10.0)
    duration = np.maximum(
        (fwd_pkts - 1.0) * iat_mean * rng.uniform(0.85, 1.15, size=n), 0.5
    )

    syn_ratio = np.clip(rng.normal(0.66, 0.12, size=n), 0.40, 0.98)
    psh_ratio = rng.uniform(0.05, 0.22, size=n)
    ack_ratio = rng.uniform(0.18, 0.48, size=n)
    dns_entropy = np.clip(rng.normal(2.75, 0.28, size=n), 1.80, 3.50)

    return pd.DataFrame(
        {
            "flow_duration_ms": duration,
            "total_fwd_packets": fwd_pkts,
            "total_bwd_packets": bwd_pkts,
            "fwd_pkt_len_mean": fwd_mean,
            "fwd_pkt_len_std": fwd_std,
            "bwd_pkt_len_mean": bwd_mean,
            "flow_iat_mean_ms": iat_mean,
            "flow_iat_std_ms": iat_std,
            "syn_flag_ratio": syn_ratio,
            "psh_flag_ratio": psh_ratio,
            "ack_flag_ratio": ack_ratio,
            "dns_query_entropy": dns_entropy,
            "label": np.ones(n, dtype=np.int64),
        }
    )


def _sample_dns_tunneling(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Simulate encrypted DNS tunneling: high subdomain Shannon entropy."""
    fwd_pkts = rng.integers(8, 28, size=n).astype(float)
    bwd_pkts = np.clip(
        np.round(fwd_pkts * rng.uniform(0.75, 1.05, size=n)), 6, 28
    ).astype(float)

    fwd_mean = np.clip(rng.normal(125.0, 22.0, size=n), 75.0, 200.0)
    fwd_std = np.clip(rng.normal(18.0, 5.5, size=n), 5.0, 38.0)
    bwd_mean = np.clip(rng.normal(160.0, 30.0, size=n), 90.0, 270.0)

    iat_mean = np.clip(rng.normal(16.0, 5.0, size=n), 4.0, 36.0)
    iat_std = np.clip(rng.normal(5.0, 2.0, size=n), 1.0, 14.0)
    total_pkts = fwd_pkts + bwd_pkts
    duration = np.maximum(
        (total_pkts - 1.0) * iat_mean * rng.uniform(0.90, 1.10, size=n), 12.0
    )

    syn_ratio = rng.uniform(0.02, 0.09, size=n)
    psh_ratio = np.clip(rng.normal(0.34, 0.07, size=n), 0.16, 0.52)
    ack_ratio = np.clip(rng.normal(0.66, 0.09, size=n), 0.42, 0.85)
    dns_entropy = np.clip(rng.normal(3.88, 0.25, size=n), 3.35, 4.65)

    return pd.DataFrame(
        {
            "flow_duration_ms": duration,
            "total_fwd_packets": fwd_pkts,
            "total_bwd_packets": bwd_pkts,
            "fwd_pkt_len_mean": fwd_mean,
            "fwd_pkt_len_std": fwd_std,
            "bwd_pkt_len_mean": bwd_mean,
            "flow_iat_mean_ms": iat_mean,
            "flow_iat_std_ms": iat_std,
            "syn_flag_ratio": syn_ratio,
            "psh_flag_ratio": psh_ratio,
            "ack_flag_ratio": ack_ratio,
            "dns_query_entropy": dns_entropy,
            "label": np.ones(n, dtype=np.int64),
        }
    )


def generate_encrypted_flow_telemetry(
    n_benign: int = 8000,
    n_malicious: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate metadata-only encrypted IoT/HTTPS benign flows and 3 attack classes.

    Args:
        n_benign: Total number of benign flows (60% HTTPS/TLS, 40% IoT telemetry).
        n_malicious: Total number of malicious flows split across C2 beaconing,
            SYN floods/scans, and encrypted DNS tunneling.
        seed: Random seed for reproducible telemetry generation.

    Returns:
        Shuffled DataFrame containing `FEATURE_COLUMNS` and binary `label`.
    """
    rng = np.random.default_rng(seed)

    n_https = int(round(n_benign * 0.6))
    n_iot = n_benign - n_https

    n_c2 = n_malicious // 3
    n_syn = n_malicious // 3
    n_dns = n_malicious - n_c2 - n_syn

    frames = [
        _sample_benign_https(n_https, rng),
        _sample_benign_iot(n_iot, rng),
        _sample_c2_beaconing(n_c2, rng),
        _sample_syn_floods(n_syn, rng),
        _sample_dns_tunneling(n_dns, rng),
    ]
    df = pd.concat(frames, ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df[FEATURE_COLUMNS + ["label"]]


def load_dataset(
    csv_path: Optional[str | Path] = None,
    test_size: float = 0.25,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, RobustScaler]:
    """Load flow telemetry and return scaled train/test splits without leakage.

    `RobustScaler` is fitted strictly on benign training flows (`y_train == 0`)
    to prevent distribution leakage from test data or attack signatures.

    Args:
        csv_path: Optional path to a custom CSV containing `FEATURE_COLUMNS` and `label`.
            When omitted, generates synthetic encrypted flow telemetry.
        test_size: Fraction of flows held out for stratified evaluation.
        seed: Random state for the stratified split.

    Returns:
        Tuple of `(X_train_scaled, X_test_scaled, y_train, y_test, scaler)`.
    """
    if csv_path is not None:
        df = pd.read_csv(csv_path)
        missing = set(FEATURE_COLUMNS + ["label"]) - set(df.columns)
        if missing:
            raise ValueError(f"Custom CSV missing required columns: {sorted(missing)}")
    else:
        df = generate_encrypted_flow_telemetry(seed=seed)

    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    scaler = RobustScaler()
    scaler.fit(X_train[y_train == 0])

    X_train_scaled = scaler.transform(X_train).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
