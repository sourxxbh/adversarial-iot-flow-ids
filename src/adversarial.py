"""Protocol-constrained adversarial evasion and benign invariance regularization."""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import RobustScaler

from src.data_loader import FEATURE_COLUMNS

MTU_MAX_BYTES = 1460.0

_IDX = {name: i for i, name in enumerate(FEATURE_COLUMNS)}


def craft_protocol_constrained_evasion(
    X_scaled: np.ndarray,
    y: np.ndarray,
    scaler: RobustScaler,
    padding_strength: float = 0.65,
    jitter_strength: float = 0.70,
    seed: int = 108,
) -> np.ndarray:
    """Mutate malicious flows with realistic MTU-capped padding and IAT jitter.

    Only malicious flows (`y == 1`) are perturbed in raw feature space. Packet
    sizes are padded up to the 1460-byte Ethernet/IP MTU limit (respecting zero
    backward packets on unidirectional scans/floods), and exponential inter-arrival
    timing jitter is applied with consistent flow duration updates. Immutable
    protocol flags (`syn_flag_ratio`, `psh_flag_ratio`, `ack_flag_ratio`), packet
    counts, and `dns_query_entropy` are strictly preserved.
    """
    rng = np.random.default_rng(seed)
    X_raw = scaler.inverse_transform(X_scaled).copy()
    mal_mask = y == 1
    n_mal = int(np.sum(mal_mask))

    if n_mal == 0:
        return X_scaled.copy()

    mal = X_raw[mal_mask]

    # 1. Dummy byte padding on forward packets (capped at 1460 MTU)
    fwd_pad_target = rng.uniform(160.0, 340.0, size=n_mal) * padding_strength
    mal[:, _IDX["fwd_pkt_len_mean"]] = np.clip(
        mal[:, _IDX["fwd_pkt_len_mean"]] + fwd_pad_target,
        0.0,
        MTU_MAX_BYTES,
    )
    pad_std_delta = rng.uniform(35.0, 95.0, size=n_mal) * padding_strength
    mal[:, _IDX["fwd_pkt_len_std"]] = np.clip(
        mal[:, _IDX["fwd_pkt_len_std"]] + pad_std_delta,
        0.0,
        MTU_MAX_BYTES * 0.35,
    )

    # Pad backward packets only when backward traffic actually exists
    has_bwd = mal[:, _IDX["total_bwd_packets"]] > 0.0
    if np.any(has_bwd):
        bwd_pad = rng.uniform(160.0, 420.0, size=int(np.sum(has_bwd))) * padding_strength
        mal[has_bwd, _IDX["bwd_pkt_len_mean"]] = np.clip(
            mal[has_bwd, _IDX["bwd_pkt_len_mean"]] + bwd_pad,
            0.0,
            MTU_MAX_BYTES,
        )

    # 2. Exponential inter-arrival timing jitter with consistent duration update
    iat_jitter = rng.exponential(scale=55.0, size=n_mal) * jitter_strength
    std_jitter = rng.exponential(scale=45.0, size=n_mal) * jitter_strength

    mal[:, _IDX["flow_iat_mean_ms"]] = np.maximum(
        mal[:, _IDX["flow_iat_mean_ms"]] + iat_jitter, 0.1
    )
    mal[:, _IDX["flow_iat_std_ms"]] = np.maximum(
        mal[:, _IDX["flow_iat_std_ms"]] + std_jitter, 0.1
    )

    total_pkts = mal[:, _IDX["total_fwd_packets"]] + mal[:, _IDX["total_bwd_packets"]]
    mal[:, _IDX["flow_duration_ms"]] = np.maximum(
        mal[:, _IDX["flow_duration_ms"]] + np.maximum(total_pkts - 1.0, 1.0) * iat_jitter,
        1.0,
    )

    X_raw[mal_mask] = mal
    return scaler.transform(X_raw).astype(np.float32)


def generate_adversarial_benign_regularization(
    X_benign_scaled: np.ndarray,
    scaler: RobustScaler,
    noise_scale: float = 0.5,
    seed: int = 202,
) -> np.ndarray:
    """Augment benign flows with controlled size and timing-jitter perturbations.

    By exposing the autoencoder to benign flows under realistic network jitter
    and TLS record-padding variance while keeping protocol flags and DNS entropy
    invariant, the detector learns protocol invariants rather than overfitting
    to rigid timing or packet-length distributions.
    """
    rng = np.random.default_rng(seed)
    X_raw = scaler.inverse_transform(X_benign_scaled).copy()
    n = len(X_raw)

    # Controlled packet-size padding & burst-size perturbations (MTU-bounded)
    fwd_delta = rng.normal(loc=40.0 * noise_scale, scale=90.0 * noise_scale, size=n)
    fwd_std_delta = rng.normal(loc=15.0 * noise_scale, scale=35.0 * noise_scale, size=n)
    bwd_delta = rng.normal(loc=50.0 * noise_scale, scale=110.0 * noise_scale, size=n)

    X_raw[:, _IDX["fwd_pkt_len_mean"]] = np.clip(
        X_raw[:, _IDX["fwd_pkt_len_mean"]] + fwd_delta, 40.0, MTU_MAX_BYTES
    )
    X_raw[:, _IDX["fwd_pkt_len_std"]] = np.clip(
        X_raw[:, _IDX["fwd_pkt_len_std"]] + fwd_std_delta, 0.0, MTU_MAX_BYTES * 0.35
    )
    has_bwd = X_raw[:, _IDX["total_bwd_packets"]] > 0.0
    X_raw[has_bwd, _IDX["bwd_pkt_len_mean"]] = np.clip(
        X_raw[has_bwd, _IDX["bwd_pkt_len_mean"]] + bwd_delta[has_bwd],
        40.0,
        MTU_MAX_BYTES,
    )

    # Controlled inter-arrival timing jitter with consistent duration update
    iat_delta = rng.exponential(scale=55.0 * noise_scale, size=n)
    std_delta = rng.exponential(scale=40.0 * noise_scale, size=n)
    X_raw[:, _IDX["flow_iat_mean_ms"]] = np.maximum(
        X_raw[:, _IDX["flow_iat_mean_ms"]] + iat_delta, 0.5
    )
    X_raw[:, _IDX["flow_iat_std_ms"]] = np.maximum(
        X_raw[:, _IDX["flow_iat_std_ms"]] + std_delta, 0.5
    )

    total_pkts = X_raw[:, _IDX["total_fwd_packets"]] + X_raw[:, _IDX["total_bwd_packets"]]
    X_raw[:, _IDX["flow_duration_ms"]] = np.maximum(
        X_raw[:, _IDX["flow_duration_ms"]] + np.maximum(total_pkts - 1.0, 1.0) * iat_delta,
        1.0,
    )

    X_pert_scaled = scaler.transform(X_raw).astype(np.float32)
    return np.vstack([X_benign_scaled, X_pert_scaled]).astype(np.float32)
