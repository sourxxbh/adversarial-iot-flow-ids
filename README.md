# Adversarial-Aware Anomaly Detection on Encrypted Network & IoT Flows

A reproducible research prototype investigating **protocol-constrained adversarial evasion** and **invariance-regularized unsupervised anomaly detection** on metadata-only encrypted IoT and HTTPS network flows.

---

## 1. Problem Statement

Modern encrypted network traffic (TLS 1.3, QUIC, MQTT-over-TLS, DNS-over-HTTPS) renders deep packet inspection (DPI) ineffective, forcing Intrusion Detection Systems (IDS) to rely on flow-level statistical metadata such as packet lengths, inter-arrival times (IATs), TCP flag ratios, and observable DNS query entropy.

Standard unsupervised anomaly detectors trained solely on clean benign traffic—such as **Isolation Forests** and **vanilla Deep Autoencoders**—frequently rely on rigid packet-size and timing correlations as discriminative shortcuts. When an adversary applies realistic, protocol-compliant traffic shaping (**dummy byte padding** and **inter-arrival timing jitter**), malicious flows migrate into the benign size/timing envelope and evade detection without altering the underlying attack semantics.

This repository provides an end-to-end, leakage-free experimental framework comparing:
1. **Isolation Forest** (`n_estimators=150`, `contamination=0.05`)
2. **Deep Autoencoder (Base)** trained on clean benign telemetry
3. **Deep Autoencoder (Hardened)** trained with **adversarial benign invariance & denoising regularization**

---

## 2. Threat Model

We consider a **grey-box, protocol-constrained traffic-shaping adversary** operating on active malicious flows ($y = 1$) across three threat classes:
- **Stealth C2 Beaconing**: Periodic heartbeats with low IAT variance, small fixed payloads, and elevated `psh_flag_ratio`.
- **TCP SYN Floods / Stealth Scans**: High `syn_flag_ratio`, minimal payload sizes, rapid bursts, and strictly zero backward packets (`total_bwd_packets = 0`).
- **Encrypted DNS Tunneling**: High subdomain Shannon entropy (`dns_query_entropy`) with structured query/response packet counts.

### Attacker Capabilities & Physical Constraints
Implemented in [`src/adversarial.py`](src/adversarial.py) (`craft_protocol_constrained_evasion`), the adversary transforms malicious flows in raw (unscaled) feature space subject to real network invariants:
- **MTU-Capped Dummy Padding**: Adds forward packet padding (`fwd_pkt_len_mean`, `fwd_pkt_len_std`) capped at the `1460`-byte Ethernet/IP payload MTU. Backward packet padding (`bwd_pkt_len_mean`) is applied **only** when `total_bwd_packets > 0`, respecting unidirectional scan/flood physics.
- **Exponential Inter-Arrival Jitter**: Injects positive exponential delays into `flow_iat_mean_ms` and `flow_iat_std_ms` to mask periodic beaconing and burst scans, updating `flow_duration_ms` consistently with packet counts.
- **Immutable Protocol Invariants**: The adversary cannot alter packet counts (`total_fwd_packets`, `total_bwd_packets`), TCP control-plane ratios (`syn_flag_ratio`, `psh_flag_ratio`, `ack_flag_ratio`), or subdomain Shannon entropy (`dns_query_entropy`) without breaking the attack channel itself.

---

## 3. Architecture & Methodology

```
adversarial-iot-flow-ids/
├── requirements.txt
├── README.md
└── src/
    ├── __init__.py
    ├── data_loader.py       # Telemetry simulation, stratified 75/25 split, benign-only RobustScaler
    ├── model.py             # FlowAutoencoder, AutoencoderDetector, IsolationForestDetector
    ├── adversarial.py       # MTU-capped evasion & benign invariance regularization
    └── run_experiment.py    # 6-regime benchmark (Precision, Recall, F1, latency in us/flow)
```

### Data & Leakage Prevention ([`src/data_loader.py`](src/data_loader.py))
- **12 Flow Metadata Features**: `flow_duration_ms`, `total_fwd_packets`, `total_bwd_packets`, `fwd_pkt_len_mean`, `fwd_pkt_len_std`, `bwd_pkt_len_mean`, `flow_iat_mean_ms`, `flow_iat_std_ms`, `syn_flag_ratio`, `psh_flag_ratio`, `ack_flag_ratio`, and `dns_query_entropy`.
- **Dataset**: `8,000` benign flows (`60%` HTTPS/TLS, `40%` encrypted IoT telemetry) and `2,000` malicious flows split evenly across C2 beaconing, SYN floods/scans, and DNS tunneling (`10,000` total, stratified `75/25` train/test split). Custom CSVs with matching schema are also supported via `load_dataset(csv_path=...)`.
- **Strict Benign Fitting**: `RobustScaler` and all anomaly detectors are fitted **exclusively** on benign training flows (`y_train == 0`) to eliminate test-set and attack-signature leakage.

### Models & Hardening ([`src/model.py`](src/model.py), [`src/adversarial.py`](src/adversarial.py))
- **`FlowAutoencoder`**: Symmetric MLP autoencoder:
  $$\text{Input}(12) \rightarrow \text{Linear}(24) + \text{LayerNorm} + \text{GELU} \rightarrow \text{Linear}(12) + \text{GELU} \rightarrow \text{Linear}(6) \rightarrow \text{Symmetric Decoder}(12)$$
- **`AutoencoderDetector`**: Optimized with `AdamW` (`lr=2e-3`, `weight_decay=1e-4`, `45` epochs) and `HuberLoss`, calibrated at the **95th percentile** of clean benign MSE reconstruction error.
- **Adversarial Benign Regularization**: `generate_adversarial_benign_regularization` perturbs benign flows with controlled packet-size and exponential timing-jitter noise (`noise_scale=0.5`) while preserving immutable protocol flags and entropy. During hardened training, `AutoencoderDetector` combines clean reconstruction with denoising projection (`0.8 * HuberLoss(recon_aug, x_clean)`) and latent invariance (`0.4 * HuberLoss(z_aug, z_clean.detach())`), preventing the bottleneck from memorizing brittle timing/size shortcuts.

---

## 4. Benchmark Results

Exact output produced by running `python3 -m src.run_experiment` inside the project virtual environment:

| Model | Regime | Precision | Recall | F1-Score | Latency (us/flow) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Isolation Forest | Clean Traffic | 0.8168 | 0.8380 | 0.8272 | 5.89 |
| Isolation Forest | Adversarial Evasion | 0.7152 | 0.4720 | 0.5687 | 6.00 |
| Deep Autoencoder (Base) | Clean Traffic | 0.8019 | 0.8420 | 0.8215 | 0.16 |
| Deep Autoencoder (Base) | Adversarial Evasion | 0.7882 | 0.7740 | 0.7810 | 0.14 |
| Deep Autoencoder (Hardened) | Clean Traffic | 0.8281 | 0.9540 | 0.8866 | 0.14 |
| Deep Autoencoder (Hardened) | Adversarial Evasion | 0.8139 | 0.8660 | 0.8391 | 0.14 |

### Key Observations
- **Sub-Microsecond Inference**: Batched PyTorch CPU inference achieves `0.14–0.16 us/flow` (~40x faster than `IsolationForest` at `5.89–6.00 us/flow`), making it viable for high-throughput gateway telemetry.
- **Robustness Under Evasion**: Under MTU-capped padding (`padding_strength=0.65`) and IAT jitter (`jitter_strength=0.70`), Isolation Forest F1 collapses by **-25.85 pp** (`0.8272 -> 0.5687`) and Base Autoencoder F1 drops by **-4.05 pp** (`0.8215 -> 0.7810`). The Hardened Autoencoder improves both clean F1 (`0.8866`) and adversarial F1 (`0.8391`, **+5.81 pp** over Base and **+27.04 pp** over Isolation Forest).

---

## 5. Failure-Mode Analysis

Per-attack-class recall diagnostics (`500` flows per class, `padding_strength=0.65`, `jitter_strength=0.70`) highlight three distinct regimes:

1. **Encrypted DNS Tunneling (`0.944 -> 0.214` IF | `0.604 -> 0.480` Base AE | `0.904 -> 0.766` Hardened AE)**:
   - *Failure mode*: Tree-based Isolation Forest splits heavily on packet sizes and IATs; padding DNS frames into the benign HTTPS range causes recall to collapse by `-73.0 pp`. The Base Autoencoder also loses sensitivity when timing/size look benign, smoothing over moderate subdomain entropy deviations (`~3.35–4.20` bits).
   - *Hardening effect*: Latent invariance forces the bottleneck to isolate `dns_query_entropy` and `ack_flag_ratio` invariants, boosting clean recall by `+30.0 pp` and adversarial recall by `+28.6 pp` over Base AE.
2. **TCP SYN Floods / Stealth Scans (`1.000 -> 1.000` across all detectors)**:
   - *Invariant dominance*: Because protocol constraints forbid synthesizing backward server responses (`total_bwd_packets = 0`, `bwd_pkt_len_mean = 0`) and high `syn_flag_ratio` persists, forward-only padding and IAT jitter fail to conceal unidirectional scan signatures.
3. **Stealth C2 Beaconing (`0.568 -> 0.156` IF | `0.888 -> 0.864` Base AE | `0.900 -> 0.842` Hardened AE)**:
   - *Residual vulnerability*: Once periodic low IAT variance (`flow_iat_std_ms`) and small fixed payloads are masked by padding and exponential jitter, beacons whose `psh_flag_ratio` falls near the upper benign boundary (`~0.50–0.58`) remain the hardest evasion edge case for purely per-flow stateless detectors, motivating future work on cross-flow temporal graph correlation.

---

## 6. Reproduction Instructions

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the 6-regime adversarial benchmark
python3 -m src.run_experiment
```
