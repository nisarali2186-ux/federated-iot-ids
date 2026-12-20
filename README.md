# Lightweight Federated Intrusion Detection for IoT Edge Networks

**Category:** Federated learning, IoT security, edge intrusion detection

**Status:** Preprint submitted (Preprints.org, December 2026); code and the 276-run results table published on Zenodo (per-run files not yet included).

**[Download code and results from Zenodo](https://zenodo.org/records/25369474)**

**Software DOI:** [10.5281/zenodo.25369474](https://doi.org/10.5281/zenodo.25369474) (all versions: [10.5281/zenodo.25369473](https://doi.org/10.5281/zenodo.25369473))

## Research question

Can a lightweight federated intrusion detector balance non-IID client data,
poisoning resilience, communication cost and edge constraints without
expensive cryptographic aggregation?

## Method

```mermaid
flowchart LR
    C1["Client 1<br/>1D-CNN, class-balanced loss,<br/>FedProx term"] -->|"top-k + 8-bit update"| S
    C2["Client 2"] -->|update| S
    CN["Client 20"] -->|update| S
    S["Server<br/>norm clipping →<br/>coordinate-wise trimmed mean (ρ = 0.2)"] -->|global model| C1 & C2 & CN
```

- Lightweight one-dimensional CNN on CIC-IoT2023 flow features.
- Class-balanced local loss and a FedProx proximal term.
- Median-norm update clipping and coordinate-wise trimmed-mean aggregation.
- Top-k sparsification and 8-bit quantization; optional differential privacy (Opacus).
- Implemented with Flower and PyTorch.

## Results (CIC-IoT2023 sample, 20 clients, 20 rounds, 6 seeds, 276 runs)

| Setting | FedAvg macro-F1 | Proposed macro-F1 |
|---|---|---|
| IID | 0.680 ± 0.005 | 0.670 ± 0.002 |
| Dirichlet α = 0.1 (severe skew) | 0.412 ± 0.062 | 0.473 ± 0.019 |
| 20% model-poisoning clients (α = 0.5) | 0.138 ± 0.178 | 0.567 ± 0.040 |

Centralized reference: 0.704 ± 0.005. Top-k (0.1) with 32-bit values cut upload
size 5.0× for a 0.47-point macro-F1 loss.

Pre-registered hypotheses: H1 (close ≥ 50% of the non-IID gap) and H2 (< 5-point
drop at 20% attackers) were **not supported**; H3 (≥ 4× smaller upload with
< 2-point loss) was supported. The no-attack false-positive rate (0.435) is too
high for unattended deployment, and Wilcoxon tests over six seeds were not
significant at p < 0.05. These negative results are reported in the paper.

## Reproducibility

- **Archived check (18 Dec 2026):** re-running `make_tables.py` on the 276
  archived per-run files reproduced every results table byte-for-byte.
- **Fresh pipeline check:** a 132-run synthetic smoke sweep completed with no
  failures. It shows the pipeline runs; its numbers are not results.
- **Not yet done:** a fresh full rerun on CIC-IoT2023 (several CPU hours, dataset
  downloaded from the Canadian Institute for Cybersecurity).
- The code review found standard per-class Dirichlet partitioning (minimum 20
  samples per client), scaling and imputation fitted on training data only, and
  no train/test leakage.

## Limitations

Edge-IIoTset experiments and Raspberry Pi latency, memory and energy
measurements were **not** run. The CIC-IoT2023 data are not redistributed;
obtain them from the original source and cite it.

Code licence: MIT. Archived results and text: CC BY 4.0.

[Back to Nisar Ali’s portfolio](https://github.com/nisarali2186-ux/nisarali2186-ux/blob/main/README.md#research)
