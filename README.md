# Federated intrusion detection for the Internet of Things under poisoning attacks, label skew, and label errors

**Author:** Nisar Ali, Sir Syed University of Engineering and Technology, Karachi, Pakistan ([ORCID](https://orcid.org/0009-0003-2308-8041))

**Status:** the paper *"Federated intrusion detection for the Internet of Things under poisoning attacks, label skew, and label errors"* was submitted to Security and Privacy (Wiley) on 31 December 2026 and is under review. It has not been accepted or published. The manuscript is not posted here.

This repository holds the code, settings, prepared data and all 410 run results of the study.

## Question

How far can a small trusted data sample at the operator's server keep a federated intrusion detection service dependable when some sites are compromised, and what does that cost?

## Main results

Test macro-F1, mean of 10 seeds, 20 simulated sites, Dirichlet 0.1, 100 rounds. Attack columns: 20% malicious sites.

| Method | CICIoT2023: no attack | label flipping | model poisoning | CICIoMT2024: no attack | label flipping | model poisoning |
|---|---|---|---|---|---|---|
| Centralized (reference) | 0.750 | - | - | 0.736 | - | - |
| **Proposed** | **0.648** | **0.638** | **0.640** | **0.697** | **0.699** | **0.700** |
| FedAvg + same warm start | 0.628 | 0.485 | 0.094 | 0.588 | 0.415 | 0.093 |
| Trusted sample only | 0.601 | - | - | 0.651 | - | - |
| FLTrust | 0.534 | 0.496 | 0.512 | 0.503 | 0.447 | 0.498 |
| FedAvg | 0.549 | 0.395 | 0.085 | 0.450 | 0.316 | 0.100 |

![Macro-F1 of five federated methods with and without attackers](experiment/results/robustness_two_datasets.png)

- Uploads are 8 times smaller; total training traffic per site falls by 44%.
- A tuned alert threshold cuts false alarms on CICIoT2023 from 31.0% to 3.1% and still flags 82.5% of attack windows.

**What did not work:** two of six pre-stated checks were narrowly missed. Without attackers the scheme is not significantly better than FedAvg with the same warm start. Only two simple attacks were tested, in simulation, and no devices were measured. See [the full results](experiment/results/REPORT.md).

## Run it

```
git clone https://github.com/nisarali2186-ux/federated-iot-ids
cd federated-iot-ids/experiment
python -m pip install -r requirements.txt
python 1_quick_check.py     # repeats two runs and compares them with the saved results
python 2_make_tables.py     # prints the paper's tables
```

On Windows you can double-click `experiment/RUN_ON_WINDOWS.bat`. All details are in [experiment/README.md](experiment/README.md).

## Licence and credit

- **Code:** MIT.
- **Data** in `experiment/data/`: derived from [IoT-PRISM release 1.3](https://doi.org/10.5281/zenodo.24382005) by H. N. Noura and O. Salman (CC BY 4.0, arXiv:2612.10484), with changes listed in [experiment/README.md](experiment/README.md). The original datasets, CICIoT2023 and CICIoMT2024, come from the Canadian Institute for Cybersecurity, University of New Brunswick. Please cite them.
- Claude (Anthropic) was used to help design the experiments, write and run the code, and analyze the results.

---

# First version (December 2026)

An earlier study with a different design and data sample. Its numbers cannot be compared directly with those above. A preprint of it was submitted to Preprints.org but was not posted. The code and the 276-run results table are on Zenodo: [10.5281/zenodo.25369474](https://doi.org/10.5281/zenodo.25369474) (all versions: [10.5281/zenodo.25369473](https://doi.org/10.5281/zenodo.25369473)).

### Research question

Can a lightweight federated intrusion detector balance non-IID client data,
poisoning resilience, communication cost and edge constraints without
expensive cryptographic aggregation?

### Method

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

### Results (CIC-IoT2023 sample, 20 clients, 20 rounds, 6 seeds, 276 runs)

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
significant at p < 0.05. These negative results are reported here in full.

### Reproducibility

- **Archived check (18 Dec 2026):** re-running `make_tables.py` on the 276
  archived per-run files reproduced every results table byte-for-byte.
- **Fresh pipeline check:** a 132-run synthetic smoke sweep completed with no
  failures. It shows the pipeline runs; its numbers are not results.
- **Not yet done:** a fresh full rerun on CIC-IoT2023 (several CPU hours, dataset
  downloaded from the Canadian Institute for Cybersecurity).
- The code review found standard per-class Dirichlet partitioning (minimum 20
  samples per client), scaling and imputation fitted on training data only, and
  no train/test leakage.

### Limitations

Edge-IIoTset experiments and Raspberry Pi latency, memory and energy
measurements were **not** run. The CIC-IoT2023 data are not redistributed;
obtain them from the original source and cite it.

Code licence: MIT. Archived results and text: CC BY 4.0.

[Back to Nisar Ali’s portfolio](https://github.com/nisarali2186-ux/nisarali2186-ux/blob/main/README.md#research)
