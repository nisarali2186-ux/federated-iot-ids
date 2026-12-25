# Results of the 410-run study

410 runs, 10 seeds (0-9), 2 datasets, no failed runs. Criteria were written down before the final runs (`final_plan.md`).

## Setup
- **Data:** IoT-PRISM release 1.3 (Noura and Salman, arXiv:2612.10484, Zenodo 24382005): 10-packet windows with the 39 published CIC features, corrected labels, and a test block later in time. Duplicate windows, and test windows whose features also appear in training, were removed. One constant feature was dropped (38 used). Classes were capped at 3,000 training windows (CIC-IoT2023) or 6,000 (CICIoMT2024), and 3,000 test windows.
- **Classes:** 8 in CIC-IoT2023; 5 in CICIoMT2024 (spoofing has no usable test windows there).
- **Federation:** 20 simulated devices, 6 per round, 100 rounds, Dirichlet 0.1, same 1-D CNN as the first paper (about 18,500 parameters).
- **New method:** (1) the server trains a starting model on a trusted sample of up to 50 labelled windows per class; (2) each device corrects its loss for its own class mix; (3) the server weights updates by FLTrust trust scores; (4) top 10% of values sent in 8 bits; (5) the last 20 global models are averaged.
- **Design choices** were made on CICIoMT2024 with pilot seeds 100-102 only. CIC-IoT2023 played no part in them.

## Main results (test macro-F1, mean over 10 seeds)
| Method | CIC-IoT2023: no attack | label flip | model poison | CICIoMT2024: no attack | label flip | model poison |
|---|---|---|---|---|---|---|
| Centralized (upper reference) | 0.750 | - | - | 0.736 | - | - |
| **New method** | **0.648** | **0.638** | **0.640** | **0.697** | **0.699** | **0.700** |
| FedAvg + warm start | 0.628 | 0.485 | 0.094 | 0.588 | 0.415 | 0.093 |
| Server sample only | 0.601 | - | - | 0.651 | - | - |
| FedProx | 0.555 | - | - | 0.449 | - | - |
| FedAvg | 0.549 | 0.395 | 0.085 | 0.450 | 0.316 | 0.100 |
| FLTrust | 0.534 | 0.496 | 0.512 | 0.503 | 0.447 | 0.498 |
| Old method (trim 0.1) | 0.516 | 0.470 | 0.381 | 0.428 | 0.384 | 0.365 |

![Macro-F1 of five federated methods with and without attackers](robustness_two_datasets.png)

Attack columns: 20% of devices are malicious. Bars are 95% confidence intervals over 10 seeds.

## Hypotheses
| Test | CIC-IoT2023 | CICIoMT2024 |
|---|---|---|
| H1: close at least 50% of the FedAvg-centralized gap | **Not met, narrowly:** 49.1% | **Met:** 86.4% |
| H2: lose under 5 points with 20% attackers | **Met:** 1.0 (flip), 0.8 (poison) | **Met:** no loss |
| H3: at least 4x smaller uploads, under 2 points lost | **Met:** 8.0x, 1.3 points | **Not met:** 8.0x, 2.4 points |

New method against FedAvg without attack: +9.9 points on CIC-IoT2023 and +24.7 on CICIoMT2024, better in 10 of 10 seeds on both (Wilcoxon p = 0.002, not corrected for multiple comparisons).

## False alarms
| CIC-IoT2023, no attack | False alarms, default | False alarms, tuned threshold | Attacks caught, tuned |
|---|---|---|---|
| Centralized | 9.7% | 2.4% | 91.5% |
| New method | 31.0% | 3.1% | 82.5% |
| FedAvg | 21.9% | 3.0% | 80.7% |
| Old method | 44.5% | 3.1% | 63.8% |

The threshold is set on the server's labelled validation data for 5% false alarms. This needs more labelled normal traffic than the 50-window trusted sample.

## Effect of the original labels (CIC-IoT2023)
With the same model and training, centralized macro-F1 is 0.546 under the original labels and 0.750 under the corrected ones; FedAvg 0.367 and 0.549. Default false alarms for centralized training are 30.0% and 9.7%. The two test sets differ in content as well as labels, so this is a comparison of benchmarks, not a pure label effect.

## Limits
- Without attackers, the new method is **not significantly better than FedAvg with the same warm start** (p = 0.19 and 0.06). Its clear advantage is under attack.
- It needs a small trusted labelled sample. That sample alone already reaches 0.601 and 0.651; federation adds about 4.6 points.
- Its parts are published ideas (FLTrust, logit adjustment, top-k compression). The contribution is the combination, the controls and the evaluation.
- Weak classes on CIC-IoT2023: web attacks (F1 0.16; only 43 test windows) and spoofing (0.21).
- Only simple attacks at 20% were tested, only Dirichlet 0.1, simulated devices, no Raspberry Pi. No attacker who knows the defence was tested.
- These numbers cannot be compared directly with the first paper's tables: data release, labels, split and class sizes differ. The old method was re-run here with a fixed trimming share of 0.1, without being told the attacker share.
- IoT-PRISM's corrected labels come from rules, not from manual checking, and its paper is a new preprint.
