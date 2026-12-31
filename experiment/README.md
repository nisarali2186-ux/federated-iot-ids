# Federated intrusion detection for the Internet of Things under poisoning attacks, label skew, and label errors
Author: Nisar Ali. This folder holds everything needed to repeat the experiments of the paper.

## Easiest way (Windows)
1. Install Python 3.11 or newer from python.org. Tick **Add python.exe to PATH**.
2. On the repository page choose **Code > Download ZIP** and unzip it.
3. Open the `experiment` folder and double-click **RUN_ON_WINDOWS.bat**.

It installs the packages, repeats two runs and compares them with the saved results, then prints the paper's tables. You need internet the first time only.

## By command (any system)
```
cd experiment
python -m venv .venv
.venv\Scripts\activate            (Linux or Mac: source .venv/bin/activate)
python -m pip install -r requirements.txt
python 1_quick_check.py
python 2_make_tables.py
```

## Repeat all 410 runs (about 2 hours on 2 processor cores)
```
python sweep2.py jobs/final_jobs.json results/my_runs 2
```
The last number is how many processes to use. You can stop and restart: finished runs are skipped.

## What is inside
| Path | Content |
|---|---|
| `fl2.py` | data preparation, all methods and attacks |
| `sweep2.py` | runs a job list |
| `data/` | ready-to-use data files |
| `jobs/` | exact settings of the 410 final and 135 pilot runs |
| `results/` | one file per final run, summary tables, pilot results, report |
| `final_plan.md` | criteria written before the final runs |
| `0_rebuild_data.py` | optional: rebuilds the data files from Zenodo |
| `first_version/` | the first version of the code (Zenodo 10.5281/zenodo.25369474) |

Data names: `iot` = CICIoT2023, `iomt` = CICIoMT2024, `iot_orig` = CICIoT2023 with its original labels.
Small differences are possible with other versions of PyTorch or another processor.

## Licences and credit
Code: MIT (see `LICENSE`). The data files are derived from IoT-PRISM release 1.3 by H. N. Noura and O. Salman
(Zenodo 10.5281/zenodo.24382005, CC BY 4.0; arXiv:2612.10484). Changes: only the 10-packet windows are used, duplicates and
windows shared by training and test are removed, classes are grouped and capped, features are scaled. Original datasets: Canadian
Institute for Cybersecurity, University of New Brunswick. Please cite them.
