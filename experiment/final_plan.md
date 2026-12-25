# Frozen before the final runs (2026-12-25)
Design chosen on CICIoMT2024 only, pilot seeds 100-102, by validation macro-F1 (worst case over attacks). Final seeds 0-9. CIC-IoT2023 was not used for any design choice.
Setting: 20 clients, 6 per round, 100 rounds, Dirichlet 0.1, 38 features, time-blocked test split.
H1: at Dirichlet 0.1 the new method closes at least 50% of the macro-F1 gap between FedAvg and centralized training.
H2: with 20% malicious clients the macro-F1 drop is under 5 points, for label flipping and for model poisoning.
H3: upload at least 4x smaller with under 2 points macro-F1 loss against the dense version.
Controls: a model trained only on the server's trusted sample (50 windows per class); FedAvg given the same warm start; FLTrust.
