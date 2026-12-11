# SRSHUAV-Benchmark-BKS

Benchmark instances, best-known objective values (BKS), and reference implementations for *Selective Routing and Scheduling for Heterogeneous Unmanned Aerial Vehicles with Time-Coupled Composite Tasks*.

## Repository contents

- `Fattahi-FUAV-dataset/` and `Kacem-FUAV-dataset/`: 48 base benchmark input files (`Relax` and `Tight` endurance settings across 20 Fattahi and 4 Kacem base instances), defining 144 UAV cases across planning horizons $H \in \{1000, 1500, 2000\}$ s.
- `known_best_solutions.txt`: best-known primary objective values ($F_1$) and MILP optimality-proof flags for all 144 UAV cases.
  - *Note:* `known_best_solutions.txt` records the best feasible primary objective values ($F_1$) known across all computational experiments conducted on these instances (including additional exploratory runs outside the fixed ten-seed evaluation protocol), whereas the BKS values used as gap denominators in the paper's tables are computed strictly from the controlled runs reported therein.
- `hexaly_80_results.csv`: case-level numerical summary for the 80-instance Hexaly benchmark (56 `Fattahi-mfjs` and 24 `Kacem` evaluation cases).
- `mvtoppc_108_results.csv`: instance-level numerical comparison on all 108 original `mvTOPpc` instances of Hanafi et al. (2020).
- `code/`: Python implementations of PAMM, the two-step CPLEX MILP, the Hexaly formulations (`list-v1`, `list-v2`, and binary `arc`), and `PAMM-mvTOPpc` (see [`code/README.md`](code/README.md) for usage).
