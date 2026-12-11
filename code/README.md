# Reproduction Guide and Reference Implementations

All commands below are run from the repository root using Python 3.10+ (`numpy`, `scipy`, and the respective commercial solver Python APIs where applicable).

## 1. PAMM (UAV selective routing and scheduling)

[`configs/pamm.json`](configs/pamm.json) specifies the ten integer evaluation seeds in run order, the stopping tolerances, and the four calibration exclusions (`H1000-R/T-mfjs05` and `H2000-R/T-mfjs10`). Requires `numpy`, `scipy`, and the IBM ILOG CPLEX Python API (used by the optional restricted MILP intensification step; `--arm a4`, `basic-ma`, and `ga-decoder` run without CPLEX).

```sh
# Run the full PAMM solver with the first evaluation seed on a benchmark case
python -B code/pamm/run_pamm.py --case Fattahi_H1000_R_FUAV_sfjs02 --seed-index 1 --arm full --output results/sfjs02_s1

# Run an ablation variant (a0..a4) or heuristic baseline (basic-ma, ga-decoder)
python -B code/pamm/run_pamm.py --case Fattahi_H1000_R_FUAV_sfjs02 --seed-index 1 --arm a4 --output results/sfjs02_a4

# Run on the standalone toy example without CPLEX (--arm a4)
python -B code/pamm/run_pamm.py --instance code/examples/uav_small.txt --horizon 30 --seed 1 --arm a4 --output results/uav_example
```

The synthetic training (12 cases) and independent confirmation (16 cases) instances used for `irace` parameter calibration are archived in [`calibration/`](calibration/) with their manifest in [`configs/calibration.json`](configs/calibration.json).

## 2. Two-step CPLEX MILP

Requires the IBM ILOG CPLEX 22.1.0.0 Python API (`cplex`). Step 1 maximizes net operational benefit $F_1$; if primary optimality is proved within tolerance and budget remains, Step 2 minimizes aggregate UAV departure time $F_2$.

```sh
python -B code/cplex/run_cplex.py --instance code/examples/uav_small.txt --horizon 30 --budget-seconds 15 --output results/cplex_example
```

## 3. Hexaly formulations

Requires Hexaly Optimizer 15.0 (`hexaly` Python package; set `HX_LICENSE_PATH` if needed), `scipy`, and `cplex` (used by the independent constraint-matrix check). Supports the binary arc formulation (`--model arc`) across all 80 larger evaluation cases as well as the two native sequence-variable models (`--model list-v1`, `--model list-v2`) and the fixed/free diagnostics on `Fattahi_H1000_R_FUAV_mfjs04`.

```sh
python -B code/hexaly/run_hexaly.py --model list-v1 --case Fattahi_H1000_R_FUAV_mfjs02 --output results/hx_list_v1
python -B code/hexaly/run_hexaly.py --model list-v2 --case Fattahi_H1000_R_FUAV_mfjs02 --output results/hx_list_v2
python -B code/hexaly/run_hexaly.py --model arc --case Fattahi_H1000_R_FUAV_mfjs02 --output results/hx_arc
```

## 4. PAMM-mvTOPpc (transfer to Hanafi et al., 2020)

Requires only `numpy` and the Python standard library. `--transfer off` corresponds to the main adaptation reported in Table 10 (`mvtoppc_108_results.csv`); `--transfer on` enables customer-chain transfer (Supplementary Table S12).

```sh
python -B code/mvtoppc/run_mvtoppc.py --instance code/examples/mvtoppc_small.txt --transfer off --budget-seconds 3 --seed 1 --output results/mvtoppc_example
python -B code/mvtoppc/checker.py --instance code/examples/mvtoppc_small.txt --solution results/mvtoppc_example/best_solution.json
```
