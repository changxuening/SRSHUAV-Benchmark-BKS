"""Run the PAMM solver (or its ablation / heuristic baseline variants) on a UAV instance."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import random
import sys
from time import perf_counter, process_time
import warnings

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "core"))

from bound_from_bundle import analytical_upper_bound
from chain_beam import ChainBeam, RouteEncodingError, encode_routes
from instance_parser import parse_instance
from schedule_verifier import audit_sfjs
from stop_policy import CAP, StopPolicy

LP_AUDIT_ROUNDOFF = 1e-9


def routes_of(instance: dict, result) -> tuple[tuple[int, ...], ...]:
    paths = result.decode_result["schedule_details"]["uav_paths"]
    return tuple(tuple(int(node) + 1 for node in paths.get(k, [])) for k in range(len(instance["uavs"])))


def incumbent_record(instance: dict, result, elapsed: float, generation: int) -> dict:
    routes = routes_of(instance, result)
    schedule = result.decode_result["schedule_details"]
    T, A, P = (list(map(int, gene)) for gene in result.chrom)
    active = [j for target, z in zip(instance["targets"], T) if z for j in target["subtasks"]]
    assignment = {str(j): str(k) for j, k in zip(active, A, strict=True)}
    dep, ret = schedule["uav_departure_times"], schedule["uav_return_info"]
    native = {
        "selection": {str(i): z for i, z in enumerate(T, 1)},
        "assignment": assignment,
        "completion": {
            str(x["id"]): float(schedule["task_completion_times"][x["id"] - 1]) if str(x["id"]) in assignment else 0.0
            for x in instance["subtasks"]
        },
        "routes": {str(k): list(route) for k, route in enumerate(routes, 1)},
        "departure": {str(k): float(dep.get(k, 0.0)) for k in range(1, len(routes) + 1)},
        "return": {str(k): float(ret.get(k, {}).get("return_time", 0.0)) for k in range(1, len(routes) + 1)},
    }
    return {
        "elapsed_seconds": elapsed,
        "generation": generation,
        "primary": float(result.primary_obj),
        "secondary": float(result.secondary_obj),
        "chromosome": [T, A, P],
        "values": native,
    }


def audit_record(instance: dict, record: dict, eps: float) -> dict:
    values = record["values"]
    metrics = audit_sfjs(instance, values)
    if not metrics["feasible"]:
        raise ValueError("Independent schedule check failed: " + "; ".join(metrics["violations"][:3]))
    primary, secondary = float(metrics["primary"]), float(metrics["secondary"])
    if abs(primary - record["primary"]) > eps + LP_AUDIT_ROUNDOFF:
        raise ValueError("Independent primary differs beyond the LP retention allowance")
    if abs(secondary - record["secondary"]) > eps:
        raise ValueError("Independent secondary mismatch")
    routes = tuple(tuple(values["routes"][str(k)]) for k in range(1, len(instance["uavs"]) + 1))
    T, A, _ = encode_routes(instance, routes)
    if [T, A] != record["chromosome"][:2]:
        raise ValueError("Selection or assignment does not round-trip")
    occurrences = Counter()
    projected = [[] for _ in routes]
    for target in record["chromosome"][2]:
        node = instance["targets"][target - 1]["subtasks"][occurrences[target]]
        occurrences[target] += 1
        projected[int(values["assignment"][str(node)]) - 1].append(node)
    if tuple(map(tuple, projected)) != routes:
        raise ValueError("The sequencing vector does not reproduce the audited routes")
    return {
        "primary": primary,
        "secondary": secondary,
        "native_primary": record["primary"],
        "elapsed_seconds": record["elapsed_seconds"],
        "generation": record["generation"],
    }


def main() -> None:
    pamm_cfg = json.loads((REPO_ROOT / "code" / "configs" / "pamm.json").read_text(encoding="utf-8"))
    arms_bundle = json.loads((HERE / "arms.json").read_text(encoding="utf-8"))
    cases_table = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", help="Benchmark case ID (e.g., Fattahi_H1000_R_FUAV_sfjs01)")
    parser.add_argument("--instance", type=Path, help="Custom instance text file path (used when --case is omitted)")
    parser.add_argument("--horizon", type=float, help="Planning horizon H in seconds (required with --instance)")
    parser.add_argument("--seed-index", type=int, choices=range(1, 11), help="1..10 evaluation seed index")
    parser.add_argument("--seed", type=int, help="Explicit integer random seed")
    parser.add_argument("--arm", choices=["full", "a0", "a1", "a2", "a3", "a4", "basic-ma", "ga-decoder"], default="full")
    parser.add_argument("--output", type=Path, required=True, help="New output directory for this run")
    args = parser.parse_args()

    if args.case:
        if args.case not in cases_table:
            parser.error(f"Unknown benchmark case: {args.case}")
        case_meta = dict(cases_table[args.case])
        inst_path = REPO_ROOT / case_meta["source"]
        if hashlib.sha256(inst_path.read_bytes()).hexdigest() != case_meta["sha256"]:
            parser.error(f"Input file SHA-256 mismatch for {args.case}")
        horizon = float(case_meta["horizon"])
        is_small = bool(case_meta["small"])
        case_id = args.case
    else:
        if not args.instance or args.horizon is None:
            parser.error("Provide either --case or both --instance and --horizon.")
        inst_path = args.instance.resolve(strict=True)
        horizon = float(args.horizon)
        case_id = inst_path.stem
        case_meta = {"id": case_id, "family": "custom", "horizon": horizon}
        is_small = None

    if args.seed is not None:
        seed = int(args.seed)
    elif args.seed_index is not None:
        seed = int(pamm_cfg["seeds"][args.seed_index - 1])
    else:
        seed = int(pamm_cfg["seeds"][0])

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("MPLCONFIGDIR", str(output / "matplotlib-cache"))

    import numpy as np
    from scipy.optimize import OptimizeWarning
    warnings.filterwarnings("ignore", message="Unrecognized options detected:.*threads", category=OptimizeWarning)

    from src.algorithm.fitness import dominates
    from src.algorithm.memetic_main import MemeticAlgorithm
    from utils.load_data import load_ctsp, nums_detec

    lines = inst_path.read_text(encoding="utf-8-sig").splitlines()
    instance = parse_instance(inst_path, case_id, horizon)
    dims = nums_detec(lines, new_format=True)
    data = load_ctsp(lines, *dims, new_format=True)
    if is_small is None:
        nt, nk, nj = dims
        lim_t, lim_j, lim_k = pamm_cfg["stopping"]["small_max"]
        is_small = (nt <= lim_t and nj <= lim_j and nk <= lim_k)
    case_meta["small"] = is_small

    if args.arm in ("basic-ma", "ga-decoder"):
        params = dict(arms_bundle["parameters"]["full"])
        params.update(exact_intensify_every=0, ls_use_p_filter=False, p_explore_T=1.0)
        arm_spec = {"seed_policy": "beam_diverse", "repair": False}
    else:
        params = dict(arms_bundle["parameters"][args.arm])
        arm_spec = arms_bundle["arms"][args.arm]["arm"]

    if params.get("exact_intensify_every", 0) > 0:
        import cplex  # noqa: F401

    params.update(
        H=horizon,
        random_seed=seed,
        instance_name=case_id,
        run_id=output.name,
        artifact_dir=str(output / "diagnostics"),
    )
    protocol = arms_bundle["operator_protocol"]
    audit_eps = float(protocol["objective_tolerance"])

    random.seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed ^ 0x145B)

    base_cls = MemeticAlgorithm
    if args.arm == "basic-ma":
        from src.algorithm.baselines.basic_ma import BasicMAMemeticAlgorithm
        base_cls = BasicMAMemeticAlgorithm
    elif args.arm == "ga-decoder":
        from src.algorithm.baselines.ga_decoder import GADecoderAlgorithm
        base_cls = GADecoderAlgorithm

    policy = StopPolicy("C", is_small)
    observations = []
    boundaries = []
    audits = {}
    last_change = 0
    origin = perf_counter()

    def get_audit(idx: int):
        if idx not in audits:
            sec, gen, inc, src = observations[idx]
            item = incumbent_record(instance, inc, sec, gen)
            metrics = audit_record(instance, item, audit_eps)
            item["audit"] = dict(metrics, verified=True)
            item["source"] = src
            audits[idx] = item
        return audits[idx]

    class ConfiguredPAMM(base_cls):
        def evaluate_donor(self, chrom, routes):
            res = self._evaluate_formal(chrom)
            if res.feasible and routes_of(instance, res) != routes:
                raise RouteEncodingError("PAMM decoding changed a proposed UAV route")
            return res

        def beam(self, cfg):
            return ChainBeam(instance, self.evaluate_donor, rng, perf_counter() + cfg["seconds"], cfg)

        def _refresh_population_virtual(self):
            if getattr(self, "_seeded_chains", False) is False and self.population:
                self._seeded_chains = True
                if arm_spec["seed_policy"] is not None:
                    cfg = protocol["initialization"]
                    beam = self.beam(cfg)
                    proposals = beam.construct(protocol["seed_policies"][arm_spec["seed_policy"]])
                    fps = {routes_of(instance, self._wrapper_to_evaluated(r)) for r in self.population if r["feasible"]}
                    repl = 0
                    for cand in proposals:
                        if repl >= cfg["slots"] or perf_counter() > beam.deadline:
                            break
                        rts = routes_of(instance, cand)
                        weakest = min(range(len(self.population)), key=lambda i: self.population[i]["rank_key"])
                        if rts in fps or not dominates(cand, self._wrapper_to_evaluated(self.population[weakest])):
                            continue
                        wrapped = self._wrap_evaluated(cand)
                        self._annotate_wrapper_origin(wrapped, "other", 0)
                        self.population[weakest] = wrapped
                        fps.add(rts)
                        repl += 1
            return super()._refresh_population_virtual()

        def _update_global_best_from_wrapper(self, indiv):
            nonlocal last_change
            improved = super()._update_global_best_from_wrapper(indiv)
            if improved and self.best_evaluated.feasible:
                last_change = int(self.t_route_tracker._current_gen or 0)
                observations.append((perf_counter() - origin, last_change, self.best_evaluated, indiv.get("origin_route", "other")))
            return improved

        def _apply_local_search_on_elites(self, gen=None):
            native = super()._apply_local_search_on_elites(gen=gen)
            cfg = protocol["repair"]
            if (not arm_spec["repair"] or not gen or gen % cfg["period"]
                    or gen - last_change < cfg["min_quiet_generations"] or not self.population[0]["feasible"]):
                return native
            anchor = self._wrapper_to_evaluated(self.population[0])
            beam = self.beam(cfg)
            cand = beam.repair(anchor, routes_of(instance, anchor))
            if perf_counter() <= beam.deadline and dominates(cand, anchor):
                wrapped = self._wrap_evaluated(cand, age=int(self.population[0].get("age", 0)))
                self._annotate_wrapper_origin(wrapped, "other", gen)
                self.population[0] = wrapped
                self.population.sort(key=self._wrapper_rank_key, reverse=True)
                self._refresh_population_virtual()
            return native

        def _stopping_boundary(self, gen):
            idx = len(observations) - 1 if observations else None
            last_imp = observations[idx][1] if idx is not None else None
            objs = None
            if idx is not None and not policy.anomalies:
                m = get_audit(idx)["audit"]
                objs = (m["primary"], m["secondary"])
            reason, cert, stall = policy.check(gen, last_imp, objs)
            boundaries.append({"generation": gen, "stop_reason": reason, "certificate": cert, "stagnation": stall})
            return reason is not None

    cpu_start = process_time()
    solver = ConfiguredPAMM(data, params)
    computed_ub = analytical_upper_bound(case_meta, instance)["upper_F1"]
    if isfinite(computed_ub) and computed_ub >= 0:
        policy.upper = computed_ub
    _, _, history = solver.run()
    wall_s = perf_counter() - origin
    cpu_s = process_time() - cpu_start

    final_audit = get_audit(len(observations) - 1)["audit"] if observations else {"verified": False}
    summary = {
        "case_id": case_id,
        "arm": args.arm,
        "seed": seed,
        "horizon": horizon,
        "status": "OK" if final_audit.get("verified") else "NO_FEASIBLE",
        "primary_F1": final_audit.get("primary"),
        "secondary_F2": final_audit.get("secondary"),
        "generations": len(history),
        "stop_reason": boundaries[-1]["stop_reason"] if boundaries else None,
        "wall_seconds": wall_s,
        "cpu_seconds": cpu_s,
        "verified": bool(final_audit.get("verified")),
    }
    (output / "result.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
