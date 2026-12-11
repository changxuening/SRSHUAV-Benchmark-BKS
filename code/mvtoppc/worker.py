"""Single-run worker from the formal mvTOPpc batch."""

from pathlib import Path
import json
import sys
import time

ROOT = Path(__file__).resolve().parent


def local_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT) or path == ROOT:
        raise ValueError(f"Expected a path inside {ROOT}: {path}")
    return path


def relative(path):
    return local_path(path).relative_to(ROOT).as_posix()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(path)


import os


def peak_working_set(process):
    if process is None:
        return None
    memory = process.memory_info()
    return getattr(memory, "peak_wset", memory.rss)


def imported_algorithm_paths():
    paths = []
    for name, module in sorted(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if path:
            path = Path(path).resolve()
            if any(path.is_relative_to(ROOT.parent / directory) for directory in ("src", "utils")):
                raise RuntimeError(f"Original algorithm module was loaded: {path}")
        if name.split(".")[0] in {"src", "utils", "pamm", "benchmark", "checker", "route_bridge"}:
            if path:
                paths.append(relative(path))
            for package_path in getattr(module, "__path__", []):
                local_path(package_path)
    if "pamm/memetic_main.py" not in paths:
        raise RuntimeError("The adapted search was not loaded")
    return paths


def run_worker(folder, started, deadline):
    import platform
    import random
    import traceback

    try:
        import psutil
        process = psutil.Process()
    except ImportError:
        process = None
    write_json(folder / "worker_started.json", {"pid": os.getpid(), "python": platform.python_version()})
    record = read_json(folder / "started.json")
    outcome = {}
    best_reward = None
    try:
        from benchmark import load_instance
        from checker import check_solution
        from pamm.memetic_main import MemeticAlgorithm
        from pamm.problem import build_search_data
        import numpy as np

        write_json(folder / "algorithm_imports.json", imported_algorithm_paths())
        instance = load_instance(record["instance_path"])
        params = dict(record["configuration"])
        seed = int(record["seed"])
        random.seed(seed)
        np.random.seed(seed)
        params.update(random_seed=seed, instance_name=instance.instance_id, run_id=record["run_id"])

        def checkpoint(solution):
            nonlocal best_reward
            found = time.monotonic() - started
            if best_reward is not None and solution["reward"] <= best_reward:
                return
            imported_algorithm_paths()
            check = check_solution(instance, solution)
            if not check["feasible"] or check["reward"] != solution["reward"]:
                write_json(folder / "invalid_solution.json", dict(solution, independent_check=check))
                raise ValueError("The independent checker rejected a search incumbent")
            write_json(folder / "best_solution.json", dict(solution, independent_check=check, time_to_best_s=found))
            best_reward = solution["reward"]

        def restart_checkpoint(summary):
            write_json(folder / "restart_checkpoint.json", dict(summary, runtime_sec=time.monotonic() - started))

        # Leave time for summary serialization and normal shutdown under the hard cap.
        shutdown_margin = min(0.5, (deadline - started) * 0.05)
        search = MemeticAlgorithm(build_search_data(instance), params, deadline=deadline - shutdown_margin,
                                  on_incumbent=checkpoint, instance=instance, on_restart=restart_checkpoint)
        _, _, history = search.run()
        write_json(folder / "algorithm_imports.json", imported_algorithm_paths())
        outcome = {"status": "time_limit" if search.stop_reason == "time_limit" else "completed",
                   "stop_reason": search.stop_reason, "generations": len(history)}
        if best_reward is None and outcome["status"] == "completed":
            outcome["status"] = "no_feasible_solution"
        write_json(folder / "search_summary.json", search.build_run_summary(runtime_sec=time.monotonic() - started))
    except Exception as exc:
        traceback.print_exc()
        invalid = (folder / "invalid_solution.json").is_file()
        outcome = {"status": "invalid_solution" if invalid else "error", "stop_reason": type(exc).__name__,
                   "error": str(exc)}
    outcome.update(elapsed_s=time.monotonic() - started, peak_working_set_bytes=peak_working_set(process))
    write_json(folder / "worker_result.json", outcome)


if __name__ == "__main__":
    run_worker(Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]))
