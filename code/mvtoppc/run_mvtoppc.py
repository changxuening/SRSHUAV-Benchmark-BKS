"""Run PAMM-mvTOPpc on an mvTOPpc benchmark instance under a wall-clock budget."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", type=Path, required=True, help="Path to mvTOPpc instance .txt file")
    parser.add_argument("--transfer", choices=["off", "on"], default="off", help="Customer-chain transfer mode")
    parser.add_argument("--budget-seconds", type=float, default=900.0, help="Wall-clock limit in seconds")
    parser.add_argument("--seed", type=int, help="Optional integer random seed")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()

    inst_path = args.instance.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    seed = int(args.seed) if args.seed is not None else secrets.randbelow(2**31 - 1)
    cfg_path = REPO_ROOT / "code" / "configs" / f"mvtoppc_{args.transfer}.json"
    config = json.loads(cfg_path.read_text(encoding="utf-8"))

    record = {
        "problem": "mvtoppc",
        "method": "pamm-mvtoppc",
        "transfer": args.transfer,
        "budget_seconds": args.budget_seconds,
        "seed": seed,
        "configuration": config,
        "instance_path": str(inst_path),
        "instance_id": inst_path.stem,
        "instance_sha256": hashlib.sha256(inst_path.read_bytes()).hexdigest(),
        "run_id": output.name,
    }
    (output / "started.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    env = dict(
        os.environ,
        PYTHONUTF8="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    env.pop("PYTHONPATH", None)

    worker = HERE / "worker.py"
    with (output / "worker.log").open("w", encoding="utf-8") as log:
        started = time.monotonic()
        deadline = started + args.budget_seconds
        proc = subprocess.Popen(
            [sys.executable, "-B", "-u", str(worker), str(output), str(started), str(deadline)],
            cwd=HERE,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            start_new_session=os.name != "nt",
        )
        try:
            while proc.poll() is None:
                now = time.monotonic()
                if now >= deadline:
                    break
                time.sleep(min(0.05, max(0.0, deadline - now)))
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        elapsed = time.monotonic() - started

    sol_path = output / "best_solution.json"
    sol = json.loads(sol_path.read_text(encoding="utf-8")) if sol_path.is_file() else None
    summary = {
        "instance": inst_path.name,
        "transfer": args.transfer,
        "seed": seed,
        "budget_seconds": args.budget_seconds,
        "elapsed_seconds": elapsed,
        "reward": sol["reward"] if sol else None,
        "feasible": bool(sol and sol["independent_check"]["feasible"]),
    }
    (output / "result.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
