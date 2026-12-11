"""Run Hexaly on one of the 80 UAV benchmark cases (binary arc or native list formulations)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

from benchmark_data import CONFIG, cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["arc", "list-v1", "list-v2", "fixed", "free"], required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    pilots = {"list-v1": "list_v1", "list-v2": "list_v2", "fixed": "diag_a", "free": "diag_b"}
    table = cases()
    if args.case not in table or (args.model in pilots and args.case not in CONFIG["pilot_cases"]):
        parser.error("Case is outside the configured pool for this model.")
    if args.model in ("fixed", "free") and args.case != "Fattahi_H1000_R_FUAV_mfjs04":
        parser.error("The fixed/free diagnostics apply to Fattahi_H1000_R_FUAV_mfjs04.")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.model in pilots:
        import diagnose_lists
        diagnose_lists.DIRECTORY = output
        diagnose_lists.collect(table[args.case], pilots[args.model])
    else:
        import formal_case
        (output / "protocol.json").write_text(json.dumps(CONFIG, indent=2) + "\n", encoding="utf-8")
        formal_case.run_case(output, args.case)
    print(output)


if __name__ == "__main__":
    main()
