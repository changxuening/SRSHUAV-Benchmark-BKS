"""Resolve archived Hexaly inputs and the audit solver relative to this release."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "data"
ARC = HERE


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


CONFIG = read(HERE.parent / "configs/hexaly.json")
SMOKE, CUTOFFS = CONFIG["pilot_cases"], CONFIG["checkpoints"]


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cases():
    return {row["case_id"]: row for row in read(SOURCE / "cases.json")}


def inputs(case):
    path = SOURCE / case["input"]
    if fingerprint(path) != case["input_sha256"]:
        raise ValueError(f"Input hash mismatch for {case['case_id']}")
    return dict(read(path), horizon=case["H"], instance_id=case["case_id"])


def optimizer_api():
    from hexaly import optimizer
    if os.environ.get("HX_LICENSE_PATH"):
        optimizer.HxVersion.set_license_path(os.environ["HX_LICENSE_PATH"])
    if optimizer.HxVersion.version != CONFIG["hexaly_version"]:
        raise RuntimeError(f"Reported runs used Hexaly {CONFIG['hexaly_version']}.")
    return optimizer


def write_json(path, data):
    from common import save
    save(path, data)
