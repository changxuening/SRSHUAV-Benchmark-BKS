"""Parse FUAV benchmark text files into normalized problem dictionaries."""
from __future__ import annotations

import math
from pathlib import Path


def parse_instance(path: Path, case_id: str, horizon: float, source: dict | None = None) -> dict:
    lines = [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    header = lines[0].split()
    nt, nk = map(int, header[:2])
    assert len(lines) == nt + 4
    tokens = list(map(float, lines[1].split()))
    assert len(tokens) == 3 * nk
    uavs = [dict(id=k + 1, cost=tokens[3 * k], speed=tokens[3 * k + 1], endurance=tokens[3 * k + 2]) for k in range(nk)]
    assert all(u["speed"] > 0 and u["cost"] >= 0 and u["endurance"] > 0 for u in uavs)
    xs, ys = [list(map(float, line.split())) for line in lines[-2:]]
    assert len(xs) == len(ys) == nt + 1
    targets, subtasks, precedence = [], [], []
    for i in range(nt):
        tokens = lines[i + 2].split()
        reward, no = float(tokens[0]), int(tokens[1])
        cursor, task_ids = 2, []
        for op in range(no):
            j = len(subtasks) + 1
            task_ids.append(j)
            nc = int(tokens[cursor])
            cursor += 1
            processing = {}
            for _ in range(nc):
                k, p = int(tokens[cursor]), float(tokens[cursor + 1])
                cursor += 2
                assert 1 <= k <= nk and p > 0 and str(k) not in processing
                processing[str(k)] = p
            delta = float(tokens[cursor])
            cursor += 1
            assert processing and delta >= 0
            subtasks.append(dict(id=j, target=i + 1, processing_times=processing))
            if op < no - 1:
                precedence.append(dict(predecessor=j, successor=j + 1, max_lag=delta))
        assert cursor == len(tokens)
        targets.append(dict(id=i + 1, reward=reward, subtasks=task_ids, coordinates=[xs[i + 1], ys[i + 1]]))
    depot = [xs[0], ys[0]]
    coords = [depot] + [targets[t["target"] - 1]["coordinates"] for t in subtasks] + [depot]
    distances = [[math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) for b in coords] for a in coords]
    travel = [[[distance / u["speed"] for distance in row] for row in distances] for u in uavs]
    return dict(
        instance_id=case_id,
        horizon=float(horizon),
        depot_departure=0,
        depot_return=len(subtasks) + 1,
        depot_coordinates=depot,
        uavs=uavs,
        targets=targets,
        subtasks=subtasks,
        precedence=precedence,
        travel_times=travel,
        source=source or {},
    )
