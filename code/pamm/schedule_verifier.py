"""Independent decimal feasibility and objective verifier for UAV schedules."""
from __future__ import annotations

from collections import Counter
from decimal import Decimal, getcontext

getcontext().prec = 40
TOL = Decimal("0.0000001")
ZERO = Decimal(0)


def decimal(value) -> Decimal:
    number = value if isinstance(value, Decimal) else Decimal(str(value))
    if not number.is_finite():
        raise ValueError("Nonfinite numeric value")
    return number


class Check:
    def __init__(self) -> None:
        self.violations: list[str] = []

    def require(self, condition: bool, label: str) -> None:
        if not condition:
            self.violations.append(label)

    def close(self, actual, expected, label: str, tolerance: Decimal = TOL) -> None:
        a, b = decimal(actual), decimal(expected)
        self.require(abs(a - b) <= tolerance, f"{label}: actual={a}, expected={b}, tolerance={tolerance}")

    def lower(self, actual, bound, label: str) -> None:
        a, b = decimal(actual), decimal(bound)
        self.require(a >= b - TOL, f"{label}: {a} < {b}")

    def upper(self, actual, bound, label: str) -> None:
        a, b = decimal(actual), decimal(bound)
        self.require(a <= b + TOL, f"{label}: {a} > {b}")

    def finish(self, **details) -> dict:
        return dict(feasible=not self.violations, violations=self.violations, **details)


def number_map(values: dict, expected_keys) -> dict[str, Decimal]:
    mapping = {str(key): decimal(value) for key, value in values.items()}
    if set(mapping) != {str(key) for key in expected_keys}:
        raise ValueError(f"Unexpected numeric map keys: {set(mapping)}; expected {set(expected_keys)}")
    return mapping


def selection_map(values: dict, expected_keys) -> dict[str, Decimal]:
    mapping = number_map(values, expected_keys)
    if any(value not in (0, 1) for value in mapping.values()):
        raise ValueError("Nonbinary task selection")
    return mapping


def audit_sfjs(data: dict, values: dict, primary_floor=None) -> dict:
    check = Check()
    targets = {str(row["id"]): row for row in data["targets"]}
    jobs = {str(row["id"]): row for row in data["subtasks"]}
    uavs = {str(row["id"]): row for row in data["uavs"]}
    z = selection_map(values["selection"], targets)
    assignment = {str(job): str(uav) for job, uav in values["assignment"].items()}
    complete = number_map(values["completion"], jobs)
    dep, ret = number_map(values["departure"], uavs), number_map(values["return"], uavs)
    routes = {str(uav): [str(job) for job in route] for uav, route in values["routes"].items()}
    check.require(set(routes) == set(uavs), "Route UAV keys")
    active = {job for job, row in jobs.items() if z[str(row["target"])]}
    check.require(set(assignment) == active, "All selected task subtasks assigned exactly once")
    for job, uav in assignment.items():
        check.require(job in jobs and uav in uavs, f"Known assignment {job}->{uav}")
        check.require(job in jobs and uav in jobs[job]["processing_times"], f"Compatible assignment {job}->{uav}")
    if check.violations:
        return check.finish()
    origin, sink = str(data["depot_departure"]), str(data["depot_return"])
    seen = []
    route_metrics = {}
    for uav, row in uavs.items():
        route = routes[uav]
        seen.extend(route)
        check.lower(dep[uav], 0, f"UAV {uav} nonnegative departure")
        check.upper(ret[uav], data["horizon"], f"UAV {uav} return horizon")
        check.lower(ret[uav], dep[uav], f"UAV {uav} return after departure")
        elapsed = ret[uav] - dep[uav]
        flight, processing = ZERO, ZERO
        previous, ready = origin, dep[uav]
        if not route:
            check.close(dep[uav], 0, f"UAV {uav} inactive departure")
            check.close(ret[uav], 0, f"UAV {uav} inactive return")
        for job in route:
            check.require(job in active and assignment.get(job) == uav, f"UAV {uav} route/assignment node {job}")
            if job not in active or assignment.get(job) != uav:
                continue
            p = decimal(jobs[job]["processing_times"][uav])
            leg = decimal(data["travel_times"][int(uav) - 1][int(previous)][int(job)])
            check.lower(complete[job] - p, ready + leg, f"UAV {uav} route timing at {job}")
            flight, processing = flight + leg, processing + p
            previous, ready = job, complete[job]
        if route:
            leg = decimal(data["travel_times"][int(uav) - 1][int(previous)][int(sink)])
            flight += leg
            check.lower(ret[uav], ready + leg, f"UAV {uav} return travel")
        check.upper(flight + processing, row["endurance"], f"UAV {uav} flight-plus-processing endurance")
        check.lower(elapsed, flight + processing, f"UAV {uav} elapsed includes waiting")
        route_metrics[uav] = dict(
            route=route,
            flight=flight,
            processing=processing,
            flight_plus_processing=flight + processing,
            endurance=row["endurance"],
            elapsed=elapsed,
            waiting=elapsed - flight - processing,
        )
    check.require(Counter(seen) == Counter(active), "Routes cover active subtasks exactly once")
    for job in jobs:
        check.lower(complete[job], 0, f"Subtask {job} nonnegative completion")
        check.upper(complete[job], data["horizon"], f"Subtask {job} completion horizon")
        if job not in active:
            check.close(complete[job], 0, f"Subtask {job} inactive completion")
    lags = []
    for edge in data["precedence"]:
        a, b = str(edge["predecessor"]), str(edge["successor"])
        if a not in active and b not in active:
            continue
        if a not in assignment or b not in assignment:
            check.require(False, f"Precedence pair {a}->{b} partly active")
            continue
        p = decimal(jobs[b]["processing_times"][assignment[b]])
        lag = complete[b] - p - complete[a]
        check.lower(lag, 0, f"Precedence {a}->{b}")
        if edge.get("max_lag") is not None:
            check.upper(lag, edge["max_lag"], f"Maximum lag {a}->{b}")
        lags.append(dict(predecessor=a, successor=b, finish_to_start_lag=lag, maximum=edge.get("max_lag")))
    reward = sum((decimal(row["reward"]) * z[target] for target, row in targets.items()), ZERO)
    cost = sum((decimal(row["cost"]) * (ret[uav] - dep[uav]) for uav, row in uavs.items()), ZERO)
    primary, secondary = reward - cost, sum(dep.values(), ZERO)
    if primary_floor is not None:
        check.lower(primary, primary_floor, "Primary objective retention")
    return check.finish(
        primary=primary,
        secondary=secondary,
        reward=reward,
        cost=cost,
        routes=route_metrics,
        lags=lags,
    )
