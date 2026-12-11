"""Reconstruct mvTOPpc schedules from raw task IDs, independently of PAMM."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmark import Instance, load_instance


TIME_TOLERANCE = 1e-9


def _distance(first: tuple[float, float], second: tuple[float, float]) -> float:
    return math.hypot(first[0] - second[0], first[1] - second[1])


def check_solution(instance: Instance, solution: object) -> dict[str, Any]:
    """Validate route arrays and evaluate their customer reward from scratch.

    A release time of zero applies to each used vehicle. Task times are induced
    by the route alone and any supplied timing fields are ignored.
    """
    violations: list[dict[str, Any]] = []
    route_timing: dict[str, Any] = {}

    def report(code: str, **details: Any) -> None:
        violations.append({"code": code, **details})

    if not isinstance(solution, dict):
        report("invalid_solution")
        solution = {}
    if solution.get("instance_id") != instance.instance_id:
        report("instance_id", expected=instance.instance_id, actual=solution.get("instance_id"))
    routes = solution.get("routes")
    if not isinstance(routes, dict):
        report("invalid_routes")
        routes = {}

    visits_by_task: dict[int, list[dict[str, Any]]] = defaultdict(list)
    allowed_vehicles = {str(vehicle_id) for vehicle_id in instance.vehicles}
    for vehicle_key in routes:
        if vehicle_key not in allowed_vehicles:
            report("unknown_vehicle", vehicle_id=vehicle_key)

    for vehicle_id, skills in instance.vehicles.items():
        vehicle_key = str(vehicle_id)
        route = routes.get(vehicle_key, [])
        if not isinstance(route, list):
            report("invalid_route", vehicle_id=vehicle_id)
            continue
        if not route:
            route_timing[vehicle_key] = {"used": False}
            continue
        unknown_tasks = [node for node in route if type(node) is not int or node not in instance.tasks]
        if unknown_tasks:
            report("unknown_task", vehicle_id=vehicle_id, task_ids=unknown_tasks)
            continue

        position = instance.start
        clock = 0.0
        vehicle_visits = []
        for node in route:
            task = instance.tasks[node]
            arrival = clock + _distance(position, task.position)
            clock = arrival + task.duration
            position = task.position
            visit = {"task_id": node, "vehicle_id": vehicle_id, "start": arrival, "end": clock}
            vehicle_visits.append(visit)
            visits_by_task[node].append(visit)
            if task.skill not in skills:
                report("skill", vehicle_id=vehicle_id, task_id=node, required_skill=task.skill)

        return_time = clock + _distance(position, instance.end)
        route_timing[vehicle_key] = {
            "used": True,
            "departure": 0.0,
            "return": return_time,
            "visits": vehicle_visits,
        }
        if return_time > instance.time_limit + TIME_TOLERANCE:
            report("time_limit", vehicle_id=vehicle_id, return_time=return_time, limit=instance.time_limit)

    claimed_selection = solution.get("selected_customers")
    inferred_selection = {
        customer_id for customer_id, customer in instance.customers.items()
        if any(node in visits_by_task for node in customer.tasks)
    }
    selected = set(inferred_selection)
    if "selected_customers" in solution:
        if not isinstance(claimed_selection, list):
            report("invalid_selection")
        else:
            known_selection = set()
            for customer_id in claimed_selection:
                if type(customer_id) is not int or customer_id not in instance.customers:
                    report("unknown_customer", customer_id=customer_id)
                    continue
                if customer_id in known_selection:
                    report("duplicate_customer", customer_id=customer_id)
                known_selection.add(customer_id)
            if unexpected := inferred_selection - known_selection:
                report("unselected_customer_served", customer_ids=sorted(unexpected))
            selected.update(known_selection)

    reward = 0
    for customer_id in sorted(selected):
        customer = instance.customers[customer_id]
        count = {node: len(visits_by_task.get(node, ())) for node in customer.tasks}
        if missing := [node for node, visits in count.items() if visits == 0]:
            report("missing_task", customer_id=customer_id, task_ids=missing)
        if repeated := [node for node, visits in count.items() if visits > 1]:
            report("duplicate_task", customer_id=customer_id, task_ids=repeated)
        if missing or repeated:
            continue
        for predecessor, successor in zip(customer.tasks, customer.tasks[1:]):
            first = visits_by_task[predecessor][0]
            second = visits_by_task[successor][0]
            if second["start"] + TIME_TOLERANCE < first["end"]:
                report(
                    "precedence",
                    customer_id=customer_id,
                    predecessor=predecessor,
                    successor=successor,
                    predecessor_end=first["end"],
                    successor_start=second["start"],
                )
        reward += customer.reward

    if not violations and "reward" in solution:
        claimed_reward = solution["reward"]
        if type(claimed_reward) not in (int, float) or claimed_reward != reward:
            report("reward_mismatch", expected=reward, actual=claimed_reward)

    return {
        "instance_id": instance.instance_id,
        "feasible": not violations,
        "reward": None if violations else reward,
        "selected_customer_ids": sorted(selected),
        "violations": violations,
        "route_timing": route_timing,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", required=True, type=Path, help="Raw Hanafi TXT file")
    parser.add_argument("--solution", required=True, type=Path, help="Solution JSON file")
    args = parser.parse_args()
    try:
        instance = load_instance(args.instance)
        solution = json.loads(args.solution.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    result = check_solution(instance, solution)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["feasible"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
