"""Decode an occurrence-based chromosome into an mvTOPpc schedule without waiting."""

from collections import Counter

TIME_TOLERANCE = 1e-9


def _structural_failure(violation, detail):
    return {
        "is_feasible": False,
        "violation": {"type": violation, "detail": detail, "value": 1.0},
        "schedule_details": None,
    }


def translate_encoding(encoding, data, flight_time_matrix=None, H=None):
    """Project P to vehicle routes, fix arrival/service times, then test precedence."""
    selection, assignment, priorities = encoding
    chains = data["target_task_chains"]
    if len(selection) != len(chains) or any(flag not in (0, 1) for flag in selection):
        return _structural_failure("ENCODING", "T must consist of one binary flag per customer.")
    required_counts = {i: len(chain) for i, chain in enumerate(chains, start=1) if selection[i - 1]}
    if Counter(priorities) != required_counts:
        return _structural_failure("ENCODING", "P must contain each selected customer's full task chain.")
    active = [task for chain, flag in zip(chains, selection) if flag for task in chain]
    if len(assignment) != len(active):
        return _structural_failure("ENCODING", "A must assign exactly one vehicle to each selected task.")

    num_vehicles = data["vehicle_count"]
    capability = data["matrix_task_uav_feasible"]
    assigned = {}
    for task, vehicle in zip(active, assignment):
        if not 1 <= vehicle <= num_vehicles:
            return _structural_failure("ENCODING", f"Invalid vehicle index {vehicle}.")
        k = vehicle - 1
        if not capability[task, k]:
            return _structural_failure("CAPABILITY", f"Vehicle {vehicle} cannot serve task index {task}.")
        assigned[task] = k

    routes = {k: [] for k in range(num_vehicles)}
    occurrences = [0] * len(chains)
    for customer in priorities:
        i = customer - 1
        task = chains[i][occurrences[i]]
        occurrences[i] += 1
        routes[assigned[task]].append(task)

    route_limit = data["route_limit"]
    end = data["end_node"]
    travel = data["travel"]
    durations = data["service_durations"]
    start_times = [-1.0] * len(durations)
    finish_times = [-1.0] * len(durations)
    departures = {}
    returns = {}
    violations = []

    for k, route in routes.items():
        if not route:
            continue
        clock = 0.0
        previous_node = 0
        departures[k + 1] = clock
        for task in route:
            node = task + 1
            clock += travel[previous_node][node]
            start_times[task] = clock
            clock += durations[task]
            finish_times[task] = clock
            previous_node = node
        return_time = clock + travel[previous_node][end]
        returns[k + 1] = {"return_time": return_time}
        excess = return_time - route_limit
        if excess > TIME_TOLERANCE:
            violations.append(("ROUTE_LIMIT", excess, {"vehicle": k + 1, "return_time": return_time}))

    for chain, flag in zip(chains, selection):
        if not flag:
            continue
        for before, after in zip(chain, chain[1:]):
            shortfall = finish_times[before] - start_times[after]
            if shortfall > TIME_TOLERANCE:
                violations.append(("PRECEDENCE", shortfall, {"before": before, "after": after}))

    violation = None
    if violations:
        kind, value, detail = max(violations, key=lambda v: v[1])
        violation = {
            "type": kind,
            "detail": detail,
            "value": sum(v[1] for v in violations),
            "maximum": value,
            "count": len(violations),
        }

    return {
        "is_feasible": violation is None,
        "violation": violation,
        "schedule_details": {
            "task_start_times": start_times,
            "task_completion_times": finish_times,
            "task_arrival_times": start_times,
            "uav_paths": routes,
            "uav_missions": routes,
            "uav_departure_times": departures,
            "uav_return_info": returns,
        },
    }
