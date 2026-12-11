"""Encode complete mvTOPpc routes for admission to a PAMM population."""

from collections import deque
from collections.abc import Mapping, Sequence


def encode_routes(routes, data):
    """Return T, A and P that project to the given original-ID vehicle routes.

    Supply one route per vehicle, including empty routes for idle vehicles.
    Vehicle keys may be original integer IDs or their exported JSON strings.
    Pass the result through PAMM's evaluator to check route times and precedence.
    """
    if not isinstance(routes, Mapping):
        raise ValueError("Expected vehicle routes keyed by vehicle ID")

    vehicle_ids = data["vehicle_ids"]
    vehicle_index = {str(vehicle): k for k, vehicle in enumerate(vehicle_ids)}
    task_ids = data["task_node_ids"]
    task_index = {task: index for index, task in enumerate(task_ids)}
    vehicle_routes = [None] * len(vehicle_ids)
    assigned = [0] * len(task_ids)
    capability = data["matrix_task_uav_feasible"]

    for vehicle, route in routes.items():
        index = vehicle_index.get(str(vehicle)) if type(vehicle) in (int, str) else None
        if index is None or vehicle_routes[index] is not None:
            raise ValueError(f"Unknown or repeated vehicle ID: {vehicle!r}")
        if not isinstance(route, Sequence) or isinstance(route, (str, bytes, bytearray)):
            raise ValueError(f"Expected a task sequence for vehicle {vehicle}")
        path = []
        for node in route:
            task = task_index.get(node) if type(node) is int else None
            if task is None or assigned[task]:
                raise ValueError(f"Unknown or repeated task node: {node!r}")
            if not capability[task, index]:
                raise ValueError(f"Vehicle {vehicle} lacks the skill for task {node}")
            assigned[task] = index + 1
            path.append(task)
        vehicle_routes[index] = path

    if any(route is None for route in vehicle_routes):
        raise ValueError("Supply a route for every vehicle, including idle vehicles")

    selection = []
    active = []
    selected_chains = []
    for customer, chain in zip(data["customer_ids"], data["target_task_chains"]):
        count = sum(assigned[task] != 0 for task in chain)
        if 0 < count < len(chain):
            raise ValueError(f"Incomplete task chain for customer {customer}")
        selection.append(int(count > 0))
        if count:
            active.extend(chain)
            selected_chains.append(chain)

    # A follows customer-chain order. P interleaves the same tasks under both
    # the chain precedence and the actual vehicle orders.
    assignment = [assigned[task] for task in active]
    successors = [[] for _ in task_ids]
    indegrees = [0] * len(task_ids)
    for sequence in vehicle_routes + selected_chains:
        for before, after in zip(sequence, sequence[1:]):
            successors[before].append(after)
            indegrees[after] += 1

    owner = data["task_to_target"]
    ready = deque(task for task in active if indegrees[task] == 0)
    priorities = []
    while ready:
        task = ready.popleft()
        priorities.append(owner[task] + 1)
        for after in successors[task]:
            indegrees[after] -= 1
            if indegrees[after] == 0:
                ready.append(after)

    if len(priorities) != len(active):
        raise ValueError("Vehicle orders and customer precedence form a cycle")

    return selection, assignment, priorities
