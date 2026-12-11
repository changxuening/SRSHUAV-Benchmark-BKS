"""Convert the public mvTOPpc instance to PAMM's canonical T/A/P indices."""

import numpy as np


def build_search_data(instance):
    customer_ids = tuple(sorted(instance.customers))
    vehicle_ids = tuple(sorted(instance.vehicles))
    customers = [instance.customers[id_] for id_ in customer_ids]
    task_nodes = tuple(node for customer in customers for node in customer.tasks)
    task_rows = [instance.tasks[node] for node in task_nodes]
    node_map = (0, *task_nodes, instance.end_node)
    travel = np.asarray([
        [instance.travel_time(a, b) for b in node_map] for a in node_map
    ])
    durations = [task.duration for task in task_rows]
    capability = np.asarray([
        [task.skill in instance.vehicles[vehicle] for vehicle in vehicle_ids]
        for task in task_rows
    ], dtype=bool).reshape(len(task_rows), len(vehicle_ids))
    target_x, target_y = zip(*(instance.tasks[c.tasks[0]].position for c in customers)) if customers else ((), ())
    target_keys = tuple(tuple(range(sum(len(c.tasks) for c in customers[:i]),
                                    sum(len(c.tasks) for c in customers[:i + 1])))
                        for i in range(len(customers)))
    return {
        "instance_name": instance.instance_id,
        "target_rewards": tuple(c.reward for c in customers),
        "target_task_chains": target_keys,
        "target_x": target_x,
        "target_y": target_y,
        "base_x": instance.start[0],
        "base_y": instance.start[1],
        "vehicle_count": len(vehicle_ids),
        "uav_speeds": [1.0] * len(vehicle_ids),
        "max_flight_times": [instance.time_limit] * len(vehicle_ids),
        "route_limit": instance.time_limit,
        "task_to_target": tuple(i for i, c in enumerate(customers) for _ in c.tasks),
        "service_durations": durations,
        "matrix_proce_time": np.broadcast_to(np.asarray(durations).reshape(-1, 1), capability.shape),
        "matrix_task_uav_feasible": capability,
        "task_node_ids": task_nodes,
        "customer_ids": customer_ids,
        "vehicle_ids": vehicle_ids,
        "travel": travel.tolist(),
        "flight_time_matrix": np.broadcast_to(travel, (len(vehicle_ids), *travel.shape)),
        "end_node": len(task_nodes) + 1,
    }


def export_solution(chrom, decoded, data):
    """Convert search indices into public instance node, customer and vehicle IDs."""
    if not decoded["is_feasible"]:
        raise ValueError("A feasible decoded chromosome is required to export routes.")
    T, A, P = chrom
    paths = decoded["schedule_details"]["uav_paths"]
    nodes = data["task_node_ids"]
    return {
        "instance_id": data["instance_name"],
        "routes": {str(data["vehicle_ids"][k]): [nodes[task] for task in route]
                   for k, route in paths.items()},
        "selected_customers": [customer for customer, flag in zip(data["customer_ids"], T) if flag],
        "reward": sum(reward for reward, flag in zip(data["target_rewards"], T) if flag),
        "chromosome": {"T": list(T), "A": list(A), "P": list(P)},
    }
