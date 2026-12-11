from stop_policy import EPS1 as EPS


def analytical_upper_bound(case, instance):
    targets = []
    for target in instance["targets"]:
        subtask_costs = []
        for task_id in target["subtasks"]:
            eligible = []
            task = instance["subtasks"][task_id-1]
            for uid, service in task["processing_times"].items():
                k = instance["uavs"][int(uid)-1]
                travel = instance["travel_times"][int(uid)-1]
                round_trip = travel[0][task_id] + travel[task_id][instance["depot_return"]]
                if round_trip + service <= min(k["endurance"], instance["horizon"]) + EPS:
                    eligible.append((k["cost"] * service, k["cost"] * round_trip))
            if not eligible:
                break
            subtask_costs.append((min(a for a, _ in eligible), min(b for _, b in eligible)))
        if len(subtask_costs) == len(target["subtasks"]):
            direct_flight = max(b for _, b in subtask_costs)
            net_reward = max(0.0, target["reward"] - sum(a for a, _ in subtask_costs))
            targets.append((direct_flight, net_reward))
    cumulative, candidates = 0.0, []
    for flight, net in sorted(targets):
        cumulative += net
        candidates.append(cumulative - flight)
    largest = max(candidates, default=None)
    return {"case_id": case["id"], "family": case["family"],
            "individually_impossible_targets": len(instance["targets"]) - len(targets),
            "upper_F1_nonempty": largest, "upper_F1": max(0.0, largest or 0.0), "lower_F2": 0.0}
