"""Independent physical checks on the list solver's unmodified binary64 witness."""

import math

TOL = 1e-6


def audit(data, point):
    jobs, fleet, targets = data["subtasks"], data["uavs"], data["targets"]
    z, routes, starts = point["selected"], point["routes"], point["starts"]
    dep, ret, native = point["departure"], point["returns"], point["native_F1"]
    if ([len(z), len(routes), len(starts), len(dep), len(ret)] !=
            [len(targets), len(fleet), len(jobs), len(fleet), len(fleet)] or
            not all(math.isfinite(x) for x in [*starts, *dep, *ret, native])):
        return dict(validated=False, raw_max_violation=None, F1=None, logic_errors=["shape or nonfinite"], violations=[])
    logic, assignment, failures = [], {}, []
    largest = 0.
    def check(row, key, residual):
        nonlocal largest
        largest = max(largest, residual)
        if residual > TOL:
            failures.append(dict(row=row, index=key, residual=residual))
    if any(x not in (0, 1) for x in z):
        logic.append("nonbinary target")
    for k, path in enumerate(routes):
        for j in path:
            if not isinstance(j, int) or not 1 <= j <= len(jobs) or j in assignment:
                logic.append(f"invalid or repeated subtask {j}")
                continue
            assignment[j] = k
            if str(k + 1) not in jobs[j - 1]["processing_times"]:
                logic.append(f"incompatible assignment {j}/{k+1}")
    for j, job in enumerate(jobs, 1):
        if (j in assignment) != bool(z[job["target"] - 1]):
            logic.append(f"all-or-nothing assignment {j}")
        check("start domain", j, max(-starts[j-1], starts[j-1]-data["horizon"]))
        if j not in assignment:
            check("inactive start", j, abs(starts[j-1]))
    primary = math.fsum([*(t["reward"] * v for t, v in zip(targets, z)),
                         *(-u["cost"] * (ret[k] - dep[k]) for k, u in enumerate(fleet))])
    check("objective agreement", "F1", abs(primary - native))
    if not logic:
        completion = {j: math.fsum([starts[j-1], jobs[j-1]["processing_times"][str(k+1)]])
                      for j, k in assignment.items()}
        for k, path in enumerate(routes):
            check("UAV domain", k+1, max(-dep[k], -ret[k], dep[k]-data["horizon"], ret[k]-data["horizon"]))
            check("return after departure", k+1, dep[k]-ret[k])
            if not path:
                check("inactive UAV", k+1, max(abs(dep[k]), abs(ret[k])))
                continue
            loads = []
            prev, clock = data["depot_departure"], dep[k]
            travel = data["travel_times"][k]
            for j in path:
                leg = travel[prev][j]
                check("route start / succession", [k+1,prev,j], math.fsum([clock,leg,-starts[j-1]]))
                loads.extend((leg, jobs[j-1]["processing_times"][str(k+1)]))
                prev, clock = j, completion[j]
            leg = travel[prev][data["depot_return"]]
            check("return flight", k+1, math.fsum([clock, leg, -ret[k]]))
            check("Eq.15 flight + processing", k+1, math.fsum([*loads, leg, -fleet[k]["endurance"]]))
        for edge in data["precedence"]:
            a, b = edge["predecessor"], edge["successor"]
            if a in assignment:
                lag = starts[b-1] - completion[a]
                check("precedence", [a,b], -lag)
                if edge["max_lag"] is not None:
                    check("maximum lag", [a,b], lag - edge["max_lag"])
    return dict(validated=not logic and largest <= TOL, raw_max_violation=largest, F1=primary,
                logic_errors=logic, violations=failures)
