"""Native list formulation of the UAV benchmark, with a single net-benefit objective."""


def at_least(lhs, rhs):
    # Center the continuous row at zero. The scale does not alter its feasible set.
    return 1000.0 * (lhs - rhs) >= 0.0


def build(m, data):
    jobs, fleet, targets = data["subtasks"], data["uavs"], data["targets"]
    n, horizon = len(jobs), float(data["horizon"])
    assert [j["id"] for j in jobs] == list(range(1, n + 1))
    assert [k["id"] for k in fleet] == list(range(1, len(fleet) + 1))
    assert [i["id"] for i in targets] == list(range(1, len(targets) + 1))
    z = [m.bool() for _ in targets]
    route = [m.list(n) for _ in fleet]
    start = [m.float(0., horizon) for _ in jobs]
    dep = [m.float(0., horizon) for _ in fleet]
    ret = [m.float(0., horizon) for _ in fleet]
    starts = m.array(start)
    m.constraint(m.disjoint(route))
    durations = []
    for j, job in enumerate(jobs):
        assigned, services = [], []
        for k, seq in enumerate(route):
            member = m.contains(seq, j)
            service = job["processing_times"].get(str(k + 1))
            if service is None:
                m.constraint(m.not_(member))
            else:
                assigned.append(member)
                services.append(service * member)
        selected = z[job["target"] - 1]
        m.constraint(m.sum(assigned) == selected)
        m.constraint(m.iif(selected, True, 1000.0 * start[j] == 0.0))
        durations.append(m.sum(services))

    origin, sink = data["depot_departure"], data["depot_return"]
    for k, seq in enumerate(route):
        length = m.count(seq)
        active = length > 0
        travel = data["travel_times"][k]
        service = m.array([j["processing_times"].get(str(k + 1), 0.) for j in jobs])
        outbound = m.array([travel[origin][j["id"]] for j in jobs])
        inbound = m.array([travel[j["id"]][sink] for j in jobs])
        between = m.array([m.array([travel[a["id"]][b["id"]] for b in jobs]) for a in jobs])
        adj = m.range(0, m.max(0, length - 1))
        first, last = seq[0], seq[length - 1]
        flight = m.iif(active, outbound[first] + inbound[last] +
                       m.sum(adj, m.lambda_function(lambda i: m.at(between, seq[i], seq[i + 1]))), 0.)
        processing = m.sum(seq, m.lambda_function(lambda j: service[j]))
        m.constraint(at_least(fleet[k]["endurance"], flight + processing))
        m.constraint(m.iif(active, at_least(ret[k], dep[k]),
                           m.and_(1000.0 * dep[k] == 0., 1000.0 * ret[k] == 0.)))
        m.constraint(m.iif(active, at_least(starts[first], dep[k] + outbound[first]), True))
        def consecutive(i):
            a, b = seq[i], seq[i + 1]
            return at_least(starts[b], starts[a] + service[a] + m.at(between, a, b))
        m.constraint(m.and_(adj, m.lambda_function(consecutive)))
        m.constraint(m.iif(active, at_least(ret[k], starts[last] + service[last] + inbound[last]), True))

    for edge in data["precedence"]:
        a, b = edge["predecessor"] - 1, edge["successor"] - 1
        assert jobs[a]["target"] == jobs[b]["target"]
        selected = z[jobs[a]["target"] - 1]
        lag = start[b] - (start[a] + durations[a])
        m.constraint(m.iif(selected, at_least(lag, 0.), True))
        if edge["max_lag"] is not None:
            m.constraint(m.iif(selected, at_least(edge["max_lag"], lag), True))
    primary = m.sum(t["reward"] * z[i] for i, t in enumerate(targets)) - m.sum(
        u["cost"] * (ret[k] - dep[k]) for k, u in enumerate(fleet))
    m.maximize(primary)
    m.close()
    return dict(z=z, route=route, start=start, dep=dep, ret=ret, primary=primary)


def extract(v):
    """Preserve all native continuous decisions and the list order; archive uses 1-based task IDs."""
    return dict(selected=[int(x.value) for x in v["z"]],
                routes=[[int(j) + 1 for j in x.value] for x in v["route"]],
                starts=[float(x.value) for x in v["start"]], departure=[float(x.value) for x in v["dep"]],
                returns=[float(x.value) for x in v["ret"]], native_F1=float(v["primary"].value))
