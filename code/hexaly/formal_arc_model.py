"""Binary arc formulation of Eqs. (1)-(26) for Hexaly Optimizer."""

EPSILON = 1e-6


def require_at_least(model, lhs, rhs):
    """Express a continuous inequality as a scaled slack against zero."""
    # In Hexaly 15.0 a direct comparison of two times around 1000 can accept
    # a shortage of about 0.002 s. At zero the measured threshold is 2e-6.
    # Scaling the slack by 1000 leaves about 2e-9 in the original units.
    model.constraint(1000.0 * (lhs - rhs) >= 0.0)


def input_index(data):
    targets = {r['id']: r for r in data['targets']}
    uavs = {r['id']: r for r in data['uavs']}
    jobs = {r['id']: r for r in data['subtasks']}
    assert sorted(uavs) == list(range(1, len(uavs) + 1))
    assert all(p > 0 for j in jobs.values() for p in j['processing_times'].values())
    assert all(jobs[edge['predecessor']]['target'] == jobs[edge['successor']]['target']
               for edge in data['precedence']), 'This pilot requires within-composite-task temporal relations.'
    compatible = {k: [j for j in jobs if str(k) in jobs[j]['processing_times']] for k in uavs}
    origin, sink = data['depot_departure'], data['depot_return']
    arcs = {k: ([(origin, j) for j in compatible[k]]
                + [(j, q) for j in compatible[k] for q in compatible[k] if j != q]
                + [(j, sink) for j in compatible[k]]) for k in uavs}
    return targets, uavs, jobs, compatible, arcs


def build(model, data, retained_primary=None):
    targets, uavs, jobs, compatible, arcs = input_index(data)
    H, origin, sink = data['horizon'], data['depot_departure'], data['depot_return']
    M = H + max(data['travel_times'][k-1][a][b] for k in uavs for a, b in arcs[k]) + max(
        p for j in jobs.values() for p in j['processing_times'].values())
    z = {t: model.bool() for t in targets}
    u = {k: model.bool() for k in uavs}
    x = {(j, k): model.bool() for k in uavs for j in compatible[k]}
    y = {(a, b, k): model.bool() for k in uavs for a, b in arcs[k]}
    c = {(j, k): model.float(0, H) for j, k in x}
    s = {k: model.float(0, H) for k in uavs}
    e = {k: model.float(0, H) for k in uavs}
    C = {j: model.sum([c[j, k] for k in uavs if (j, k) in c]) for j in jobs}
    P = {j: model.sum([jobs[j]['processing_times'][str(k)] * x[j, k]
                       for k in uavs if (j, k) in x]) for j in jobs}
    for j in jobs:
        model.constraint(model.sum([x[j, k] for k in uavs if (j, k) in x]) == z[jobs[j]['target']])
    for k in uavs:
        model.constraint(model.sum([x[j, k] for j in compatible[k]]) >= u[k])
        model.constraint(model.sum([y[origin, j, k] for j in compatible[k]]) == u[k])
        model.constraint(model.sum([y[j, sink, k] for j in compatible[k]]) == u[k])
        require_at_least(model, H * u[k], s[k])
        require_at_least(model, H * u[k], e[k])
        require_at_least(model, e[k], s[k])
        for j in compatible[k]:
            model.constraint(x[j, k] <= u[k])
            require_at_least(model, H * x[j, k], c[j, k])
            model.constraint(model.sum([y[a, b, k] for a, b in arcs[k] if b == j]) == x[j, k])
            model.constraint(model.sum([y[a, b, k] for a, b in arcs[k] if a == j]) == x[j, k])
        for a, b in arcs[k]:
            travel = data['travel_times'][k-1][a][b]
            previous_time = s[k] if a == origin else c[a, k]
            if b == sink:
                next_time, service = e[k], 0.0
            else:
                next_time, service = c[b, k], jobs[b]['processing_times'][str(k)]
            require_at_least(model, next_time, previous_time + travel + service - M*(1-y[a, b, k]))
        flight = model.sum([data['travel_times'][k-1][a][b] * y[a, b, k] for a, b in arcs[k]])
        processing = model.sum([jobs[j]['processing_times'][str(k)] * x[j, k] for j in compatible[k]])
        require_at_least(model, uavs[k]['endurance'] * u[k], flight + processing)
    for edge in data['precedence']:
        a, b = edge['predecessor'], edge['successor']
        start_b = C[b] - P[b]
        require_at_least(model, start_b, C[a])
        if edge.get('max_lag') is not None:
            require_at_least(model, edge['max_lag'], start_b - C[a])
    primary = model.sum([targets[t]['reward'] * z[t] for t in targets]) - model.sum([
        uavs[k]['cost']*(e[k]-s[k]) for k in uavs])
    secondary = model.sum(list(s.values()))
    if retained_primary is None:
        model.maximize(primary)
    else:
        require_at_least(model, primary, retained_primary - EPSILON)
        model.minimize(secondary)
    model.close()
    return {'u': u, 'c': c, 'z': z, 'x': x, 'y': y, 'C': C, 's': s, 'e': e, 'primary': primary,
            'secondary': secondary, 'big_m': M}
