"""Bounded six-case selection experiment. Capture unmodified native points before any timing LP."""
import time
from pathlib import Path

from run_benchmark import arc_operators, finite
from benchmark_data import HERE, SMOKE, cases, inputs, optimizer_api, read, write_json, fingerprint
from common import now
from hexaly_list_model import build as list_v1, extract
from schedule_audit import audit

DIRECTORY = HERE / "runs/selection_20261206"


def collect(case, mode):
    path = DIRECTORY / mode / (case["case_id"] + ".json")
    if path.exists():
        return
    hx, data = optimizer_api(), inputs(case)
    if mode == "arc":
        build, get_point = arc_operators()
    else:
        if mode == "list_v2":
            from hexaly_list_model_v2 import build
        else:
            build = list_v1
        get_point = lambda variables, data: (extract(variables), [])
    with hx.HexalyOptimizer() as opt:
        m = opt.model
        v = build(m, data)
        if mode in ("diag_a", "diag_b"):
            m.open()
            for i, z in enumerate(v["z"]):
                m.constraint(z == int(i == 0))
            if mode == "diag_a":
                fixed = {2: [0], 7: [1, 2]}
                for k, route in enumerate(v["route"], 1):
                    seq = fixed.get(k, [])
                    m.constraint(m.count(route) == len(seq))
                    for pos, j in enumerate(seq):
                        m.constraint(route[pos] == j)
            m.close()
            for i, z in enumerate(v["z"]):
                z.value = int(i == 0)
            if mode == "diag_a":
                for k, seq in fixed.items():
                    v["route"][k-1].value.add_all(seq)
        opt.param.nb_threads, opt.param.seed, opt.param.time_limit = 1, 0, 60
        opt.param.time_between_ticks, opt.param.verbosity = 1, 0
        opt.param.set_gap_limit(0.)
        samples, previous = [], None
        def capture(optimizer, event=None):
            nonlocal previous
            wall = time.perf_counter()-start
            if optimizer.solution.status not in (hx.HxSolutionStatus.FEASIBLE,hx.HxSolutionStatus.OPTIMAL):
                return None
            point, extra = get_point(v, data)
            if event is not None and point == previous:
                return None
            previous = point
            a = audit(data,point)
            checks = list(a["logic_errors"]) + list(extra)
            maximum = a["raw_max_violation"]
            record = dict(t=int(optimizer.statistics.running_time),wall_s=wall,point=point,
                          F1=a["F1"],raw_max_violation=maximum,logic_errors=checks,
                          strict_1e6_pass=not checks and maximum is not None and maximum<=1e-6,
                          std_1e5_pass=not checks and maximum is not None and maximum<=1e-5)
            if event is not None or not samples or samples[-1]["point"] != point:
                samples.append(record)
            return record
        opt.add_callback(hx.HxCallbackType.TIME_TICKED,capture)
        t0=now()
        start=time.perf_counter()
        opt.solve()
        elapsed=time.perf_counter()-start
        final=capture(opt)
        status=opt.solution.status.name
        bound=finite(opt.solution.get_objective_bound(0))
        gap=finite(opt.solution.get_objective_gap(0)) if final else None
        version=hx.HxVersion.version
    write_json(path,dict(case_id=case["case_id"],mode=mode,started_at=t0,finished_at=now(),
                         input_sha256=case["input_sha256"],nb_threads=1,seed=0,budget_s=60,
                         hexaly_version=version,solve_s=elapsed,status=status,upper_bound=bound,
                         native_gap=gap,samples=samples,final=final))
    print(now(),mode,case["case_id"],status, final and final["F1"], flush=True)


if __name__=="__main__":
    import sys
    idx=cases()
    for mode in sys.argv[1:]:
        ids = [SMOKE[1]] if mode.startswith("diag_") else (SMOKE[:2] if mode=="arc" else SMOKE)
        for cid in ids:
            collect(idx[cid],mode)
