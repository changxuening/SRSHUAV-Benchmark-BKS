"""One 600-second primary-objective case with durable raw incumbents and original-matrix audits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"

from benchmark_data import CUTOFFS, HERE, cases, fingerprint, inputs, optimizer_api, read
from common import now, save
from formal_audit import MatrixAudit
from hexaly_list_model import extract
from run_benchmark import arc_operators, finite


def model_operators(engine):
    if engine=="list_v2":
        from hexaly_list_model_v2 import build
        return build, lambda v,d: (extract(v),None,[])
    if engine!="arc":
        raise ValueError(engine)
    from formal_arc_model import build
    _,get_point=arc_operators()
    def capture(v,data):
        point,problems=get_point(v,data)
        values={}
        for group in ("z","u","x","y","c","s","e"):
            for keys,expr in v[group].items():
                value=expr.value
                if value!=0:
                    idx=keys if isinstance(keys,tuple) else (keys,)
                    values[group+"_"+"_".join(map(str,idx))]=value
        return point,values,problems
    return build,capture


def verify_sources(protocol):
    for name,sha in protocol["sources"].items():
        if fingerprint(HERE/name)!=sha:
            raise RuntimeError("Frozen source changed: "+name)


def run_case(directory,cid):
    protocol=read(directory/"protocol.json")
    verify_sources(protocol)
    engine,budget=protocol["model"],protocol["budget_s"]
    case=cases()[cid]
    data=inputs(case)
    assert case["input_sha256"]==protocol["inputs"][cid] and budget==600
    folder=directory/"cases"/cid
    if (folder/"result.json").is_file():
        return
    matrix=MatrixAudit(case,data)
    build,get_point=model_operators(engine)
    hx=optimizer_api()
    assert hx.HxVersion.version==protocol["hexaly_version"]
    # A license refusal here occurs before an attempt and cannot consume a search budget.
    with hx.HexalyOptimizer() as opt:
        t0=time.perf_counter()
        variables=build(opt.model,data)
        assert opt.model.get_nb_objectives()==1
        opt.param.nb_threads,opt.param.seed,opt.param.time_limit=1,0,budget
        opt.param.time_between_ticks,opt.param.verbosity=1,0
        opt.param.set_gap_limit(0.)
        if (folder/"search.json").exists():
            raise RuntimeError("Interrupted search already recorded for "+cid)
        save(folder/"search.json",dict(started_at=now(),pid=os.getpid(),case_id=cid,model=engine,
             budget_s=budget,seed=opt.param.seed,nb_threads=opt.param.nb_threads,
             matrix_rows=len(matrix.rhs),matrix_variables=len(matrix.names)))
        events,seen=[],{}
        progress_at=-30.
        errors=[]
        def observe(optimizer):
            observed=time.perf_counter()-started
            native_time=int(optimizer.statistics.running_time)
            if optimizer.solution.status not in (hx.HxSolutionStatus.OPTIMAL,hx.HxSolutionStatus.FEASIBLE):
                return None
            point,values,issues=get_point(variables,data)
            key=hashlib.sha256(json.dumps([point,values,issues],separators=(",",":"),allow_nan=False).encode()).hexdigest()
            if key in seen:
                return seen[key]
            check=matrix.evaluate(point,values,issues)
            i=len(events)
            name=f"{i:04d}"
            save(folder/"candidates"/(name+".json"),dict(id=i,observed_wall_s=observed,
                 native_s=native_time,point=point,native_nonzero_variables=values,issues=issues,audit=check))
            # Include the witness at a cutoff only after the audited witness actually exists on disk.
            committed=time.perf_counter()-started
            events.append(dict(id=i,native_s=native_time,observed_s=observed,saved_s=committed,
                               raw_F1=check["raw_F1"],raw_max_violation=check["raw_max_violation"],
                               strict_1e6_pass=check["strict_1e6_pass"],std_1e5_pass=check["std_1e5_pass"]))
            seen[key]=i
            with (folder/"events.jsonl").open("a",encoding="utf-8") as stream:
                stream.write(json.dumps(events[-1],allow_nan=False)+"\n")
                stream.flush()
                os.fsync(stream.fileno())
            return i
        def tick(optimizer,event):
            nonlocal progress_at
            try:
                observe(optimizer)
                elapsed=time.perf_counter()-started
                if elapsed-progress_at>=30:
                    accepted=[e["raw_F1"] for e in events if e["std_1e5_pass"]]
                    save(folder/"progress.json",dict(at=now(),elapsed_s=elapsed,observations=len(events),
                         best_verified=max(accepted,default=None)),replace=True)
                    progress_at=elapsed
            except Exception as exc:
                errors.append(repr(exc))
                optimizer.stop()
        opt.add_callback(hx.HxCallbackType.TIME_TICKED,tick)
        started=time.perf_counter()
        opt.solve()
        solve_s=time.perf_counter()-started
        if errors:
            raise RuntimeError("Native callback: "+str(errors))
        final_id=observe(opt)
        status=opt.solution.status.name
        bound=finite(opt.solution.get_objective_bound(0))
        gap=finite(opt.solution.get_objective_gap(0)) if final_id is not None else None
        search_wall=time.perf_counter()-t0
        save(folder/"search_end.json",dict(finished_at=now(),status=status,upper_bound=bound,
             native_gap=gap,final_id=final_id,solve_s=solve_s,wall_s=search_wall))
    finish_case(directory,cid,matrix)


def finish_case(directory,cid,matrix=None):
    folder=directory/"cases"/cid
    if (folder/"result.json").exists():
        return
    protocol=read(directory/"protocol.json")
    verify_sources(protocol)
    case=cases()[cid]
    if matrix is None:
        matrix=MatrixAudit(case,inputs(case))
    end=read(folder/"search_end.json")
    ledger=folder/"events.jsonl"
    events=[json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()] if ledger.exists() else []
    final=events[end["final_id"]] if end["final_id"] is not None else None
    lp_results={}
    for e in events:
        if not e["std_1e5_pass"]:
            continue
        idx=e["id"]
        path=folder/"lp"/f"{idx:04d}.json"
        if not path.exists():
            raw=read(folder/"candidates"/f"{idx:04d}.json")
            start=time.perf_counter()
            result=matrix.polish(raw["point"])
            save(path,dict(result,seconds=time.perf_counter()-start,raw_candidate_id=idx))
        lp_results[idx]=read(path)
    snapshots={}
    for s in CUTOFFS:
        accepted=[e for e in events if e["std_1e5_pass"] and e["native_s"]<=s and e["saved_s"]<=s]
        snapshots[s]=max(accepted,key=lambda e:e["raw_F1"],default=None)
    best=snapshots[protocol["budget_s"]]
    lp=lp_results.get(best["id"],{}) if best else {}
    row=dict(case_id=cid,family=case["family"],H=case["H"],scenario=case["scenario"],model=protocol["model"],
             budget_s=protocol["budget_s"],nb_threads=1,seed=0,hexaly_version=protocol["hexaly_version"],
             status=end["status"],validated=best is not None,raw_F1=best["raw_F1"] if best else None,
             raw_max_violation=best["raw_max_violation"] if best else None,
             strict_1e6_pass=bool(best and best["strict_1e6_pass"]),std_1e5_pass=bool(best),
             scored_candidate_id=best["id"] if best else None,
             **{f"F1_{s}s":e["raw_F1"] if e else None for s,e in snapshots.items()},
             time_to_best_s=best["saved_s"] if best else None,upper_bound=end["upper_bound"],native_gap=end["native_gap"],
             solve_s=end["solve_s"],wall_s=end["wall_s"],lp_polished_F1=lp.get("F1") if lp.get("success") else None,
             abs_raw_vs_lp=lp.get("abs_diff") if lp.get("success") else None,lp_pass=lp.get("success"),
             terminal_raw_F1=final["raw_F1"] if final else None,
             terminal_raw_max_violation=final["raw_max_violation"] if final else None,
             terminal_strict_1e6_pass=bool(final and final["strict_1e6_pass"]),
             terminal_std_1e5_pass=bool(final and final["std_1e5_pass"]),
             terminal_candidate_id=end["final_id"],accepted_witnesses=len(lp_results),
             lp_verified_witnesses=sum(bool(r["success"]) for r in lp_results.values()),
             lp_total_s=sum(r["seconds"] for r in lp_results.values()))
    save(folder/"result.json",dict(row=row,snapshot_ids={s:e["id"] if e else None for s,e in snapshots.items()},
         completed_at=now(),input_sha256=case["input_sha256"],protocol_sha256=fingerprint(directory/"protocol.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("case_id")
    args=parser.parse_args()
    try:
        if (args.directory/"cases"/args.case_id/"search_end.json").exists():
            finish_case(args.directory,args.case_id)
        else:
            run_case(args.directory,args.case_id)
    except Exception as exc:
        if "no token available" in str(exc).lower() and not (args.directory/"cases"/args.case_id/"search.json").exists():
            print("NO_TOKEN_AVAILABLE",flush=True)
            raise SystemExit(75)
        raise
