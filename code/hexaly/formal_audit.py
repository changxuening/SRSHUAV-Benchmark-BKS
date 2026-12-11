"""Evaluate the original paper CPLEX matrix in physical units and polish fixed routes with HiGHS."""
import contextlib
import io
import math
import sys
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import csr_matrix, vstack

from benchmark_data import ARC, SOURCE, read
from schedule_audit import audit as physical_audit

DIAGNOSTICS = ARC / "diagnostics/feasibility"
sys.path.append(str(DIAGNOSTICS))
import audit as original

STRICT, STANDARD, LP_TOL = 1e-6, 1e-5, 1e-9


def lift(data, point):
    """The list representation determines every CPLEX arc, assignment and finishing time."""
    v = {}
    for i, selected in enumerate(point["selected"], 1):
        v[f"z_{i}"] = selected
    for k, route in enumerate(point["routes"], 1):
        v[f"u_{k}"] = int(bool(route))
        v[f"s_{k}"], v[f"e_{k}"] = point["departure"][k-1], point["returns"][k-1]
        if route:
            nodes = [data["depot_departure"], *route, data["depot_return"]]
            for a,b in zip(nodes,nodes[1:]):
                v[f"y_{a}_{b}_{k}"] = 1
        for j in route:
            v[f"x_{j}_{k}"] = 1
            processing = data["subtasks"][j-1]["processing_times"].get(str(k))
            if processing is not None:
                v[f"c_{j}_{k}"] = point["starts"][j-1] + processing
    return v


class MatrixAudit:
    def __init__(self, case, data):
        self.data = data
        with contextlib.redirect_stdout(io.StringIO()):
            scope,_ = original.original_code(read(SOURCE/"protocol.json"))
            src,_ = original.original_input(case,data,scope)
            problem = original.original_problem(scope,src,case,None)
        try:
            con, var = problem.linear_constraints, problem.variables
            self.names, self.row_names = var.get_names(), con.get_names()
            self.index = {name:i for i,name in enumerate(self.names)}
            self.lo, self.hi = np.array(var.get_lower_bounds()), np.array(var.get_upper_bounds())
            self.binary = np.array([k=="B" for k in var.get_types()])
            assert all(k in ("C","B") for k in var.get_types()) and not problem.quadratic_constraints.get_num()
            self.obj = np.array(problem.objective.get_linear())
            self.offset = problem.objective.get_offset()
            assert problem.objective.get_sense()==problem.objective.sense.maximize
            rows = con.get_rows()
            ends, inds, vals = [0], [], []
            for row in rows:
                inds.extend(row.ind)
                vals.extend(row.val)
                ends.append(len(inds))
            self.A = csr_matrix((vals,inds,ends),shape=(len(rows),len(self.names)))
            self.abs_A=abs(self.A)
            self.rhs, self.sense = np.array(con.get_rhs()),np.array(list(con.get_senses()))
            assert set(self.sense)<=set("LGE")
            self.sign=np.where(self.sense=="G",-1.,1.)
        finally:
            problem.end()

    def vector(self, values):
        x = np.zeros(len(self.names))
        for name,value in values.items():
            x[self.index[name]] = value
        return x

    def evaluate(self, point, native_values=None, issues=()):
        physical=physical_audit(self.data,point)
        logic=[*physical["logic_errors"],*issues]
        # Valid list indices/compatibility are native invariants. A partial target is
        # evaluated against the full original matrix even when it fails integrality logic.
        values=lift(self.data,point) if native_values is None else native_values
        x=self.vector(values)
        if not np.isfinite(x).all() or not math.isfinite(point["native_F1"]):
            raise ValueError("Nonfinite native solution")
        bound=np.maximum(0.,np.maximum(self.lo-x,x-self.hi))
        integer=np.max(np.abs(x[self.binary]-np.rint(x[self.binary])),initial=0.)
        if integer:
            logic.append("nonintegral discrete decisions")
        # Fast screen, with a conservative forward-error enclosure. Re-evaluate the
        # possible maximizers using compensated summation in the original row units.
        residual=self.A@x-self.rhs
        signed=np.where(self.sense=="E",np.abs(residual),self.sign*residual)
        errors=(np.diff(self.A.indptr)+3)*np.finfo(float).eps*(self.abs_A@np.abs(x)+np.abs(self.rhs))*4
        base=max(0.,float(bound.max()),float(np.max(signed-errors,initial=0.)))
        largest, row_name=0.,None
        for i in np.flatnonzero((signed+errors>=base)&(signed+errors>0.)):
            a,b=self.A.indptr[i:i+2]
            val=math.fsum([-self.rhs[i],*(self.A.data[t]*x[self.A.indices[t]] for t in range(a,b))])
            excess=abs(val) if self.sense[i]=="E" else val*self.sign[i]
            if excess>largest:
                largest,row_name=float(excess),self.row_names[i]
        wb=int(np.argmax(bound))
        if bound[wb]>largest:
            largest,row_name=float(bound[wb]),self.names[wb]
        objective=math.fsum([self.offset,*(self.obj[i]*x[i] for i in np.flatnonzero(self.obj))])
        discrepancy=abs(objective-point["native_F1"])
        maximum=max(largest,physical["raw_max_violation"] or 0.,discrepancy,float(integer))
        return dict(raw_F1=point["native_F1"],recomputed_F1=objective,raw_max_violation=maximum,
                    matrix_max_violation=largest,matrix_worst_row=row_name,
                    physical_max_violation=physical["raw_max_violation"],objective_discrepancy=discrepancy,
                    logical_errors=logic,strict_1e6_pass=not logic and maximum<=STRICT,
                    std_1e5_pass=not logic and maximum<=STANDARD,matrix_rows=len(self.rhs),
                    variable_bounds=len(x))

    def polish(self, point):
        values=lift(self.data,point)
        x=self.vector(values)
        x[~self.binary]=0.
        free=[]
        for k,route in enumerate(point["routes"],1):
            if route:
                free.extend((self.index[f"s_{k}"],self.index[f"e_{k}"]))
                free.extend(self.index[f"c_{j}_{k}"] for j in route)
        free=np.array(free,dtype=int)
        a=self.A[:,free].tocsr()
        rhs=self.rhs-self.A@x
        # Inactive rows are constants after substitution. Check those too.
        variable=np.diff(a.indptr)>0
        residue=np.where(self.sense=="E",np.abs(rhs),-self.sign*rhs)
        fixed_violation=float(np.max(residue[~variable],initial=0.))
        if fixed_violation>LP_TOL:
            return dict(success=False,status="fixed structure violates a constant CPLEX row",fixed_violation=fixed_violation)
        eq=variable&(self.sense=="E")
        le=variable&(self.sense=="L")
        ge=variable&(self.sense=="G")
        if len(free):
            obj=-self.obj[free]
            bounds=list(zip(self.lo[free],self.hi[free]))
            aub=vstack((a[le],-a[ge]),format="csr")
            bub=np.concatenate((rhs[le],-rhs[ge]))
        else:
            # Still call HiGHS for an empty route, using a fixed dummy variable.
            obj,bounds,aub,bub=[0.],[(0.,0.)],None,None
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options.*")
            sol=linprog(obj,A_ub=aub,b_ub=bub,A_eq=a[eq] if eq.any() else None,
                        b_eq=rhs[eq] if eq.any() else None,bounds=bounds,method="highs-ds",
                        options={"threads":1,"primal_feasibility_tolerance":LP_TOL,"dual_feasibility_tolerance":LP_TOL})
        if not sol.success:
            return dict(success=False,status=sol.message,fixed_violation=fixed_violation)
        if len(free):
            x[free]=sol.x
        polished=dict(selected=point["selected"],routes=point["routes"],starts=[0.]*len(point["starts"]),
                      departure=[],returns=[])
        for k,route in enumerate(point["routes"],1):
            polished["departure"].append(float(x[self.index[f"s_{k}"]]))
            polished["returns"].append(float(x[self.index[f"e_{k}"]]))
            for j in route:
                p=self.data["subtasks"][j-1]["processing_times"][str(k)]
                polished["starts"][j-1]=float(x[self.index[f"c_{j}_{k}"]]-p)
        polished["native_F1"]=float(math.fsum([self.offset,*(self.obj[i]*x[i] for i in np.flatnonzero(self.obj))]))
        check=self.evaluate(polished,{self.names[i]:x[i] for i in np.flatnonzero(x)})
        return dict(success=check["strict_1e6_pass"],status=sol.message,F1=polished["native_F1"],
                    raw_max_violation=check["raw_max_violation"],point=polished,
                    abs_diff=abs(point["native_F1"]-polished["native_F1"]),fixed_violation=fixed_violation)
