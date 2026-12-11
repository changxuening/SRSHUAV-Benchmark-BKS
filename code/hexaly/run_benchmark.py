import math
import sys

def arc_operators():
    import formal_arc_model as arc
    import worker
    def raw(v, data):
        values, issues = worker.solution_values(data,v)
        ass = values["assignment"]
        starts = [values["completion"][j["id"]] - (j["processing_times"][str(ass[j["id"]])] if j["id"] in ass else 0.)
                  for j in data["subtasks"]]
        return dict(selected=list(values["selection"].values()), routes=list(values["routes"].values()), starts=starts,
                    departure=list(values["departure"].values()), returns=list(values["return"].values()),
                    native_F1=float(v["primary"].value)), issues
    return arc.build, raw

def finite(value):
    return float(value) if math.isfinite(value) and abs(value) < sys.float_info.max else None
