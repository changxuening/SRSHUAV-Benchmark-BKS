"""Evaluate frozen stopping rules on online and offline incumbent records."""

from math import isfinite


CAP = 200
EARLIEST = 160
PATIENCE = 60
EPS1 = 1e-6 + 1e-9
EPS2 = 1e-6 + 1e-9


def instance_size(instance):
    size = {"locations": len(instance["targets"]), "subtasks": len(instance["subtasks"]),
            "uavs": len(instance["uavs"])}
    return dict(size, small=size["locations"] <= 4 and size["subtasks"] <= 12 and size["uavs"] <= 5)


class StopPolicy:
    def __init__(self, arm, small, upper=None):
        self.arm = arm
        self.small = small
        self.upper = upper
        self.anomalies = []

    def disable_certificate(self, generation, detail):
        if not self.anomalies:
            self.anomalies.append({"generation": generation, "detail": detail})

    def check(self, generation, last_improvement, objectives):
        certificate = False
        if self.arm in ("B", "C") and not self.anomalies:
            if self.upper is None or not isfinite(self.upper) or self.upper < 0:
                self.disable_certificate(generation, "Analytical upper bound is missing or invalid")
            elif objectives is not None:
                primary, secondary = objectives
                if not (isfinite(primary) and isfinite(secondary)):
                    self.disable_certificate(generation, "Schedule audit returned nonfinite objectives")
                elif primary - self.upper > EPS1 or secondary < -EPS2:
                    self.disable_certificate(generation, f"U={self.upper!r}, F1={primary!r}, F2={secondary!r}")
                else:
                    certificate = self.upper - primary <= EPS1 and secondary <= EPS2
        stall = (self.arm in ("C", "stall_only") and self.small and generation >= EARLIEST
                 and last_improvement is not None and generation - last_improvement >= PATIENCE)
        # Cap wins only on the last generation: neither condition saves any search there.
        reason = ("cap" if generation == CAP else "certificate" if certificate
                  else "stagnation" if stall else None)
        return reason, certificate, stall


def replay(arm, small, upper, boundaries, updates):
    """Inspect only the incumbent in force at each completed boundary."""
    policy = StopPolicy(arm, small, upper)
    for boundary in boundaries:
        gen = boundary["generation"]
        index = boundary["incumbent_index"]
        event = updates[index] if index is not None else None
        objectives = None
        if event is not None:
            metrics = event["audit"]
            if not metrics.get("verified") and arm in ("B", "C"):
                policy.disable_certificate(gen, metrics.get("error", "Schedule audit failed"))
            if metrics.get("verified"):
                objectives = metrics["primary"], metrics["secondary"]
        reason, certificate, _ = policy.check(gen, event["generation"] if event else None, objectives)
        if reason:
            return dict(boundary, reason=reason, certificate_reached=certificate, objectives=objectives,
                        certificate_anomalies=policy.anomalies)
    raise ValueError("Replay requires a complete 200-generation trace")
