"""Construct complete target chains in route space and encode them for PAMM."""

from __future__ import annotations

from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from time import perf_counter


class RouteEncodingError(ValueError):
    pass


def encode_routes(instance, routes):
    """Retain every UAV route and the within-target precedence in occurrence-based P."""
    tasks = instance["subtasks"]
    if len(routes) != len(instance["uavs"]):
        raise RouteEncodingError("One route per UAV is required")
    assignment = {}
    predecessors = {}
    for uav, route in enumerate(routes, 1):
        previous = None
        for node in route:
            if type(node) is not int or not 1 <= node <= len(tasks) or node in assignment:
                raise RouteEncodingError("Unknown or repeated subtask")
            if str(uav) not in tasks[node - 1]["processing_times"]:
                raise RouteEncodingError("Incompatible UAV assignment")
            assignment[node] = uav
            predecessors[node] = {previous} if previous is not None else set()
            previous = node
    selected = []
    for target in instance["targets"]:
        chain = target["subtasks"]
        covered = sum(node in assignment for node in chain)
        if covered not in (0, len(chain)):
            raise RouteEncodingError("A composite task was only partly assigned")
        selected.append(int(covered > 0))
        if covered:
            for before, after in zip(chain, chain[1:]):
                predecessors[after].add(before)
    graph = {node: tuple(sorted(predecessors[node])) for node in sorted(predecessors)}
    try:
        order = list(TopologicalSorter(graph).static_order())
    except CycleError:
        raise RouteEncodingError("Route order conflicts with subtask precedence") from None
    return selected, [assignment[node] for node in sorted(assignment)], [tasks[node - 1]["target"] for node in order]


@dataclass(frozen=True)
class PartialRoutes:
    routes: tuple[tuple[int, ...], ...]
    loads: tuple[float, ...]
    added_cost: float = 0.0


class ChainBeam:
    """Use LACE's whole-chain construction with PAMM's own lexicographic evaluator."""

    def __init__(self, instance, evaluate, rng, deadline, budget):
        self.data, self.evaluate, self.rng, self.deadline = instance, evaluate, rng, deadline
        self.budget = budget
        self.targets = {row["id"]: row for row in instance["targets"]}
        self.processing = {row["id"]: {int(k) - 1: t for k, t in row["processing_times"].items()}
                           for row in instance["subtasks"]}
        self.travel = instance["travel_times"]
        self.uavs = instance["uavs"]
        self.sink = instance["depot_return"]
        self.empty = tuple(() for _ in self.uavs)
        self.calls, self.cache = 0, {}

    def available(self):
        return self.calls < self.budget["evaluation_limit"] and perf_counter() < self.deadline

    def load(self, k, route):
        edges = zip((0,) + route, route + (self.sink,))
        return sum(self.travel[k][a][b] for a, b in edges) + sum(self.processing[node][k] for node in route)

    def extension(self, routes, target):
        """Beam expansion for compatible chain-to-UAV assignments, using intrinsic route cost."""
        beam = [PartialRoutes(routes, tuple(self.load(k, route) for k, route in enumerate(routes)))]
        for node in self.targets[target]["subtasks"]:
            choices = []
            for partial in beam:
                if not self.available():
                    return []
                for k, processing in self.processing[node].items():
                    route = partial.routes[k]
                    last = route[-1] if route else 0
                    travel = self.travel[k]
                    extra = travel[last][node] + processing + travel[node][self.sink] - travel[last][self.sink]
                    load = partial.loads[k] + extra
                    if load > min(self.uavs[k]["endurance"], self.data["horizon"]) + 1e-9:
                        continue
                    next_routes = partial.routes[:k] + (route + (node,),) + partial.routes[k + 1:]
                    next_loads = partial.loads[:k] + (load,) + partial.loads[k + 1:]
                    choices.append(PartialRoutes(next_routes, next_loads, partial.added_cost + self.uavs[k]["cost"] * extra))
            if not choices:
                return []
            beam = sorted(choices, key=lambda option: (option.added_cost, option.routes))[:self.budget["width"]]
        return [option.routes for option in beam[:self.budget["evaluated_per_chain"]]]

    def score(self, routes):
        if routes in self.cache:
            return self.cache[routes]
        if not self.available():
            return None
        try:
            chrom = encode_routes(self.data, routes)
        except RouteEncodingError:
            return None
        self.calls += 1
        candidate = self.evaluate(chrom, routes)
        if candidate is None or not candidate.feasible or perf_counter() > self.deadline:
            candidate = None
        self.cache[routes] = candidate
        return candidate

    def target_order(self, policy):
        def keys(target):
            row = self.targets[target]
            reward, chain = row["reward"], row["subtasks"]
            density = reward / len(chain)
            scarcity = sum(len(self.processing[node]) for node in chain) / len(chain)
            if policy == "scarcity":
                return scarcity, -density, -reward, target
            if policy == "reward":
                return -reward, -density, scarcity, target
            return -density, -reward, scarcity, target

        order = sorted(self.targets, key=keys)
        if policy == "perturbed_density" and len(order) > 1:
            for _ in range(min(len(order), 4)):
                a, b = self.rng.sample(range(len(order)), 2)
                order[a], order[b] = order[b], order[a]
        return order

    def construct(self, policies):
        candidates = {}
        empty = self.score(self.empty)
        if empty is None:
            return []
        for policy in policies:
            if not self.available():
                break
            routes, incumbent = self.empty, empty
            for target in self.target_order(policy):
                if not self.available():
                    break
                for proposal in self.extension(routes, target):
                    candidate = self.score(proposal)
                    if candidate is not None and candidate.rank_key > incumbent.rank_key:
                        routes, incumbent = proposal, candidate
            if routes != self.empty:
                # One representative per task set keeps initialization diversity.
                selected = tuple(incumbent.chrom[0])
                if selected not in candidates or incumbent.rank_key > candidates[selected].rank_key:
                    candidates[selected] = incumbent
        return sorted(candidates.values(), key=lambda result: result.rank_key, reverse=True)

    def repair(self, anchor, routes):
        """Try adding a missing chain or exchanging one entire selected chain."""
        unserved = [i for i in self.target_order("density") if not anchor.chrom[0][i - 1]][:2]
        if not unserved:
            return anchor
        candidates = [routes]
        served = [i for i in self.target_order("density") if anchor.chrom[0][i - 1]]
        if served:
            removed = set(self.targets[served[-1]]["subtasks"])
            candidates.append(tuple(tuple(node for node in route if node not in removed) for route in routes))
        best = anchor
        for partial in candidates:
            for target in unserved:
                for proposal in self.extension(partial, target):
                    candidate = self.score(proposal)
                    if candidate is not None and candidate.rank_key > best.rank_key:
                        best = candidate
        return best
