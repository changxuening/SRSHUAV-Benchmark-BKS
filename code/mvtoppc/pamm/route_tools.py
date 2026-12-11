"""Trusted no-wait mvTOPpc route operations for standalone LACE solvers."""

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from math import dist, inf
from random import Random
from time import monotonic

from checker import check_solution


TIME_TOLERANCE = 1e-9
MAX_INSERTION_WIDTH = 12


@dataclass(frozen=True)
class _Timing:
    starts: tuple[float, ...]
    finishes: tuple[float, ...]
    return_time: float


@dataclass(frozen=True)
class _Schedule:
    timing: tuple[_Timing, ...]
    visits: dict[int, tuple[int, int, float, float]]
    served: frozenset[int]
    reward: int
    complete: bool
    within_horizon: bool
    deficits: tuple[tuple[tuple[int, int, float], ...], ...]
    pressure: float


class RouteTools:
    """Expose seeded route construction and strict verified incumbent recording.

    Internal and solver-facing routes use original integer vehicle and task
    IDs. Only the verified incumbent passed to the callback uses JSON keys.
    """

    def __init__(self, instance, deadline, seed, on_incumbent):
        self._instance = instance
        self._deadline = deadline
        self._random = Random(seed)
        self._on_incumbent = on_incumbent
        self._ids = tuple(sorted(instance.vehicles))
        self._skills = tuple(instance.vehicles[k] for k in self._ids)
        self._task_skills = {task: detail.skill for task, detail in instance.tasks.items()}
        self._duration = {task: detail.duration for task, detail in instance.tasks.items()}
        self._customers = instance.customers
        self._end = instance.end_node
        self._horizon = instance.time_limit
        self._customer_by_task = {task: owner for owner, customer in self._customers.items() for task in customer.tasks}
        self._next = {a: b for customer in self._customers.values() for a, b in zip(customer.tasks, customer.tasks[1:])}
        self._compatible = {task: tuple(k for k, skills in enumerate(self._skills) if skill in skills)
                            for task, skill in self._task_skills.items()}
        positions = {node: instance.position(node) for node in (0, *instance.tasks, self._end)}
        self._distance = {i: {j: dist(p, q) for j, q in positions.items()} for i, p in positions.items()}
        self._timing = lru_cache(maxsize=4096)(self._compute_timing)
        self._schedule = lru_cache(maxsize=384)(self._compute_schedule)
        self._best_reward = -1
        self.stats = {"insert_calls": 0, "insert_successes": 0, "verified_incumbents": 0}

    def interface(self):
        """Return the callable interface exposed to a solver."""
        return {
            "empty": self.empty, "reward": self.reward, "fits": self.fits,
            "remaining": self.remaining, "record": self.record, "remove": self.remove,
            "served": self.served, "costs": self.costs, "insert": self.insert,
            "rand": self._random.random, "sample": self._random.sample,
        }

    def _route_key(self, routes):
        if not isinstance(routes, Mapping) or any(type(k) is not int or k not in self._ids for k in routes):
            return None
        paths = []
        for vehicle in self._ids:
            path = routes.get(vehicle, ())
            if not isinstance(path, (list, tuple)) or any(type(node) is not int for node in path):
                return None
            paths.append(tuple(path))
        return tuple(paths)

    def _map(self, paths):
        return dict(zip(self._ids, paths))

    def _compute_timing(self, path):
        starts = []
        finishes = []
        time, previous = 0.0, 0
        for task in path:
            start = time + self._distance[previous][task]
            time = start + self._duration[task]
            starts.append(start)
            finishes.append(time)
            previous = task
        return _Timing(tuple(starts), tuple(finishes), time + self._distance[previous][self._end])

    def _compute_schedule(self, paths):
        visits = {}
        timing = []
        within_horizon = True
        amounts = {}
        for vehicle, path in enumerate(paths):
            for task in path:
                if (task not in self._task_skills or self._task_skills[task] not in self._skills[vehicle]
                        or task in visits):
                    return None
                visits[task] = None
            clock = self._timing(path)
            timing.append(clock)
            if path and clock.return_time > self._horizon + TIME_TOLERANCE:
                within_horizon = False
            for pos, task in enumerate(path):
                visits[task] = vehicle, pos, clock.starts[pos], clock.finishes[pos]
                owner = self._customer_by_task[task]
                amounts[owner] = amounts.get(owner, 0) + 1

        served = frozenset(owner for owner, count in amounts.items() if count == len(self._customers[owner].tasks))
        deficits = [[] for _ in self._ids]
        pressure = 0.0
        for task, (k, pos, _, finish) in visits.items():
            successor = visits.get(self._next.get(task))
            if successor is None:
                continue
            target_k, target_pos, start, _ = successor
            gap = finish - start
            pressure += max(0.0, gap - TIME_TOLERANCE)
            if k == target_k:
                deficits[k].append((pos, target_pos, gap))
            else:
                deficits[k].append((pos, -1, gap))
                deficits[target_k].append((-1, target_pos, gap))
        return _Schedule(
            tuple(timing), visits, served, sum(self._customers[i].reward for i in served), len(served) == len(amounts),
            within_horizon, tuple(tuple(arcs) for arcs in deficits), pressure,
        )

    def _inspect(self, routes):
        paths = self._route_key(routes)
        return self._schedule(paths) if paths is not None else None

    def empty(self):
        return dict.fromkeys(self._ids, ())

    def remaining(self):
        return inf if self._deadline is None else max(0.0, self._deadline - monotonic())

    @contextmanager
    def time_slice(self, seconds):
        """Temporarily bound the route search by the call and run deadlines."""
        previous = self._deadline
        self._deadline = min(previous if previous is not None else inf, monotonic() + seconds)
        try:
            yield
        finally:
            self._deadline = previous

    def served(self, routes):
        state = self._inspect(routes)
        return set(state.served) if state else set()

    def reward(self, routes):
        state = self._inspect(routes)
        return state.reward if state else 0

    def fits(self, routes):
        state = self._inspect(routes)
        return bool(state and state.complete and state.within_horizon and not state.pressure)

    def costs(self, routes):
        paths = self._route_key(routes)
        state = self._schedule(paths) if paths is not None else None
        if state is None:
            raise ValueError("Expected structurally valid routes")
        return {vehicle: state.timing[k].return_time if paths[k] else 0.0 for k, vehicle in enumerate(self._ids)}

    def remove(self, routes, customer_ids):
        """Remove complete customers without reordering or retiming by waiting."""
        paths = self._route_key(routes)
        if paths is None or self._schedule(paths) is None:
            raise ValueError("Expected structurally valid routes")
        omitted = {task for customer in customer_ids for task in self._customers[customer].tasks}
        return self._map(tuple(tuple(task for task in path if task not in omitted) for path in paths))

    def record(self, routes):
        """Independently replay a strict feasible gain before exposing it."""
        paths = self._route_key(routes)
        state = self._schedule(paths) if paths is not None else None
        if (state is None or not state.complete or not state.within_horizon or state.pressure
                or state.reward <= self._best_reward):
            return False
        solution = {"instance_id": self._instance.instance_id, "reward": state.reward,
                    "selected_customers": sorted(state.served),
                    "routes": {str(k): list(path) for k, path in zip(self._ids, paths)}}
        checked = check_solution(self._instance, solution)
        if not checked["feasible"] or checked["reward"] != state.reward:
            raise ValueError(f"Independent route replay rejected a proposed incumbent: {checked['violations']}")
        if self._on_incumbent is not None:
            self._on_incumbent(solution)
        self._best_reward = state.reward
        self.stats["verified_incumbents"] += 1
        return True

    def _placements(self, paths, state, task, prefix, suffix_service):
        """Score route gaps by projected precedence shortfall and route duration."""
        timing, visits = state.timing, state.visits
        duration = self._duration[task]
        travel = self._distance
        horizon = self._horizon + TIME_TOLERANCE
        earliest = visits[prefix[-1]][3] if prefix else 0.0
        latest = horizon - suffix_service - duration - travel[task][self._end]
        if earliest > latest:
            return
        costs = [clock.return_time if path else 0.0 for clock, path in zip(timing, paths)]
        total = sum(costs)

        for vehicle in self._compatible[task]:
            path = paths[vehicle]
            clock = timing[vehicle]
            if clock.return_time + duration > horizon:
                continue
            first_position = max((visits[before][1] + 1 for before in prefix if visits[before][0] == vehicle), default=0)
            other_max = max((cost for k, cost in enumerate(costs) if k != vehicle), default=0.0)
            sensitive = state.deficits[vehicle]
            for pos in range(first_position, len(path) + 1):
                before = path[pos - 1] if pos else 0
                following = path[pos] if pos < len(path) else self._end
                arrival = (clock.finishes[pos - 1] if pos else 0.0) + travel[before][task]
                if arrival + TIME_TOLERANCE < earliest or arrival > latest:
                    continue
                delay = max(0.0, travel[before][task] + duration + travel[task][following] - travel[before][following])
                final_time = clock.return_time + delay
                if final_time > horizon:
                    continue
                pressure = state.pressure
                for left, right, deficit in sensitive:
                    if (left >= pos) != (right >= pos):
                        new_deficit = deficit + (delay if left >= pos else -delay)
                        pressure += max(0.0, new_deficit - TIME_TOLERANCE) - max(0.0, deficit - TIME_TOLERANCE)
                route_cost = total - costs[vehicle] + final_time + 0.2 * max(other_max, final_time)
                yield (max(0.0, pressure), route_cost), vehicle, pos

    def insert(self, routes, customer, width=3, *, allow_precedence_violation=False):
        """Insert one whole customer through a bounded beam over independent route gaps.

        Each task is assigned to a compatible vehicle. Existing tasks retain
        their assignments and relative order. Only precedence can remain
        violated when explicitly requested for a destruction/repair step.
        """
        self.stats["insert_calls"] += 1
        if (type(customer) is not int or customer not in self._customers or type(width) is not int
                or width < 1 or self.remaining() <= 0):
            return None
        paths = self._route_key(routes)
        if paths is None:
            return None
        base = self._schedule(paths)
        if base is None or not base.complete or not base.within_horizon or customer in base.served:
            return None

        width = min(width, MAX_INSERTION_WIDTH)
        chain = self._customers[customer].tasks
        suffix_service = sum(self._duration[task] for task in chain)
        beam = [paths]
        for index, task in enumerate(chain):
            suffix_service -= self._duration[task]
            prefix = chain[:index]
            terminal = index + 1 == len(chain)
            proposals = []
            for state_index, partial in enumerate(beam):
                if self.remaining() <= 0:
                    return None
                state = self._schedule(partial)
                for score, vehicle, position in self._placements(partial, state, task, prefix, suffix_service):
                    proposals.append((score, state_index, vehicle, position))
            if not proposals:
                return None

            next_beam = []
            seen = set()
            for rank, (score, state_index, vehicle, position) in enumerate(sorted(proposals)):
                if not rank % 16 and self.remaining() <= 0:
                    return None
                if terminal and not allow_precedence_violation and score[0] > TIME_TOLERANCE:
                    break
                partial = beam[state_index]
                path = partial[vehicle]
                new_path = path[:position] + (task,) + path[position:]
                proposal = partial[:vehicle] + (new_path,) + partial[vehicle + 1:]
                if proposal in seen:
                    continue
                seen.add(proposal)
                if terminal:
                    exact = self._schedule(proposal)
                    if (exact and exact.complete and exact.within_horizon
                            and (allow_precedence_violation or not exact.pressure)):
                        self.stats["insert_successes"] += 1
                        return self._map(proposal)
                elif len(next_beam) < width:
                    next_beam.append(proposal)
                    if len(next_beam) == width:
                        break
            beam = next_beam
            if not beam:
                return None
        return None
