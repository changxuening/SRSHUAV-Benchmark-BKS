"""Transfer complete customer chains from archival PAMM routes."""

from collections import Counter
from dataclasses import dataclass
from math import dist
from random import Random

from .route_tools import TIME_TOLERANCE


@dataclass(frozen=True)
class _ArchiveEntry:
    rank: tuple[int, float]
    routes: dict[int, tuple[int, ...]]


@dataclass(frozen=True)
class _RouteClock:
    arrivals: tuple[float, ...]
    finishes: tuple[float, ...]
    return_time: float


@dataclass(frozen=True)
class _Fragment:
    path: tuple[int, ...]
    anchor: float
    duration: float


class ClosedDonor:
    """Propose a complete, clock-aligned transplant from a different customer set."""

    def __init__(self, instance, route_tools, seed, archive_size=8):
        if archive_size < 1:
            raise ValueError("The donor archive must have a positive capacity")
        self._tools = route_tools
        self._rng = Random(seed)
        self._archive_size = archive_size
        self._archive: dict[frozenset[int], _ArchiveEntry] = {}
        self._trial = 0
        self._vehicles = tuple(sorted(instance.vehicles))
        self._end = instance.end_node
        self._horizon = instance.time_limit
        self._points = {node: instance.position(node) for node in (0, *instance.tasks, self._end)}
        self._duration = {task: row.duration for task, row in instance.tasks.items()}
        self._owner = {task: customer for customer, row in instance.customers.items() for task in row.tasks}
        self._site = {customer: self._points[row.tasks[0]] for customer, row in instance.customers.items()}
        self._reward = {customer: row.reward for customer, row in instance.customers.items()}
        self._density = {customer: row.reward / len(row.tasks) for customer, row in instance.customers.items()}
        self._positive = frozenset(customer for customer, reward in self._reward.items() if reward > 0)
        self.stats = Counter(dict.fromkeys((
            "closed_donor_archive_updates", "closed_donor_archive_size", "closed_donor_calls",
            "closed_donor_usable_donors", "closed_donor_splices", "closed_donor_feasible_splices",
            "closed_donor_evicted_customers", "closed_donor_refill_attempts", "closed_donor_refill_successes",
            "closed_donor_returned", "closed_donor_strict_returns", "closed_donor_equal_returns",
        ), 0))

    def observe(self, routes):
        """Archive one feasible route per customer set, preferring shorter ties."""
        tools = self._tools
        if not tools.fits(routes):
            return
        served = frozenset(tools.served(routes))
        if not served:
            return
        rank = tools.reward(routes), -sum(tools.costs(routes).values())
        current = self._archive.get(served)
        if current is not None:
            if rank <= current.rank:
                return
        elif len(self._archive) >= self._archive_size:
            lowest = min(self._archive, key=lambda key: self._archive[key].rank)
            if rank <= self._archive[lowest].rank:
                return
            del self._archive[lowest]
        snapshot = {vehicle: tuple(routes.get(vehicle, ())) for vehicle in self._vehicles}
        self._archive[served] = _ArchiveEntry(rank, snapshot)
        self.stats["closed_donor_archive_updates"] += 1
        self.stats["closed_donor_archive_size"] = len(self._archive)

    def _distance(self, a, b):
        return dist(self._points[a], self._points[b])

    def _clock(self, route):
        arrivals, finishes = [], []
        previous, clock = 0, 0.0
        for task in route:
            arrival = clock + self._distance(previous, task)
            clock = arrival + self._duration[task]
            arrivals.append(arrival)
            finishes.append(clock)
            previous = task
        return _RouteClock(tuple(arrivals), tuple(finishes), clock + self._distance(previous, self._end))

    def _pick_customers(self, preferred, trial):
        sample = self._rng.sample(sorted(preferred), min(5, len(preferred)))
        center = max(sample, key=lambda customer: self._density[customer])
        others = sorted(preferred - {center}, key=lambda customer: (
            dist(self._site[center], self._site[customer]), -self._density[customer], customer,
        ))
        return {center, *others[:trial % 3]}

    def _fragments(self, receiver, donor, inherited):
        fragments, evictions = {}, set()
        for vehicle, route in donor.items():
            path = tuple(task for task in route if self._owner[task] in inherited)
            if not path:
                continue
            anchor = self._clock(route).arrivals[route.index(path[0])]
            duration = sum(self._duration[task] for task in path)
            duration += sum(self._distance(a, b) for a, b in zip(path, path[1:]))
            fragments[vehicle] = _Fragment(path, anchor, duration)

            old = receiver.get(vehicle, ())
            nearest = sorted(zip(old, self._clock(old).arrivals), key=lambda pair: abs(pair[1] - anchor))[:3]
            owners = {self._owner[task] for task, _ in nearest}
            if owners:
                evictions.add(min(owners, key=lambda customer: (self._density[customer], customer)))
        return fragments, sorted(evictions, key=lambda customer: (self._density[customer], customer))[:2]

    def _aligned_gap(self, route, clock, fragment, shift):
        first, last = fragment.path[0], fragment.path[-1]
        target = fragment.anchor + shift
        best = None
        for gap, (before, after) in enumerate(zip((0, *route), (*route, self._end))):
            incoming = self._distance(before, first)
            arrival = (clock.finishes[gap - 1] if gap else 0.0) + incoming
            extra = incoming + fragment.duration + self._distance(last, after) - self._distance(before, after)
            if clock.return_time + extra > self._horizon + TIME_TOLERANCE:
                continue
            rank = abs(arrival - target) + 0.08 * extra, extra, gap
            if best is None or rank < best:
                best = rank
        return best

    def _splice(self, receiver, donor, inherited):
        tools = self._tools
        fragments, evictions = self._fragments(receiver, donor, inherited)
        if not fragments:
            return None, 0
        best, best_rank = (None, 0), None
        shift_size = 0.045 * self._horizon
        eviction_options = ((), evictions) if evictions else ((),)
        for evicted in eviction_options:
            base = tools.remove(receiver, evicted)
            clocks = {vehicle: self._clock(base[vehicle]) for vehicle in fragments}
            for shift in (0.0, -shift_size, shift_size):
                if tools.remaining() <= 0:
                    return best
                child = base.copy()
                alignment = 0.0
                for vehicle, fragment in fragments.items():
                    route = base[vehicle]
                    match = self._aligned_gap(route, clocks[vehicle], fragment, shift)
                    if match is None:
                        break
                    error, _, gap = match
                    alignment += error
                    child[vehicle] = route[:gap] + fragment.path + route[gap:]
                else:
                    self.stats["closed_donor_splices"] += 1
                    if tools.fits(child):
                        self.stats["closed_donor_feasible_splices"] += 1
                        return child, len(evicted)
                    rank = len(evicted), alignment
                    if best_rank is None or rank < best_rank:
                        best, best_rank = (child, len(evicted)), rank
        return best

    def _refill(self, routes, preferred, trial):
        tools = self._tools
        feasible = tools.fits(routes)
        incumbent = routes if feasible else None
        weights = self._density if trial % 2 == 0 else self._reward
        unserved = self._positive - tools.served(routes)
        scores = {customer: weights[customer] * self._rng.uniform(0.58, 1.58)
                  * (1.35 if customer in preferred else 1.0) for customer in sorted(unserved)}
        omitted = sorted(scores, key=lambda customer: (-scores[customer], -self._reward[customer], customer))
        for width in (3, 5):
            deferred = []
            for customer in omitted:
                if tools.remaining() <= 0:
                    return incumbent
                self.stats["closed_donor_refill_attempts"] += 1
                child = tools.insert(routes, customer, width=width, allow_precedence_violation=not feasible)
                if child is None:
                    deferred.append(customer)
                    continue
                self.stats["closed_donor_refill_successes"] += 1
                routes = child
                feasible = tools.fits(routes)
                if feasible:
                    incumbent = routes
            if not deferred or len(deferred) == len(omitted):
                break
            omitted = deferred
        return incumbent

    def propose(self, receiver, *, seconds):
        """Return a feasible transplant with at least the receiver's reward."""
        tools = self._tools
        self.stats["closed_donor_calls"] += 1
        with tools.time_slice(seconds):
            if tools.remaining() <= 0 or not tools.fits(receiver):
                return None
            paid = tools.reward(receiver)
            served = tools.served(receiver)
            donors = [(entry, (selected & self._positive) - served) for selected, entry in self._archive.items()]
            eligible = [(entry, missing) for entry, missing in donors if missing]
            if not eligible:
                return None
            self.stats["closed_donor_usable_donors"] += 1
            sampled = self._rng.sample(eligible, min(3, len(eligible)))
            donor, preferred = max(sampled, key=lambda item: (len(item[1]), item[0].rank))
            trial = self._trial
            self._trial += 1
            inherited = self._pick_customers(preferred, trial)
            spliced, evicted_count = self._splice(receiver, donor.routes, inherited)
            if spliced is None:
                return None
            self.stats["closed_donor_evicted_customers"] += evicted_count
            candidate = self._refill(spliced, preferred, trial)
            if candidate is None or not inherited <= tools.served(candidate):
                return None
            reward = tools.reward(candidate)
            if reward < paid:
                return None
            self.stats["closed_donor_returned"] += 1
            if reward > paid:
                self.stats["closed_donor_strict_returns"] += 1
            else:
                self.stats["closed_donor_equal_returns"] += 1
            return candidate
