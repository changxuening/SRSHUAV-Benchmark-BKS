"""Bounded regret-guided reconstruction of complete-customer routes."""

from collections import Counter
from math import dist
from random import Random


class RegretRestart:
    """Adapt LACE's constructive regret rule to one PAMM restart proposal."""

    def __init__(self, instance, route_tools, seed):
        self._instance = instance
        self._tools = route_tools
        self._rng = Random(seed)
        self._trial = 0
        self.stats = Counter()

        self._customers = sorted(instance.customers)
        self._positions = {task: row.position for task, row in instance.tasks.items()}
        self._sites = {}
        self._rewards = {}
        self._density = {}
        direct = dist(instance.start, instance.end)
        priorities = [{}, {}, {}, {}]
        for customer in self._customers:
            row = instance.customers[customer]
            site = self._positions[row.tasks[0]]
            service = sum(instance.tasks[task].duration for task in row.tasks)
            detour = max(0.0, dist(instance.start, site) + dist(site, instance.end) - direct)
            self._sites[customer] = site
            self._rewards[customer] = row.reward
            self._density[customer] = row.reward / (1.0 + service)
            priorities[0][customer] = row.reward
            priorities[1][customer] = row.reward / (1.0 + service) ** 0.55
            priorities[2][customer] = row.reward / (1.0 + 0.2 * detour) ** 0.45
            priorities[3][customer] = row.reward / len(row.tasks) ** 0.5
        self._priorities = priorities

    def _starting_routes(self, anchor_routes, trial, noise):
        """Cycle between empty routes and two kinds of whole-customer deletion."""
        tools = self._tools
        served = sorted(tools.served(anchor_routes)) if anchor_routes else []
        removal_mode = trial % 5
        if not served or removal_mode == 0:
            self.stats["regret_restart_cold_reconstructions"] += 1
            return tools.empty()

        self.stats["regret_restart_partial_reconstructions"] += 1
        if removal_mode in (1, 2):
            count = min(len(served), 1 + trial % 3)
            ordered = sorted(served, key=lambda customer: (self._density[customer], customer))
            dropped = self._rng.sample(ordered[:count + 4], count)
        else:
            count = min(len(served), max(2, len(served) // 4))
            center = self._sites[self._rng.choice(served)]
            ordered = sorted(served, key=lambda customer: (
                dist(center, self._sites[customer]) * noise[customer], customer,
            ))
            dropped = ordered[:count]
        return tools.remove(anchor_routes, dropped)

    def _vehicle_edges(self, routes):
        edges = {}
        for vehicle, route in routes.items():
            trace = (self._instance.start, *(self._positions[task] for task in route), self._instance.end)
            # An idle vehicle contributes zero to the current route duration.
            edges[vehicle] = [(a, b, dist(a, b) if route else 0.0) for a, b in zip(trace, trace[1:])]
        return edges

    def _placement_regret(self, customer, edges, costs):
        """Approximate the loss from using the second-best geometric vehicle."""
        site = self._sites[customer]
        horizon = self._instance.time_limit
        alternatives = []
        for vehicle, arcs in edges.items():
            extra = min(dist(a, site) + dist(site, b) - leg for a, b, leg in arcs)
            if costs[vehicle] + extra <= horizon:
                alternatives.append(max(0.0, extra))
        if len(alternatives) < 2:
            return 0.10 if alternatives else 0.0
        alternatives.sort()
        return min(0.25, (alternatives[1] - alternatives[0]) / max(1.0, horizon))

    def _choose_insertion(self, current, served, feasible, order, noise, trial):
        tools = self._tools
        costs = tools.costs(current)
        total = sum(costs.values())
        longest = max(costs.values(), default=0.0)
        edges = self._vehicle_edges(current)
        exponent = 0.40 + 0.12 * (trial % 4)
        width = 3 if trial % 3 else 5
        choices = []
        attempts = 0
        for customer in order:
            if tools.remaining() <= 0:
                break
            if customer in served:
                continue
            attempts += 1
            self.stats["regret_restart_insert_attempts"] += 1
            proposal = tools.insert(current, customer, width=width, allow_precedence_violation=not feasible)
            if proposal is not None:
                self.stats["regret_restart_insert_successes"] += 1
                new_costs = tools.costs(proposal)
                extra = max(0.0, sum(new_costs.values()) - total)
                pressure = max(0.0, max(new_costs.values(), default=0.0) - longest)
                regret = self._placement_regret(customer, edges, costs)
                score = noise[customer] * self._rewards[customer] * (1.0 + 2.5 * regret)
                score /= (1.0 + extra + 0.30 * pressure) ** exponent
                restored = feasible or tools.fits(proposal)
                choices.append(((restored, score, -customer), customer, proposal))
            if len(choices) >= 4 or (choices and attempts >= 12):
                break
        return max(choices, key=lambda item: item[0], default=None)

    def propose(self, anchor_routes, *, seconds, excluded_selections):
        """Return the best feasible nonempty novel prefix of one construction."""
        tools = self._tools
        best = None
        best_rank = None
        with tools.time_slice(seconds):
            if tools.remaining() <= 0:
                return None
            trial = self._trial
            self._trial += 1
            self.stats["regret_restart_reconstructions"] += 1
            priorities = self._priorities[trial % 4]
            noise = {customer: self._rng.uniform(0.75, 1.25) if trial else 1.0
                     for customer in self._customers}
            order = sorted(self._customers, key=lambda customer: (
                -noise[customer] * priorities[customer], customer,
            ))
            current = self._starting_routes(anchor_routes, trial, noise)
            served = tools.served(current)
            feasible = tools.fits(current)
            while len(served) < len(self._customers) and tools.remaining() > 0:
                chosen = self._choose_insertion(current, served, feasible, order, noise, trial)
                if chosen is None:
                    break
                score, customer, current = chosen
                served.add(customer)
                feasible = score[0]
                if feasible and frozenset(served) not in excluded_selections:
                    self.stats["regret_restart_novel_prefixes"] += 1
                    rank = tools.reward(current), -sum(tools.costs(current).values())
                    if best_rank is None or rank > best_rank:
                        best_rank, best = rank, current
        if best is not None:
            self.stats["regret_restart_novel_proposals"] += 1
        return best
