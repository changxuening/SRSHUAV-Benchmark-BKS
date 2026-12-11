"""Bounded targeted destroy and repair for PAMM's explore-T offspring."""

from collections import Counter
from math import dist

from .route_tools import RouteTools


class TargetedReinsertion:
    """Adapt the frozen standalone targeted repair to one PAMM parent at a time."""

    def __init__(self, instance, deadline, seed):
        self._instance = instance
        self.route_tools = RouteTools(instance, deadline, seed, on_incumbent=None)
        self._random = self.route_tools.interface()["rand"]
        self._customers = tuple(sorted(instance.customers))
        self._rewards = {c: row.reward for c, row in instance.customers.items()}
        self._owner = {task: c for c, row in instance.customers.items() for task in row.tasks}
        self._location = {c: instance.tasks[row.tasks[0]].position for c, row in instance.customers.items()}
        self._density = {}
        for customer, row in instance.customers.items():
            center = self._location[customer]
            span = dist(instance.start, center) + dist(center, instance.end)
            effort = 1.0 + 0.15 * span + sum(0.65 + instance.tasks[task].duration for task in row.tasks)
            self._density[customer] = row.reward / effort

        self._tried = Counter()
        self._step = 0
        self.stats = dict.fromkeys((
            "targeted_reinsertion_calls",
            "targeted_reinsertion_ejections",
            "targeted_reinsertion_insert_attempts",
            "targeted_reinsertion_insert_successes",
            "targeted_reinsertion_target_insertions",
            "targeted_reinsertion_profitable_returns",
        ), 0)

    def _ejection_order(self, routes, focus):
        """Rank whole customers by approximate route time freed per lost reward."""
        instance = self._instance
        target = self._location[focus]
        costs = self.route_tools.costs(routes)
        influence = Counter()
        for vehicle, path in routes.items():
            load = costs[vehicle] / max(1.0, instance.time_limit)
            for index, task in enumerate(path):
                detail = instance.tasks[task]
                previous = instance.tasks[path[index - 1]].position if index else instance.start
                following = instance.tasks[path[index + 1]].position if index + 1 < len(path) else instance.end
                saving = max(0.0, dist(previous, detail.position) + dist(detail.position, following)
                             - dist(previous, following))
                proximity = 1.0 + 10.0 / (1.0 + dist(detail.position, target))
                influence[self._owner[task]] += (0.25 + saving + detail.duration) * (0.5 + load) * proximity
        noise = {customer: 0.65 + 0.70 * self._random() for customer in sorted(influence)}
        return sorted(influence, key=lambda customer: (
            -noise[customer] * influence[customer] / max(3, self._rewards[customer]),
            customer,
        ))

    def propose(self, routes, *, seconds):
        """Try one directed repair and return the best strict feasible gain found."""
        tools = self.route_tools
        self.stats["targeted_reinsertion_calls"] += 1
        with tools.time_slice(seconds):
            if tools.remaining() <= 0 or not tools.fits(routes):
                return None
            served = tools.served(routes)
            omitted = [customer for customer in self._customers if customer not in served]
            if not omitted:
                return None

            step = self._step
            self._step += 1
            weights = self._rewards if step % 3 == 0 else self._density
            noise = {customer: 0.7 + 0.6 * self._random() for customer in omitted}
            omitted.sort(key=lambda customer: (
                -noise[customer] * weights[customer] / (1 + self._tried[customer]),
                customer,
            ))
            focus = omitted[0]
            self._tried[focus] += 1

            drop_count = step % 4
            dropped = self._ejection_order(routes, focus)[:drop_count] if drop_count else []
            self.stats["targeted_reinsertion_ejections"] += len(dropped)
            current = tools.remove(routes, dropped) if dropped else routes
            feasible = tools.fits(current)
            best, best_reward = None, tools.reward(routes)
            width = 3 if drop_count else 5

            # The first omitted customer is the target. Try the other omissions
            # before attempting to restore customers removed during destruction.
            for customer in omitted[:24] + dropped:
                if tools.remaining() <= 0:
                    break
                self.stats["targeted_reinsertion_insert_attempts"] += 1
                proposal = tools.insert(current, customer, width=width, allow_precedence_violation=not feasible)
                if proposal is None:
                    continue
                self.stats["targeted_reinsertion_insert_successes"] += 1
                if customer == focus:
                    self.stats["targeted_reinsertion_target_insertions"] += 1
                current = proposal
                feasible = tools.fits(current)
                if feasible:
                    reward = tools.reward(current)
                    if reward > best_reward:
                        best, best_reward = current, reward
            if best is not None:
                self.stats["targeted_reinsertion_profitable_returns"] += 1
            return best
