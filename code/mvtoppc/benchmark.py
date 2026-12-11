"""Read Hanafi, Mansini and Zanotti's original MTOP-PC benchmark files."""

from __future__ import annotations

from dataclasses import dataclass
from math import dist, isfinite
from pathlib import Path
import re


INSTANCE_ID = re.compile(r"p([4-7])\.([2-4])\.[a-z][0-2](?:t[23])?")


@dataclass(frozen=True)
class Task:
    position: tuple[float, float]
    skill: int
    duration: float


@dataclass(frozen=True)
class Customer:
    reward: int
    tasks: tuple[int, ...]


@dataclass(frozen=True)
class Instance:
    instance_id: str
    group: str
    start: tuple[float, float]
    end: tuple[float, float]
    time_limit: float
    tasks: dict[int, Task]
    customers: dict[int, Customer]
    vehicles: dict[int, frozenset[int]]

    @property
    def end_node(self) -> int:
        return len(self.tasks) + 1

    def position(self, node_id: int) -> tuple[float, float]:
        if node_id == 0:
            return self.start
        if node_id == self.end_node:
            return self.end
        return self.tasks[node_id].position

    def travel_time(self, origin: int, destination: int) -> float:
        """Calculate planar Euclidean time without quantizing coordinates or arcs."""
        return dist(self.position(origin), self.position(destination))


def _header(row: list[str], key: str) -> str:
    if len(row) != 2 or row[0] != key:
        raise ValueError(f"expected header {key}, got {row}")
    return row[1]


def _position(pair: list[str]) -> tuple[float, float]:
    x, y = map(float, pair)
    if not isfinite(x) or not isfinite(y):
        raise ValueError("coordinates must be finite")
    return x, y


def _parse(raw: bytes, source: str, instance_id: str, group: str) -> Instance:
    rows = [line.split() for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    try:
        return _parse_rows(rows, instance_id, group)
    except (ValueError, IndexError, KeyError) as error:
        raise ValueError(f"{source}: {error}") from error


def _parse_rows(rows: list[list[str]], instance_id: str, group: str) -> Instance:
    customer_count = int(_header(rows[0], "c"))
    vehicle_count = int(_header(rows[1], "v"))
    skill_count = int(_header(rows[2], "s"))
    node_count = int(_header(rows[3], "n"))
    time_limit = float(_header(rows[4], "tmax"))
    legal_skills = range(skill_count)
    if min(customer_count, vehicle_count, skill_count) < 1 or node_count < 3:
        raise ValueError("invalid customer, vehicle, skill or node count")
    if not isfinite(time_limit) or time_limit < 0:
        raise ValueError("invalid route time limit")
    if len(rows) != 5 + node_count + customer_count + vehicle_count:
        raise ValueError("row count disagrees with the header")
    match = INSTANCE_ID.fullmatch(instance_id)
    if match and (group != f"c{match[1]}" or vehicle_count != int(match[2])):
        raise ValueError("instance ID disagrees with the group or fleet size")

    start = _position(rows[5])
    terminal_row = 5 + node_count - 1
    end = _position(rows[terminal_row])
    tasks = {}
    for node_id, row in enumerate(rows[6:terminal_row], start=1):
        x, y, skill_token, duration_token = row
        skill, duration = int(skill_token), float(duration_token)
        if skill not in legal_skills or not isfinite(duration) or duration < 0:
            raise ValueError(f"invalid skill or duration at task {node_id}")
        tasks[node_id] = Task(_position([x, y]), skill, duration)

    first_vehicle_row = terminal_row + 1 + customer_count
    customers = {}
    listed_tasks = []
    customer_rows = rows[terminal_row + 1:first_vehicle_row]
    for customer_id, row in enumerate(customer_rows, start=1):
        reward, task_ids = float(row[0]), tuple(map(int, row[1:]))
        if not reward.is_integer() or reward < 0 or not task_ids:
            raise ValueError(f"invalid reward or empty task list at customer {customer_id}")
        if len({tasks[node_id].position for node_id in task_ids}) != 1:
            raise ValueError(f"customer {customer_id} tasks disagree on location")
        customers[customer_id] = Customer(int(reward), task_ids)
        listed_tasks.extend(task_ids)
    if len(listed_tasks) != len(tasks) or set(listed_tasks) != tasks.keys():
        raise ValueError("customer rows must list every task exactly once")

    vehicles = {}
    for vehicle_id, row in enumerate(rows[first_vehicle_row:], start=1):
        skills = frozenset(map(int, row))
        if not skills <= set(legal_skills) or len(row) != len(skills):
            raise ValueError(f"invalid or repeated skill for vehicle {vehicle_id}")
        vehicles[vehicle_id] = skills
    return Instance(instance_id, group, start, end, time_limit, tasks, customers, vehicles)


def load_instance(path: str | Path) -> Instance:
    """Read a raw file using the archive's 1-based task, customer and vehicle IDs."""
    path = Path(path)
    match = INSTANCE_ID.fullmatch(path.stem)
    group = f"c{match[1]}" if match else path.parent.name
    return _parse(path.read_bytes(), str(path), path.stem, group)
