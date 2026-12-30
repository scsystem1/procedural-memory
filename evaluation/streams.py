"""Each stream is one uninterrupted sequence of scored tasks."""
from dataclasses import dataclass
from importlib import import_module

from pm_alfworld.environment import TASKS as ALF
from pm_webarena.environment import TASKS as WEB
from pm_latentgym.environment import SEEDS, RULES, STREAM_LENGTH
from pm_orbit.environment import TASKS as ORBIT

CLIENTS = {
    "alfworld": "ALFWorldEnv", "webarena": "WebArenaEnv",
    "latentgym": "LatentGymEnv", "orbit": "OrbitEnv",
}


@dataclass(frozen=True)
class Stream:
    benchmark: str
    group: str
    start: int
    size: int

    @property
    def name(self):
        return f"{self.benchmark}/{self.group}/{self.start}"

    @property
    def online(self):
        return range(self.start, self.start + self.size)

    def open(self, **options):
        module = import_module("pm_" + self.benchmark)
        return getattr(module, CLIENTS[self.benchmark])(self.group, **options)


def streams(profile="main"):
    """One independent memory per stream, even for adjacent matched worlds."""
    if profile not in ("main", "full", "legacy"):
        raise ValueError("Choose main, full or legacy.")
    old = (
        ("alfworld", ALF, ("clean_and_place", "pick_two_and_place")),
        ("webarena", WEB, ("map", "shopping")),
    )
    result = [
        Stream(benchmark, group, 0, len(tasks[group]))
        for benchmark, tasks, selected in old
        for group in (selected if profile == "main" else tasks)
    ]
    if profile != "legacy":
        for group, rows in SEEDS.items():
            for i in range(len(rows) * len(RULES[group])):
                result.append(Stream("latentgym", group, i * STREAM_LENGTH, STREAM_LENGTH))
        result.append(Stream("orbit", "mastermind", 0, len(ORBIT["mastermind"])))
    return tuple(result)
