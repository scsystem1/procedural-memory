"""Dataset boundaries for online learning and fixed-history comparisons."""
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
    support: int
    probes: int = 0

    @property
    def name(self):
        return f"{self.benchmark}/{self.group}/{self.start}"

    @property
    def build(self):
        return range(self.start, self.start + self.support)

    @property
    def test(self):
        return range(self.build.stop, self.start + self.size - self.probes)

    @property
    def diagnostic(self):
        return range(self.test.stop, self.start + self.size)

    @property
    def online(self):
        # Keep unseen codes and custom paired probes out of online training.
        return self.build if self.benchmark == "orbit" else range(self.start, self.test.stop)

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
        Stream(benchmark, group, 0, len(tasks[group]), 4)
        for benchmark, tasks, selected in old
        for group in (selected if profile == "main" else tasks)
    ]
    if profile != "legacy":
        for group, rows in SEEDS.items():
            for i in range(len(rows) * len(RULES[group])):
                result.append(Stream("latentgym", group, i * STREAM_LENGTH,
                                     STREAM_LENGTH, 4, 2 if group == "secretary" else 0))
        result.append(Stream("orbit", "mastermind", 0, len(ORBIT["mastermind"]), 80))
    return tuple(result)
