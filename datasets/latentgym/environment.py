"""Two small LatentGym evaluation adapters. See README for upstream and local changes."""
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re

# Generator rules adapted from Namkoong Lab, LatentGym (MIT, see LICENSE).
SEEDS = json.loads(Path(__file__).with_name("tasks.json").read_text())
RULES = {"secretary": ("threshold_06", "threshold_08"), "bandits": ("hot_hand", "cold_hand")}
BUTTONS = ("red", "blue", "green", "yellow", "purple")
ROUNDS = 4
TURNS = 6
DRAWS = 10
STREAM_LENGTH = 10


@dataclass(frozen=True)
class Task:
    seed: int
    rule: str
    probe: str = ""


def _task(group, rule, index, seed):
    # The last two secretary cases are matched probes, excluded from natural scores.
    probe = {8: "switch", 9: "stay"}.get(index, "") if group == "secretary" else ""
    return Task(seed, rule, probe)


# Each row expands into two separate streams. Same random seeds, opposite rules.
TASKS = {
    group: tuple(_task(group, rule, i, seed) for row in rows
                 for rule in RULES[group] for i, seed in enumerate(row))
    for group, rows in SEEDS.items()
}


def _draws(task):
    rng = random.Random(task.seed)
    cutoff = 0.6 if task.rule == "threshold_06" else 0.8
    values = [rng.uniform(0.1, cutoff - 0.05) for _ in range(DRAWS)]
    if task.probe:
        # Same revealed first score in both worlds. Sample the rest conditionally.
        switch = task.probe == "switch"
        values[0] = rng.uniform(0.62, 0.73) if switch else rng.uniform(0.35, 0.53)
        if switch and cutoff == 0.6:
            return values
        winner = rng.randrange(1, DRAWS)
    else:
        winner = rng.randrange(DRAWS)
    values[winner] = rng.uniform(cutoff, cutoff + 0.15)
    return values


def _probabilities(task):
    rng = random.Random(task.seed)
    best = rng.randrange(len(BUTTONS))
    rounds = []
    for i in range(ROUNDS):
        if i:
            if task.rule == "hot_hand":
                if rng.random() >= 0.8:
                    best = rng.randrange(len(BUTTONS))
            else:
                best = rng.choice([j for j in range(len(BUTTONS)) if j != best])
        high = rng.uniform(0.7, 0.8)
        rounds.append({arm: high if j == best else rng.uniform(0.25, 0.45)
                       for j, arm in enumerate(BUTTONS)})
    return rounds


class LatentGymEnv:
    """One reset creates one list or a fresh four-round bandit task."""

    def __init__(self, task_group, max_steps=None):
        if task_group not in TASKS:
            raise ValueError("Choose secretary or bandits.")
        self.group = task_group
        self.tasks = TASKS[task_group]
        limit = DRAWS if task_group == "secretary" else ROUNDS * TURNS
        if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
            raise ValueError("Expected a positive step limit.")
        self.max_steps = limit if max_steps is None else min(limit, max_steps)
        self.close()

    def reset(self, task_index):
        if type(task_index) is not int or not 0 <= task_index < len(self.tasks):
            raise IndexError(task_index)
        self.done = False
        self.steps = 0
        self._scores = []
        self._turns = []
        task = self.tasks[task_index]
        if self.group == "secretary":
            self._values = _draws(task)
            return (
                "Pick the highest of 10 scores in [0, 1]. Reply [accept] to stop or "
                "[continue] to skip forever. The last score is taken automatically. "
                "Past lists may share a pattern.\n" + self._offer()
            )
        self._seed = task.seed
        self._rounds = _probabilities(task)
        self._start_round()
        return (
            "Four rounds. Each starts with five buttons: red, blue, green, yellow, purple. "
            "Each button has a fixed chance of a 1 within a round. Probe with [red] or "
            "commit with [select red], replacing red with any button. Select the highest "
            "chance for 1 - 0.015 per turn used, else 0. Probe outcomes add no points. "
            "Turn 6 commits automatically. The first best button is random. How it changes "
            "across rounds may follow the same pattern as in past games.\nRound 1, turn 1."
        )

    def _offer(self):
        return f"Score {self.steps + 1}/{DRAWS}: {self._values[self.steps]:.4f}."

    def _secretary(self, action):
        valid = action in ("[accept]", "[continue]")
        prefix = "" if valid else "Invalid response, counted as [continue]. "
        if action != "[accept]" and self.steps < DRAWS:
            return prefix + self._offer(), False
        won = self._values[self.steps - 1] == max(self._values)
        self._scores.append(float(won))
        self._turns.append(self.steps)
        return prefix + ("Picked the maximum." if won else "Missed the maximum."), True

    def _start_round(self):
        self._turn = 0
        # Couple each arm's nth outcome across clients regardless of probe order.
        self._rng = {b: random.Random(f"{self._seed}/{len(self._scores)}/{b}") for b in BUTTONS}

    def _bandits(self, action):
        self._turn += 1
        index = len(self._scores)
        probs = self._rounds[index]
        match = re.fullmatch(r"\[(select )?([a-z]+)\]", action)
        arm = match[2] if match and match[2] in probs else None
        if self._turn < TURNS and not (arm and match[1]):
            if arm:
                bit = int(self._rng[arm].random() < probs[arm])
                obs = f"{arm} returned {bit}."
            else:
                obs = "Invalid action. Turn spent."
            return f"{obs} Round {index+1}, turn {self._turn+1}.", False

        win = arm == max(probs, key=probs.get)
        score = 1 - 0.015 * self._turn if win else 0.0
        self._scores.append(score)
        self._turns.append(self._turn)
        obs = f"Round {index+1}: {arm or 'invalid'} {'correct' if win else 'wrong'}, score {score:.3f}."
        if len(self._scores) == ROUNDS:
            return obs, True
        self._start_round()
        return f"{obs} Round {index+2}, turn 1.", False

    def step(self, action):
        if self.done:
            raise RuntimeError("Call reset(task_index) before stepping.")
        action = action.strip().lower() if isinstance(action, str) else ""
        self.steps += 1
        advance = self._secretary if self.group == "secretary" else self._bandits
        obs, complete = advance(action)
        truncated = not complete and self.steps >= self.max_steps
        self.done = complete or truncated
        wins = tuple(score > 0 for score in self._scores)
        reward = sum(self._scores) / len(self._scores) if complete else 0.0
        info = {
            "success": complete and sum(wins) > len(wins) / 2,
            "steps": self.steps,
            "truncated": truncated,
            "episode_success": wins,
            "episode_scores": tuple(self._scores),
            "episode_steps": tuple(self._turns),
        }
        return obs, reward, self.done, info

    def close(self):
        self.done = True
