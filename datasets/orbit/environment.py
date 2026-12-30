"""Offline evaluator for the three-episode ORBIT/GEM code inference task."""
import json
import re
from pathlib import Path

TASKS = json.loads(Path(__file__).with_name("tasks.json").read_text())
INSTRUCTIONS = (
    "Infer a code of three distinct digits from 1 to 6. The same code is used "
    "for three episodes of up to three guesses each. Black counts correct digits "
    "in the correct position. White counts correct digits in a different position. "
    "A failed third guess gets no counts. Do not repeat a guess within an episode. "
    r"Reply with three digits or \boxed{a b c} using digits for a, b and c."
)


def _parse(action):
    boxes = re.findall(r"\\boxed\{(\d+(?:\s+\d+)*)\}", action)
    raw = boxes[-1] if boxes else action.strip()
    if not re.fullmatch(r"\d+(?:\s+\d+)*", raw):
        return None
    try:
        return tuple(map(int, raw if raw.isdigit() and len(raw) == 3 else raw.split()))
    except ValueError:
        return None


class OrbitEnv:
    def __init__(self, task_group, max_steps=9):
        if task_group not in TASKS or max_steps < 1:
            raise ValueError("Choose a valid task group and a positive step limit.")
        self.tasks = TASKS[task_group]
        self.max_steps = max_steps
        self.close()

    def reset(self, task_index):
        if not 0 <= task_index < len(self.tasks):
            raise IndexError(task_index)
        self._target = tuple(map(int, self.tasks[task_index]))
        self._results = []
        self._guesses = set()
        self.steps = self._turn = 0
        self.done = False
        return INSTRUCTIONS + "\nEpisode 1, guess 1."

    def step(self, action):
        if self.done:
            raise RuntimeError("Call reset(task_index) before stepping.")
        self.steps += 1
        self._turn += 1
        guess = _parse(action)
        correct = guess == self._target
        if correct or guess is None or self._turn == 3:
            if correct:
                obs = "Correct."
            elif guess is None:
                obs = "Invalid format. Episode ended."
            else:
                # GEM withholds the counts on the last unsuccessful turn.
                obs = "No guesses left in this episode."
            self._results.append(correct)
            self._turn = 0
            self._guesses.clear()
        elif len(guess) != 3 or any(d < 1 or d > 6 for d in guess):
            obs = "Invalid guess. Use three digits from 1 to 6."
        elif guess in self._guesses:
            obs = "Already guessed in this episode."
        else:
            self._guesses.add(guess)
            black = sum(a == b for a, b in zip(self._target, guess))
            # Each target digit occurs once, even if a guess repeats a digit.
            white = len(set(self._target).intersection(guess)) - black
            obs = f"{black} black, {white} white."

        complete = len(self._results) == 3
        truncated = not complete and self.steps >= self.max_steps
        self.done = complete or truncated
        if not self.done:
            obs += f"\nEpisode {len(self._results) + 1}, guess {self._turn + 1}."
        success = any(self._results)
        return obs, float(self.done and success), self.done, {
            "success": success,
            "steps": self.steps,
            "truncated": truncated,
            "episode_success": self._results.copy(),
        }

    def close(self):
        self._target = None
        self.done = True
