"""Single-game Mastermind with GEM black/white feedback and a five-guess budget."""
import json
from pathlib import Path
import re

TASKS = json.loads(Path(__file__).with_name("tasks.json").read_text())
GUESSES = 5
INSTRUCTIONS = (
    "Infer a code of three distinct digits from 1 to 6 in at most five guesses. "
    "Black counts correct digits in the correct position. White counts correct "
    "digits in a different position. Each guess must also have three distinct "
    "digits from 1 to 6. Do not repeat a guess. "
    r"Reply with three digits or \boxed{a b c} using digits for a, b and c."
)


def _parse(action):
    if not isinstance(action, str):
        return None
    boxes = re.findall(r"\\boxed\{(\d+(?:\s+\d+)*)\}", action)
    raw = boxes[-1] if boxes else action.strip()
    if not re.fullmatch(r"\d+(?:\s+\d+)*", raw):
        return None
    try:
        return tuple(map(int, raw if raw.isdigit() and len(raw) == 3 else raw.split()))
    except ValueError:
        return None


class OrbitEnv:
    """Keep the existing client name for compatibility with the initial adapter."""

    def __init__(self, task_group, max_steps=GUESSES):
        if task_group not in TASKS or type(max_steps) is not int or max_steps < 1:
            raise ValueError("Choose mastermind and a positive step limit.")
        self.tasks = TASKS[task_group]
        self.max_steps = min(max_steps, GUESSES)
        self.close()

    def reset(self, task_index):
        if type(task_index) is not int or not 0 <= task_index < len(self.tasks):
            raise IndexError(task_index)
        self._target = tuple(map(int, self.tasks[task_index]))
        self._guesses = set()
        self.steps = 0
        self.done = False
        return INSTRUCTIONS + "\nGuess 1."

    def step(self, action):
        if self.done:
            raise RuntimeError("Call reset(task_index) before stepping.")
        self.steps += 1
        guess = _parse(action)
        correct = guess == self._target
        if correct:
            obs = "Correct."
        elif guess is None:
            obs = "Invalid format. Game ended."
        elif self.steps == GUESSES:
            obs = "No guesses left."
        elif len(guess) != 3 or len(set(guess)) != 3 or any(d < 1 or d > 6 for d in guess):
            obs = "Invalid guess. Use three distinct digits from 1 to 6."
        elif guess in self._guesses:
            obs = "Already guessed."
        else:
            self._guesses.add(guess)
            black = sum(a == b for a, b in zip(self._target, guess))
            white = len(set(self._target).intersection(guess)) - black
            obs = f"{black} black, {white} white."

        complete = correct or guess is None or self.steps == GUESSES
        truncated = not complete and self.steps >= self.max_steps
        self.done = complete or truncated
        if not self.done:
            obs += f"\nGuess {self.steps + 1}."
        return obs, float(correct), self.done, {
            "success": correct, "steps": self.steps, "truncated": truncated,
        }

    def close(self):
        self._target = None
        self.done = True
