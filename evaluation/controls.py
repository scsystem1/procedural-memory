"""Optional controls for distinguishing strategy transfer from answer recall."""
from dataclasses import replace
import random
import re

from pm_orbit.environment import INSTRUCTIONS


def relabel_mastermind(history, *, seed):
    """Independently permute digit identities in each completed game, keeping peg counts."""
    digits = "123456"
    rng = random.Random(seed)
    result = []
    # Keep the most recent games identically transformed across history-size sweeps.
    for trace in reversed(history):
        if not trace.observations or not str(trace.observations[0]).startswith(INSTRUCTIONS):
            raise ValueError("Expected Mastermind traces.")
        table = str.maketrans(digits, "".join(rng.sample(digits, len(digits))))
        actions = []
        for action in trace.actions:
            # Arbitrary explanatory prose may include counts or positions. Never
            # translate those numbers as if they were guesses.
            boxed = re.fullmatch(r"\\boxed\{(.+)\}", action.strip())
            guess = boxed[1] if boxed else action.strip()
            if not re.fullmatch(r"[1-6]{3}|[1-6]\s+[1-6]\s+[1-6]", guess):
                raise ValueError("Use action-only three-digit guesses for the relabeling control.")
            actions.append(action.translate(table))
        result.append(replace(trace, actions=tuple(actions)))
    return tuple(reversed(result))
