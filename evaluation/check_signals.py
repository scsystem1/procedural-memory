"""Reproducible feedback-only controls. No LLM and no access to hidden task state."""
import re
from statistics import mean

from . import run_online, score_stream, streams


def threshold(value):
    def act(obs):
        offer = float(obs.split()[-1].rstrip("."))
        return "[accept]" if offer >= value else "[continue]"
    return act


def fit_threshold(history):
    # Start at the low threshold. A miss above it rules that world out.
    for trace in history:
        offer = float(trace.observations[-2].split()[-1].rstrip("."))
        if offer >= 0.8 or (offer >= 0.6 and not trace.success):
            return lambda: threshold(0.8)
    return lambda: threshold(0.6)


def buttons(mode):
    """Sample each eligible arm once. Optionally repeat or exclude a known winner."""
    arms = []
    choice = None
    fallback = None

    def act(obs):
        nonlocal choice, fallback
        if obs.endswith("turn 1."):
            arms[:] = ["red", "blue", "green", "yellow", "purple"]
            win = re.search(r"(\w+) correct,", obs)
            if win and mode == "repeat":
                return f"[select {win[1]}]"
            if win and mode == "exclude":
                arms.remove(win[1])
            choice = None
            fallback = arms[0]
        elif "returned 1" in obs and choice is None:
            choice = obs.split()[0]
        if arms:
            return f"[{arms.pop(0)}]"
        return f"[select {choice or fallback}]"
    return act


def fit_buttons(history):
    # Start by repeating a known winner. Use only actual repeat attempts as evidence.
    repeated = []
    for trace in history:
        outcomes = [o.split() for o in trace.observations if ", score " in o]
        repeated.extend(b[3] == "correct," for a, b in zip(outcomes, outcomes[1:])
                        if a[3] == "correct," and a[2] == b[2])
    mode = "exclude" if repeated and not any(repeated) else "repeat"
    return lambda: buttons(mode)


def main():
    print("Scripted online controls. All ten tasks in every stream count.")
    print("Secretary                 success")
    for label, prepare in [("fixed 0.60", lambda h: lambda: threshold(0.6)),
                           ("fit cutoff", fit_threshold)]:
        success = []
        for s in streams():
            if s.group != "secretary":
                continue
            success.append(score_stream(s, run_online(s, prepare))["success"])
        print(f"{label:25} {mean(success):7.3f}")
    print("Bandits                   round 1  rounds 2–5    all five")
    for label, prepare in [("sample", lambda h: lambda: buttons("sample")),
                           ("always repeat on win", lambda h: lambda: buttons("repeat")),
                           ("fit repeat/exclude", fit_buttons)]:
        first, later, overall = [], [], []
        for s in streams():
            if s.group != "bandits":
                continue
            metrics = score_stream(s, run_online(s, prepare))
            first.append(metrics["round_1"])
            later.append(metrics["rounds_2_to_5"])
            overall.append(metrics["mean_score"])
        print(f"{label:25} {mean(first):7.3f} {mean(later):11.3f} {mean(overall):11.3f}")


if __name__ == "__main__":
    main()
