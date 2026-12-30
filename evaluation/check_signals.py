"""Reproducible feedback-only controls. No LLM and no access to hidden task state."""
import re
from statistics import mean

from . import collect_support, run_frozen, score_stream, streams


def threshold(value):
    def act(obs):
        offer = float(obs.split()[-1].rstrip("."))
        return "[accept]" if offer >= value else "[continue]"
    return act


def fit_threshold(history):
    # The collector sees all ten offers by always continuing.
    peak = max(float(o.split()[-1].rstrip(".")) for t in history for o in t.observations[:-1])
    return lambda: threshold(0.8 if peak >= 0.8 else 0.6)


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
    # The collector always repeats a correct selection on the following round.
    repeated = []
    for trace in history:
        outcomes = [" correct," in o for o in trace.observations if ", score " in o]
        repeated.extend(b for a, b in zip(outcomes, outcomes[1:]) if a)
    mode = "repeat" if any(repeated) else ("exclude" if repeated else "sample")
    return lambda: buttons(mode)


def main():
    print("Scripted controls only. Each row is averaged over held-out tasks.")
    print("Secretary                 natural  switch-action  stay-action")
    for label, prepare in [("fixed 0.70", lambda h: lambda: threshold(0.7)),
                           ("fit cutoff", fit_threshold)]:
        natural, switch, stay = [], [], []
        for s in streams():
            if s.group != "secretary":
                continue
            prefix = collect_support(s, lambda: threshold(1.0))
            rows = run_frozen(s, prefix, prepare)
            metrics = score_stream(s, rows)
            natural.append(metrics["success"])
            switch.append(metrics["switch_correct"])
            stay.append(metrics["stay_correct"])
        print(f"{label:25} {mean(natural):7.3f} {mean(switch):14.3f} {mean(stay):12.3f}")
    print("Bandits                   round 1  rounds 2–4")
    for label, prepare in [("sample", lambda h: lambda: buttons("sample")),
                           ("always repeat on win", lambda h: lambda: buttons("repeat")),
                           ("fit repeat/exclude", fit_buttons)]:
        first, later = [], []
        for s in streams():
            if s.group != "bandits":
                continue
            prefix = collect_support(s, lambda: buttons("repeat"))
            metrics = score_stream(s, run_frozen(s, prefix, prepare))
            first.append(metrics["round_1"])
            later.append(metrics["rounds_2_to_4"])
        print(f"{label:25} {mean(first):7.3f} {mean(later):11.3f}")


if __name__ == "__main__":
    main()
