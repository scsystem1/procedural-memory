"""Per-stream metrics. Every task counts, including the first."""
from statistics import mean

from pm_latentgym.environment import ROUNDS


def score_stream(stream, results, *, mode="online"):
    """Score a full stream or, only for an optional frozen run, its ordered suffix."""
    rows = tuple(results)
    if mode == "online":
        expected = stream.online
    elif mode == "frozen" and 0 < len(rows) < stream.size:
        expected = stream.online[-len(rows):]
    else:
        raise ValueError("Choose online for a full stream or frozen for a nonempty suffix.")
    if tuple(r.index for r in rows) != tuple(expected):
        raise ValueError("Expected all results for this stream and mode, in order.")
    metrics = {
        "tasks": len(rows),
        "mean_steps": mean(len(r.trace.actions) for r in rows),
    }
    if stream.group == "bandits":
        # External truncation leaves any missing rounds worth zero.
        scores = [r.episode_scores + (0.0,) * (ROUNDS - len(r.episode_scores)) for r in rows]
        metrics["mean_score"] = mean(x for s in scores for x in s)
        metrics["round_1"] = mean(s[0] for s in scores)
        metrics["rounds_2_to_5"] = mean(x for s in scores for x in s[1:])
    else:
        metrics["success"] = mean(r.trace.success for r in rows)
    metrics["truncated"] = sum(r.trace.truncated for r in rows)
    return metrics
