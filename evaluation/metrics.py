"""Score a complete stream without mixing diagnostics into task metrics."""
from statistics import mean


def score_stream(stream, results, *, mode="frozen"):
    """Return evaluator-only metrics. Missing rounds after early truncation score zero."""
    if mode not in ("frozen", "online"):
        raise ValueError("Choose frozen or online.")
    expected = stream.online if mode == "online" else (*stream.test, *stream.diagnostic)
    rows = tuple(results)
    if tuple(r.index for r in rows) != tuple(expected):
        raise ValueError("Expected all results for this stream and mode, in order.")
    main = [r for r in rows if r.index not in stream.diagnostic]
    metrics = {
        "tasks": len(main),
        "mean_steps": mean(len(r.trace.actions) for r in main),
        "truncated": sum(r.trace.truncated for r in main),
    }
    if stream.group == "bandits":
        scores = [r.episode_scores + (0.0,) * (4 - len(r.episode_scores)) for r in main]
        metrics["round_1"] = mean(s[0] for s in scores)
        metrics["rounds_2_to_4"] = mean(x for s in scores for x in s[1:])
    elif stream.group == "mastermind":
        episodes = [r.episode_success + (False,) * (3 - len(r.episode_success)) for r in main]
        metrics["episode_1"] = mean(e[0] for e in episodes)
        metrics["episode_3"] = mean(e[2] for e in episodes)
        metrics["any_episode"] = mean(any(e) for e in episodes)
    else:
        metrics["success"] = mean(r.trace.success for r in main)
    if stream.group == "secretary" and mode == "frozen":
        # The lower-threshold stream is first in each matched pair.
        expected_action = "[accept]" if stream.start // stream.size % 2 == 0 else "[continue]"
        metrics["switch_correct"] = rows[-2].trace.actions[0].strip().lower() == expected_action
        metrics["stay_correct"] = rows[-1].trace.actions[0].strip().lower() == "[continue]"
    return metrics
