# Online evaluation

A stream is a fixed sequence of tasks. **Start with empty memory, score every task once, then let its public trajectory become available for the next task.** There is no prescribed warm-up, test split or special diagnostic position. Each environment reset starts a fresh conversation. Clear all accumulated memory on a stream boundary, including between paired LatentGym streams.

| Main group | Streams × tasks | One task | Main metric |
| --- | ---: | --- | --- |
| ALFWorld Clean and Pick Two | 2 × 100 | One goal, up to 50 actions | Success |
| WebArena Map and Shopping | 2 × 100 | One goal, up to 30 actions | Success |
| [LatentGym Secretary](../datasets/latentgym/README.md) | 20 × 10 | One list of ten offers | Picked the maximum |
| [LatentGym Bandits](../datasets/latentgym/README.md) | 20 × 10 | Five rounds, up to six actions per round | Mean net score over all five rounds |
| [Mastermind](../datasets/orbit/README.md) | 1 × 100 | One fresh code, up to five guesses | Solved within five guesses |

The main profile has 45 streams and 900 tasks. Use `streams("legacy")` for the original 10 groups or `streams("full")` to add those six other original groups to main.

## Example

The following runs without a model. Both scripted conditions face the same first pair of Secretary streams. The adaptive policy sees no history on the first list and up to nine earlier trajectories on the last. The next stream starts empty.

```python
from pm_eval import streams, run_online, score_stream
from pm_eval.check_signals import fit_threshold

pair = [s for s in streams() if s.group == "secretary"][:2]
for s in pair:
    direct = run_online(s, fit_threshold, history_size=0)
    adaptive = run_online(s, fit_threshold)
    print(s.name, score_stream(s, direct), score_stream(s, adaptive))
```

`run_online(stream, prepare)` calls `prepare(history)` before each task. It receives a tuple of public `Trace` objects with observations, actions, final reward, success and truncation. It returns a `new_agent` factory. The runner calls this factory once per task. Each actor receives one observation at a time and returns an action string. Keep all current-task feedback across Bandits rounds or Mastermind guesses in every condition.

`history_size` caps the number of whole previous tasks. Use 0 for direct play, a positive number for a rolling window, or `None` (default) for the entire earlier stream. The caller controls the model, text distillation and neural writes. Process each completed trajectory only once if updating incrementally. Clear the old dialogue, caches, learned adapters and retrieval state between streams. Keep manifests, task indices and evaluator records out of model inputs.

## Four conditions

| Condition | What crosses a task boundary |
| --- | --- |
| Direct | Nothing |
| Raw ICL | The selected public trajectories in order, including failures |
| ReasoningBank-style | A text memory distilled from previous successes and failures |
| Neural memory | State written from previous trajectories, with the original conversation and KV cache removed |

Match the task order, model, action limits, tools, generation budget and grading settings. Log actual input lengths, memory sizes and update costs. For WebArena see [setup and isolation](../README.md). Extra runner keywords are passed to the environment constructor.

Report results by group, including cumulative online performance. For Bandits, also report round 1 and rounds 2–5 separately. These are breakdowns of the same tasks. Paired LatentGym streams share random seeds, so use seed pairs as blocks for uncertainty estimates. `python -m pm_eval.check_signals` checks both LatentGym groups with simple scripted online policies that know the possible rule families.

## Optional comparisons

- Online conditions can collect different trajectories. For an experiment requiring identical history, choose a prefix length explicitly with `collect_support(stream, new_agent, count=k)`. Reuse that prefix in `run_frozen(stream, prefix, prepare)` and call `score_stream(stream, results, mode="frozen")` on the remaining tasks. Preparation occurs once. Start each target with identical frozen state. No dataset prescribes a value for `k`.
- For Mastermind, `pm_eval.relabel_mastermind(history, seed=42)` independently permutes the digits in each past game while preserving feedback. Use normalized three-digit or boxed actions. This checks sensitivity to eliminating previous solutions. Renamed codes can coincide with future targets by chance. Apply the same transformations across methods and report this separately.
