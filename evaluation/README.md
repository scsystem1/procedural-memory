# Comparing memory across tasks

Use **frozen history** to compare memory representations on identical data. Use a separate **online** run for learning curves. A model may change the trajectories it collects online, so differences in online scores can also reflect data collection.

## Schedule

Within a stream a task is one environment reset. Use a fresh conversation for each reset. Keep all dialogue within a task for every condition, including the four Bandits rounds or three Mastermind episodes. Never train on the held-out Mastermind codes or on the Secretary probes.

| Main group | Streams × tasks | Online per stream | Frozen build + test + probes per stream |
| --- | ---: | ---: | ---: |
| ALFWorld Clean and Pick Two | 2 × 100 | 100 | 4 + 96 + 0 |
| WebArena Map and Shopping | 2 × 100 | 100 | 4 + 96 + 0 |
| [LatentGym Secretary](../datasets/latentgym/README.md) | 20 × 10 | 8 | 4 + 4 + 2 |
| [LatentGym Bandits](../datasets/latentgym/README.md) | 20 × 10 | 10 | 4 + 6 + 0 |
| [ORBIT / GEM Mastermind](../datasets/orbit/README.md) | 1 × 120 | 80 | 80 + 40 + 0 |

These are alternative runs over the same manifest. The online column overlaps the frozen columns. For the main frozen run there are 256 build tasks, 624 test tasks and 40 diagnostics. Use `streams("legacy")` for the original 10 groups or `streams("full")` to add the six other original groups to main. A stream boundary clears all history, trained adapters, cached keys and values, summaries, and any retrieval store. The caller owns this state.

## Why these tasks

[ORBIT](https://arxiv.org/html/2602.04089) evaluates adaptation to partial feedback across repeated attempts. [HExA, Appendix F.8.2 and Table 17](https://arxiv.org/html/2606.29315) also tests transfer **between** codes. For Qwen3-8B on 40 held-out codes, any-episode success is 36.7% without cross-code memory, 49.2% with retrieved trajectories and 64.0% with HExA skills. First-episode success is 9.2%, 9.2% and 7.9%, respectively. Retrieved experience helps mainly after observing feedback on the new code. The published experiment uses different prompts and memory construction. These numbers do not predict 4B performance or the effect of a fixed four-game prefix.

[LatentGym, Table 4](https://arxiv.org/html/2606.15306v2) reports a 15% relative first-to-last reward increase on Secretary for the starting Qwen3-8B model. The paired probes, shortened Bandits games and frozen split here require separate validation. Use Secretary to check whether the model changes actions when it should. Use Bandits to study how noisy evidence affects exploration and stopping decisions.

## Example

The following runs without a model. It collects the prefix once and uses two deterministic policies on the same four natural target lists and two probes.

```python
from pm_eval import streams, collect_support, run_frozen, run_online, score_stream
from pm_eval.check_signals import threshold, fit_threshold

s = next(x for x in streams() if x.group == "secretary")
prefix = collect_support(s, lambda: threshold(1.0))

def fixed(history):
    return lambda: threshold(0.70)

direct = run_frozen(s, prefix, fixed, history_size=0)
adapted = run_frozen(s, prefix, fit_threshold, history_size=4)
for results in (direct, adapted):
    print(score_stream(s, results))

curve = run_online(s, fixed, history_size=0)
print(score_stream(s, curve, mode="online"))
```

- `collect_support(stream, new_agent)` calls `new_agent()` for each build task. Each fresh actor receives one observation at a time and returns one action string. The actor maintains its own current conversation. Use a single collector and save its prefix locally for reuse. Never provide the task manifest, private environment or evaluator records to the model.
- `prepare(history)` receives a tuple of public `Trace` objects before seeing a target. Each trace has an opening observation, alternating actions and new observations, plus terminal reward, success and truncation. It returns a `new_agent` factory. For frozen runs preparation happens once. Create a clean actor from that same frozen state for each target. Do not write target feedback into shared state. The API cannot reset mutable state held in a model service or Python closure.
- `run_online(stream, prepare)` calls preparation on earlier trajectories before each reset, starting empty. Each condition collects its own history. Recompute from the supplied prefix or maintain a stream-local incremental update. Do not ingest the same trajectory twice.
- `history_size` caps the number of whole tasks at the smaller of the requested and available counts. Use 0 for no past tasks, 1, 2 or 4 for short comparisons, or `None` (default) for all available tasks. The prefix of 80 Mastermind games is the full memory pool. Use the same preselected subset for a short comparison. A retrieval run over all 80 is a separate setting. Match the selected history before encoding it and log actual token counts, model calls and memory sizes. Web pages can be large. Use one deterministic observation filter across methods.
- `score_stream` requires the complete run in order. It excludes Secretary probes from all natural metrics and scores their first actions separately. For externally shortened tasks it assigns zero to missing rounds or episodes. Use default step limits for primary scores.
- Extra keywords go to the environment constructor, including WebArena's explicit judge opt-in. See [setup and isolation](../README.md). Keep the collector, task order, observations, judge, step limits, generation budget and seeds matched. A server-side site reset is separate from a chat reset.

## Four conditions to implement with the same actor

| Condition | What crosses a task boundary |
| --- | --- |
| Direct | Nothing. Keep current-task feedback. |
| Raw ICL | The selected public trajectories, including failures, in chronological order. |
| ReasoningBank-style | A text memory distilled from the same successes and failures. Log its construction and retrieval cost. |
| Neural memory | State written from the same history. Remove the original dialogue and KV cache before the new task, then restore the same frozen state before each target. |

The package supplies data, scheduling, public histories and scoring. Model calls, text distillation and neural writes are external callbacks. A length-matched comparison and an equal-source-history comparison answer different questions.

## Reading the results

- Report success per group, paired target differences and action counts. For online runs show cumulative success. Avoid averaging across unrelated reward scales.
- Secretary measures acquisition of a concise threshold. Report switch and stay first actions separately from natural success. Bandits primarily measures rounds 2–4 net score. Report the first round and a simple repeat-on-win policy alongside it. Use the matched seed row as the unit of resampling.
- Mastermind tests transfer of search strategy to unseen codes. Report first, third and any-episode success separately. Replaying a solution within a code is possible. A finite code inventory also permits elimination of previous solutions. Use the original disjoint 80/40 split for the main result.
- Hidden state alone does not establish that a skill is hard to verbalize. Compare to a strong text memory at several budgets. A positive ICL gain over direct play is an important feasibility check before interpreting a difference between text and neural memory.

### Optional Mastermind sensitivity check

Call `pm_eval.relabel_mastermind(history, seed=42)` during preparation. It consistently renames digits within each historical game using independent permutations, preserving all feedback. Use only three-digit or boxed actions without free-form reasoning. Apply the same transform to all memory methods and keep test inputs fixed. Average over multiple seeds. This breaks the original elimination cue but also changes digit preferences. Renamed codes can coincide with test codes by chance, so report this control separately from the unseen-code result.
