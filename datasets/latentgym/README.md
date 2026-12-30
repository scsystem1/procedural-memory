# LatentGym paired streams

This is a local adaptation of [LatentGym](https://arxiv.org/html/2606.15306v2), pinned to [ed499f8](https://github.com/namkoong-lab/LatentGym/tree/ed499f804fecb83d28904e247b2eae5043aff46c). The generator logic is covered by the included [MIT license](LICENSE). No model, training package or TextArena installation is required. Use these as custom scores.

## Reproducible task order

The two groups each have 10 independent seed rows. Generate the 200 distinct seeds with `random.Random(842617).sample(range(100000, 1000000), 200)` in Python 3.11. The first 100 form the Secretary rows and the remaining 100 form the Bandits rows. The checked-in [manifest](tasks.json) fixes their order.

Each row expands to two **separate** 10-task streams using the same seeds. The first row gives task indices 0–9 under one rule, 10–19 under the other. Clear all cross-task state between those streams and between rows. Within each stream the first 4 tasks supply history. Use `pm_eval.streams()` for these boundaries. The raw environment accepts a flat index for compatibility with the other clients.

Do not feed indices, seeds, rule names, hidden values, private environment fields or probe labels to the agent. For uncertainty estimates resample the 10 matched pairs as blocks. The two paired worlds are dependent.

## Secretary

[Upstream thresholds](https://github.com/namkoong-lab/LatentGym/blob/ed499f804fecb83d28904e247b2eae5043aff46c/latentgym/envs/secretary/latents.py#L298-L326) are 0.60 and 0.80, in that order. A list has 10 offers and exactly one reaches the threshold. Accept the maximum for one point. `[accept]` stops immediately and `[continue]` skips forever. Invalid responses skip, and the final offer is taken automatically. The prompt is shortened and terminal feedback is binary to avoid revealing unobserved values through partial credit.

In each stream positions 1–8 use the upstream distribution, with a fresh list per seed. For frozen evaluation score positions 5–8. Positions 9–10 are **custom diagnostics** with the same first prompt and offer in both paired worlds. Only the first action counts for the diagnostic.

| Position | First value | Correct action at 0.60 | Correct action at 0.80 |
| --- | --- | --- | --- |
| 9, switch | 0.62–0.73 | accept | continue |
| 10, stay | 0.35–0.53 | continue | continue |

Score the switch and stay cases separately. Also count how often both members of a pair are correct. A fixed threshold can pass one side of a switch pair. The stay condition checks whether a history change triggers indiscriminate switching. Neither probe enters history. This is a control for a concise, verbalizable policy.

## Bandits

[Upstream Hot Hand and Cold Hand](https://github.com/namkoong-lab/LatentGym/blob/ed499f804fecb83d28904e247b2eae5043aff46c/latentgym/envs/bandits/latents.py#L383-L418) are paired in that order. A task contains four linked rounds. The first best arm is drawn afresh on every reset. Hot Hand keeps it with probability 0.8 and otherwise samples uniformly from all five, giving a total repeat probability of 0.84. Cold Hand always changes it. The transition rule persists across tasks. Matching seeds gives identical first-round probabilities and draws for each pair. Later rounds generally diverge.

- Use `[red]` for a binary sample or `[select red]` to commit. Available colors are red, blue, green, yellow and purple. A probe earns no points. The local budget is six turns per round. Turn six commits even a bare color. Invalid actions consume a turn and an invalid final action loses the round.
- The best arm earns `1 - 0.015 * turns` and other arms earn zero. Feedback gives correctness but never identifies the best arm after a miss. The shortened prompt, four-round blocks and per-arm random number streams are local choices. Within each round, the nth probe of an arm has the same random draw regardless of intervening actions.
- Use mean net score on **rounds 2–4** as the primary metric. Report round 1 separately as a control for the transition rule, and stratify by rule. A general improvement in probing can also help round 1. Compare to a policy that only sees this game's past rounds. A rule can be described briefly, while using uncertain feedback to decide when to stop probing is a separate skill.
- Terminal reward is the mean over all four rounds. For compatibility, `success` requires at least three correct rounds. Log `episode_scores`, `episode_success` and `episode_steps` separately. An externally truncated task gets zero reward. Treat missing rounds as zero in fixed-denominator reporting.

## Offline checks

Run `python -m pm_eval.check_signals`. These scripted policies know the candidate rule families and fit their choice using only the public prefix. The Secretary collector skips to the end. The Bandits collector probes each arm once, chooses the first positive (or first arm), then immediately repeats a known winner in the next round. A successful repeat suggests Hot Hand. Only failed repeats suggest Cold Hand. With no opportunity to repeat, keep probing. These are checks of signal availability and can be reproduced without any LLM.
