# LatentGym paired streams

These two local environments use the natural task generators from [LatentGym](https://arxiv.org/html/2606.15306v2), pinned to [ed499f8](https://github.com/namkoong-lab/LatentGym/tree/ed499f804fecb83d28904e247b2eae5043aff46c). Each group has **20 streams of 10 tasks**, giving 200 Secretary tasks and 200 Bandits tasks. Each task starts with a fresh environment. The hidden rule stays the same throughout a stream.

The generator logic is covered by the included [MIT license](LICENSE). The prompts, task schedule and scoring are local choices. Report these as custom evaluations. No model, training package or TextArena installation is required.

## Reproducible task order

Generate the 200 distinct seeds with `random.Random(842617).sample(range(100000, 1000000), 200)` in Python 3.11. The first 100 form the Secretary rows and the remaining 100 form the Bandits rows. The checked-in [manifest](tasks.json) fixes their order.

Each of the 10 rows in a group expands to two **separate** streams with the same seeds. The first row gives task indices 0–9 under one rule and 10–19 under the other. Use `pm_eval.streams()` for [stream boundaries](../../evaluation/README.md). The raw environment accepts a flat index for compatibility with the other clients.

For online evaluation, start with empty memory, play all 10 tasks in order and score each first attempt. Only completed earlier tasks in the same stream may supply experience. Clear all cross-task state between streams, including between members of a pair.

Do not feed indices, seeds, rule names, hidden values or private environment fields to the agent. For uncertainty estimates resample the 10 matched pairs as blocks. Paired streams share randomness.

## Secretary

One reset generates one list of 10 offers. The paired rules use [thresholds of 0.60 and 0.80](https://github.com/namkoong-lab/LatentGym/blob/ed499f804fecb83d28904e247b2eae5043aff46c/latentgym/envs/secretary/latents.py#L298-L326), in that order. Exactly one offer reaches the threshold. All 10 tasks in each stream follow the same sampling procedure. Matching seeds preserves the winning position across the two streams while the scores vary with the threshold.

Reply `[accept]` to take the current offer or `[continue]` to skip it permanently. Invalid responses skip, and the final offer is taken automatically. Selecting the maximum earns one point. All other choices earn zero. Binary feedback avoids disclosing hidden values through partial credit.

## Bandits

One reset starts **five linked rounds with six turns per round**, up to 30 actions. Keep the current conversation through all five rounds in every condition. A fresh best button is drawn at the start of each task. The [Hot Hand and Cold Hand rules](https://github.com/namkoong-lab/LatentGym/blob/ed499f804fecb83d28904e247b2eae5043aff46c/latentgym/envs/bandits/latents.py#L383-L418) govern changes within a task. Hot Hand keeps the best button with probability 0.8 and otherwise samples uniformly from all five, giving a total repeat probability of 0.84. Cold Hand always changes it.

- Use `[red]` for a binary sample or `[select red]` to commit. Available colors are red, blue, green, yellow and purple. Sampling earns no points. Turn six commits even a bare color. Invalid actions consume a turn and an invalid final action loses the round.
- Choosing the best button earns `1 - 0.015 * turns` including the commitment turn. Other choices earn zero. After a miss the agent learns only that its choice was incorrect.
- Matching seeds gives identical first-round probabilities for each pair. Within each round the nth sample of a particular button uses the same random draw across policies, regardless of intervening actions. Later rounds can have different best buttons across the pair.
- Track round 1 separately from rounds 2–5 to distinguish initial exploration from reuse of the transition rule. Terminal reward averages all five round scores. The `success` flag requires at least three correct rounds. Log `episode_scores`, `episode_success` and `episode_steps` separately. An externally truncated task gets zero reward. Count missing rounds as zero in fixed-denominator reporting.

## Offline checks

Run `python datasets/tests/test_latentgym.py` from the repository root after installing the package. The tests cover stream pairing, natural sampling, scoring, feedback, resets and turn limits.
