# Mastermind · AB(3,6)

Play **100 different codes in one continuous stream**. Each task has a fresh hidden code and one game with at most five guesses. Start with empty cross-task memory, score every game and carry experience forward in order. A correct guess immediately ends the task. No retries on the same code.

## Where the design comes from

- **Game and guess budget.** The generalized AB game is a variant of Mastermind. Both the target and every valid guess have three distinct symbols from a set of six. [Huang and Lin, Theorem 1 and Table 1](https://www.rosenbaum-games.de/3m/p1/Mastermind/2009LiTe01.pdf#page=10) give the optimal worst-case number of guesses. [Jäger and Peczarski, Eq. 2 and Table 1](https://arxiv.org/html/1306.1713#S2.T1) confirm that AB(3,6) takes five guesses in the worst case, counting the winning guess. This is a bound for optimal play with the full 120-code space. It makes no prediction about LLM performance.
- **Environment lineage.** [TextArena's single-player implementation, February 2025](https://github.com/TextArena/TextArena/blob/6964ab551a29033a2d8aee842476909eab04ceeb/textarena/envs/Mastermind/env.py) supports configurable length, alphabet and guess limit. [GEM PR 9](https://github.com/axon-rl/gem/pull/9) introduced its TextArena implementation. We follow [GEM's black and white feedback](https://github.com/axon-rl/gem/blob/4069f2f8d45f5047ac13221f7c90c8b19927d43a/gem/envs/game_env/mastermind.py) for legal guesses, with a shorter prompt, a distinct-digit check for submissions and binary task reward.
- **Earlier multi-episode protocol.** [ORBIT's configuration change](https://github.com/XiaofengLin7/ORBIT/commit/77187e05fe1553871d8ad9fdd57bf171b0a4a437) sets three guesses per episode and nine total steps. [ORBIT, Table 1](https://arxiv.org/html/2602.04089) studies adaptation across attempts. [HExA, Appendices D.1 and F.8.2](https://arxiv.org/html/2606.29315) uses 80 build and 40 held-out codes. The present stream measures transfer to a new code after each game. Scores are not directly comparable.
- **Local evaluation choice.** [MastermindEval, Section 4](https://arxiv.org/html/2503.05891) also evaluates 100 games, with different rules and scoring. Our 100-code sequence, online memory and inclusion of first-guess wins are project choices. The package and directory keep their original `pm_orbit` and `orbit` names for compatibility.

## Fixed order and scoring

Enumerate the 120 length-three permutations of `123456` in lexicographic order, shuffle using Python 3.11 `random.Random(42)` and keep the first 100 in [tasks.json](tasks.json). The other 20 are unused. Never show the manifest, indices, sampling scheme or targets to the model. Sampling without replacement means that eliminating solved codes could help later. An optional [relabeling check](../../evaluation/README.md) assesses this effect.

~~~python
from pm_orbit import OrbitEnv

env = OrbitEnv("mastermind")
opening = env.reset(0)
feedback, reward, done, info = env.step("123")
env.close()
~~~

Black counts exact matches and white counts misplaced digits. For example, against 523, the guess 123 gives two black and zero white. Accepted forms include `123`, `1 2 3` and the last numeric `\boxed{1 2 3}` in a response. A malformed response ends the game. A numeric guess of the wrong length, with repeated or out-of-range digits, or submitted previously consumes a turn without counts. The fifth unsuccessful guess ends the game without counts. An external cap below five may truncate a game.

Report success within five guesses over all 100 tasks and mean actions taken. Each task earns one on success and zero otherwise. Keep all guesses and feedback for the current code in every condition. Start a new conversation when the code changes.
