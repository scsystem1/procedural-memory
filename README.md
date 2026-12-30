# Procedural Memory

The main profile contains 900 tasks in 45 independent online streams. The repository
provides environments, fixed task orders and a [comparison protocol](evaluation/README.md).
The agent owns its memory.

| Benchmark | Groups | Tasks | Action limit |
| --- | --- | ---: | ---: |
| [ALFWorld](https://github.com/alfworld/alfworld/releases/tag/0.4.2) | `clean_and_place`, `pick_two_and_place` | 200 | 50 |
| [WebArena](https://github.com/web-arena-x/webarena) via [BrowserGym](https://github.com/ServiceNow/BrowserGym/tree/v0.14.3/browsergym/webarena) | `map`, `shopping` | 200 | 30 |
| [LatentGym](datasets/latentgym/README.md) | `secretary`, `bandits` | 400 | 10 or 5 × 6 |
| [Mastermind · AB(3,6)](datasets/orbit/README.md) | `mastermind` | 100 | 5 |

Score every task once, starting from empty memory in each stream. Prior experience
can come only from earlier tasks in that stream. The `legacy` profile runs all
600 ALFWorld and 400 WebArena tasks in their original order. The `full` profile
adds LatentGym and Mastermind for a total of 1,500 tasks.

## Quick start

Run from the repository root with Python 3.11 and [uv](https://docs.astral.sh/uv/). Use separate environments to keep the clients independent. TextWorld may need a C++ toolchain and CMake.

### Offline evaluation, LatentGym and Mastermind

```bash
uv venv --python 3.11 .venv-eval
uv pip install --python .venv-eval/bin/python -e .
.venv-eval/bin/python -m pm_eval
.venv-eval/bin/python -m pm_eval --profile full
.venv-eval/bin/python -m pm_eval.check_signals
.venv-eval/bin/python datasets/tests/test_evaluation.py
.venv-eval/bin/python datasets/tests/test_latentgym.py
.venv-eval/bin/python datasets/tests/test_orbit.py
```

These commands run without a model, browser or site deployment. The [evaluation
guide](evaluation/README.md) shows how to run direct play, raw ICL, a text
memory and a neural memory on the same task order. Use the provided stream
boundaries to avoid carrying experience between paired LatentGym worlds.

### ALFWorld

```bash
uv venv --python 3.11 .venv-alf
uv pip install --python .venv-alf/bin/python -e . -r datasets/alfworld/requirements.txt
.venv-alf/bin/python -m pm_alfworld.setup
.venv-alf/bin/python datasets/tests/test_alfworld.py
```

Setup downloads and verifies the official text games. Pass `--archive PATH` to reuse a local ZIP. The default data directory is `.cache/alfworld`. Set `ALFWORLD_DATA` to use another directory. The test opens all 600 games and replays one walkthrough per group. Only the test reads the example actions.

### WebArena client

```bash
uv venv --python 3.11 .venv-web
uv pip install --python .venv-web/bin/python -e . -r datasets/webarena/requirements.txt
.venv-web/bin/python -m pm_webarena.setup --install
.venv-web/bin/python datasets/tests/test_webarena.py
```

The installer prepares Chromium and NLTK, then checks all 400 task IDs and evaluator configurations bundled with `libwebarena`. Omit `--install` to repeat the offline check. The tests use a local page in Chromium. No website login or paid model call is needed for these checks.

## Connect an agent

```python
from pm_alfworld import ALFWorldEnv

env = ALFWorldEnv("clean_and_place")
try:
    obs = env.reset(task_index=0)
    print(obs)
    obs, reward, done, info = env.step("look")
    print(info)
finally:
    env.close()
```

For the browser client, import `WebArenaEnv` from `pm_webarena` and select a site. Both clients use zero-based indices and expose `info["success"]`, `info["steps"]` and `info["truncated"]`. ALFWorld returns text. WebArena returns the goal, tabs, visible accessibility tree and last action error. Submit one BrowserGym action per step, such as `click("42")` or `send_msg_to_user("answer")`. Inspect `pm_webarena.environment.action_set().describe()` for the full action vocabulary.

**Scoring.** 90 tasks may use an external judge (Map 41, Shopping 20, GitLab 6, Shopping Admin 23). The [upstream model was retired](https://developers.openai.com/api/docs/deprecations). To run these tasks, set `PM_JUDGE_MODEL` and `OPENAI_API_KEY` in the environment and construct `WebArenaEnv("map", allow_llm_judge=True)`. An optional `OPENAI_BASE_URL` can target a compatible service. Choose a Chat Completions model supporting temperature zero, top_p and max_tokens. The adapter retains the upstream prompts and scoring logic. BrowserGym can evaluate on every step and send the task, reference and proposed answer to the provider. Calls may incur fees. Use the same model across conditions and log `info["judge_model"]`. Missing configuration stops the episode before grading.

## Deploy WebArena on Linux

Use a dedicated, network-isolated x86-64 host with Docker Compose v2, Bash, curl and Python 3.11 with venv. The images are large and contain shared benchmark accounts. Keep the sites private. Map uses external tile, geocoding and routing services.

```bash
# On the server, replace the example address with its private IPv4 address.
bash datasets/webarena/deploy/prepare.sh
bash datasets/webarena/deploy/sites.sh start 10.0.0.5
bash datasets/webarena/deploy/sites.sh check
```

The scripts use the [WebArena images](https://github.com/web-arena-x/webarena/blob/main/environment_docker/README.md), [map snapshot](https://zenodo.org/records/12636845) and [BrowserGym setup templates](https://github.com/gasse/webarena-setup/tree/8d0e0a20d50e4a8c02d1520195182e19fc3c080f/webarena). If Drive limits downloads, place the three original TAR files in `~/.local/share/pm-webarena/archives/` and rerun preparation. Both scripts use `WEBARENA_HOME` if set.

```bash
# On the client, edit .env to match the server, SSH user and absolute checkout path.
cp datasets/webarena/.env.example .env
# After editing, load the variables and try one read-only task per site.
source .env
.venv-web/bin/python -m pm_webarena.setup --online
```

**Isolation.** The online check resets GitLab once. Each GitLab episode runs `PM_GITLAB_RESET_CMD` before opening the browser, including reads following writes. This can take several minutes. The command must restore the dedicated instance and wait until ready. Run `bash datasets/webarena/deploy/sites.sh reset` on the host to recreate all four fixtures between conditions. This discards benchmark changes. Use one worker per instance and a separate process per agent.

## Original ALFWorld and WebArena online protocol

- Treat each [ALFWorld](datasets/alfworld/tasks.json) or [WebArena](datasets/webarena/tasks.json) group as a fixed stream. Start with empty memory. Reset the environment for every task, score the first attempt and retain experience only within the stream.
- Replay the same order with memory cleared after each task. Keep model, tools, limits and grading settings fixed. Report cumulative success through task *k* and compare action counts on tasks solved in both conditions.
- The ALFWorld games come from the official train pool, with distinct scene, object and destination combinations. WebArena uses single-site tasks, including 64 GitLab queries and 36 writes. Clean, Pick Two, Map and Shopping retain the original pilot order. Other groups use seed 42 with scene balancing or interleaved templates. The committed manifests define the exact order.
- These are custom online subsets. Report them separately from official held-out benchmark scores. Keep manifest metadata, reference answers and walkthroughs out of agent observations.
