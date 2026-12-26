"""Install local resources, check all 400 tasks, or smoke-test deployed sites."""
import argparse
import hashlib
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .environment import FUZZY, TASKS, WRITES, WebArenaEnv, configure_client

SHA256 = "7b50386fd69163dbc05d615d834df4c6ed2c35596e97a1b10d17451c02537652"


def install():
    import nltk
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", raise_on_error=True)
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "0")
    os.environ.setdefault("PLAYWRIGHT_DOWNLOAD_HOST", "https://cdn.playwright.dev")
    subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], check=True)


def check():
    import nltk
    nltk.data.find("tokenizers/punkt_tab")
    import browsergym.webarena
    import gymnasium as gym
    from browsergym.webarena.instance import WebArenaInstance

    # Offline process only. No HTTP requests or login during evaluator construction.
    for site in TASKS:
        os.environ.setdefault("WA_" + site.upper(), f"http://{site.replace('_', '-')}.invalid")
    configure_client()
    WebArenaInstance()
    from webarena.evaluation_harness.evaluators import evaluator_router

    raw = distribution("libwebarena").locate_file("webarena/test.raw.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unexpected WebArena task version. Install libwebarena==0.0.4.")
    source = {t["task_id"]: t for t in json.loads(raw)}
    ids = [i for stream in TASKS.values() for i in stream]
    if set(TASKS) != {"map", "shopping", "gitlab", "shopping_admin"}:
        raise ValueError("Unexpected WebArena groups")
    if len(set(ids)) != 400 or len({source[i]["intent"] for i in ids}) != 400:
        raise ValueError("Expected 400 distinct WebArena tasks and instructions")
    if len(WRITES) != 36 or not WRITES.issubset(TASKS["gitlab"]):
        raise ValueError("Unexpected GitLab write tasks")
    fuzzy = {i for i in ids if "fuzzy_match" in (source[i]["eval"]["reference_answers"] or {})}
    if fuzzy != FUZZY or len(fuzzy) != 90:
        raise ValueError("Unexpected judge requirements")
    with TemporaryDirectory() as directory:
        config = Path(directory) / "task.json"
        for site, tasks in TASKS.items():
            if len(tasks) != 100:
                raise ValueError(f"Expected 100 tasks for {site}")
            for task_id in tasks:
                gym.spec(f"browsergym/webarena.{task_id}")
                task = source[task_id]
                if task["sites"] != [site]:
                    raise ValueError(f"Wrong site for task {task_id}")
                config.write_text(json.dumps(task))
                evaluator_router(str(config))
            print(f"{site}: {len(tasks)} verified, {len(FUZZY.intersection(tasks))} judge-dependent")


def online():
    configure_client()
    for site, ids in TASKS.items():
        index = next(i for i, task_id in enumerate(ids) if task_id not in FUZZY | WRITES)
        env = WebArenaEnv(site)
        try:
            obs = env.reset(index)
            if not obs["goal"] or not obs["page"]:
                raise RuntimeError(f"No goal or blank page for {site}")
            obs, _, _, _ = env.step("noop()")
            if obs["error"]:
                raise RuntimeError(obs["error"])
            print(f"{site}: loaded task {ids[index]} and executed noop()")
        finally:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--install", action="store_true", help="Download Chromium and punkt_tab")
    mode.add_argument("--online", action="store_true", help="Use live test sites, resetting GitLab once")
    args = parser.parse_args()
    if args.online:
        online()
    else:
        if args.install:
            install()
        check()
