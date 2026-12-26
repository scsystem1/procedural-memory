"""Single-site WebArena episodes using BrowserGym's restricted action set."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shlex
import subprocess
from unittest.mock import patch
from urllib.parse import urlsplit

MANIFEST = json.loads(Path(__file__).with_name("tasks.json").read_text())
TASKS = MANIFEST["groups"]
FUZZY = frozenset(MANIFEST["fuzzy_match"])
WRITES = frozenset(MANIFEST["writes"])


def configure_client():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "0")
    # BrowserGym requires values even for domains unused in these single-site tasks.
    for name in ("REDDIT", "WIKIPEDIA", "HOMEPAGE"):
        os.environ.setdefault(f"WA_{name}", "todo")
    for name in TASKS:
        var = "WA_" + name.upper()
        url = urlsplit(os.environ.get(var, ""))
        if url.scheme not in {"http", "https"} or not url.hostname:
            raise RuntimeError(f"Set {var} to an isolated benchmark site before reset().")


def action_set():
    from browsergym.core.action.highlevel import HighLevelActionSet
    return HighLevelActionSet(subsets=["webarena"], multiaction=False, strict=True)


@contextmanager
def judge_model(model):
    """Keep libwebarena's prompts and scoring, replacing its retired model ID."""
    if model is None:
        yield
        return
    from webarena.evaluation_harness import helper_functions
    generate = helper_functions.generate_from_openai_chat_completion

    def completion(**kwargs):
        kwargs["model"] = model
        reply = generate(**kwargs)
        # The upstream adapter would otherwise score a malformed reply as failure.
        text = reply.lower() if reply else ""
        choices = ("same", "different") if "unachievable reason" in kwargs["messages"][-1]["content"] else ("correct",)
        if not any(c in text for c in choices):
            raise RuntimeError("Invalid WebArena judge reply. Check the configured model.")
        return reply

    with patch.object(helper_functions, "generate_from_openai_chat_completion", completion):
        yield


def observation(obs):
    from browsergym.utils.obs import flatten_axtree_to_str

    return {
        "goal": "\n".join(m["text"] for m in obs["goal_object"] if m["type"] == "text"),
        "tabs": list(zip(obs["open_pages_titles"], obs["open_pages_urls"])),
        "active_tab": int(obs["active_page_index"][0]),
        "error": obs["last_action_error"],
        "page": flatten_axtree_to_str(
            obs["axtree_object"], extra_properties=obs["extra_element_properties"],
            filter_visible_only=True,
        ),
    }


class WebArenaEnv:
    def __init__(self, task_group, max_steps=30, *, allow_llm_judge=False):
        if task_group not in TASKS or max_steps < 1:
            raise ValueError("Choose a valid site and a positive step limit.")
        self.site = task_group
        self.tasks = TASKS[task_group]
        self.max_steps = max_steps
        self.allow_llm_judge = allow_llm_judge
        self._env = None

    def reset(self, task_index):
        if not 0 <= task_index < len(self.tasks):
            raise IndexError(task_index)
        self.close()
        task_id = self.tasks[task_index]
        self._judge = os.getenv("PM_JUDGE_MODEL") if task_id in FUZZY else None
        if task_id in FUZZY and not (self.allow_llm_judge and self._judge and os.getenv("OPENAI_API_KEY")):
            raise RuntimeError(
                f"Task {task_id} can invoke WebArena's external judge. "
                "Set PM_JUDGE_MODEL and OPENAI_API_KEY, and opt in with allow_llm_judge=True."
            )
        configure_client()
        import browsergym.webarena  # register Gym tasks
        import gymnasium as gym

        # A new browser context does not undo website writes. Reset even for reads
        # so the previous episode cannot change the answer or navigation path.
        if self.site == "gitlab":
            command = shlex.split(os.getenv("PM_GITLAB_RESET_CMD", ""))
            if not command:
                raise RuntimeError("Set PM_GITLAB_RESET_CMD for an isolated GitLab reset.")
            subprocess.run(command, check=True, timeout=1200)

        self._env = gym.make(
            f"browsergym/webarena.{task_id}", headless=True,
            action_mapping=action_set().to_python_code,
        )
        try:
            obs, _ = self._env.reset(seed=42)
            self.steps = 0
            self.done = False
            return observation(obs)
        except Exception:
            self.close()
            raise

    def step(self, action):
        if self._env is None or self.done:
            raise RuntimeError("Call reset(task_index) before stepping.")
        with judge_model(self._judge):
            obs, reward, terminated, truncated, _ = self._env.step(action)
        self.steps += 1
        truncated = bool(truncated or (not terminated and self.steps >= self.max_steps))
        self.done = bool(terminated or truncated)
        return observation(obs), float(reward), self.done, {
            "success": bool(reward > 0), "steps": self.steps, "truncated": truncated,
            "judge_model": self._judge,
        }

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None
