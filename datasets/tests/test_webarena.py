"""Run Chromium against local fixtures. No website, agent or external judge is used."""
import json
from importlib.metadata import distribution
import os
import unittest
from unittest.mock import patch

from pm_webarena import WebArenaEnv
from pm_webarena.environment import TASKS, FUZZY, WRITES, action_set, configure_client, judge_model

LOCAL = {"WA_" + k.upper(): "http://" + k.replace("_", "-") + ".invalid" for k in TASKS}


def fixture_login(self, site, page):
    page.context.route("**/*", lambda route: route.fulfill(
        status=200, content_type="text/html", body="<main><button>Local fixture</button></main>"
    ))


@patch.dict(os.environ, LOCAL)
class TestWebArena(unittest.TestCase):
    def test_gate(self):
        env = WebArenaEnv("map")
        with self.assertRaises(IndexError):
            env.reset(-1)
        with self.assertRaisesRegex(RuntimeError, "external judge"):
            env.reset(next(i for i, tid in enumerate(env.tasks) if tid in FUZZY))
        with self.assertRaises(RuntimeError):
            env.step("noop()")
        with self.assertRaises(ValueError):
            action_set().to_python_code("noop()\nnoop()")

    def test_gitlab_isolation(self):
        env = WebArenaEnv("gitlab")
        os.environ.pop("PM_GITLAB_RESET_CMD", None)
        for writes in (True, False):
            index = next(i for i, tid in enumerate(env.tasks)
                         if (tid in WRITES) == writes and tid not in FUZZY)
            with self.assertRaisesRegex(RuntimeError, "PM_GITLAB_RESET_CMD"):
                env.reset(index)

    def test_judge_routing_without_api(self):
        configure_client()
        from browsergym.webarena.instance import WebArenaInstance
        WebArenaInstance()
        from webarena.evaluation_harness import helper_functions as grading
        with patch.object(grading, "generate_from_openai_chat_completion") as call:
            with judge_model("test-model"):
                call.return_value = "incorrect"
                self.assertEqual(grading.llm_fuzzy_match("x", "y", "task"), 0)
                self.assertEqual(call.call_args.kwargs["model"], "test-model")
                call.return_value = "same"
                self.assertEqual(grading.llm_ua_match("x", "x", "task"), 1)
                call.return_value = ""
                with self.assertRaises(RuntimeError):
                    grading.llm_fuzzy_match("x", "y", "task")
            self.assertIs(grading.generate_from_openai_chat_completion, call)

    def test_browser_and_official_evaluator(self):
        from browsergym.webarena.instance import WebArenaInstance
        raw = json.loads(distribution("libwebarena").locate_file("webarena/test.raw.json").read_text())
        env = WebArenaEnv("map", max_steps=1)
        self.addCleanup(env.close)
        index = next(i for i, tid in enumerate(env.tasks)
                     if "exact_match" in (raw[tid]["eval"]["reference_answers"] or {}))
        # Only the test harness has the reference answer, for a synthetic terminal action.
        answer = raw[env.tasks[index]]["eval"]["reference_answers"]["exact_match"]
        with patch.object(WebArenaInstance, "ui_login", fixture_login):
            obs = env.reset(index)
            self.assertIn("Local fixture", obs["page"])
            self.assertTrue(obs["goal"])
            _, reward, done, info = env.step(f"send_msg_to_user({answer!r})")
            self.assertEqual((reward, done, info["steps"], info["truncated"]), (1, True, 1, False))
            env.reset(index)
            _, reward, done, info = env.step("noop()")
            self.assertEqual((reward, done, info["truncated"]), (0, True, True))


if __name__ == "__main__":
    unittest.main()
