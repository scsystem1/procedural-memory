"""Offline protocol checks, including the actual new environments."""
from dataclasses import replace
import random
import unittest
from unittest.mock import patch

from pm_eval import (
    Stream, Trace, streams, collect_support, run_online, run_frozen,
    relabel_mastermind, score_stream,
)
from pm_alfworld.environment import TASKS as ALF
from pm_webarena.environment import TASKS as WEB


def fresh():
    return lambda obs: "[continue]"


class TestEvaluation(unittest.TestCase):
    def test_profiles(self):
        for name, count, total in [("main", 45, 900), ("legacy", 10, 1000), ("full", 51, 1500)]:
            catalog = streams(name)
            self.assertEqual(len(catalog), count)
            self.assertEqual(len({s.name for s in catalog}), count)
            self.assertEqual(sum(s.size for s in catalog), total)
            covered = {}
            for s in catalog:
                indices = list(s.online)
                self.assertEqual(indices, list(range(s.start, s.start+s.size)))
                covered.setdefault((s.benchmark, s.group), []).extend(indices)
            for (bench, group), indices in covered.items():
                if bench in ("alfworld", "webarena"):
                    self.assertEqual(len((ALF if bench == "alfworld" else WEB)[group]), 100)
                    size = 100
                else:
                    size = 200 if bench == "latentgym" else 100
                self.assertEqual(indices, list(range(size)))
        self.assertEqual([s.group for s in streams()[:4]],
                         ["clean_and_place", "pick_two_and_place", "map", "shopping"])
        with self.assertRaises(ValueError):
            streams("typo")

    def test_history_boundaries(self):
        a, b = streams()[4:6]
        observed = []

        def prepare(history):
            observed.append(len(history))
            for trace in history:
                self.assertIsInstance(trace, Trace)
                self.assertFalse(hasattr(trace, "index"))
                self.assertEqual(len(trace.observations), len(trace.actions)+1)
            return fresh

        for s in (a, b):
            online = run_online(s, prepare)
            self.assertEqual([r.index for r in online], list(s.online))
        self.assertEqual(observed, list(range(10)) * 2)
        prefix = collect_support(a, fresh, count=3)
        observed.clear()
        for _ in range(2):
            records = run_frozen(a, prefix, prepare)
            self.assertEqual([r.index for r in records], list(range(3, 10)))
        self.assertEqual(observed, [3, 3])
        observed.clear()
        run_frozen(a, prefix, prepare, history_size=0)
        run_frozen(a, prefix, prepare, history_size=2)
        run_online(a, prepare, history_size=1)
        self.assertEqual(observed, [0, 2, 0] + [1] * 9)
        with self.assertRaises(ValueError):
            run_frozen(a, prefix, prepare, history_size=-1)
        for bad in [replace(prefix, stream=b), replace(prefix, records=prefix.records[::-1]),
                    replace(prefix, records=prefix.records[1:])]:
            with self.assertRaises(ValueError):
                run_frozen(a, bad, prepare)

        for n in (0, 10, -1, True):
            with self.assertRaises(ValueError):
                collect_support(a, fresh, count=n)
        self.assertEqual(score_stream(a, records, mode="frozen")["tasks"], 7)

    def test_new_task_each_reset_only(self):
        for group, action, count in [("mastermind", "123", 100), ("bandits", "[select red]", 10)]:
            s = next(x for x in streams() if x.group == group)
            calls = []

            def prepare(history):
                self.assertEqual(len(history), len(calls))
                def factory():
                    calls.append([])
                    return lambda obs: calls[-1].append(obs) or action
                return factory

            rows = run_online(s, prepare)
            self.assertEqual(len(rows), count)
            self.assertEqual(len(calls), count)
            self.assertEqual([r.index for r in rows], list(s.online))
            metrics = score_stream(s, rows)
            self.assertEqual(metrics["tasks"], count)
            if group == "mastermind":
                self.assertEqual(metrics["success"], 1/100)
                self.assertEqual(sorted(map(len, calls)), [1] + [5] * 99)
                self.assertTrue(all(not r.episode_success for r in rows))
            else:
                self.assertTrue(all(len(c) == 5 for c in calls))
                self.assertTrue(all(len(r.episode_scores) == 5 for r in rows))
                self.assertAlmostEqual(metrics["mean_score"], sum(r.trace.reward for r in rows)/count)
                self.assertAlmostEqual(metrics["mean_score"],
                                       (metrics["round_1"] + 4 * metrics["rounds_2_to_5"])/5)

    def test_code_relabeling_preserves_all_feedback(self):
        s = streams()[-1]

        def factory():
            guesses = iter(["123", "456", r"\boxed{1 2 4}", "264", "165"])
            return lambda obs: next(guesses)

        traces = tuple(x.trace for x in run_online(s, lambda h: factory, history_size=0))
        changed = relabel_mastermind(traces, seed=42)
        self.assertNotEqual(traces, changed)
        self.assertEqual(changed[-4:], relabel_mastermind(traces[-4:], seed=42))
        env = s.open()
        self.addCleanup(env.close)
        # Renamed targets can fall outside the 100 sampled codes.
        rng = random.Random(42)
        digits = "123456"
        codes = []
        for target in reversed(env.tasks):
            table = str.maketrans(digits, "".join(rng.sample(digits, len(digits))))
            codes.append(target.translate(table))
        env.tasks = codes[::-1]
        for i, trace in enumerate(changed):
            obs = [env.reset(i)]
            for action in trace.actions:
                feedback, reward, done, info = env.step(action)
                obs.append(feedback)
            self.assertTrue(done)
            self.assertEqual(tuple(obs), traces[i].observations)
            self.assertEqual(reward, traces[i].reward)
        with self.assertRaises(ValueError):
            relabel_mastermind([replace(traces[0], actions=("try 123",))], seed=42)

    def test_scoring_whole_stream(self):
        for s in streams()[4:6]:
            rows = run_online(s, lambda h: fresh)
            m = score_stream(s, rows)
            self.assertEqual(m["tasks"], 10)
            self.assertEqual(m["success"], sum(r.trace.success for r in rows)/10)
            with self.assertRaises(ValueError):
                score_stream(s, rows[:-1])
        s = next(x for x in streams() if x.group == "bandits")
        rows = run_online(s, lambda h: lambda: lambda obs: "[select red]", max_steps=1)
        score = score_stream(s, rows)
        self.assertEqual(score["truncated"], 10)
        self.assertEqual(score["rounds_2_to_5"], 0)
        self.assertAlmostEqual(score["mean_score"], score["round_1"]/5)

    def test_mutable_observations_and_cleanup(self):
        class Browser:
            closed = False

            def reset(self, i):
                return {"tabs": ["initial"]}

            def step(self, action):
                info = dict(success=True, truncated=False, hidden="private", judge_model="model")
                return {"tabs": ["done"]}, 1, True, info

            def close(self):
                self.closed = True

        def mutate(history):
            history[0].observations[0]["tabs"].clear()
            self.assertFalse(hasattr(history[0], "judge_model"))
            return lambda: lambda obs: obs["tabs"].pop()

        s = streams()[2]
        env = Browser()
        with patch.object(Stream, "open", return_value=env):
            prefix = collect_support(s, fresh, count=2)
            r = run_frozen(s, prefix, mutate)[0]
            self.assertEqual(prefix.records[0].trace.observations[0]["tabs"], ["initial"])
            self.assertEqual(r.trace.observations[0]["tabs"], ["initial"])
            self.assertEqual(r.judge_model, "model")
            env.closed = False
            with self.assertRaises(TypeError):
                run_online(s, lambda h: lambda: lambda obs: None)
            self.assertTrue(env.closed)


if __name__ == "__main__":
    unittest.main()
