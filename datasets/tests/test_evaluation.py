"""Offline protocol checks, including the actual new environments."""
from dataclasses import replace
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
        for name, count, total in [("main", 45, 920), ("legacy", 10, 1000), ("full", 51, 1520)]:
            catalog = streams(name)
            self.assertEqual(len(catalog), count)
            self.assertEqual(len({s.name for s in catalog}), count)
            self.assertEqual(sum(s.size for s in catalog), total)
            covered = {}
            for s in catalog:
                indices = [*s.build, *s.test, *s.diagnostic]
                self.assertEqual(indices, list(range(s.start, s.start+s.size)))
                covered.setdefault((s.benchmark, s.group), []).extend(indices)
            for (bench, group), indices in covered.items():
                if bench in ("alfworld", "webarena"):
                    self.assertEqual(len((ALF if bench == "alfworld" else WEB)[group]), 100)
                    size = 100
                else:
                    size = 200 if bench == "latentgym" else 120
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
        self.assertEqual(observed, list(range(8)) * 2)
        prefix = collect_support(a, fresh)
        observed.clear()
        for _ in range(2):
            records = run_frozen(a, prefix, prepare)
            self.assertEqual([r.index for r in records], [4, 5, 6, 7, 8, 9])
        self.assertEqual(observed, [4, 4])
        observed.clear()
        run_frozen(a, prefix, prepare, history_size=0)
        run_frozen(a, prefix, prepare, history_size=2)
        run_online(a, prepare, history_size=1)
        self.assertEqual(observed, [0, 2, 0] + [1] * 7)
        with self.assertRaises(ValueError):
            run_frozen(a, prefix, prepare, history_size=-1)
        for bad in [replace(prefix, stream=b), replace(prefix, records=prefix.records[::-1]),
                    replace(prefix, records=prefix.records[:-1])]:
            with self.assertRaises(ValueError):
                run_frozen(a, bad, prepare)

    def test_new_task_each_reset_only(self):
        for group, action, build, test, episodes in [
            ("mastermind", "123", 80, 40, 3), ("bandits", "[select red]", 4, 6, 4)
        ]:
            s = next(x for x in streams() if x.group == group)
            calls = []

            def factory():
                calls.append([])
                return lambda obs: calls[-1].append(obs) or action

            prefix = collect_support(s, factory)

            def prepare(history):
                self.assertEqual(len(history), build)
                self.assertEqual(len(calls), build)
                return factory

            results = run_frozen(s, prefix, prepare)
            self.assertEqual(len(results), test)
            self.assertEqual(len(calls), build+test)
            self.assertTrue(all(len(x.episode_success) == episodes for x in results))
            self.assertTrue(all(len(t) >= episodes for t in calls))
            if group == "mastermind":
                self.assertEqual(list(s.online), list(range(80)))

    def test_code_relabeling_preserves_all_feedback(self):
        s = streams()[-1]

        def factory():
            guesses = iter(["123", "456", r"\boxed{1 1 3}"] * 3)
            return lambda obs: next(guesses)

        traces = tuple(x.trace for x in collect_support(s, factory).records)
        changed = relabel_mastermind(traces, seed=42)
        self.assertNotEqual(traces, changed)
        self.assertEqual(changed[-4:], relabel_mastermind(traces[-4:], seed=42))
        env = s.open()
        self.addCleanup(env.close)
        for i, trace in enumerate(changed):
            mapping = str.maketrans("123456", "".join(trace.actions[:2]))
            target = env.tasks[i].translate(mapping)
            obs = [env.reset(env.tasks.index(target))]
            for action in trace.actions:
                feedback, reward, done, info = env.step(action)
                obs.append(feedback)
            self.assertTrue(done)
            self.assertEqual(tuple(obs), traces[i].observations)
            self.assertEqual(reward, traces[i].reward)
        with self.assertRaises(ValueError):
            relabel_mastermind([replace(traces[0], actions=("try 123",))], seed=42)

    def test_probe_separation_and_missing_episodes(self):
        for s in streams()[4:6]:
            rows = run_frozen(s, collect_support(s, fresh), lambda h: fresh)
            m = score_stream(s, rows)
            self.assertEqual(m["tasks"], 4)
            self.assertEqual(m["switch_correct"], s.start == 10)
            self.assertTrue(m["stay_correct"])
            self.assertEqual(m["success"], sum(r.trace.success for r in rows[:4])/4)
            with self.assertRaises(ValueError):
                score_stream(s, rows[:-1])
            online = run_online(s, lambda h: fresh)
            score = score_stream(s, online, mode="online")
            self.assertEqual(score["tasks"], 8)
            self.assertNotIn("switch_correct", score)

        for group, action in [("mastermind", "123"), ("bandits", "[select red]")]:
            s = next(x for x in streams() if x.group == group)
            rows = run_online(s, lambda h: lambda: lambda obs: action, max_steps=1)
            score = score_stream(s, rows, mode="online")
            self.assertEqual(score["truncated"], len(s.online))
            if group == "mastermind":
                self.assertEqual(score["episode_3"], 0)
                self.assertEqual(score["episode_1"], score["any_episode"])
            else:
                self.assertEqual(score["rounds_2_to_4"], 0)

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
            prefix = collect_support(s, fresh)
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
