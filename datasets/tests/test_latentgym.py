"""Offline checks for matched LatentGym streams and public feedback."""
import random
import unittest

from pm_latentgym import LatentGymEnv
from pm_latentgym.environment import TASKS, _probabilities


class TestLatentGym(unittest.TestCase):
    def setUp(self):
        self.secretary = LatentGymEnv("secretary")
        self.bandits = LatentGymEnv("bandits")
        self.addCleanup(self.secretary.close)
        self.addCleanup(self.bandits.close)

    def test_streams(self):
        for group, rules in [("secretary", ("threshold_06", "threshold_08")),
                             ("bandits", ("hot_hand", "cold_hand"))]:
            tasks = TASKS[group]
            self.assertEqual(len(tasks), 200)
            self.assertEqual(len({t.seed for t in tasks}), 100)
            for start in range(0, 200, 20):
                a, b = tasks[start:start+10], tasks[start+10:start+20]
                self.assertEqual([t.seed for t in a], [t.seed for t in b])
                self.assertEqual([t.probe for t in a], [t.probe for t in b])
                self.assertEqual([t.probe for t in a[:8]], [""] * 8)
                for stream, rule in zip((a, b), rules):
                    self.assertEqual({t.rule for t in stream}, {rule})
                    expected = ["switch", "stay"] if group == "secretary" else ["", ""]
                    self.assertEqual([t.probe for t in stream[8:]], expected)

    def test_secretary_probes(self):
        env = self.secretary
        for start in range(0, 200, 20):
            for i in (start + 8, start + 9):
                prompt = env.reset(i)
                self.assertEqual(prompt, env.reset(i + 10))
                for index in (i, i + 10):
                    env.reset(index)
                    obs, reward, done, info = env.step("[accept]")
                    win = index == start + 8
                    self.assertEqual((reward, done, info["success"]), (float(win), True, win))
                    self.assertEqual(obs, "Picked the maximum." if win else "Missed the maximum.")

    def test_secretary_offers(self):
        env = self.secretary
        header = env.reset(0).splitlines()[:-1]
        for i, task in enumerate(env.tasks):
            # A threshold policy sees only the current offer. No future scores in feedback.
            *rules, obs = env.reset(i).splitlines()
            self.assertEqual(rules, header)
            threshold = 0.6 if task.rule == "threshold_06" else 0.8
            for n in range(1, 11):
                self.assertRegex(obs, rf"^Score {n}/10: 0\.\d{{4}}\.$")
                value = float(obs.split()[-1][:-1])
                action = "[accept]" if value >= threshold else "[continue]"
                obs, reward, done, info = env.step(action)
                if done:
                    break
                self.assertEqual((reward, info["episode_scores"]), (0, ()))
            self.assertEqual((reward, done, info["episode_steps"]), (1, True, (n,)))
        env.reset(6)
        self.assertIn("Invalid", env.step("accept")[0])
        for _ in range(9):
            _, reward, done, info = env.step("[continue]")
        self.assertEqual((reward, done, info["truncated"]), (1, True, False))

    def test_bandit_pairs(self):
        env = self.bandits
        prompt = env.reset(0)
        for i, task in enumerate(env.tasks):
            self.assertEqual(env.reset(i), prompt)
            if task.rule == "cold_hand":
                probs = _probabilities(task)
                self.assertEqual(probs[0], _probabilities(env.tasks[i - 10])[0])
                best = [max(p, key=p.get) for p in probs]
                self.assertTrue(all(a != b for a, b in zip(best, best[1:])))

    def test_bandit_sampling(self):
        env = self.bandits
        state = random.getstate()

        def probes(index, arms):
            env.reset(index)
            return [env.step(f"[{arm}]")[0].split(".")[0] for arm in arms]

        # The nth draw of a given arm is invariant to intervening probes and resets.
        for i in range(10):
            a = probes(i, ["green", "red", "green"])
            b = probes(i + 10, ["red", "green", "green"])
            self.assertEqual(a, [b[1], b[0], b[2]])
            self.assertEqual(a, probes(i, ["green", "red", "green"]))
        self.assertEqual(random.getstate(), state)

    def test_bandit_scoring(self):
        env = self.bandits
        env.reset(10)
        actions = ["[red]", "[select purple]", "[select green]", "[select red]", "[select blue]"]
        results = [env.step(action) for action in actions]
        self.assertEqual(results[0][0], "red returned 0. Round 1, turn 2.")
        self.assertEqual(results[1][0], "Round 1: purple correct, score 0.970. Round 2, turn 1.")
        self.assertTrue(all(r == 0 and not d for _, r, d, _ in results[:-1]))
        obs, reward, done, info = results[-1]
        self.assertEqual(obs, "Round 4: blue wrong, score 0.000.")
        self.assertAlmostEqual(reward, (0.97 + 0.985 * 2) / 4)
        self.assertTrue(done)
        with self.assertRaises(RuntimeError):
            env.step("[red]")
        for _, _, _, step_info in results:
            self.assertEqual(set(step_info), set(info))
        self.assertEqual(info, {
            "success": True, "steps": 5, "truncated": False,
            "episode_scores": (0.97, 0.985, 0.985, 0),
            "episode_success": (True, True, True, False), "episode_steps": (2, 1, 1, 1),
        })
        env.reset(0)
        for _ in range(4):
            for _ in range(5):
                self.assertIn("Invalid", env.step("[select orange]")[0])
            _, reward, done, info = env.step("[purple]")
        self.assertEqual((done, info["steps"], info["truncated"]), (True, 24, False))
        self.assertAlmostEqual(reward, 0.91)

    def test_limits(self):
        for group in TASKS:
            env = LatentGymEnv(group, max_steps=1)
            for i in (-1, 200, True):
                with self.assertRaises(IndexError):
                    env.reset(i)
            env.reset(0)
            _, reward, done, info = env.step("[continue]" if group == "secretary" else "[red]")
            self.assertEqual((reward, done, info["truncated"]), (0, True, True))
            self.assertEqual(info["episode_success"], ())
            with self.assertRaises(RuntimeError):
                env.step("[red]")
            env.reset(0)
            env.close()
            with self.assertRaises(RuntimeError):
                env.step("[red]")


if __name__ == "__main__":
    unittest.main()
