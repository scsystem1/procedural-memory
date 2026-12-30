"""Offline checks for matched LatentGym streams and public feedback."""
import random
import unittest

from pm_latentgym import LatentGymEnv
from pm_latentgym.environment import TASKS, _draws, _probabilities


class TestLatentGym(unittest.TestCase):
    def setUp(self):
        self.secretary = LatentGymEnv("secretary")
        self.bandits = LatentGymEnv("bandits")
        self.addCleanup(self.secretary.close)
        self.addCleanup(self.bandits.close)

    def test_streams(self):
        seeds = random.Random(842617).sample(range(100000, 1000000), 200)
        for group, rules in [("secretary", ("threshold_06", "threshold_08")),
                             ("bandits", ("hot_hand", "cold_hand"))]:
            tasks = TASKS[group]
            self.assertEqual(len(tasks), 200)
            self.assertEqual(len({t.seed for t in tasks}), 100)
            for start in range(0, 200, 20):
                a, b = tasks[start:start+10], tasks[start+10:start+20]
                self.assertEqual([t.seed for t in a], [t.seed for t in b])
                offset = (0 if group == "secretary" else 100) + start // 2
                self.assertEqual([t.seed for t in a], seeds[offset:offset+10])
                for stream, rule in zip((a, b), rules):
                    self.assertEqual({t.rule for t in stream}, {rule})

    def test_secretary_distribution(self):
        # The upstream seed determines all ten offers and the natural winner position.
        for task in self.secretary.tasks:
            cutoff = 0.6 if task.rule == "threshold_06" else 0.8
            rng = random.Random(task.seed)
            expected = [rng.uniform(0.1, cutoff - 0.05) for _ in range(10)]
            winner = rng.randrange(10)
            expected[winner] = rng.uniform(cutoff, cutoff + 0.15)
            self.assertEqual(_draws(task), expected)
        self.secretary.reset(8)
        self.assertEqual(self.secretary.step("[accept]")[:3], ("Missed the maximum.", 0, True))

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
            self.assertEqual(obs, "Picked the maximum.")
        env.reset(6)
        self.assertIn("Invalid", env.step("accept")[0])
        for _ in range(9):
            _, reward, done, info = env.step("[continue]")
        self.assertEqual((reward, done, info["truncated"]), (1, True, False))

    def test_bandit_pairs(self):
        env = self.bandits
        prompt = env.reset(0)
        self.assertIn("5 rounds", prompt)
        for i, task in enumerate(env.tasks):
            self.assertEqual(env.reset(i), prompt)
            probs = _probabilities(task)
            self.assertEqual(len(probs), 5)
            if task.rule == "cold_hand":
                self.assertEqual(probs[0], _probabilities(env.tasks[i - 10])[0])
                best = [max(p, key=p.get) for p in probs]
                self.assertTrue(all(a != b for a, b in zip(best, best[1:])))

    def test_bandit_sampling(self):
        env = self.bandits
        state = random.getstate()

        def samples(index, arms):
            env.reset(index)
            return [env.step(f"[{arm}]")[0].split(".")[0] for arm in arms]

        # The nth draw of a given arm is invariant to intervening samples and resets.
        for i in range(10):
            a = samples(i, ["green", "red", "green"])
            b = samples(i + 10, ["red", "green", "green"])
            self.assertEqual(a, [b[1], b[0], b[2]])
            self.assertEqual(a, samples(i, ["green", "red", "green"]))
        self.assertEqual(random.getstate(), state)

    def test_bandit_scoring(self):
        env = self.bandits
        env.reset(10)
        actions = ["[red]", "[select purple]", "[select green]", "[select red]",
                   "[select blue]", "[select red]"]
        results = [env.step(action) for action in actions]
        self.assertEqual(results[0][0], "red returned 0. Round 1, turn 2.")
        self.assertEqual(results[1][0], "Round 1: purple correct, score 0.970. Round 2, turn 1.")
        self.assertTrue(all(r == 0 and not d for _, r, d, _ in results[:-1]))
        obs, reward, done, info = results[-1]
        self.assertEqual(obs, "Round 5: red wrong, score 0.000.")
        self.assertAlmostEqual(reward, (0.97 + 0.985 * 2) / 5)
        self.assertTrue(done)
        with self.assertRaises(RuntimeError):
            env.step("[red]")
        for _, _, _, step_info in results:
            self.assertEqual(set(step_info), set(info))
        self.assertEqual(info, {
            "success": True, "steps": 6, "truncated": False,
            "episode_scores": (0.97, 0.985, 0.985, 0, 0),
            "episode_success": (True, True, True, False, False), "episode_steps": (2, 1, 1, 1, 1),
        })
        env.reset(0)
        for _ in range(5):
            for _ in range(5):
                self.assertIn("Invalid", env.step("[select orange]")[0])
            _, reward, done, info = env.step("[purple]")
        self.assertEqual((done, info["steps"], info["truncated"]), (True, 30, False))
        self.assertEqual(info["episode_steps"], (6,) * 5)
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
