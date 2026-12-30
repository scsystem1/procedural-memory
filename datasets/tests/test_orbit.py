"""Offline checks for the fixed ORBIT stream and local scoring protocol."""
import itertools
import random
import unittest
from collections import Counter

from pm_orbit import OrbitEnv
from pm_orbit.environment import TASKS


class TestOrbit(unittest.TestCase):
    def setUp(self):
        self.env = OrbitEnv("mastermind")
        self.addCleanup(self.env.close)
        self.codes = TASKS["mastermind"]

    def test_stream(self):
        codes = ["".join(p) for p in itertools.permutations("123456", 3)]
        random.Random(42).shuffle(codes)
        self.assertEqual(self.codes, codes)
        self.assertTrue(set(codes[:80]).isdisjoint(codes[80:]))
        # Reset prompts must not depend on the target or preceding task.
        self.assertEqual(len({self.env.reset(i) for i in range(120)}), 1)

    def test_all_first_guesses(self):
        # Independent multiset scoring, including submissions with repeated digits.
        for i, code in enumerate(self.codes):
            for guess in itertools.product("123456", repeat=3):
                self.env.reset(i)
                obs, reward, done, info = self.env.step("".join(guess))
                black = sum(a == b for a, b in zip(code, guess))
                white = sum((Counter(code) & Counter(guess)).values()) - black
                expected = "Correct." if black == 3 else f"{black} black, {white} white."
                self.assertTrue(obs.startswith(expected), (code, guess, obs))
                self.assertNotIn(code, obs)
                self.assertEqual(info["episode_success"], [True] if black == 3 else [])
                self.assertEqual((reward, done), (0, False))

    def test_transcript(self):
        self.env.reset(self.codes.index("123"))
        actions = ["132", "456", "124", "132", "123", "132", "456", "124"]
        results = [self.env.step(a) for a in actions]
        self.assertEqual(results[0][0], "1 black, 2 white.\nEpisode 1, guess 2.")
        self.assertEqual(results[2][0], "No guesses left in this episode.\nEpisode 2, guess 1.")
        self.assertEqual(results[2][3]["episode_success"], [False])
        self.assertIn("1 black, 2 white.", results[3][0])
        self.assertEqual(results[4][3]["episode_success"], [False, True])
        self.assertTrue(all(r == 0 and not d for _, r, d, _ in results[:-1]))
        self.assertEqual(results[-1][1:], (1, True, {
            "steps": 8, "success": True, "truncated": False,
            "episode_success": [False, True, False],
        }))
        with self.assertRaises(RuntimeError):
            self.env.step("123")

    def test_format_and_reset(self):
        self.env.reset(self.codes.index("123"))
        self.assertIn("2 black", self.env.step("1 2 4")[0])
        self.assertIn("Already", self.env.step(r"\boxed{1 2 4}")[0])
        self.env.reset(self.codes.index("124"))
        self.assertIn("Correct", self.env.step(r"Try \boxed{123}, then \boxed{1 2 4}")[0])
        self.assertIn("Invalid guess", self.env.step("789")[0])
        self.assertIn("Episode 3", self.env.step("no answer")[0])
        _, reward, done, info = self.env.step("124")
        self.assertEqual((reward, done, info["steps"]), (1, True, 4))
        self.assertEqual(info["episode_success"], [True, False, True])

    def test_limits(self):
        for index in (-1, 120):
            with self.assertRaises(IndexError):
                self.env.reset(index)
        self.env.reset(self.codes.index("123"))
        for action in ["456", "654", "465"] * 3:
            _, reward, done, info = self.env.step(action)
        self.assertEqual((reward, done, info["truncated"]), (0, True, False))
        self.assertEqual(info["episode_success"], [False] * 3)
        env = OrbitEnv("mastermind", max_steps=1)
        env.reset(self.codes.index("123"))
        _, reward, done, info = env.step("456")
        self.assertEqual((reward, done, info["truncated"]), (0, True, True))
        self.assertEqual(info["episode_success"], [])
        env.close()
        with self.assertRaises(RuntimeError):
            env.step("123")


if __name__ == "__main__":
    unittest.main()
