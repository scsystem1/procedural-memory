"""Offline checks for a single five-guess Mastermind game per task."""
from collections import Counter
import itertools
import random
import unittest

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
        self.assertEqual(self.codes, codes[:100])
        self.assertEqual(len(set(self.codes)), 100)
        openings = {self.env.reset(i) for i in range(100)}
        self.assertEqual(len(openings), 1)
        self.assertNotIn("episode", openings.pop().lower())

    def test_all_first_guesses(self):
        for i, code in enumerate(self.codes):
            for guess in itertools.product("123456", repeat=3):
                self.env.reset(i)
                obs, reward, done, info = self.env.step("".join(guess))
                black = sum(a == b for a, b in zip(code, guess))
                white = sum((Counter(code) & Counter(guess)).values()) - black
                if len(set(guess)) < 3:
                    self.assertIn("Invalid guess", obs)
                    self.assertNotIn("black", obs)
                else:
                    expected = "Correct." if black == 3 else f"{black} black, {white} white."
                    self.assertTrue(obs.startswith(expected), (code, guess, obs))
                self.assertNotIn(code, obs)
                self.assertEqual((reward, done, info["success"]), (float(black == 3), black == 3, black == 3))

    def test_fifth_guess_and_early_success(self):
        self.env.reset(self.codes.index("123"))
        for i, action in enumerate(["132", "456", "124", "152"], 1):
            obs, reward, done, info = self.env.step(action)
            self.assertIn("black", obs)
            self.assertIn(f"Guess {i + 1}.", obs)
            self.assertEqual((reward, done, info["steps"]), (0, False, i))
        self.assertEqual(self.env.step("123"), ("Correct.", 1, True, {
            "steps": 5, "success": True, "truncated": False,
        }))
        with self.assertRaises(RuntimeError):
            self.env.step("123")
        self.env.reset(self.codes.index("124"))
        self.assertEqual(self.env.step("124")[1:], (1, True, {
            "steps": 1, "success": True, "truncated": False,
        }))

    def test_format_and_reset(self):
        self.env.reset(self.codes.index("123"))
        self.assertIn("2 black", self.env.step("1 2 4")[0])
        self.assertIn("Already", self.env.step(r"\boxed{1 2 4}")[0])
        self.assertIn("Invalid guess", self.env.step("789")[0])
        self.assertIn("Invalid guess", self.env.step("112")[0])
        self.env.reset(self.codes.index("124"))
        self.assertIn("Correct", self.env.step(r"Try \boxed{123}, then \boxed{1 2 4}")[0])
        self.env.reset(0)
        obs, reward, done, info = self.env.step("no answer")
        self.assertEqual((reward, done, info["success"]), (0, True, False))
        self.assertIn("Invalid format", obs)

    def test_limits(self):
        for index in (-1, 100, True):
            with self.assertRaises(IndexError):
                self.env.reset(index)
        for limit in (5, 9):
            env = OrbitEnv("mastermind", max_steps=limit)
            env.reset(self.codes.index("123"))
            for action in ["456", "654", "465", "546", "564"]:
                obs, reward, done, info = env.step(action)
            self.assertEqual((obs, reward, done, info["truncated"]), ("No guesses left.", 0, True, False))
            with self.assertRaises(RuntimeError):
                env.step("123")
            env.close()
        env = OrbitEnv("mastermind", max_steps=1)
        env.reset(self.codes.index("123"))
        _, reward, done, info = env.step("456")
        self.assertEqual((reward, done, info["truncated"]), (0, True, True))
        env.close()


if __name__ == "__main__":
    unittest.main()
