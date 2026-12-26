"""Environment-only checks. Walkthroughs are loaded exclusively by the test."""
import json
import unittest
from zipfile import ZipFile

from pm_alfworld import ALFWorldEnv
from pm_alfworld.environment import TASKS, data_path


class TestALFWorld(unittest.TestCase):
    def test_streams(self):
        with ZipFile(data_path()) as archive:
            for name, tasks in TASKS.items():
                env = ALFWorldEnv(name)
                try:
                    for i, path in enumerate(tasks):
                        with self.subTest(group=name, index=i):
                            obs = env.reset(i)
                            self.assertIn("Your task is to:", obs)
                            self.assertNotIn("walkthrough", obs)
                            if i == 0:
                                actions = json.loads(archive.read(path))["walkthrough"]
                                for step, command in enumerate(actions, 1):
                                    _, reward, done, info = env.step(command)
                                    if done:
                                        break
                                self.assertTrue(done and info["success"])
                                self.assertEqual(reward, 1)
                                self.assertEqual(info["steps"], step)
                                with self.assertRaises(RuntimeError):
                                    env.step("look")
                    print(f"{name}: {len(tasks)} resets, first walkthrough replayed", flush=True)
                finally:
                    env.close()

    def test_limits(self):
        env = ALFWorldEnv("clean_and_place", max_steps=1)
        self.addCleanup(env.close)
        for invalid in (-1, 100):
            with self.assertRaises(IndexError):
                env.reset(invalid)
        env.reset(0)
        _, reward, done, info = env.step("look")
        self.assertEqual((reward, done, info["steps"], info["truncated"]), (0, True, 1, True))
        env.reset(1)
        self.assertEqual(env.steps, 0)


if __name__ == "__main__":
    unittest.main()
