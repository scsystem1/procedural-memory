"""TextWorld episodes. Only public textual feedback reaches the agent."""
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

ARCHIVE = "json_2.1.3_tw-pddl.zip"
SHA256 = "5df77ea759f2211a4106082839ddbbb790f1ba4e7d097ed732cf453f72aa36cf"
TASKS = json.loads(Path(__file__).with_name("tasks.json").read_text())
FAMILIES = {
    "pick_and_place": "pick_and_place_simple",
    "pick_two_and_place": "pick_two_obj_and_place",
    "clean_and_place": "pick_clean_then_place_in_recep",
    "heat_and_place": "pick_heat_then_place_in_recep",
    "cool_and_place": "pick_cool_then_place_in_recep",
    "examine_in_light": "look_at_obj_in_light",
}


def data_path():
    return Path(os.environ.get("ALFWORLD_DATA", ".cache/alfworld")).expanduser().resolve() / ARCHIVE


def verify(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Unexpected ALFWorld archive checksum: {path}")


class ALFWorldEnv:
    def __init__(self, task_group, max_steps=50):
        if task_group not in TASKS or max_steps < 1:
            raise ValueError("Choose a valid task group and a positive step limit.")
        self.tasks = TASKS[task_group]
        self.max_steps = max_steps
        self._env = None
        self._path = data_path()
        verify(self._path)
        os.environ.setdefault("ALFWORLD_DATA", str(self._path.parent))

    def reset(self, task_index):
        if not 0 <= task_index < len(self.tasks):
            raise IndexError(task_index)
        self.close()
        import textworld
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
        from textworld.envs.pddl.pddl import PddlEnv

        with ZipFile(self._path) as archive:
            game = json.loads(archive.read(self.tasks[task_index]))
        game.pop("walkthrough", None)
        self._env = AlfredDemangler(PddlEnv(textworld.EnvInfos(won=True)), shuffle=False)
        self._env.load(game)
        state = self._env.reset()
        self.steps = 0
        self.done = False
        return state["feedback"]

    def step(self, action):
        if self._env is None or self.done:
            raise RuntimeError("Call reset(task_index) before stepping.")
        state, _, terminated = self._env.step(action)
        self.steps += 1
        success = bool(state["won"])
        truncated = not (terminated or success) and self.steps >= self.max_steps
        self.done = bool(terminated or success or truncated)
        return state["feedback"], float(success), self.done, {
            "success": success, "steps": self.steps, "truncated": truncated
        }

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None
