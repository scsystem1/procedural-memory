"""Keep task data and evaluation metadata apart from the agent's inputs."""
from copy import deepcopy
from dataclasses import dataclass

from .streams import Stream


@dataclass(frozen=True)
class Trace:
    """Only information available to a participant. Observations include the final one."""
    observations: tuple[str | dict, ...]
    actions: tuple[str, ...]
    reward: float
    success: bool
    truncated: bool


@dataclass(frozen=True)
class Result:
    """Evaluator record. Never put this object in a prompt."""
    index: int
    trace: Trace
    episode_success: tuple[bool, ...]
    episode_scores: tuple[float, ...]
    episode_steps: tuple[int, ...]
    judge_model: str | None


@dataclass(frozen=True)
class Prefix:
    stream: Stream
    records: tuple[Result, ...]


def _play(env, index, new_agent):
    # Initialize one fresh conversation before revealing any part of the target.
    act = new_agent()
    observations = [env.reset(index)]
    actions = []
    while True:
        action = act(deepcopy(observations[-1]))
        if not isinstance(action, str):
            raise TypeError("An actor must return one text action.")
        obs, reward, done, info = env.step(action)
        actions.append(action)
        observations.append(obs)
        if done:
            trace = Trace(tuple(observations), tuple(actions), reward,
                          info["success"], info["truncated"])
            return Result(index, trace, tuple(info.get("episode_success", ())),
                          tuple(info.get("episode_scores", ())),
                          tuple(info.get("episode_steps", ())), info.get("judge_model"))


def _batch(stream, indices, new_agent, options):
    env = stream.open(**options)
    try:
        return tuple(_play(env, i, new_agent) for i in indices)
    finally:
        env.close()


def collect_support(stream, new_agent, *, count, **options):
    """Optional separate comparison. Only the experimenter chooses the prefix length."""
    if type(count) is not int or not 0 < count < stream.size:
        raise ValueError("Leave at least one task for collection and one for evaluation.")
    return Prefix(stream, _batch(stream, stream.online[:count], new_agent, options))


def _history(records, history_size):
    if history_size is not None:
        if type(history_size) is not int or history_size < 0:
            raise ValueError("history_size must be a nonnegative task count or None.")
        records = records[-history_size:] if history_size else ()
    # WebArena observations contain mutable lists and dictionaries.
    return deepcopy(tuple(r.trace for r in records))


def run_frozen(stream, prefix, prepare, *, history_size=None, **options):
    """Fit once to an explicitly collected prefix, then play the rest independently."""
    count = len(prefix.records)
    if (prefix.stream != stream or not 0 < count < stream.size
            or tuple(r.index for r in prefix.records) != tuple(stream.online[:count])):
        raise ValueError("Expected the complete ordered prefix for this stream.")
    new_agent = prepare(_history(prefix.records, history_size))
    return _batch(stream, stream.online[count:], new_agent, options)


def run_online(stream, prepare, *, history_size=None, **options):
    """Score every task once, preparing from completed public trajectories only."""
    records = []
    env = stream.open(**options)
    try:
        for i in stream.online:
            new_agent = prepare(_history(records, history_size))
            records.append(_play(env, i, new_agent))
        return tuple(records)
    finally:
        env.close()
