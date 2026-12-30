"""Inspect the evaluation schedule without starting any environments."""
import argparse
from collections import defaultdict

from .streams import streams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("main", "full", "legacy"), default="main")
    args = parser.parse_args()
    catalog = streams(args.profile)
    groups = defaultdict(list)
    for stream in catalog:
        groups[f"{stream.benchmark}/{stream.group}"].append(stream)
    print(f"{'Group':32} {'Streams':>7} {'Tasks':>6} {'Online':>7} {'Build':>6} {'Test':>6} {'Probes':>7}")
    for name, group in [*groups.items(), ("Total", catalog)]:
        counts = [sum(len(getattr(s, field)) for s in group)
                  for field in ("online", "build", "test", "diagnostic")]
        print(f"{name:32} {len(group):7} {sum(s.size for s in group):6}", end="")
        print(" %7d %6d %6d %7d" % tuple(counts))


if __name__ == "__main__":
    main()
