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
    print(f"{'Group':32} {'Streams':>7} {'Tasks/stream':>13} {'Tasks':>6}")
    for name, group in [*groups.items(), ("Total", catalog)]:
        size = group[0].size if name != "Total" else ""
        print(f"{name:32} {len(group):7} {size:>13} {sum(s.size for s in group):6}")


if __name__ == "__main__":
    main()
