"""Print a reproducible sequence of commands. Pass --execute to run it serially."""

import argparse
import itertools
import shlex
import subprocess
import sys

from .data import CROWD
from .prepare.qa import DATASETS


def commands(dataset, size, protocol):
    base = [dataset, "--size", size, "--protocol", protocol]
    if dataset in CROWD:
        for seed in (40, 41, 42):
            for regime in ("sparse", "shared"):
                methods = (
                    ("realm", "noisy")
                    if regime == "sparse"
                    else ("realm", "noisy", "mv", "ds")
                )
                for method in methods:
                    yield base + [
                        "--seed",
                        str(seed),
                        "--regime",
                        regime,
                        "--method",
                        method,
                    ]
    else:
        yield base + ["--method", "oracle"]
        for dist, noise, seed, method in itertools.product(
            ("D1", "D2", "D3"),
            ("uniform", "asymmetric", "systematic"),
            (40, 41, 42, 43, 45),
            ("realm", "noisy"),
        ):
            yield base + [
                "--distribution",
                dist,
                "--noise",
                noise,
                "--seed",
                str(seed),
                "--method",
                method,
            ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=["real", "qa", "multi", *DATASETS, *CROWD])
    p.add_argument("--size", choices=["small", "base", "large"])
    p.add_argument("--protocol", choices=["original", "paper"], default="original")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    datasets = {"real": tuple(CROWD), "qa": DATASETS}.get(args.suite, (args.suite,))
    for name in datasets:
        sizes = ["base", "large"] if name in CROWD else ["small", "base", "large"]
        for size in [args.size] if args.size else sizes:
            for options in commands(name, size, args.protocol):
                cmd = ["-m", "realm.train", *options]
                print(shlex.join(["python", *cmd]), flush=True)
                if args.execute:
                    subprocess.run([sys.executable, *cmd], check=True)


if __name__ == "__main__":
    main()
