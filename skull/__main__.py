"""Command line: `python -m skull run bots/gen1 baselines --out runs/gen1`."""

import argparse
import json
import sys
import time
from pathlib import Path

from . import report, tournament


def main():
    parser = argparse.ArgumentParser(prog="skull", description=__doc__)
    parser.add_argument("command", choices=["run"])
    parser.add_argument("bots", nargs="+", help="bot files, or folders of them")
    parser.add_argument("--out", required=True, type=Path, help="new folder for the results")
    parser.add_argument("--games", type=int, default=10_000)
    parser.add_argument("--table", type=int, nargs="+", default=[4], choices=range(3, 7),
                        help="players per game; give several to rotate through them")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget", type=float, default=1.0,
                        help="seconds each bot may think per game (AGENT_BRIEF.md promises 1)")
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games must be at least 1")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} already has files in it")

    bots = tournament.find_bots(args.bots)
    tournament.check_loads(bots)
    args.out.mkdir(parents=True, exist_ok=True)
    games_path = args.out / "games.jsonl"
    start = time.perf_counter()
    step = max(1, args.games // 20)
    with open(games_path, "w", encoding="utf-8", newline="\n") as f:
        records = tournament.run_games(bots, args.games, args.table, args.seed, args.budget, args.workers)
        for done, game in enumerate(records, 1):
            f.write(json.dumps(game, separators=(",", ":")) + "\n")
            if done % step == 0:
                print(f"\r{done}/{args.games} games, {time.perf_counter() - start:.0f}s", end="", file=sys.stderr)
    print(file=sys.stderr)
    stats = report.write_reports(games_path, bots, args.out)
    print(report.standings(stats))
    print(f"\nFeedback folders: {args.out / 'feedback'}")


if __name__ == "__main__":
    main()
