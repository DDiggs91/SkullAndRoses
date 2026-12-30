"""Plays many games in parallel and returns their records in a reproducible order."""

import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .engine import BotFault, play_game
from .host import BotProcess, RemotePlayer

_worker = {}


def find_bots(paths):
    """Map 'folder/file' names to bot files. Each path is a .py file or a folder of them."""
    bots = {}
    for path in map(Path, paths):
        if not path.exists():
            raise SystemExit(f"no such file or folder: {path}")
        files = sorted(path.glob("*.py")) if path.is_dir() else [path]
        if not files:
            raise SystemExit(f"no .py files in {path}")
        for file in files:
            file = file.resolve()
            name = f"{file.parent.name}/{file.stem}"
            if bots.get(name, file) != file:
                raise SystemExit(f"two bots are both called {name}: {bots[name]} and {file}")
            bots[name] = file
    return bots


def check_loads(bots):
    """Fail early, naming every bot that cannot be imported."""
    problems = []
    for name, path in bots.items():
        process = BotProcess(str(path))
        try:
            process.start()
        except BotFault as fault:
            problems.append(f"{name} failed to load:\n{fault}")
        finally:
            process.kill()
    if problems:
        raise SystemExit("\n".join(problems))


def run_games(bots, games, table_sizes, seed, budget, workers=None):
    """Yield game records in order. Table sizes are rotated through; seating is random."""
    if len(bots) < max(table_sizes):
        raise SystemExit(f"{len(bots)} bots cannot fill a table of {max(table_sizes)}; add some, e.g. baselines")
    workers = min(workers or max(1, (os.cpu_count() or 2) - 1), 61, games)  # 61: Windows limit
    paths = {name: str(path) for name, path in bots.items()}
    jobs = ((i, table_sizes[i % len(table_sizes)], seed) for i in range(games))
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(paths, budget)) as pool:
        yield from pool.map(_play, jobs, chunksize=max(1, min(20, games // workers)))


def _init_worker(paths, budget):
    _worker["bots"] = {name: BotProcess(path) for name, path in paths.items()}
    _worker["budget"] = budget


def _play(job):
    index, size, seed = job
    rng = random.Random(f"{seed}:{index}")
    names = rng.sample(sorted(_worker["bots"]), size)
    players = [
        RemotePlayer(_worker["bots"][name], seat, names, rng.getrandbits(32), _worker["budget"])
        for seat, name in enumerate(names)
    ]
    return {"game": index, "players": names, **play_game(players, rng)}
