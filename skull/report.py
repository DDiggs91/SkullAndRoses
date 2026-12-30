"""Turns game records into standings and a per-bot feedback folder.

Each folder holds everything an agent needs for its next attempt, in layers:
REPORT.md is small enough to read whole, games.jsonl is meant to be queried
with code, and the brief and the bot's own source are there for reference.
"""

import json
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

BRIEF = Path(__file__).resolve().parent.parent / "AGENT_BRIEF.md"
REPLAY_LOSSES, REPLAY_WINS = 8, 4


class BotStats:
    def __init__(self):
        self.count = Counter()
        self.expected_wins = 0.0
        self.versus = defaultdict(Counter)  # opponent -> games / wins / losses to them
        self.needed = defaultdict(Counter)  # discs needed from others -> tries / wins
        self.fault_games = Counter()
        self.fault_examples = {}

    def rate(self, part, whole):
        return self.count[part] / self.count[whole] if self.count[whole] else None

    @property
    def win_rate(self):
        return self.count["wins"] / self.count["games"]

    @property
    def par(self):
        return self.expected_wins / self.count["games"]

    @property
    def margin(self):
        """Half-width of the 95% confidence interval on win_rate."""
        return 1.96 * math.sqrt(self.win_rate * (1 - self.win_rate) / self.count["games"])


def collect(games):
    stats = defaultdict(BotStats)
    for game in games:
        names = game["players"]
        for seat, name in enumerate(names):
            s = stats[name]
            won = game["winner"] == seat
            s.count["games"] += 1
            s.expected_wins += 1 / len(names)
            if won:
                s.count["wins"] += 1
                s.count["wins_" + game["win_by"]] += 1
            elif any(r["eliminated"] and r["challenger"] == seat for r in game["rounds"]):
                s.count["eliminated"] += 1
            for other, opponent in enumerate(names):
                if other != seat:
                    s.versus[opponent]["games"] += 1
                    s.versus[opponent]["wins"] += won
                    s.versus[opponent]["lost_to"] += game["winner"] == other
        for rnd in game["rounds"]:
            _collect_round(rnd, names, stats)
        for fault in game["faults"]:
            s = stats[names[fault["seat"]]]
            s.count["faults"] += 1
            kind = fault["error"].strip().splitlines()[-1]
            if kind.startswith("illegal action"):
                kind = "illegal action"
            s.fault_games[kind] += 1
            s.fault_examples.setdefault(kind, {"game": game["game"], **fault})
    return dict(stats)


def _collect_round(rnd, names, stats):
    stacks = defaultdict(list)
    bid_with_skull, bidders = set(), set()
    opened = False
    for seat, action in rnd["actions"]:
        s = stats[names[seat]].count
        if action in ("rose", "skull"):
            if not stacks[seat] and rnd["has_skull"][seat]:
                s["first_with_skull_available"] += 1
                s["first_skull"] += action == "skull"
            stacks[seat].append(action)
        elif action != "pass":
            if not opened:
                opened = True
                s["opens"] += 1
                s["open_total"] += action
            bidders.add(seat)
            if "skull" in stacks[seat]:
                bid_with_skull.add(seat)
    for seat in stacks:
        s = stats[names[seat]].count
        s["rounds"] += 1
        s["rounds_bid"] += seat in bidders
        s["rounds_bluffed"] += seat in bid_with_skull
        s["discs_placed"] += len(stacks[seat])
    me, owner = rnd["challenger"], rnd["skull_owner"]
    s = stats[names[me]]
    s.count["challenges"] += 1
    s.count["challenge_wins"] += rnd["success"]
    s.count["own_skull"] += owner == me
    if owner is not None and owner != me:
        stats[names[owner]].count["traps"] += 1
    needed = max(0, rnd["bid"] - len(stacks[me]))
    if owner != me:
        s.needed[needed]["tries"] += 1
        s.needed[needed]["wins"] += rnd["success"]


# -- rendering -------------------------------------------------------------

def _pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def _num(x):
    return "-" if x is None else f"{x:.2f}"


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(lines + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def _ranked(stats):
    # Dividing by par keeps bots comparable if they sat at different table sizes.
    return sorted(stats, key=lambda name: -stats[name].win_rate / stats[name].par)


def standings(stats, me=None):
    rows = []
    for rank, name in enumerate(_ranked(stats), 1):
        s = stats[name]
        rows.append([
            rank, f"**{name} (you)**" if name == me else name, s.count["games"],
            f"{_pct(s.win_rate)} ± {100 * s.margin:.1f}", _pct(s.par),
            _pct(s.rate("wins_points", "wins")), _pct(s.rate("eliminated", "games")), s.count["faults"],
        ])
    return _table(["#", "bot", "games", "win rate (95% CI)", "par", "wins by points", "eliminated", "faults"], rows)


def _behaviour(stats, me):
    rows = []
    for name in _ranked(stats):
        s = stats[name]
        rows.append([
            f"**{name} (you)**" if name == me else name,
            _pct(s.rate("first_skull", "first_with_skull_available")),
            _num(s.rate("discs_placed", "rounds")),
            _num(s.rate("open_total", "opens")),
            _pct(s.rate("rounds_bid", "rounds")),
            _pct(s.rate("rounds_bluffed", "rounds")),
            _pct(s.rate("challenges", "rounds")),
            _pct(s.rate("challenge_wins", "challenges")),
            _pct(s.rate("own_skull", "challenges")),
            _num(s.rate("traps", "games")),
        ])
    return _table(["bot", "skull first", "discs placed", "opening bid", "bid", "bid with own skull",
                   "challenged", "challenge won", "hit own skull", "traps/game"], rows)


def replay(game, me=None):
    names = [n + (" (you)" if n == me else "") for n in game["players"]]
    lines = [f"Game {game['game']}: " + ", ".join(f"{i}={n}" for i, n in enumerate(names))]
    short = {"rose": "R", "skull": "S"}
    for rnd in game["rounds"]:
        first = sum(d > 0 for d in rnd["discs"])
        placed = " ".join(f"{s}:{short[a]}" for s, a in rnd["actions"][:first])
        turns = " ".join(f"{s}:{'+' + short[a] if a in short else a}" for s, a in rnd["actions"][first:])
        flips = " ".join(f"{s}:{short[d]}" for s, d in rnd["flips"])
        if rnd["success"]:
            result = "WON"
        else:
            result = f"hit {rnd['skull_owner']}'s skull, lost {rnd['lost']}" + (" OUT" if rnd["eliminated"] else "")
        lines.append(
            f"R{rnd['round']} discs {'/'.join(map(str, rnd['discs']))} points {'/'.join(map(str, rnd['points']))}"
            f" | {placed} | {turns} | {rnd['challenger']} flips for {rnd['bid']}: {flips} -> {result}"
        )
    lines.append(f"Winner: {game['winner']} by {game['win_by'].replace('_', ' ')}")
    return "\n".join(lines)


def _faults(s):
    if not s.count["faults"]:
        return "None."
    parts = [f"{s.count['faults']} decisions failed and were replaced with `legal[0]`. **Fix these first.** "
             "One example of each kind:"]
    for kind, count in s.fault_games.most_common(5):
        e = s.fault_examples[kind]
        parts.append(f"{count}x in `{e['phase']}`, e.g. game {e['game']} round {e['round']}:\n\n"
                     f"```\n{e['error'].strip()}\n```")
    return "\n\n".join(parts)


def bot_report(name, stats, sample):
    s = stats[name]
    versus = [
        [opponent, v["games"], _pct(v["wins"] / v["games"]), _pct(v["lost_to"] / v["games"])]
        for opponent, v in sorted(s.versus.items(), key=lambda kv: kv[1]["wins"] / kv[1]["games"])
    ]
    needed = [[k, v["tries"], _pct(v["wins"] / v["tries"])] for k, v in sorted(s.needed.items())]
    replays = "\n\n".join(replay(g, name) for g in sample)
    return f"""# Results for {name}

Your bot has played a tournament. Your task is to write an improved version.
This folder contains:

- `REPORT.md`: this file. Read all of it.
- `bot.py`: the source of the bot these results are for.
- `AGENT_BRIEF.md`: the rules and API. They have not changed.
- `games.jsonl`: every game you played, one JSON object per line. It is too big to
  read directly. Query it with a script; the format is described at the end.

Submit one complete file that replaces `bot.py`.

Your bot is told every player's name during a game, so you can use what you learn here
about specific opponents. The records show every hidden disc, including when each of them
bluffed. The bots in these results may play again under the same names, but expect new
versions too: `gen2/alice` is an improved `gen1/alice`, written by an author who has also
studied you. Keep a strong general strategy for those.

## Faults

{_faults(s)}

## Standings

Par is the win rate of an average player at the same tables. Treat differences
smaller than the confidence interval as noise.

{standings(stats, name)}

## Head to head

Games where each opponent was at your table, worst matchups first.

{_table(["opponent", "games", "you won", "they won"], versus)}

## How everyone plays

{_behaviour(stats, name)}

- skull first: first disc of the round was the skull, when the player still had it
- discs placed, opening bid: averages, per round and per bid opened
- bid, bid with own skull, challenged: share of rounds where the player made any bid,
  made one with its skull in its own stack, and ended up as the challenger
- challenge won, hit own skull: share of the player's challenges
- traps/game: opponents' challenges that ended on this player's skull

## Your challenges, by discs needed from opponents

This is the bid minus the size of your own stack. Challenges lost to your own skull are left out.

{_table(["needed", "challenges", "won"], needed)}

## Sample games

Up to {REPLAY_LOSSES} losses and {REPLAY_WINS} wins, picked at random. All hidden discs are shown. Each round reads:
discs owned and points by seat | first discs | turns | flips and result.
`2:R` is seat 2 with a rose, `2:+S` is seat 2 adding a skull, `2:3` is seat 2 bidding 3.

```
{replays}
```

## Format of games.jsonl

```python
import json
games = [json.loads(line) for line in open("games.jsonl", encoding="utf-8")]
```

Each game has `game` (id), `players` (bot names by seat), `winner` (seat), `win_by`
(`"points"` or `"last_standing"`), `faults`, and `rounds`. Rounds have the same format
as `view["history"]` in the brief, but with the hidden information included. `faults` lists only
your own.

- placements in `actions` are `"rose"` or `"skull"` instead of `"place"`
- `has_skull`: by seat, whether the player still owned its skull when the round began
- `lost`: the disc the challenger lost, or null
"""


def write_reports(games_path, bots, out):
    """Write standings.md and a feedback folder per bot. Returns the stats."""
    def read():
        with open(games_path, encoding="utf-8") as f:
            for line in f:
                yield line, json.loads(line)

    stats = collect(game for _, game in read())
    (out / "standings.md").write_text(standings(stats) + "\n", encoding="utf-8")

    folders, files, samples = {}, {}, {}
    for name in stats:
        folders[name] = out / "feedback" / name.replace("/", "_")
        folders[name].mkdir(parents=True)
        files[name] = open(folders[name] / "games.jsonl", "w", encoding="utf-8", newline="\n")
        samples[name] = {True: _Reservoir(REPLAY_WINS, name), False: _Reservoir(REPLAY_LOSSES, name)}
    try:
        for _, game in read():
            for seat, name in enumerate(game["players"]):
                # Fault messages quote the bot's source, so each bot only gets its own.
                own = {**game, "faults": [f for f in game["faults"] if f["seat"] == seat]}
                files[name].write(json.dumps(own, separators=(",", ":")) + "\n")
                samples[name][game["winner"] == seat].offer(game)
    finally:
        for f in files.values():
            f.close()

    for name, folder in folders.items():
        sample = samples[name][False].items + samples[name][True].items
        (folder / "REPORT.md").write_text(bot_report(name, stats, sample), encoding="utf-8")
        shutil.copyfile(bots[name], folder / "bot.py")
        shutil.copyfile(BRIEF, folder / "AGENT_BRIEF.md")
    return stats


class _Reservoir:
    """Uniform random sample of a stream, repeatable for a given seed."""

    def __init__(self, size, seed):
        self.size, self.seen, self.items = size, 0, []
        self.rng = random.Random(seed)

    def offer(self, item):
        self.seen += 1
        if len(self.items) < self.size:
            self.items.append(item)
        elif (i := self.rng.randrange(self.seen)) < self.size:
            self.items[i] = item
