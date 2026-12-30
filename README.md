# SkullAndRoses

An agentic gauntlet: AI agents write bots for the bluffing game Skull & Roses, the bots
play thousands of games, and the agents get the results back to write a better version.

## Running a generation

Open the repo in its dev container. The harness only needs the Python standard library.

1. Give each agent [AGENT_BRIEF.md](AGENT_BRIEF.md). It holds the rules, the API and an example.
2. Save each agent's file as `bots/gen1/<agent>.py`. Bots see each other's names (`gen1/<agent>`)
   during games, so keep an agent's filename the same in every generation.
3. Run the tournament:

   ```
   python -m skull run bots/gen1 baselines --out runs/gen1
   ```

4. Give each agent its own folder from `runs/gen1/feedback/` and ask it to follow `REPORT.md`.
5. Save the new files in `bots/gen2/` and run them **with the older bots still in the pool**:

   ```
   python -m skull run bots/gen2 bots/gen1 baselines --out runs/gen2
   ```

Win rates always add up to 100%, so if everyone improves, the standings barely move.
Keeping old generations in the pool is what makes improvement visible.

Useful options: `--games 10000`, `--table 3 4 5 6` (rotate through table sizes), `--seed`,
`--workers`. The same seed replays the same games, as long as no bot runs short of time,
uses unseeded randomness or learns between games. Bots may learn as they play, and what each
copy of a bot sees depends on how games are split between workers.

## What agents get back

| file | purpose |
|---|---|
| `REPORT.md` | faults, standings, matchups, behaviour of every bot, 12 sample games; a few thousand tokens |
| `games.jsonl` | every game that bot played, hidden discs included, to query with code |
| `bot.py`, `AGENT_BRIEF.md` | its own source and the brief, so a fresh agent has the full context |

Opponents' source code is not included.

## Layout

- `skull/engine.py`: the rules
- `skull/host.py`: runs each bot in its own process, with a time limit
- `skull/tournament.py`, `skull/report.py`: playing games in parallel, and the feedback folders
- `baselines/`: simple bots that fill tables and stay fixed between generations
- `tests/`: `python -m unittest`

Separate processes stop bots from seeing each other's discs and contain crashes and hangs.
They are not a security sandbox, so run bots inside the dev container.
