# Write a bot for Skull & Roses

Write a Python bot that plays the bluffing game Skull & Roses. It will play thousands
of games against other bots, and **its score is the share of games it wins**. Second
place is worth nothing.

Submit one Python file that defines a class called `Bot`. This document is all you
need: the rules, then the API, then a working example.

## Rules

There are 3 to 6 players. Each starts with four discs: three **roses** and one **skull**.
You win the game by scoring 2 points, or by being the last player with any discs left.

The game is a series of rounds. Seats are numbered from 0 and play goes in
increasing seat order, wrapping around. Players with no discs are skipped.

1. **First disc.** Everyone with discs secretly picks one and places it face down, at the
   same time. These start each player's stack.
2. **Placing.** Starting with the round's starter, each player in turn does one of:
   - add another disc from their hand, face down on top of their own stack
   - open the bidding with a number from 1 to the total number of discs on the table

   A player with an empty hand must open the bidding.
3. **Bidding.** A bid is a claim that you can flip that many discs without revealing a
   skull. Once bidding opens, no more discs are placed. Each player in turn either raises
   to a higher number or passes, and a player who passes is out of the bidding for the round.
   Bidding ends when everyone else has passed, or at once if someone bids the total number
   of discs on the table. The highest bidder is the **challenger**.
4. **Flipping.** The challenger first flips **all of their own stack**, even if that is
   more than they bid. If they still need more, they flip other players' discs one at a time
   until they reach the bid. They choose whose stack each time, and take its top unflipped disc.
5. **Result.**
   - Reached the bid with no skull: the challenger scores 1 point.
   - Hit a skull: the challenger stops and permanently loses one disc. If it was their own
     skull, they choose which disc to lose. If it was someone else's, a random one is lost.
     Only the challenger knows which disc it was.
6. **Next round.** Everyone takes their remaining discs back. The challenger starts the next
   round. If the challenger was just eliminated, the owner of the skull they hit starts
   instead, or the next player still in the game if it was their own skull.

Your skull is therefore both a trap for others and a danger to you: you can bid with it in
your stack as a bluff, but if nobody raises, you will flip it.

## API

```python
class Bot:
    def __init__(self, seat: int, players: list[str], seed: int): ...

    def place(self, view: dict) -> str: ...         # first disc: "rose" or "skull"
    def act(self, view: dict) -> str | int: ...     # add "rose" / "skull", or an int to open the bidding
    def bid(self, view: dict) -> str | int: ...     # a higher int, or "pass"
    def flip(self, view: dict) -> int: ...          # seat whose top disc to flip; your own are automatic
    def discard(self, view: dict) -> str: ...       # after hitting your own skull: "rose" or "skull"
    def game_over(self, view: dict) -> None: ...    # optional: the game has ended
```

The first five methods are required. A new `Bot` is created for every game. `view["legal"]`
lists every action you may return.

`game_over` is called once when the game ends, even if you were eliminated earlier. Its
`view["history"]` holds every round, including the last one, and the view also has
`winner` (a seat) and `win_by` (`"points"` or `"last_standing"`). The other keys show the
table as the last round ended, `view["legal"]` is empty and anything you return is
ignored. It counts against your time like any other call.

### The view

| key | meaning |
|---|---|
| `phase` | name of the method being called |
| `legal` | list of allowed actions |
| `me` | your seat |
| `players` | names by seat, e.g. `["gen1/alice", "baselines/honest_bot", "gen1/bob"]`; also passed to `__init__` |
| `num_players` | seats in the game, including eliminated players |
| `round` | round number, from 1 |
| `starter` | seat that started this round |
| `my_discs` | every disc you still own, e.g. `["rose", "rose", "skull"]` |
| `hand` | your discs not yet placed this round |
| `my_stack` | your placed discs, bottom to top |
| `discs` | number of discs each seat owns; 0 means eliminated |
| `stacks` | number of discs each seat has placed this round, including any since flipped |
| `points` | points by seat |
| `bid` | current highest bid, 0 if none |
| `bidder` | seat holding the highest bid, or `None` |
| `passed` | seats that have passed this round, in order |
| `actions` | this round so far, as `[seat, action]`: `"place"`, an int bid, or `"pass"` |
| `flips` | discs revealed so far this round, as `[seat, disc]` |
| `time_left` | seconds of thinking time you have left this game |
| `history` | all finished rounds of this game, oldest first |

`actions` begins with everyone's first disc. During `place` it is empty and `stacks` is all
zeros, because the first discs are placed simultaneously.

Each entry in `history` looks like this:

```python
{
    "round": 1, "starter": 2,
    "discs": [4, 4, 4], "points": [0, 0, 0],    # when the round began
    "actions": [[2, "place"], [0, "place"], [1, "place"], [2, "place"], [0, 2], [1, 3], [2, "pass"], [0, "pass"]],
    "flips": [[1, "rose"], [0, "rose"], [2, "skull"]],
    "challenger": 1, "bid": 3,
    "success": False,
    "skull_owner": 2,       # whose skull was hit; None on success
    "eliminated": False,    # whether the challenger lost their last disc
}
```

### Constraints

- **Time:** 1 second in total per game, including `__init__`. A typical game has 10 to 40
  decisions, and you can spend the time unevenly. Imports and module-level code run once,
  outside this limit.
- **Failures:** if a method raises or returns something not in `legal`, `legal[0]` is played
  for you (a rose, a pass, or the first seat). If you run out of time or crash the process,
  that happens for the rest of the game.
- **Python 3.14, standard library only,** in a single file. Do not use files, the network,
  threads or subprocesses.
- **You know who you are playing.** Names have the form `group/player`, and the same name is
  always the same bot. The same player in a later group, such as `gen2/alice` after
  `gen1/alice`, is a newer version by the same author. You may play differently against
  different opponents, but your bot must also cope with names it has never seen.
- **You may learn as you play.** Module-level and class variables survive from one game to
  the next, so your bot can build up knowledge of its opponents during a tournament. Note:
  - The tournament runs several copies of your bot in parallel. Each plays only some of the
    games, and they share nothing.
  - A crash or running out of time restarts that copy, and it forgets everything.
  - The round that ends a game, and anything after your elimination, reaches you only
    through `game_over`.
  - Learning counts against your 1 second per game.
  - Nothing is kept from one tournament to the next, so anything you know beforehand has to
    be written into your file.
- **Randomness:** use `random.Random(seed)` with the seed you are given, so games can be replayed.
- Anything you print is thrown away.

## Example

This bot is legal but weak.

```python
import random


class Bot:
    def __init__(self, seat, players, seed):
        self.rng = random.Random(seed)

    def place(self, view):
        return self.rng.choice(view["legal"])

    def act(self, view):
        if "rose" in view["legal"] and len(view["my_stack"]) < 2:
            return "rose"
        return len(view["my_stack"])

    def bid(self, view):
        raised = view["bid"] + 1
        if "skull" not in view["my_stack"] and raised <= len(view["my_stack"]) + 1:
            return raised
        return "pass"

    def flip(self, view):
        return self.rng.choice(view["legal"])

    def discard(self, view):
        return view["legal"][0]
```
