"""Rules of Skull & Roses. Knows nothing about processes, files or tournaments.

A player is any object with `decide(phase, view, history)` that returns an
action or raises BotFault. It is also called once when the game ends, with
phase "game_over" and no legal actions; the answer is ignored. The rules here must match AGENT_BRIEF.md.
"""

ROSE, SKULL, PASS = "rose", "skull", "pass"
POINTS_TO_WIN = 2
MIN_PLAYERS, MAX_PLAYERS = 3, 6


class BotFault(Exception):
    """A player failed to produce an action.

    `record=False` marks repeats of a fault that has already been logged, e.g.
    every later decision in a game whose bot process has died.
    """

    def __init__(self, message, record=True):
        super().__init__(message)
        self.record = record


def play_game(players, rng):
    """Play one game and return its full-information record (JSON-serialisable)."""
    return _Game(players, rng).play()


def public_round(record):
    """The part of a finished round's record that everyone at the table saw."""
    public = {k: v for k, v in record.items() if k not in ("has_skull", "lost")}
    public["actions"] = _mask(record["actions"])
    return public


def _mask(actions):
    return [[seat, "place" if a in (ROSE, SKULL) else a] for seat, a in actions]


def _kinds(discs):
    return [d for d in (ROSE, SKULL) if d in discs]


class _Game:
    def __init__(self, players, rng):
        if not MIN_PLAYERS <= len(players) <= MAX_PLAYERS:
            raise ValueError(f"need {MIN_PLAYERS}-{MAX_PLAYERS} players, got {len(players)}")
        self.players = players
        self.rng = rng
        self.n = len(players)
        self.owned = [[ROSE, ROSE, ROSE, SKULL] for _ in players]
        self.points = [0] * self.n
        self.rounds = []
        self.history = []
        self.faults = []

    def play(self):
        starter = self.rng.randrange(self.n)
        while True:
            starter = self._play_round(starter)
            alive = [s for s in range(self.n) if self.owned[s]]
            if max(self.points) >= POINTS_TO_WIN:
                winner, win_by = self.points.index(max(self.points)), "points"
            elif len(alive) == 1:
                winner, win_by = alive[0], "last_standing"
            else:
                continue
            self._game_over(winner, win_by)
            return {"winner": winner, "win_by": win_by, "faults": self.faults, "rounds": self.rounds}

    def _game_over(self, winner, win_by):
        """Show every seat, eliminated ones too, how the game ended."""
        for seat, player in enumerate(self.players):
            view = self._view(seat, "game_over", [])
            view.update(round=len(self.rounds), winner=winner, win_by=win_by)
            try:
                player.decide("game_over", view, self.history)
            except BotFault as fault:
                self._record(seat, len(self.rounds), "game_over", fault)

    # -- one round ---------------------------------------------------------

    def _play_round(self, starter):
        """Play a round and return the seat that starts the next one."""
        self.starter = starter
        self.hands = [list(d) for d in self.owned]
        self.stacks = [[] for _ in range(self.n)]  # bottom to top
        self.actions, self.flips = [], []
        self.bid, self.bidder, self.passed = 0, None, []
        record = {
            "round": len(self.rounds) + 1,
            "starter": starter,
            "discs": [len(d) for d in self.owned],
            "points": list(self.points),
            "has_skull": [SKULL in d for d in self.owned],
        }
        order = [s for s in self._clockwise(starter) if self.owned[s]]

        # Everyone chooses before anything is applied: placement is simultaneous.
        first = [(s, self._ask(s, "place", _kinds(self.hands[s]))) for s in order]
        for seat, disc in first:
            self._place(seat, disc)
        self._turns(order)
        skull_owner = self._reveal()

        me = self.bidder
        lost = None
        if skull_owner is None:
            self.points[me] += 1
        else:
            if skull_owner == me:
                lost = self._ask(me, "discard", _kinds(self.owned[me]))
            else:
                lost = self.rng.choice(self.owned[me])
            self.owned[me].remove(lost)

        record.update(
            actions=self.actions,
            flips=self.flips,
            challenger=me,
            bid=self.bid,
            success=skull_owner is None,
            skull_owner=skull_owner,
            lost=lost,
            eliminated=not self.owned[me],
        )
        self.rounds.append(record)
        self.history.append(public_round(record))

        if self.owned[me]:
            return me
        if skull_owner != me:
            return skull_owner
        return next(s for s in self._clockwise(me) if self.owned[s])

    def _turns(self, order):
        """Placing and bidding, until one player is left as the challenger."""
        turn = 0
        while True:
            seat = order[turn % len(order)]
            turn += 1
            if seat in self.passed:
                continue
            on_table = sum(map(len, self.stacks))
            if self.bidder is None:
                legal = _kinds(self.hands[seat]) + list(range(1, on_table + 1))
                action = self._ask(seat, "act", legal)
            else:
                legal = [PASS] + list(range(self.bid + 1, on_table + 1))
                action = self._ask(seat, "bid", legal)

            if action in (ROSE, SKULL):
                self._place(seat, action)
                continue
            self.actions.append([seat, action])
            if action == PASS:
                self.passed.append(seat)
            else:
                self.bid, self.bidder = action, seat
            if self.bid == on_table or len(self.passed) == len(order) - 1:
                return

    def _reveal(self):
        """Flip discs for the challenger. Returns the skull's owner, or None on success."""
        me = self.bidder
        unflipped = [list(s) for s in self.stacks]
        while unflipped[me]:
            if self._flip(me, unflipped) == SKULL:
                return me
        while len(self.flips) < self.bid:
            seat = self._ask(me, "flip", [s for s in range(self.n) if unflipped[s]])
            if self._flip(seat, unflipped) == SKULL:
                return seat
        return None

    # -- helpers -----------------------------------------------------------

    def _clockwise(self, seat):
        return [(seat + i) % self.n for i in range(self.n)]

    def _place(self, seat, disc):
        self.hands[seat].remove(disc)
        self.stacks[seat].append(disc)
        self.actions.append([seat, disc])

    def _flip(self, seat, unflipped):
        disc = unflipped[seat].pop()
        self.flips.append([seat, disc])
        return disc

    def _view(self, seat, phase, legal):
        return {
            "phase": phase,
            "legal": legal,
            "me": seat,
            "num_players": self.n,
            "round": len(self.rounds) + 1,
            "starter": self.starter,
            "my_discs": list(self.owned[seat]),
            "hand": list(self.hands[seat]),
            "my_stack": list(self.stacks[seat]),
            "discs": [len(d) for d in self.owned],
            "stacks": [len(s) for s in self.stacks],
            "points": list(self.points),
            "bid": self.bid,
            "bidder": self.bidder,
            "passed": list(self.passed),
            "actions": _mask(self.actions),
            "flips": [list(f) for f in self.flips],
        }

    def _ask(self, seat, phase, legal):
        """Get a legal action from a player, substituting legal[0] if it fails."""
        try:
            action = self.players[seat].decide(phase, self._view(seat, phase, legal), self.history)
            # The type check rejects True and 2.0, which `in` would accept as 1 and 2.
            if type(action) in (int, str) and action in legal:
                return action
            raise BotFault(f"illegal action {action!r}; legal: {legal}")
        except BotFault as fault:
            self._record(seat, len(self.rounds) + 1, phase, fault)
            return legal[0]

    def _record(self, seat, round_number, phase, fault):
        if fault.record:
            self.faults.append({"seat": seat, "round": round_number, "phase": phase, "error": str(fault)})
