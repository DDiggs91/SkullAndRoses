"""A competitive Skull & Roses bot.

The strategy is deliberately conservative about exposing its own skull and
aggressive when its own stack is known safe.  It builds a rose-only stack,
then opens the auction.  During bidding and flipping it estimates the risk of
opponents' hidden discs from prior reveals and from whether a player has put
all of their remaining discs on the table.

Only the Python standard library is used.  The class-level model learns across
games in the same tournament process; each Bot instance also processes the
finished-round history only once.
"""

from __future__ import annotations

import random
from typing import Any


class Bot:
    # Shared only by games handled by this process.  Tournament workers do not
    # share memory, which is fine: each worker learns from its own games.
    _models: dict[str, dict[str, Any]] = {}

    def __init__(self, seat: int, players: list[str], seed: int):
        self.seat = seat
        self.players = list(players)
        self.rng = random.Random(seed)
        self._processed_history = 0

    # ------------------------------------------------------------------
    # Opponent model
    # ------------------------------------------------------------------
    @classmethod
    def _model(cls, name: str) -> dict[str, Any]:
        model = cls._models.get(name)
        if model is None:
            model = {
                # depth -> [skulls, roses], where depth 0 is the top disc
                "slots": {},
                "skull_q": 1.0,  # estimated probability the original skull remains
                "bids": 0,
                "passes": 0,
                "overbids": 0,
                "bid_excess_sum": 0.0,
                "bid_excess_n": 0,
                "wins": 0,
                "failed_challenges": 0,
                "successful_challenges": 0,
            }
            cls._models[name] = model
        return model

    def _ingest_round(self, rnd: dict[str, Any]) -> None:
        n = len(self.players)
        actions = rnd.get("actions", [])
        stack_sizes = [0] * n

        # Reconstruct stack sizes at the moment each player bid.
        for action in actions:
            if not isinstance(action, (list, tuple)) or len(action) < 2:
                continue
            try:
                s = int(action[0])
            except (TypeError, ValueError):
                continue
            if not 0 <= s < n:
                continue
            a = action[1]
            model = self._model(self.players[s])
            if a == "place":
                stack_sizes[s] += 1
            elif a == "pass":
                model["passes"] += 1
            elif isinstance(a, int):
                model["bids"] += 1
                excess = max(0, a - stack_sizes[s])
                model["bid_excess_sum"] += excess
                model["bid_excess_n"] += 1
                if excess:
                    model["overbids"] += 1

        # Every player's stack is revealed from top to bottom.  The first
        # reveal from a seat is depth zero (the current top disc).
        seen = [0] * n
        for flip in rnd.get("flips", []):
            if not isinstance(flip, (list, tuple)) or len(flip) < 2:
                continue
            try:
                s = int(flip[0])
            except (TypeError, ValueError):
                continue
            if not 0 <= s < n:
                continue
            disc = flip[1]
            depth = seen[s]
            seen[s] += 1
            slot_map = self._model(self.players[s])["slots"]
            counts = slot_map.setdefault(depth, [0, 0])
            if disc == "skull":
                counts[0] += 1
            else:
                counts[1] += 1

        challenger = rnd.get("challenger")
        owner = rnd.get("skull_owner")
        if isinstance(challenger, int) and 0 <= challenger < n and owner is not None:
            name = self.players[challenger]
            cm = self._model(name)
            start_discs = rnd.get("discs", [])
            d = start_discs[challenger] if challenger < len(start_discs) else 4
            if owner == challenger:
                cm["failed_challenges"] += 1
                # This bot deliberately discards its own skull.  For other
                # players, retain a small probability for bots that discard
                # a rose instead.
                cm["skull_q"] *= 0.0 if challenger == self.seat else 0.12
            else:
                cm["failed_challenges"] += 1
                # A random lost disc removes the skull with probability 1/d.
                if d > 0:
                    cm["skull_q"] *= max(0.0, (d - 1.0) / d)
        elif isinstance(challenger, int) and 0 <= challenger < n and rnd.get("success"):
            self._model(self.players[challenger])["successful_challenges"] += 1

        winner = rnd.get("winner")
        if isinstance(winner, int) and 0 <= winner < n:
            self._model(self.players[winner])["wins"] += 1

    def _process_history(self, view: dict[str, Any]) -> None:
        history = view.get("history", [])
        while self._processed_history < len(history):
            self._ingest_round(history[self._processed_history])
            self._processed_history += 1

    def _slot_weight(self, seat: int, depth: int) -> float:
        """Relative likelihood that this player's disc at a depth is a skull."""
        model = self._model(self.players[seat])
        slots = model["slots"]
        skulls, roses = slots.get(depth, (0, 0))
        # A modest rose-favoring prior: competent players usually preserve
        # their skull, while random placement still leaves meaningful risk.
        prior_p = (0.16, 0.18, 0.21, 0.25, 0.25)[min(depth, 4)]
        strength = 4.0
        return (skulls + prior_p * strength) / (skulls + roses + strength)

    def _slot_risk(self, seat: int, depth: int, stack_size: int, disc_count: int) -> float:
        """Risk for a slot when the player still has discs in hand."""
        # When not all discs are on the table, a rational player can still be
        # holding the skull.  The empirical slot posterior handles players
        # who instead tend to place it.
        p = self._slot_weight(seat, depth)
        if stack_size < disc_count:
            # Slightly favor the hypothesis that the hidden skull is being
            # kept in hand, but do not assume every opponent is optimal.
            p *= 0.88
        return min(0.97, max(0.005, p))

    def _risk_lists(
        self,
        view: dict[str, Any],
        flipped_override: dict[int, int] | None = None,
    ) -> dict[int, list[float]]:
        n = view.get("num_players", len(self.players))
        stacks = view.get("stacks", [0] * n)
        discs = view.get("discs", [0] * n)
        flips = view.get("flips", [])
        seen = [0] * n
        for f in flips:
            if isinstance(f, (list, tuple)) and len(f) >= 2:
                try:
                    s = int(f[0])
                except (TypeError, ValueError):
                    continue
                if 0 <= s < n:
                    seen[s] += 1
        if flipped_override:
            for s, count in flipped_override.items():
                if 0 <= s < n:
                    seen[s] = count

        result: dict[int, list[float]] = {}
        for s in range(n):
            if s == self.seat:
                continue
            stack_size = stacks[s] if s < len(stacks) else 0
            disc_count = discs[s] if s < len(discs) else stack_size
            count_seen = min(seen[s], stack_size)
            remaining = max(0, stack_size - count_seen)
            if remaining <= 0:
                continue

            model = self._model(self.players[s])
            q = min(1.0, max(0.0, float(model.get("skull_q", 1.0))))
            risks: list[float] = []

            if stack_size >= disc_count and disc_count > 0:
                # All owned discs are on the table.  If the skull was retained,
                # it must be somewhere among the as-yet-unflipped slots.
                weights = [
                    max(0.015, self._slot_weight(s, depth))
                    for depth in range(count_seen, stack_size)
                ]
                tail_weight = sum(weights) or 1.0
                q_remaining = q
                for weight in weights:
                    p = q_remaining * weight / max(1e-9, tail_weight)
                    p = min(1.0, max(0.0, p))
                    risks.append(p)
                    # Condition on this card having been safely revealed.
                    # If a skull remains, its probability is redistributed
                    # over the not-yet-revealed slots.
                    q_remaining = (q_remaining - p) / max(1e-9, 1.0 - p)
                    tail_weight -= weight
            else:
                for depth in range(count_seen, stack_size):
                    risks.append(self._slot_risk(
                        s, depth, stack_size, disc_count))
            result[s] = risks
        return result

    @staticmethod
    def _best_probability(risk_lists: dict[int, list[float]], need: int) -> float:
        """Best probability of finding `need` safe discs across stacks.

        A selection from one stack must take a prefix of its unflipped cards.
        Dynamic programming finds the safest allocation across all stacks.
        """
        if need <= 0:
            return 1.0
        capacities = sum(len(v) for v in risk_lists.values())
        if capacities < need:
            return 0.0

        dp = [0.0] * (need + 1)
        dp[0] = 1.0
        for risks in risk_lists.values():
            prefix = [1.0]
            p = 1.0
            for r in risks:
                p *= 1.0 - r
                prefix.append(p)
            nxt = [0.0] * (need + 1)
            for have, old_p in enumerate(dp):
                if old_p <= 0.0:
                    continue
                limit = min(len(risks), need - have)
                for take in range(limit + 1):
                    value = old_p * prefix[take]
                    if value > nxt[have + take]:
                        nxt[have + take] = value
            dp = nxt
        return dp[need]

    def _success_probability(self, view: dict[str, Any], target: int) -> float:
        my_stack = view.get("my_stack", [])
        if "skull" in my_stack:
            return 0.0
        need = max(0, int(target) - len(my_stack))
        if need == 0:
            return 1.0
        return self._best_probability(self._risk_lists(view), need)

    # ------------------------------------------------------------------
    # Decision policy
    # ------------------------------------------------------------------
    def _threshold(self, view: dict[str, Any]) -> float:
        me = view.get("me", self.seat)
        points = view.get("points", [])
        discs = view.get("discs", [])
        my_points = points[me] if me < len(points) else 0
        my_discs = discs[me] if me < len(discs) else 4
        best_opp = max((p for i, p in enumerate(points) if i != me), default=0)

        threshold = 0.64
        if my_discs <= 1:
            threshold += 0.19
        elif my_discs == 2:
            threshold += 0.09
        elif my_discs == 3:
            threshold += 0.03

        # A successful challenge at one point wins immediately.
        if my_points >= 1:
            threshold -= 0.20
        # Do not let a one-point opponent win uncontested when the chance to
        # take the challenge is reasonable.
        if best_opp >= 1:
            threshold -= 0.07
        return min(0.91, max(0.40, threshold))

    def place(self, view: dict[str, Any]) -> str:
        self._process_history(view)
        legal = view.get("legal", ["rose"])
        if "rose" in legal:
            return "rose"
        return legal[0]

    def act(self, view: dict[str, Any]) -> str | int:
        self._process_history(view)
        legal = view.get("legal", [])
        hand = view.get("hand", [])
        my_stack = view.get("my_stack", [])
        points = view.get("points", [])
        me = view.get("me", self.seat)

        # A rose-only stack is safe to flip in full.  Use the three roses
        # available before the skull to make later raises harder for rivals.
        if "rose" in legal and "rose" in hand:
            my_points = points[me] if me < len(points) else 0
            best_opp = max(
                (p for i, p in enumerate(points) if i != me), default=0)
            if "skull" not in my_stack and my_points == 0 and best_opp == 0 and len(my_stack) < 3:
                return "rose"
            if "skull" in my_stack and len(my_stack) < 3:
                return "rose"

        # If our stack is safe, open at its size: if nobody raises, the point
        # is certain.  If we already have a point or an opponent is on match
        # point, do not wait to build a larger stack.
        if "skull" not in my_stack:
            candidates = [x for x in legal if isinstance(x, int)]
            if candidates:
                target = max(1, len(my_stack))
                exact = [x for x in candidates if x == target]
                if exact:
                    return exact[0]
                safe = [x for x in candidates if x >= target and self._success_probability(
                    view, x) >= self._threshold(view)]
                if safe:
                    return min(safe)

        # If our own skull is already on the table, adding the skull (when it
        # is the only remaining disc) delays a forced challenge and gives
        # another player a chance to open first.  Otherwise use the first
        # legal action as a safe fallback.
        if "skull" in legal and "skull" in hand and "skull" in my_stack:
            return "skull"
        if "rose" in legal:
            return "rose"
        if "skull" in legal:
            return "skull"
        ints = [x for x in legal if isinstance(x, int)]
        if ints:
            return min(ints)
        return legal[0]

    def bid(self, view: dict[str, Any]) -> str | int:
        self._process_history(view)
        legal = view.get("legal", ["pass"])
        if "pass" not in legal:
            return legal[0]
        if "skull" in view.get("my_stack", []):
            return "pass"

        threshold = self._threshold(view)
        total = sum(view.get("stacks", []))
        numeric = sorted(x for x in legal if isinstance(
            x, int) and x > view.get("bid", 0))
        if not numeric:
            return "pass"

        best = None
        for target in numeric:
            p = self._success_probability(view, target)
            # Going all-in ends the auction immediately, so require a little
            # extra margin unless the challenge is effectively certain.
            local_threshold = threshold
            if target >= total:
                local_threshold = max(local_threshold, 0.82)
            if p >= local_threshold:
                best = target
            else:
                # Probability generally falls as the target rises.
                break
        return best if best is not None else "pass"

    def flip(self, view: dict[str, Any]) -> int:
        self._process_history(view)
        legal = view.get("legal", [])
        if not legal:
            return self.seat

        try:
            bid = int(view.get("bid", 0))
        except (TypeError, ValueError):
            bid = 0
        already = len(view.get("flips", []))
        need = max(1, bid - already)

        current_counts = [0] * view.get("num_players", len(self.players))
        for f in view.get("flips", []):
            if isinstance(f, (list, tuple)) and len(f) >= 2:
                try:
                    s = int(f[0])
                except (TypeError, ValueError):
                    continue
                if 0 <= s < len(current_counts):
                    current_counts[s] += 1

        base_risks = self._risk_lists(view)
        best_seat = None
        best_value = -1.0
        for candidate in legal:
            if not isinstance(candidate, int) or candidate == self.seat:
                continue
            risks = base_risks.get(candidate, [])
            if not risks:
                continue
            first_risk = risks[0]
            override = {candidate: current_counts[candidate] + 1}
            after_risks = self._risk_lists(view, override)
            continuation = self._best_probability(after_risks, need - 1)
            value = (1.0 - first_risk) * continuation
            if value > best_value + 1e-12:
                best_value = value
                best_seat = candidate
            elif abs(value - best_value) <= 1e-12 and best_seat is not None:
                # Stable seeded tie-break prevents deterministic seat bias.
                if self.rng.random() < 0.5:
                    best_seat = candidate

        if best_seat is not None:
            return best_seat
        # Legal actions are authoritative; this also handles unusual view
        # representations without risking an illegal return.
        return legal[0]

    def discard(self, view: dict[str, Any]) -> str:
        self._process_history(view)
        legal = view.get("legal", [])
        # When our own skull caused the loss, discard it and retain roses for
        # future safe challenges.
        if "skull" in legal:
            return "skull"
        if "rose" in legal:
            return "rose"
        return legal[0]

    def game_over(self, view: dict[str, Any]) -> None:
        self._process_history(view)
