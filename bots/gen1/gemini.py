"""Skull & Roses bot optimized for win-rate tournaments."""

from __future__ import annotations

import math
import random


def _base_name(player_name: str) -> str:
    """Return the player handle without a group/generation prefix if present."""
    if "/" in player_name:
        return player_name.split("/", 1)[1]
    return player_name


class _OpponentStats:
    """Lightweight online statistics for an opponent across games."""

    __slots__ = (
        "games",
        "rounds",
        "bids",
        "bid_sum",
        "passes",
        "skull_hits_given",
        "challenges",
        "challenge_wins",
        "late_places",
    )

    def __init__(self) -> None:
        self.games: int = 0
        self.rounds: int = 0
        self.bids: int = 0
        self.bid_sum: int = 0
        self.passes: int = 0
        self.skull_hits_given: int = 0
        self.challenges: int = 0
        self.challenge_wins: int = 0
        self.late_places: int = 0

    @property
    def avg_bid(self) -> float:
        if self.bids == 0:
            return 2.0
        return self.bid_sum / self.bids

    @property
    def aggression(self) -> float:
        total = self.bids + self.passes
        if total == 0:
            return 0.5
        return self.bids / total

    @property
    def trap_rate(self) -> float:
        if self.rounds == 0:
            return 0.25
        return min(0.85, self.skull_hits_given / self.rounds)


class Bot:
    """Bluffing, risk-aware Skull & Roses bot."""

    _STATS: dict[str, _OpponentStats] = {}

    def __init__(self, seat: int, players: list[str], seed: int) -> None:
        self.seat = seat
        self.players = list(players)
        self.rng = random.Random(seed)
        self._recorded_game_over = False

    @classmethod
    def _get_stats(cls, name: str) -> _OpponentStats:
        stats = cls._STATS.get(name)
        if stats is not None:
            return stats
        base = _base_name(name)
        stats = cls._STATS.get(base)
        if stats is not None:
            return stats
        stats = _OpponentStats()
        cls._STATS[name] = stats
        return stats

    @classmethod
    def _record_stats(cls, name: str) -> _OpponentStats:
        stats = cls._STATS.setdefault(name, _OpponentStats())
        base = _base_name(name)
        if base != name:
            cls._STATS.setdefault(base, _OpponentStats())
        return stats

    def _legal_or_fallback(self, choice, legal: list):
        if choice in legal:
            return choice
        return legal[0]

    def _known_skull_counts(self, view: dict) -> list[float]:
        """Estimate remaining skull probability for each seat's disc pool."""
        n = view["num_players"]
        discs = view["discs"]
        probs = [0.0] * n

        # Track if any opponent has lost their skull in prior rounds.
        lost_skull = [False] * n
        for entry in view["history"]:
            skull_owner = entry.get("skull_owner")
            if skull_owner is not None and not entry.get("success", True):
                if skull_owner != entry.get("challenger"):
                    # Random disc lost when hitting another's skull; approximate decay.
                    pass
                else:
                    # Challenger chose which disc to lose; if they didn't win after,
                    # still only approximate.
                    pass

        for s in range(n):
            d = discs[s]
            if d <= 0:
                probs[s] = 0.0
            elif s == self.seat:
                skulls = sum(1 for x in view["my_discs"] if x == "skull")
                probs[s] = skulls / d
            else:
                stats = self._get_stats(self.players[s])
                # Base prior: 1 skull out of up to 4 discs, slightly adjusted by trap_rate.
                base_p = min(0.95, max(0.05, (1.0 / d) *
                             (0.85 + 0.5 * stats.trap_rate)))
                if d == 1 and not lost_skull[s]:
                    base_p = max(base_p, 0.45)
                probs[s] = base_p
        return probs

    def _my_stack_has_skull(self, view: dict) -> bool:
        return "skull" in view["my_stack"]

    def _my_stack_safe_flips(self, view: dict) -> int:
        stack = view["my_stack"]
        if "skull" in stack:
            return 0
        return len(stack)

    def _alive_opponents(self, view: dict) -> list[int]:
        return [s for s, d in enumerate(view["discs"]) if s != self.seat and d > 0]

    def _threat_score(self, view: dict, seat: int) -> float:
        pts = view["points"][seat]
        discs = view["discs"][seat]
        score = pts * 2.0 + discs * 0.25
        if pts >= 1:
            score += 2.5
        return score

    def _estimate_safe_external_flips(self, view: dict, needed: int) -> float:
        """Estimate how many safe discs can be flipped from opponents."""
        if needed <= 0:
            return 0.0
        stacks = view["stacks"]
        flips = view["flips"]
        flipped_by_seat = [0] * view["num_players"]
        for s, _disc in flips:
            flipped_by_seat[s] += 1

        skull_probs = self._known_skull_counts(view)
        candidates: list[float] = []
        for s in range(view["num_players"]):
            if s == self.seat:
                continue
            rem = max(0, stacks[s] - flipped_by_seat[s])
            p_skull = skull_probs[s]
            # Expected safe discs before hitting a skull (geometric-ish approximation).
            for _ in range(rem):
                candidates.append(1.0 - p_skull)

        candidates.sort(reverse=True)
        return sum(candidates[:needed])

    def place(self, view: dict) -> str:
        legal = view["legal"]
        if len(legal) == 1:
            return legal[0]

        my_pts = view["points"][self.seat]
        alive_opp = self._alive_opponents(view)
        any_opp_at_match = any(view["points"][s] >= 1 for s in alive_opp)

        # If we are at match point, playing a rose avoids self-sabotage.
        if my_pts >= 1:
            return self._legal_or_fallback("rose", legal)

        # If an opponent is at match point, a skull can punish aggressive challengers.
        if any_opp_at_match:
            opp_agg = sum(self._get_stats(self.players[s]).aggression for s in alive_opp) / max(
                1, len(alive_opp)
            )
            if opp_agg > 0.55 and self.rng.random() < 0.45:
                return self._legal_or_fallback("skull", legal)

        # Default: mostly roses early so we can safely bid or absorb flips.
        if self.rng.random() < 0.22:
            return self._legal_or_fallback("skull", legal)
        return self._legal_or_fallback("rose", legal)

    def act(self, view: dict):
        legal = view["legal"]
        hand = view["hand"]
        stack = view["my_stack"]
        my_pts = view["points"][self.seat]
        total_discs = sum(view["stacks"])

        can_place_rose = "rose" in legal
        can_place_skull = "skull" in legal

        if not can_place_rose and not can_place_skull:
            # Must open bidding.
            bid_options = [x for x in legal if isinstance(x, int)]
            if not bid_options:
                return legal[0]
            return self._choose_opening_bid(view, bid_options)

        # Decide whether to add another disc or open bidding.
        has_skull_in_stack = "skull" in stack
        safe_stack = len(stack) if not has_skull_in_stack else 0

        # If we already have a skull in our stack, adding a rose on top can hide it
        # slightly in round counts, or we can open a low bluff bid if opponents are weak.
        if len(stack) < 2 and can_place_rose:
            return "rose"

        # Topping our stack with a skull is strong when we have >= 1 rose beneath it
        # and we aren't at match point (where we want to close out cleanly).
        if can_place_skull and my_pts == 0 and len(hand) == 1 and safe_stack >= 1:
            if self.rng.random() < 0.65:
                return "skull"

        # If we have a strong safe stack (2+ roses, no skull), consider opening or adding.
        if not has_skull_in_stack and len(stack) >= 2:
            bid_options = [x for x in legal if isinstance(x, int)]
            if bid_options and (my_pts >= 1 or total_discs >= len(stack) + 2):
                return self._choose_opening_bid(view, bid_options)

        if can_place_rose and len(stack) < 3:
            return "rose"

        bid_options = [x for x in legal if isinstance(x, int)]
        if bid_options:
            return self._choose_opening_bid(view, bid_options)
        return legal[0]

    def _choose_opening_bid(self, view: dict, bid_options: list[int]) -> int:
        my_pts = view["points"][self.seat]
        stack = view["my_stack"]
        has_skull = "skull" in stack
        safe_own = 0 if has_skull else len(stack)

        # Target bid: safe_own + small read on opponents.
        alive_opp = self._alive_opponents(view)
        avg_opp_stack = (
            sum(view["stacks"][s] for s in alive_opp) / max(1, len(alive_opp))
        )
        bonus = 1 if (avg_opp_stack >= 1.5 and not has_skull) else 0
        if my_pts >= 1 and not has_skull:
            bonus += 1

        desired = max(1, min(max(bid_options), safe_own + bonus))
        if has_skull and my_pts == 0:
            # Opening with a skull in our stack is dangerous; bid minimal if forced.
            desired = min(bid_options)

        # Pick closest legal bid >= desired if available, else min.
        ge = [b for b in bid_options if b >= desired]
        return ge[0] if ge else min(bid_options)

    def bid(self, view: dict):
        legal = view["legal"]
        if "pass" not in legal:
            int_bids = [x for x in legal if isinstance(x, int)]
            return int_bids[0] if int_bids else legal[0]

        current_bid = view["bid"]
        my_pts = view["points"][self.seat]
        stack = view["my_stack"]
        has_skull = "skull" in stack

        # Never raise if our own stack contains a skull (we'd be forced to flip it).
        if has_skull:
            return "pass"

        # Total discs on table.
        total_on_table = sum(view["stacks"])
        own_count = len(stack)
        external_count = max(0, total_on_table - own_count)

        # Conservative estimate of how many external discs we can safely flip.
        skull_probs = self._known_skull_counts(view)
        alive_opp = self._alive_opponents(view)
        avg_skull_p = (
            sum(skull_probs[s] for s in alive_opp) / max(1, len(alive_opp))
            if alive_opp
            else 0.5
        )
        expected_safe_ext = external_count * max(0.0, 1.0 - avg_skull_p * 1.15)
        max_comfortable = own_count + int(math.floor(expected_safe_ext + 0.35))

        # Endgame urgency: if we are at 1 point, push slightly harder to win the game.
        if my_pts >= 1:
            max_comfortable += 1

        # Also check if raising to total_on_table immediately wins/ends bidding.
        int_bids = [x for x in legal if isinstance(
            x, int) and x <= max_comfortable]
        if not int_bids:
            return "pass"

        # Avoid pointless micro-raises if we're already near our ceiling unless closing out.
        target = max(int_bids)
        if target > current_bid:
            return target
        return "pass"

    def flip(self, view: dict) -> int:
        legal = view["legal"]
        if len(legal) == 1:
            return legal[0]

        skull_probs = self._known_skull_counts(view)
        stacks = view["stacks"]
        flips = view["flips"]
        flipped_by_seat = [0] * view["num_players"]
        for s, _disc in flips:
            flipped_by_seat[s] += 1

        best_seat = legal[0]
        best_score = -1e9

        for s in legal:
            rem = max(1, stacks[s] - flipped_by_seat[s])
            p_skull = skull_probs[s]
            # Lower skull probability is much better.
            score = -p_skull * 10.0

            # Slight preference for larger remaining stacks when equally safe.
            score += rem * 0.2

            # If a seat is at match point and has 1 disc left, hitting their skull
            # could eliminate them (risky, only if p_skull is high and we can afford loss).
            if view["points"][s] >= 1 and view["discs"][s] == 1:
                score += 0.4

            # Tie-breaker with slight jitter.
            score += self.rng.uniform(-0.05, 0.05)

            if score > best_score:
                best_score = score
                best_seat = s

        return best_seat

    def discard(self, view: dict) -> str:
        legal = view["legal"]
        if len(legal) == 1:
            return legal[0]

        # When hitting our own skull, prefer discarding "skull" so our remaining
        # discs are safer to bid with, unless we have no roses left.
        my_discs = view["my_discs"]
        roses = sum(1 for d in my_discs if d == "rose")
        if "skull" in legal and roses >= 1:
            return "skull"
        if "rose" in legal:
            return "rose"
        return legal[0]

    def game_over(self, view: dict) -> None:
        if self._recorded_game_over:
            return
        self._recorded_game_over = True

        history = view.get("history", [])
        winner = view.get("winner")

        for s, name in enumerate(self.players):
            stats = self._record_stats(name)
            stats.games += 1
            if s == winner:
                stats.challenge_wins += 1

        for entry in history:
            actions = entry.get("actions", [])
            challenger = entry.get("challenger")
            success = bool(entry.get("success", False))
            skull_owner = entry.get("skull_owner")
            discs_start = entry.get("discs", [])

            round_seats = {s for s, _act in actions}
            for s in round_seats:
                if 0 <= s < len(self.players):
                    self._record_stats(self.players[s]).rounds += 1

            for s, act in actions:
                if not (0 <= s < len(self.players)):
                    continue
                st = self._record_stats(self.players[s])
                if isinstance(act, int):
                    st.bids += 1
                    st.bid_sum += act
                elif act == "pass":
                    st.passes += 1

            if challenger is not None and 0 <= challenger < len(self.players):
                st = self._record_stats(self.players[challenger])
                st.challenges += 1
                if success:
                    st.challenge_wins += 1

            if (
                not success
                and skull_owner is not None
                and skull_owner != challenger
                and 0 <= skull_owner < len(self.players)
            ):
                self._record_stats(
                    self.players[skull_owner]).skull_hits_given += 1

            if discs_start:
                for s, d in enumerate(discs_start):
                    if d == 1 and 0 <= s < len(self.players):
                        self._record_stats(self.players[s]).late_places += 1
