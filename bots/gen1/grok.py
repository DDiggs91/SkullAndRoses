import random
from collections import defaultdict


class Bot:
    def __init__(self, seat: int, players: list[str], seed: int):
        self.seat = seat
        self.players = players
        self.num_players = len(players)
        self.rng = random.Random(seed)

        # Persistent learning across games (module-level would be better, but instance is safer)
        self.opponent_stats = defaultdict(lambda: {
            "skull_rate": 0.25,
            "bluff_rate": 0.3,
            "aggressive_bid": 0.4,
            "games": 0,
            "wins": 0,
        })

    def place(self, view: dict) -> str:
        """First disc placement (simultaneous). Prefer rose early, skull later or as trap."""
        legal = view["legal"]
        if "skull" not in legal:
            return "rose"
        if "rose" not in legal:
            return "skull"

        my_discs = view["my_discs"]
        skulls_left = my_discs.count("skull")
        roses_left = my_discs.count("rose")

        # Early game / full discs: almost always rose
        if len(my_discs) >= 3:
            return "rose" if self.rng.random() < 0.92 else "skull"

        # Mid/late: place skull more often if we have few roses left
        if roses_left == 0:
            return "skull"
        if skulls_left == 0:
            return "rose"

        # When low on discs, skull becomes a stronger trap / bluff piece
        skull_prob = 0.18 + 0.12 * (4 - len(my_discs))
        return "skull" if self.rng.random() < skull_prob else "rose"

    def act(self, view: dict) -> str | int:
        """Add a disc or open bidding."""
        legal = view["legal"]
        hand = view["hand"]
        my_stack = view["my_stack"]
        stacks = view["stacks"]
        total_on_table = sum(stacks)
        points = view["points"]
        me = view["me"]
        discs = view["discs"]

        # Must open if empty hand
        if not hand:
            # Bid safely: our stack size is known safe if no skull
            safe = len(my_stack) if "skull" not in my_stack else 0
            # Be aggressive if leading or close to winning
            if points[me] == 1:
                target = min(total_on_table, max(safe + 1, 2))
            else:
                target = min(total_on_table, max(safe, 1))
            # Never bid 0; legal will have ints
            return max(1, target) if isinstance(legal[0], int) else legal[0]

        # Decide whether to place or open
        has_skull_in_hand = "skull" in hand
        has_rose_in_hand = "rose" in hand
        my_stack_len = len(my_stack)
        has_skull_in_stack = "skull" in my_stack

        # Count active opponents
        active = sum(1 for d in discs if d > 0) - 1

        # Prefer placing a second rose if we can keep stack safe
        if has_rose_in_hand and my_stack_len < 2 and not has_skull_in_stack:
            if "rose" in legal:
                return "rose"

        # Occasionally place skull as trap when we have a small safe stack
        if has_skull_in_hand and my_stack_len >= 1 and not has_skull_in_stack:
            if self.rng.random() < 0.22 and "skull" in legal:
                return "skull"

        # Open bidding when stack is reasonably safe and table is not too large
        if my_stack_len >= 1 and not has_skull_in_stack:
            # Opening bid strength
            if points[me] == 1 or active <= 2:
                open_bid = min(total_on_table + 1, my_stack_len + 1)
            else:
                open_bid = min(total_on_table, max(1, my_stack_len))
            if open_bid in legal or any(isinstance(x, int) and x >= open_bid for x in legal):
                # Prefer opening over adding more risk
                if self.rng.random() < 0.55 or my_stack_len >= 2:
                    candidates = [x for x in legal if isinstance(x, int)]
                    if candidates:
                        return min(candidates) if open_bid not in candidates else open_bid

        # Default: place rose if possible, else skull, else lowest bid
        if "rose" in legal:
            return "rose"
        if "skull" in legal:
            return "skull"
        ints = [x for x in legal if isinstance(x, int)]
        return min(ints) if ints else legal[0]

    def bid(self, view: dict) -> str | int:
        """Raise or pass."""
        legal = view["legal"]
        current = view["bid"]
        my_stack = view["my_stack"]
        stacks = view["stacks"]
        total = sum(stacks)
        me = view["me"]
        points = view["points"]
        has_skull = "skull" in my_stack
        my_safe = 0 if has_skull else len(my_stack)

        # Possible raises
        raises = [x for x in legal if isinstance(x, int) and x > current]
        if not raises:
            return "pass"

        # If we are close to winning, be more aggressive
        need_point = points[me] == 1

        # Max we are willing to bid
        if has_skull:
            # Bluffing with skull: only bid a little above our safe (which is 0)
            max_willing = 1 if self.rng.random() < 0.25 else 0
        else:
            # Honest: our stack + some risk on others
            extra = 1 if need_point or self.rng.random() < 0.35 else 0
            max_willing = my_safe + extra

        good = [r for r in raises if r <= max_willing]
        if not good:
            return "pass"

        # Prefer the lowest raise that still puts pressure
        choice = min(good)
        # Sometimes jump higher if table is small
        if total <= 4 and need_point and max(good) in raises:
            if self.rng.random() < 0.4:
                choice = max(good)
        return choice

    def flip(self, view: dict) -> int:
        """Choose whose stack to flip next (own stack already auto-flipped)."""
        legal = view["legal"]
        if not legal:
            return 0

        me = view["me"]
        stacks = view["stacks"]
        flips = view["flips"]
        actions = view["actions"]
        discs = view["discs"]

        # Count remaining unflipped per seat
        flipped_count = defaultdict(int)
        for s, _ in flips:
            flipped_count[s] += 1

        remaining = {}
        for s in legal:
            remaining[s] = stacks[s] - flipped_count[s]

        # Prefer players who placed many discs (more likely to have roses on top early)
        # and who still have discs left
        scored = []
        for s in legal:
            if remaining[s] <= 0:
                continue
            # Prefer larger remaining stacks slightly, and players with more total discs
            score = remaining[s] * 1.5 + discs[s] * 0.3
            # Slight preference for seats that opened/raised aggressively (may be bluffing)
            for seat, act in actions:
                if seat == s and isinstance(act, int):
                    score += 0.4
            scored.append((score, s))

        if not scored:
            return self.rng.choice(legal)

        scored.sort(reverse=True)
        # Take the highest scored with some randomness
        top = scored[: max(1, len(scored) // 2)]
        return self.rng.choice([s for _, s in top])

    def discard(self, view: dict) -> str:
        """After hitting own skull, choose which disc to lose permanently."""
        legal = view["legal"]
        # still includes the skull that was hit? careful
        my_discs = view["my_discs"]

        # Prefer keeping skull if we still have roses (skull is the powerful trap)
        # But if only one rose left, sometimes keep rose for safer play
        if "skull" in legal and "rose" in legal:
            roses = my_discs.count("rose")
            if roses >= 2:
                return "rose"  # discard a rose, keep the skull
            # Low on roses: sometimes keep the rose
            return "rose" if self.rng.random() < 0.55 else "skull"
        return legal[0]

    def game_over(self, view: dict) -> None:
        """Optional learning hook."""
        winner = view.get("winner")
        me = view["me"]
        players = view["players"]

        for i, name in enumerate(players):
            if i == me:
                continue
            stats = self.opponent_stats[name]
            stats["games"] += 1
            if winner == i:
                stats["wins"] += 1

        # Very light adaptation could go here; kept minimal for time budget
