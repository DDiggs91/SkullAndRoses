"""Likes to play its skull and make small bids to bait others into a challenge."""

import random


class Bot:
    def __init__(self, seat, players, seed):
        self.rng = random.Random(seed)

    def place(self, view):
        if "skull" in view["legal"] and self.rng.random() < 0.6:
            return "skull"
        return view["legal"][0]

    def act(self, view):
        if "skull" in view["my_stack"]:
            if "rose" in view["legal"] and self.rng.random() < 0.5:
                return "rose"
            return 1
        if "rose" in view["legal"] and self.rng.random() < 0.4:
            return "rose"
        return min(len(view["my_stack"]) + 1, sum(view["stacks"]))

    def bid(self, view):
        raised = view["bid"] + 1
        if "skull" not in view["my_stack"] and raised <= len(view["my_stack"]) + 1:
            return raised
        return "pass"

    def flip(self, view):
        # Whoever passed first probably had the least faith in the table.
        passed_late = [s for s in reversed(view["passed"]) if s in view["legal"]]
        return passed_late[0] if passed_late else self.rng.choice(view["legal"])

    def discard(self, view):
        return "rose" if "rose" in view["legal"] else "skull"
