"""Mostly plays roses and only bids when its own stack is clean."""

import random


class Bot:
    def __init__(self, seat, players, seed):
        self.rng = random.Random(seed)

    def place(self, view):
        if "skull" in view["legal"] and self.rng.random() < 0.25:
            return "skull"
        return view["legal"][0]

    def target(self, view):
        """The highest bid this bot is comfortable with."""
        mine = view["stacks"][view["me"]]
        others = sum(view["stacks"]) - mine
        return mine + others // 3

    def act(self, view):
        if "skull" in view["my_stack"]:
            return "rose" if "rose" in view["legal"] else 1
        if "rose" in view["legal"] and len(view["my_stack"]) < 2:
            return "rose"
        return self.target(view)

    def bid(self, view):
        raised = view["bid"] + 1
        if "skull" in view["my_stack"] or raised > self.target(view):
            return "pass"
        return raised

    def flip(self, view):
        smallest = min(view["stacks"][s] for s in view["legal"])
        return self.rng.choice([s for s in view["legal"] if view["stacks"][s] == smallest])

    def discard(self, view):
        return "rose" if "rose" in view["legal"] else "skull"
