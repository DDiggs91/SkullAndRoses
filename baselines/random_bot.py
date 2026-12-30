"""Uniformly random legal moves. Reckless, which beats more timid bots than you would expect."""

import random


class Bot:
    def __init__(self, seat, players, seed):
        self.rng = random.Random(seed)

    def choose(self, view):
        return self.rng.choice(view["legal"])

    place = act = bid = flip = discard = choose
