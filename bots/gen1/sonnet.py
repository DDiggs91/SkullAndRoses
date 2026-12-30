"""Skull & Roses bot.

Idea: the flipping part of the game can be solved exactly once we have, for each
opponent, the chance that their stack holds a skull. Those chances, and how often
each opponent raises or succeeds, are learned per name. Every bid is then an
expected-value comparison on an estimate of the probability of winning the game.
"""

import math
import random

# Tuned by self-play against a mixed field of bots.
PARAMS = {
    "point_weight": 0.791,     # value of a point, as log-strength
    "disc_exp": 0.7,         # value of holding discs
    "skull_loss": 0.169,      # value lost by no longer owning a skull
    "q_quiet": 0.332,         # prior: skull in stack of a player who has not bid
    "q_bid": 0.295,           # prior: skull in stack of a player who has bid
    "bottom": 0.774,          # chance a skull is the first disc placed
    "skull_base": 0.204,      # first disc: chance of choosing the skull
    "skull_my_point": -0.147,  # adjustment when I need one more point
    "skull_opp_point": -0.068,  # adjustment when an opponent needs one more point
    "out_scale": 1.123,        # trust in "someone will outbid me"
    "bid_margin": 0.024,       # extra value a bid needs over passing
    "open_margin": 0.054,     # extra value an opening needs over adding a disc
    "add_bonus": 0.004,       # value of waiting and placing another disc
    "add_skull": 0.189,       # chance of adding the skull when it is still in hand
    "bluff_open": 0.11,      # chance of a low opening with my skull down
    "noise": 0.012,          # randomness in choices, to stay unpredictable
}


class Bot:
    params = PARAMS
    # name -> learned counts, kept across games
    memory = {}

    def __init__(self, seat, players, seed):
        self.me = seat
        self.players = list(players)
        self.n = len(players)
        self.rng = random.Random(seed)
        self.p = self.params
        self.seen = 0
        self.has_skull = [1.0] * self.n  # chance each seat still owns a skull
        for name in self.players:
            if name not in self.memory:
                self.memory[name] = {
                    # [skull, none]
                    "skull": {False: [0.0, 0.0], True: [0.0, 0.0]},
                    # [raised, passed]
                    "raise": [[0.0, 0.0] for _ in range(5)],
                    "win": [0.0, 0.0],  # challenges [made, failed]
                    "first": [0.0, 0.0],
                }

    # ------------------------------------------------------------------ learning

    def _learn(self, view):
        history = view["history"]
        while self.seen < len(history):
            self._learn_round(history[self.seen])
            self.seen += 1

    def _learn_round(self, rnd):
        stacks = [0] * self.n
        bidders = set()
        passed = set()
        bid = 0
        total = 0
        for seat, action in rnd["actions"]:
            if action == "place":
                stacks[seat] += 1
                total += 1
            elif action == "pass":
                passed.add(seat)
                if seat != self.me:
                    self._count_raise(seat, bid + 1 - stacks[seat], False)
            else:
                if bid and seat != self.me:
                    self._count_raise(seat, bid + 1 - stacks[seat], True)
                bid = action
                bidders.add(seat)

        challenger = rnd["challenger"]
        flipped = {}
        for seat, disc in rnd["flips"]:
            flipped.setdefault(seat, []).append(disc)
        for seat, discs in flipped.items():
            if seat == self.me:
                continue
            counts = self.memory[self.players[seat]]["skull"][seat in bidders]
            if "skull" in discs:
                counts[0] += 1.0
                self.has_skull[seat] = 1.0
            else:
                # only part of the stack seen: partial evidence of no skull
                counts[1] += len(discs) / max(1, stacks[seat])

        if challenger != self.me:
            win = self.memory[self.players[challenger]]["win"]
            win[0] += 1
            if not rnd["success"]:
                win[1] += 1

        if not rnd["success"]:
            before = rnd["discs"][challenger]
            if before and rnd["skull_owner"] != challenger:
                # a random disc was lost; with their own skull they usually keep it
                self.has_skull[challenger] *= (before - 1) / before

    def _count_raise(self, seat, extra, raised):
        bucket = max(0, min(4, extra))
        cell = self.memory[self.players[seat]]["raise"][bucket]
        cell[0 if raised else 1] += 1.0
        if cell[0] + cell[1] > 60:  # let old behaviour fade
            cell[0] *= 0.9
            cell[1] *= 0.9

    # ----------------------------------------------------------------- estimates

    def _skull_chance(self, seat, bidder):
        """Chance this opponent's stack contains a skull."""
        hit, miss = self.memory[self.players[seat]]["skull"][bidder]
        prior = self.p["q_bid"] if bidder else self.p["q_quiet"]
        q = (hit + prior * 5.0) / (hit + miss + 5.0)
        return q * self.has_skull[seat]

    def _raise_chance(self, seat, bid, view, total):
        """Chance this opponent raises when the bid to beat is `bid`."""
        if bid >= total:
            return 0.0
        extra = bid + 1 - view["stacks"][seat]
        bucket = max(0, min(4, extra))
        prior = (0.65, 0.40, 0.22, 0.10, 0.04)[bucket]
        up, down = self.memory[self.players[seat]]["raise"][bucket]
        r = (up + prior * 4.0) / (up + down + 4.0)
        if bid + 1 >= total:
            r *= 0.6
        return r

    def _safety(self, view, seat, bidders, my_skull_q=None):
        """safety[a] = chance the next `a` unflipped discs of `seat` are all roses."""
        size = view["stacks"][seat]
        done = 0
        for s, _ in view["flips"]:
            if s == seat:
                done += 1
        if size == done:
            return [1.0]
        if seat == self.me:
            if my_skull_q is None:
                q = 1.0 if "skull" in view["my_stack"] else 0.0
                if q:
                    pos = view["my_stack"].index("skull")
                    return [1.0 if a <= size - 1 - pos else 0.0 for a in range(size + 1)]
                return [1.0] * (size + 1)
            q = my_skull_q
        else:
            q = self._skull_chance(seat, seat in bidders)
        bottom = self.p["bottom"] if size > 1 else 1.0
        upper = (1.0 - bottom) / (size - 1) if size > 1 else 0.0

        def covered(k):  # chance the skull is among the top k discs
            if k >= size:
                return q
            return q * upper * k

        base = 1.0 - covered(done)
        return [(1.0 - covered(done + a)) / base for a in range(size - done + 1)]

    @staticmethod
    def _best_plan(options, need):
        """Best way to take `need` discs. options: list of (seat, safety).
        Returns (chance, {seat: count})."""
        best = [(1.0, ())] + [(-1.0, ())] * need
        for seat, safe in options:
            new = best[:]
            for have in range(need):
                chance, plan = best[have]
                if chance < 0:
                    continue
                for a in range(1, min(len(safe), need - have + 1)):
                    c = chance * safe[a]
                    if c > new[have + a][0]:
                        new[have + a] = (c, plan + ((seat, a),))
            best = new
        chance, plan = best[need]
        return max(chance, 0.0), dict(plan)

    def _success(self, view, who, bid, bidders):
        """Chance that `who` makes a bid of `bid`, as far as I can tell."""
        own = 1.0
        if who == self.me:
            if "skull" in view["my_stack"]:
                return 0.0
        else:
            own = 1.0 - self._skull_chance(who, True)
        need = bid - view["stacks"][who]
        if need <= 0:
            return own
        options = [(s, self._safety(view, s, bidders))
                   for s in range(self.n) if s != who and view["stacks"][s]]
        chance = own * self._best_plan(options, need)[0]
        if who != self.me:
            # blend with how often their challenges have actually succeeded
            made, failed = self.memory[self.players[who]]["win"]
            if made:
                rate = (made - failed + 0.5) / (made + 1.0)
                w = min(0.35, made / (made + 15.0))
                chance = (1 - w) * chance + w * rate * min(1.0, chance * 1.6)
        return chance

    # --------------------------------------------------------------------- value

    def _value(self, points, discs, skull_lost=0.0):
        """Estimated chance that I win the game from this score."""
        if points[self.me] >= 2:
            return 1.0
        if discs[self.me] <= 0:
            return 0.0
        total = 0.0
        mine = 0.0
        for s in range(self.n):
            if points[s] >= 2:
                return 0.0
            if discs[s] <= 0:
                continue
            strength = math.exp(
                self.p["point_weight"] * points[s]) * discs[s] ** self.p["disc_exp"]
            if s == self.me:
                strength *= 1.0 - skull_lost
                mine = strength
            total += strength
        return mine / total

    def _if_scores(self, view, who):
        points = list(view["points"])
        points[who] += 1
        return self._value(points, view["discs"])

    def _if_fails(self, view, who):
        discs = list(view["discs"])
        discs[who] -= 1
        if sum(1 for d in discs if d > 0) == 1:
            return 1.0 if discs[self.me] > 0 else 0.0
        lost = 0.0
        if who == self.me:
            lost = self.p["skull_loss"] / \
                max(1, discs[who]) if "skull" in view["my_discs"] else 0.0
        return self._value(view["points"], discs, lost)

    def _challenge_value(self, view, who, bid, bidders):
        p = self._success(view, who, bid, bidders)
        return p * self._if_scores(view, who) + (1 - p) * self._if_fails(view, who)

    def _active(self, view):
        passed = set(view["passed"])
        return [s for s in range(self.n)
                if s != self.me and view["discs"][s] > 0 and s not in passed
                and s != view["bidder"]]

    def _bid_value(self, view, k, bidders):
        """Value of bidding k now."""
        total = sum(view["stacks"])
        stay = 1.0
        chances = []
        for s in self._active(view):
            r = self._raise_chance(s, k, view, total)
            chances.append((r, s))
            stay *= 1.0 - r
        if view["bidder"] is not None and view["bidder"] != self.me:
            r = 0.6 * self._raise_chance(view["bidder"], k, view, total)
            chances.append((r, view["bidder"]))
            stay *= 1.0 - r
        out = min(1.0, (1.0 - stay) * self.p["out_scale"])
        mine = bidders | {self.me}
        value = (1.0 - out) * self._challenge_value(view, self.me, k, mine)
        if out > 0:
            weight = sum(r for r, _ in chances)
            other = sum(r * self._challenge_value(view, s, k + 1, mine | {s})
                        for r, s in chances) / weight
            value += out * other
        return value

    def _pick(self, scored):
        noise = self.p["noise"]
        return max(scored, key=lambda item: item[1] + self.rng.random() * noise)

    # ----------------------------------------------------------------- decisions

    def place(self, view):
        self._learn(view)
        legal = view["legal"]
        if len(legal) == 1:
            return legal[0]
        p = self.p
        chance = p["skull_base"]
        others = [s for s in range(self.n) if s !=
                  self.me and view["discs"][s] > 0]
        if view["points"][self.me] == 1:
            chance += p["skull_my_point"]
        if any(view["points"][s] == 1 for s in others):
            chance += p["skull_opp_point"]
        # opponents who often take challenges are more likely to flip my stack
        made = sum(self.memory[self.players[s]]["win"][0] for s in others)
        rounds = len(view["history"])
        if rounds >= 3 and made:
            share = made / rounds
            chance += 0.12 * (share - 0.6)
        if len(view["my_discs"]) == 2:
            chance += 0.05
        chance = max(0.05, min(0.85, chance))
        return "skull" if self.rng.random() < chance else "rose"

    def act(self, view):
        self._learn(view)
        legal = view["legal"]
        bids = [a for a in legal if isinstance(a, int)]
        discs = [a for a in legal if isinstance(a, str)]
        bidders = set()
        p = self.p
        now = self._value(view["points"], view["discs"])
        skull_down = "skull" in view["my_stack"]

        best_bid = None
        if bids:
            best_bid = self._pick(
                [(k, self._bid_value(view, k, bidders)) for k in bids])

        if not discs:
            return best_bid[0]

        if skull_down:
            # a small bluff opening, only when someone is likely to take it over
            low = [k for k in bids if k <= len(view["my_stack"]) + 1]
            if low and self.rng.random() < p["bluff_open"]:
                k = self.rng.choice(low)
                stay = 1.0
                for s in self._active(view):
                    stay *= 1.0 - \
                        self._raise_chance(s, k, view, sum(view["stacks"]))
                if stay < 0.2:
                    return k
        elif best_bid is not None:
            if best_bid[1] > now + p["open_margin"] + p["add_bonus"]:
                return best_bid[0]

        if "skull" in discs and "rose" in discs:
            return "skull" if self.rng.random() < p["add_skull"] else "rose"
        if "rose" in discs:
            return "rose"
        # only the skull is left in hand: add it, or open
        if best_bid is not None and best_bid[1] > now + p["open_margin"]:
            return best_bid[0]
        return discs[0]

    def bid(self, view):
        self._learn(view)
        legal = view["legal"]
        bidders = {s for s, a in view["actions"] if isinstance(a, int)}
        options = [a for a in legal if isinstance(a, int)]
        if not options:
            return "pass"
        passing = self._challenge_value(
            view, view["bidder"], view["bid"], bidders)
        scored = [("pass", passing + self.p["bid_margin"])]
        scored += [(k, self._bid_value(view, k, bidders)) for k in options]
        return self._pick(scored)[0]

    def flip(self, view):
        self._learn(view)
        legal = view["legal"]
        bidders = {s for s, a in view["actions"] if isinstance(a, int)}
        done = [0] * self.n
        for s, _ in view["flips"]:
            done[s] += 1
        need = view["bid"] - len(view["flips"])
        options = [(s, self._safety(view, s, bidders)) for s in legal]
        plan = self._best_plan(options, max(1, need))[1]
        safety = dict(options)
        chosen = [s for s in plan if s in legal]
        if not chosen:
            return legal[0]
        return max(chosen, key=lambda s: (safety[s][1], self.rng.random()))

    def discard(self, view):
        self._learn(view)
        legal = view["legal"]
        if len(legal) == 1:
            return legal[0]
        mine = view["my_discs"]
        # keep the skull unless it would leave me without a rose to score with
        if mine.count("rose") >= 2 and "rose" in legal:
            choice = "rose"
        else:
            choice = "skull"
        return choice

    def game_over(self, view):
        self._learn(view)
