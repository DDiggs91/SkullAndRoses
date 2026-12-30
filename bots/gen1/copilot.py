import random
import math


class Bot:
    def __init__(self, seat, players, seed):
        self.seat = seat
        self.players = players
        self.rng = random.Random(seed)

    def _stats(self, view):
        stats = {i: [1.0, 3.0] for i in range(len(self.players))}
        for row in view.get('history', []):
            actions = row.get('actions', [])
            placed = {}
            for s, a in actions:
                if a == 'place':
                    placed[s] = placed.get(s, 0) + 1
            for s, disc in row.get('flips', []):
                if s == self.seat:
                    continue
                if disc == 'skull':
                    stats[s][0] += 1.0 / max(1, placed.get(s, 1))
                else:
                    stats[s][1] += 0.65 / max(1, placed.get(s, 1))
            owner = row.get('skull_owner')
            if owner is not None and owner != self.seat:
                stats[owner][0] += 0.35
        return stats

    def _risk(self, seat, view, stats):
        skull, rose = stats[seat]
        base = skull / (skull + rose)
        count = view['discs'][seat]
        if count <= 1:
            base *= 0.72
        if view['points'][seat] == 1:
            base *= 0.88
        return max(0.035, min(0.65, base))

    def _target(self, view):
        own = view['my_stack']
        if 'skull' in own:
            return 0
        stats = self._stats(view)
        probabilities = []
        for i, n in enumerate(view['stacks']):
            if i == self.seat or n <= 0:
                continue
            p = self._risk(i, view, stats)
            # The top disc is the most uncertain; lower discs are usually roses.
            probabilities.extend([1-p] + [1-min(0.20, p*0.58)] * (n-1))
        probabilities.sort(reverse=True)
        k = len(own)
        threshold = 0.67 if view['points'][self.seat] == 1 else 0.76
        if max(view['points']) == 1 and view['points'][self.seat] == 0:
            threshold -= 0.08
        success = 1.0
        for prob in probabilities:
            success *= prob
            if success >= threshold:
                k += 1
            else:
                break
        return k

    def place(self, view):
        legal = view['legal']
        if 'skull' not in legal:
            return 'rose' if 'rose' in legal else legal[0]
        pts = view['points']
        active = sum(x > 0 for x in view['discs'])
        trap = 0.25 if active >= 4 else 0.18
        if pts[self.seat] == 1:
            trap = 0.10
        if view['discs'][self.seat] <= 2:
            trap *= 0.5
        return 'skull' if self.rng.random() < trap else 'rose'

    def act(self, view):
        legal = view['legal']
        stack = view['my_stack']
        hand = view['hand']
        total = sum(view['stacks'])
        if 'skull' in stack:
            if 'rose' in legal and self.rng.random() < 0.70:
                return 'rose'
            if 'skull' in legal and self.rng.random() < 0.35:
                return 'skull'
            bids = [x for x in legal if isinstance(x, int)]
            return min(bids) if bids else legal[0]
        # Build a guaranteed-safe personal stack before bidding.
        if 'rose' in legal and len(stack) < min(3, view['discs'][self.seat]):
            if total < 5 or len(stack) < 2 or self.rng.random() < 0.52:
                return 'rose'
        target = self._target(view)
        bids = [x for x in legal if isinstance(x, int)]
        if bids:
            desired = min(total, max(len(stack), target))
            if desired in bids:
                return desired
            smaller = [x for x in bids if x <= desired]
            if smaller:
                return max(smaller)
            return min(bids)
        return 'rose' if 'rose' in legal else legal[0]

    def bid(self, view):
        legal = view['legal']
        raises = sorted(x for x in legal if isinstance(x, int))
        if not raises or 'skull' in view['my_stack']:
            return 'pass' if 'pass' in legal else legal[0]
        target = self._target(view)
        eligible = [x for x in raises if x <= target]
        if eligible:
            # Raise minimally to avoid claiming unnecessary extra flips.
            return eligible[0]
        # With one point, take a modest additional risk to win outright.
        if view['points'][self.seat] == 1 and raises[0] == target + 1:
            if self.rng.random() < 0.22:
                return raises[0]
        return 'pass' if 'pass' in legal else legal[0]

    def flip(self, view):
        legal = view['legal']
        stats = self._stats(view)
        revealed = {}
        for s, disc in view.get('flips', []):
            revealed[s] = revealed.get(s, 0) + 1

        def score(s):
            p = self._risk(s, view, stats)
            remaining = view['stacks'][s] - revealed.get(s, 0)
            if remaining < view['stacks'][s]:
                p *= 0.56
            if remaining == 1 and view['stacks'][s] > 1:
                p *= 0.70
            return p + self.rng.random() * 0.018
        return min(legal, key=score)

    def discard(self, view):
        legal = view['legal']
        return 'skull' if 'skull' in legal else legal[0]

    def game_over(self, view):
        pass
