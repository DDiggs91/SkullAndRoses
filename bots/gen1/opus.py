"""Skull & Roses bot: Bayesian skull tracking + learned opponent models + Monte Carlo rounds.

Every option is scored by simulating the rest of the round against sampled hidden
discs, with opponents acting as their per-name behaviour model says, and valuing the
resulting position with a fitted win-probability formula.  Models start from built-in
priors and are updated after each round, across games.
"""
import json
import random
from math import exp, log
from time import perf_counter
DATA = json.loads(
    '{"opp":{"F":{"0":0.48,"0,4,0,0":0.481,"0,4,0,1":0.452,"0,4,1,1":0.444,"0,3,0,0":0.499,"0,2,0,0":0.525,"0,4,1,0":0.364,"0,3,0,1":0.484,"0,2,0,1":0.51,"0,3,1,1":0.485,"0,3,1,0":0.486,"0,2,1,1":0.407,"0,2,1,0":0.42},"R":{"1":0.105,"0":0.572,"1,2,2,0":0.081,"0,2,4,0":0.58,"0,1,4,0":0.585,"1,0,0,0":0.284,"0,1,4,1":0.782,"1,3,2,0":0.034,"1,1,1,0":0.237,"1,2,1,0":0.092,"0,1,1,0":0.877,"0,2,1,0":0.776,"0,3,2,0":0.539,"0,4,2,0":0.48,"0,4,3,0":0.328,"0,2,2,0":0.727,"0,1,1,1":0.889,"0,3,4,0":0.336,"0,3,3,0":0.464,"0,1,2,1":0.874,"1,3,4,1":0.007,"0,1,2,0":0.804,"1,2,4,0":0.009,"1,1,1,1":0.334,"0,0,0,1":0.97,"0,2,4,1":0.728,"1,2,2,1":0.083,"1,1,2,1":0.416,"1,1,2,0":0.289,"0,2,2,1":0.819,"1,3,4,0":0.004,"0,3,4,1":0.56,"0,4,4,1":0.442,"1,4,4,0":0.001,"0,4,4,0":0.208,"1,3,3,1":0.015,"0,3,3,1":0.671,"1,2,4,1":0.024,"1,1,4,1":0.243,"1,3,3,0":0.014,"0,0,0,0":0.989,"1,3,1,0":0.058,"0,4,3,1":0.623,"1,4,2,0":0.025,"1,4,3,0":0.008,"1,4,4,1":0.002,"0,3,2,1":0.74,"1,4,3,1":0.013,"1,3,2,1":0.031,"1,4,2,1":0.022,"0,4,2,1":0.727,"1,0,0,1":0.237,"0,2,1,1":0.79,"1,1,4,0":0.115,"1,2,1,1":0.044,"1,-1,0,1":0.233,"0,3,1,0":0.67,"1,3,1,1":0.097,"0,3,1,1":0.744,"0,-1,0,0":0.843,"1,-1,0,0":0.247,"1,4,1,0":0.07,"0,4,1,0":0.629,"0,-1,0,1":0.74,"1,-2,0,0":0.207,"1,-2,0,1":0.096,"0,4,1,1":0.697},"J":{"0,1":[0.871,0.085,0.03,0.013],"1,1":[0.854,0.117,0.028,0.0],"0,0":[0.683,0.164,0.064,0.09],"1,0":[0.971,0.012,0.012,0.005],"0,-1":[0.044,0.692,0.044,0.221],"1,-1":[0.885,0.038,0.038,0.038],"1,-2":[0.531,0.157,0.157,0.157]},"O":{"1":0.394,"0":0.501,"1,1,1":0.426,"0,1,1":0.518,"0,1,2":0.412,"1,1,2":0.351,"0,2,2":0.675,"1,2,3":0.266,"1,2,2":0.215,"0,2,3":0.584,"1,3,3":0.291,"0,3,3":0.732},"A":{"1,1":[0.0,0.0,0.0,0.536,0.264,0.124,0.075],"0,2":[0.002,0.002,0.046,0.466,0.107,0.254,0.123],"0,1":[0.0,0.0,0.0,0.425,0.22,0.212,0.143],"1,2":[0.002,0.002,0.374,0.482,0.112,0.013,0.015],"1,3":[0.017,0.433,0.046,0.327,0.144,0.017,0.017],"0,3":[0.046,0.071,0.046,0.38,0.071,0.046,0.338],"1,4":[0.375,0.075,0.075,0.25,0.075,0.075,0.075]},"L":{"0":0.277,"0,1,4":0.269,"0,1,3":0.293,"0,2,4":0.237}},"self":{"F":{"0":0.581,"0,4,0,0":0.603,"0,4,0,1":0.592,"0,4,1,0":0.256,"0,3,1,0":0.445,"0,4,1,1":0.39,"0,3,1,1":0.49,"0,3,0,0":0.643,"0,2,0,0":0.639,"0,3,0,1":0.619,"0,2,1,0":0.396,"0,2,1,1":0.416,"0,2,0,1":0.651},"O":{"0":0.723,"1":0.84,"0,1,1":0.72,"1,1,2":0.841,"0,1,2":0.679,"1,1,1":0.842,"0,2,2":0.865,"1,2,2":0.635,"0,2,3":0.861,"1,2,3":0.512,"0,3,3":0.884},"A":{"0,1":[0.0,0.0,0.0,0.376,0.219,0.21,0.194],"1,1":[0.0,0.0,0.0,0.388,0.343,0.166,0.102],"0,2":[0.002,0.002,0.314,0.175,0.301,0.177,0.03],"1,2":[0.038,0.038,0.135,0.283,0.278,0.077,0.148],"0,3":[0.029,0.562,0.077,0.077,0.123,0.077,0.054],"1,3":[0.107,0.107,0.107,0.357,0.107,0.107,0.107]},"R":{"0":0.671,"1":0.136,"0,1,2,0":0.683,"1,3,4,1":0.008,"1,1,2,1":0.588,"0,2,4,0":0.54,"1,3,2,0":0.082,"1,2,2,0":0.107,"1,1,1,0":0.261,"1,2,1,0":0.19,"1,0,0,0":0.139,"0,1,1,0":0.805,"0,2,1,0":0.899,"0,3,2,0":0.742,"0,4,2,0":0.805,"0,4,3,0":0.654,"0,2,2,0":0.734,"0,1,1,1":0.835,"0,3,4,0":0.453,"0,4,4,0":0.397,"1,2,4,0":0.012,"1,1,2,0":0.302,"1,1,4,0":0.201,"1,3,4,0":0.005,"1,4,4,1":0.004,"1,1,1,1":0.487,"0,2,2,1":0.758,"1,2,4,1":0.034,"0,3,3,0":0.687,"1,2,2,1":0.174,"1,4,4,0":0.001,"0,4,4,1":0.362,"1,3,3,1":0.032,"0,2,4,1":0.627,"0,1,4,0":0.27,"1,0,0,1":0.345,"1,4,3,0":0.022,"0,3,3,1":0.663,"1,4,3,1":0.057,"0,3,2,1":0.679,"1,3,2,1":0.104,"0,4,3,1":0.671,"0,1,2,1":0.796,"1,1,4,1":0.336,"0,3,4,1":0.498,"1,3,3,0":0.029,"1,4,2,0":0.092,"0,0,0,0":0.974,"0,2,1,1":0.838,"0,1,4,1":0.639,"0,4,2,1":0.747,"1,2,1,1":0.185,"1,3,1,0":0.246,"0,0,0,1":0.837,"0,3,1,0":0.938,"1,4,2,1":0.186,"1,3,1,1":0.303,"1,4,1,0":0.204,"1,-1,0,0":0.064,"0,3,1,1":0.719,"1,-1,0,1":0.079,"0,-1,0,0":0.667,"0,4,1,0":0.839},"J":{"0,1":[0.781,0.153,0.048,0.017],"1,1":[0.778,0.175,0.047,0.0],"0,0":[0.443,0.384,0.106,0.068],"1,0":[0.703,0.193,0.068,0.036],"0,-1":[0.188,0.438,0.188,0.188]},"L":{"0":0.072,"0,1,4":0.049,"0,1,3":0.107,"0,2,4":0.012}},"val":{"s":[[0.0,-1.747,-0.602,0.289,0.643],[0.0,-1.124,0.28,1.185,1.675]],"me":0.44,"nosk":-0.1,"st":0.02}}')
CFG = dict(budget=.60, KN=8., KS=6., KG=60., soft=4., tau=0.005, sims=400)
CFG['mul'] = 1.0
SELF = '<me>'


def _t(d):
    return {tuple(int(x) for x in k.split(',')): v for k, v in d.items()}


PRI = {'opp': {t: _t(d) for t, d in DATA['opp'].items()}, 'self': {
    t: _t(d) for t, d in DATA['self'].items()}}
DEF = {'F': .35, 'L': .35, 'O': .35, 'R': .35}
VAL = DATA['val'] or {'s': [[0, -1., -.5, -.2, 0],
                            [0, -.2, .5, .9, 1.1]], 'me': 0., 'nosk': -.1, 'st': .1}

# ---------------------------------------------------------------- features


def kO(s, st, T, al):
    return (s, st, min(3, int((T - st) / max(1, al - 1) + .5)))


def kR(s, st, bid, T, bp):
    need = bid + 1 - st
    if need <= 0:
        return (s, max(-2, need), 0, bp)
    r = need / max(1, T - st)
    return (s, min(4, need), 1 if r <= .34 else 2 if r <= .67 else 3 if r < 1 else 4, bp)


def kA(s, st):
    return (s, st)


def kJ(s, st, bid):
    return (s, max(-3, min(1, bid + 1 - st)))


NA = 7   # open amount category: delta to stack, clipped -3..3
NJ = 4   # jump size 0..3


class Table:
    """Prior counts -> all-opponent posterior -> per-name posterior."""
    __slots__ = ('c', 'sh', 'n')

    def __init__(self):
        self.c = {}
        self.sh = {}
        self.n = 0


MEM = {}


def mem(name):
    m = MEM.get(name)
    if m is None:
        m = MEM[name] = Table()
    return m


GL = mem('<all>')


def prior(kind, t, k):
    d = PRI[kind].get(t)
    if d is None:
        return DEF[t]
    v = d.get(k)
    return v if v is not None else d.get((k[0],), DEF[t])


def lg(p):
    return log(p / (1 - p))


def prob(name, t, k):
    """P(yes) for a binary decision of `name` in context k (k[0] is the hidden state bit)."""
    p = prior('self' if name == SELF else 'opp', t, k)
    if name != SELF:
        g = GL.c.get((t, k))
        if g:
            K = CFG['KG']
            p = (K * p + g[1]) / (K + g[0] + g[1])
    m = MEM.get(name)
    if m:
        a = m.sh.get((t, k[0]))
        if a:                     # name-level tendency: observed vs expected
            K = CFG['KS']
            n, y, e = a
            b = e / n if n else .5
            b = min(.97, max(.03, b))
            o = (K * b + y) / (K + n)
            o = min(.985, max(.015, o))
            x = lg(min(.99, max(.01, p))) + lg(o) - lg(b)
            p = 1 / (1 + exp(-x))
        c = m.c.get((t, k))
        if c:
            K = CFG['KN']
            p = (K * p + c[1]) / (K + c[0] + c[1])
    return .005 if p < .005 else .995 if p > .995 else p


def dist(name, t, k, N):
    d = PRI['self' if name == SELF else 'opp'].get(t, {}).get(k)
    if d is None:
        d = [1. / N] * N
    m = MEM.get(name)
    c = m.c.get((t, k)) if m else None
    if c:
        K = 5.
        s = K + sum(c)
        d = [(K * a + b) / s for a, b in zip(d, c)]
    return d


def upd(name, t, k, y, w, N=0):
    if w < .01:
        return
    m = mem(name)
    if N:
        c = m.c.get((t, k))
        if c is None:
            c = m.c[(t, k)] = [0.] * N
        c[y] += w
        return
    p = prior('self' if name == SELF else 'opp', t, k)
    a = m.sh.setdefault((t, k[0]), [0., 0., 0.])
    a[0] += w
    a[2] += w * p
    if y:
        a[1] += w
    c = m.c.setdefault((t, k), [0., 0.])
    c[y] += w
    if name != SELF:
        c = GL.c.setdefault((t, k), [0., 0.])
        c[y] += w


# ---------------------------------------------------------------- inference
def events(actions, discs, points):
    """Per seat list of public decisions with their context."""
    n = len(discs)
    ev = [[] for _ in range(n)]
    st = [0] * n
    al = sum(1 for d in discs if d)
    T = 0
    bid = 0
    bp = 0
    for j, a in actions:
        if a == 'place':
            if st[j]:
                ev[j].append(('O', st[j], T, al, 0, 0))
                ev[j].append(('L', st[j]))
            st[j] += 1
            T += 1
        elif bid == 0:
            if st[j] < discs[j]:
                ev[j].append(('O', st[j], T, al, 1, a))
            ev[j].append(('A', st[j], T, a))
            bid = a
            bp = points[j]
        elif a == 'pass':
            ev[j].append(('R', st[j], bid, T, bp, 0))
        else:
            ev[j].append(('R', st[j], bid, T, bp, 1))
            ev[j].append(('J', st[j], bid, T, a))
            bid = a
            bp = points[j]
    return ev, st


def kF(discs, pts, dang):
    return (0, discs, pts, dang)


def kL(st, discs):
    return (0, st, discs)


def acat(a, st):
    d = a - st
    return 0 if d < -3 else 6 if d > 3 else d + 3


def lik(name, ev, h, d, pts, dang, own=True):
    """Likelihood of a seat's public actions when its skull is at stack index h (-1 = in hand, -2 = not owned)."""
    w = 1.
    if h != -2:
        if d == 1:
            if h != 0:
                return 0.
        else:
            p = prob(name, 'F', kF(d, pts, dang))
            w = p if h == 0 else 1 - p
    for e in ev:
        t = e[0]
        st = e[1]
        s = 1 if 0 <= h < st else 0
        if t == 'O':
            p = prob(name, 'O', kO(s, st, e[2], e[3]))
            w *= p if e[4] else 1 - p
        elif t == 'L':
            if h == -2 or s:
                continue
            if st == d - 1:            # only the skull is left
                if h != st:
                    return 0.
                continue
            p = prob(name, 'L', kL(st, d))
            w *= p if h == st else 1 - p
        elif t == 'R':
            p = prob(name, 'R', kR(s, st, e[2], e[3], e[4]))
            w *= p if e[5] else 1 - p
        elif t == 'A':
            w *= .02 + dist(name, 'A', kA(s, st), NA)[acat(e[3], st)]
        else:
            w *= .02 + \
                dist(name, 'J', kJ(s, st, e[2]), NJ)[min(3, e[4] - e[2] - 1)]
    return w


def learn(name, ev, h, d, pts, dang, w):
    if h != -2 and d > 1:
        upd(name, 'F', kF(d, pts, dang), 1 if h == 0 else 0, w)
    for e in ev:
        t = e[0]
        st = e[1]
        s = 1 if 0 <= h < st else 0
        if t == 'O':
            upd(name, 'O', kO(s, st, e[2], e[3]), e[4], w)
        elif t == 'L':
            if h == -2 or s or st == d - 1:
                continue
            upd(name, 'L', kL(st, d), 1 if h == st else 0, w)
        elif t == 'R':
            upd(name, 'R', kR(s, st, e[2], e[3], e[4]), e[5], w)
        elif t == 'A':
            upd(name, 'A', kA(s, st), acat(e[3], st), w, NA)
        else:
            upd(name, 'J', kJ(s, st, e[2]), min(3, e[4] - e[2] - 1), w, NJ)


def belief(name, ev, st, d, pts, dang, q, fl):
    """Posterior over skull position, given revealed discs fl (top first)."""
    hs = []
    ws = []
    lo = st - len(fl)
    sk = lo if fl and fl[-1] == 'skull' else None
    for h in range(-2, st):
        if sk is not None:
            if h != sk:
                continue
        elif h >= lo:
            continue
        w = (1 - q) if h == -2 else q
        if w <= 0:
            continue
        w *= lik(name, ev, h, d, pts, dang)
        if w > 0:
            hs.append(h)
            ws.append(w)
    s = sum(ws)
    if s <= 0:
        return ([sk], [1.]) if sk is not None else ([-2], [1.])
    return hs, [w / s for w in ws]


# ---------------------------------------------------------------- the bot
class Bot:
    def __init__(self, seat, players, seed):
        self.rng = random.Random(seed)
        self.me = seat
        self.n = len(players)
        self.names = [('%s' % p) for p in players]
        self.names[seat] = SELF
        self.q = [1.] * self.n
        self.seen = 0
        self.mine = {}            # round -> my stack bottom to top
        self.ndec = 0
        self.hadsk = {}           # round -> did I still own my skull

    # ---- bookkeeping
    def sync(self, v):
        hist = v['history']
        while self.seen < len(hist):
            self.seen += 1
            try:
                self.digest(hist[self.seen - 1])
            except Exception:
                pass          # never let a learning problem cost a decision
        self.names[self.me] = SELF

    def digest(self, r):
        n = self.n
        discs = r['discs']
        pts = r['points']
        ev, st = events(r['actions'], discs, pts)
        c = r['challenger']
        post = []
        for j in range(n):
            if not discs[j]:
                post.append(None)
                continue
            fl = [x[1] for x in r['flips'] if x[0] == j]
            dang = 1 if any(pts[k] and k != j for k in range(n)) else 0
            if j == self.me and r['round'] in self.mine:
                ms = self.mine[r['round']][:st[j]]
                h = ms.index('skull') if 'skull' in ms else - \
                    1 if self.hadsk.get(r['round']) else -2
                hs, ws = [h], [1.]
            else:
                hs, ws = belief(
                    self.names[j], ev[j], st[j], discs[j], pts[j], dang, self.q[j], fl)
            post.append((hs, ws))
        for j in range(n):
            if post[j] is None:
                continue
            hs, ws = post[j]
            dang = 1 if any(pts[k] and k != j for k in range(n)) else 0
            for h, w in zip(hs, ws):
                learn(self.names[j], ev[j], h, discs[j], pts[j], dang, w)
            q = sum(w for h, w in zip(hs, ws) if h != -2)
            if j == c and not r['success']:
                if r['skull_owner'] == j:
                    q = .93 if discs[j] > 1 else 0
                else:
                    q *= 1 - 1 / discs[j]
            self.q[j] = q

    # ---- value of a position for me at the start of a round
    def value(self, pts, discs, starter, mysk):
        me = self.me
        if not discs[me]:
            return 0.
        S = VAL['s']
        tot = 0.
        al = 0
        for j in range(self.n):
            if discs[j]:
                if pts[j] >= 2:
                    return 1. if j == me else 0.
                al += 1
                x = S[pts[j]][discs[j]]
                if j == starter:
                    x += VAL['st']
                if j == me:
                    x += VAL['me']
                    if not mysk:
                        x += VAL['nosk']
                    x = exp(x)
                    m = x
                else:
                    x = exp(x)
                tot += x
        if al == 1:
            return 1.
        return m / tot

    def outcome(self, c, owner):
        """Value when challenger c succeeds (owner None) or hits owner's skull."""
        k = (c, owner)
        r = self.memo.get(k)
        if r is None:
            pts = list(self.pts)
            d = list(self.discs)
            sk = self.havesk
            if owner is None:
                pts[c] += 1
                r = self.value(pts, d, c, sk)
            else:
                d[c] -= 1
                s = c
                if not d[c]:
                    s = owner
                    if owner == c:
                        s = (c + 1) % self.n
                        while not d[s]:
                            s = (s + 1) % self.n
                if c == self.me and owner != c and sk and d[c]:
                    f = 1 / (d[c] + 1)
                    r = f * self.value(pts, d, s, False) + \
                        (1 - f) * self.value(pts, d, s, True)
                elif c == self.me and owner == c and d[c]:
                    r = max(self.value(pts, d, s, False),
                            self.value(pts, d, s, True))
                else:
                    r = self.value(pts, d, s, sk)
            self.memo[k] = r
        return r

    # ---- set-up for a decision
    def prep(self, v):
        self.sync(v)
        self.memo = {}
        self.pc = {}
        self.dc = {}
        self.pts = v['points']
        self.discs = v['discs']
        self.havesk = 'skull' in v['my_discs']
        n = self.n
        self.alive = [j for j in range(n) if self.discs[j]]
        self.dang = [1 if any(self.pts[k] and k !=
                              j for k in range(n)) else 0 for j in range(n)]
        if v['phase'] != 'place':
            ev, st = events(v['actions'], self.discs, self.pts)
            self.st = st
            self.bel = []
            for j in range(n):
                if not self.discs[j]:
                    self.bel.append(None)
                    continue
                fl = [x[1] for x in v['flips'] if x[0] == j]
                self.bel.append(belief(
                    self.names[j], ev[j], st[j], self.discs[j], self.pts[j], self.dang[j], self.q[j], fl))
            self.psk = [0. if b is None else sum(
                w for h, w in zip(*b) if h >= 0) for b in self.bel]
        else:
            self.psk = [0.] * n
            for j in self.alive:
                self.psk[j] = self.q[j] * .45
        ms = v['my_stack']
        self.myh = ms.index('skull') if 'skull' in ms else - \
            1 if self.havesk else -2
        s = CFG['soft']
        self.fw = [exp(-s * p) for p in self.psk]

    def P(self, j, t, k):
        key = (j, t, k)
        p = self.pc.get(key)
        if p is None:
            p = self.pc[key] = prob(self.names[j], t, k)
        return p

    def D(self, j, t, k, N):
        key = (j, t, k)
        p = self.dc.get(key)
        if p is None:
            d = dist(self.names[j], t, k, N)
            p = []
            s = 0
            for x in d:
                s += x
                p.append(s)
            self.dc[key] = p
        return p

    def deal(self):
        """Sample every opponent's hidden skull position."""
        rnd = self.rng.random
        H = [-2] * self.n
        for j in self.alive:
            if j == self.me:
                H[j] = self.myh
                continue
            hs, ws = self.bel[j]
            x = rnd()
            for h, w in zip(hs, ws):
                x -= w
                if x <= 0:
                    break
            H[j] = h
        return H

    # ---- one simulated round from the current decision with my first action fixed
    def sim(self, H, st, p, act, bid, bidder, inn):
        rnd = self.rng.random
        n = self.n
        me = self.me
        discs = self.discs
        T = sum(st)
        nal = len(self.alive)
        rc = self.rc
        # placing
        while not bid:
            d = discs[p]
            if act is not None:
                a = act
                act = None
                if a == 'skull':
                    H[p] = st[p]
                    st[p] += 1
                    T += 1
                elif a == 'rose':
                    st[p] += 1
                    T += 1
                else:
                    bid = a
                    bidder = p
                    break
            else:
                k = st[p]
                h = H[p]
                s = 1 if h >= 0 else 0
                if k >= d or rnd() < self.P(p, 'O', kO(s, k, T, nal)):
                    cum = self.D(p, 'A', (s, k), NA)
                    x = rnd()
                    i = 0
                    while i < 6 and x > cum[i]:
                        i += 1
                    b = k + i - 3
                    bid = 1 if b < 1 else T if b > T else b
                    bidder = p
                    break
                if h == -1 and (k == d - 1 or rnd() < self.P(p, 'L', (0, k, d))):
                    H[p] = k
                st[p] = k + 1
                T += 1
            p += 1
            if p == n:
                p = 0
            while not discs[p]:
                p += 1
                if p == n:
                    p = 0
        left = sum(inn)
        pts = self.pts
        while bid < T and left > 1:
            p += 1
            if p == n:
                p = 0
            if not inn[p]:
                continue
            if p == bidder:
                break
            k = st[p]
            s = 1 if H[p] >= 0 else 0
            key = (p, s, k, bid, T, pts[bidder])
            pr = rc.get(key)
            if pr is None:
                pr = rc[key] = self.P(p, 'R', kR(s, k, bid, T, pts[bidder]))
            if rnd() < pr:
                cum = self.D(p, 'J', kJ(s, k, bid), NJ)
                x = rnd()
                i = 0
                while i < 3 and x > cum[i]:
                    i += 1
                bid += 1 + i
                if bid > T:
                    bid = T
                bidder = p
            else:
                inn[p] = 0
                left -= 1
        c = bidder
        if H[c] >= 0:
            return self.outcome(c, c)
        need = bid - st[c]
        if need > 0:
            o = [j for j in self.alive if j != c]
            if c == me:
                for j in self.plan(need, o, st):
                    k, t = j
                    h = H[k]
                    if h >= 0 and h >= st[k] - t:
                        return self.outcome(c, k)
            else:
                fw = self.fw
                w = [fw[j] for j in o]
                rem = [st[j] for j in o]
                tot = sum(w)
                while need:
                    x = rnd() * tot
                    i = 0
                    m = len(o) - 1
                    while i < m:
                        x -= w[i]
                        if x <= 0:
                            break
                        i += 1
                    if not rem[i]:
                        tot -= w[i]
                        w[i] = 0
                        for i in range(m + 1):
                            if rem[i]:
                                break
                    rem[i] -= 1
                    if rem[i] == H[o[i]]:
                        return self.outcome(c, o[i])
                    need -= 1
        return self.outcome(c, None)

    def plan(self, need, o, st):
        """Best split of `need` flips over other stacks: [(seat, count)]."""
        key = (need, tuple(st))
        r = self.pl.get(key)
        if r is not None:
            return r
        best = {0: (1., ())}
        for j in o:
            k = st[j]
            if self.st is not None and self.st[j] == k:
                hs, ws = self.bel[j]
                f = [1.]
                for t in range(1, k + 1):
                    f.append(sum(w for h, w in zip(hs, ws) if h < k - t))
            else:
                q = self.psk[j]
                f = [1 - q * t / k for t in range(k + 1)]
            nb = {}
            for a, (p, l) in best.items():
                for t in range(min(k, need - a) + 1):
                    x = p * f[t]
                    b = a + t
                    if b not in nb or x > nb[b][0]:
                        nb[b] = (x, l + ((j, t),) if t else l)
            best = nb
        r = best[need][1]
        self.pl[key] = r
        self.plp = best[need][0]
        return r

    def choose(self, v, cands, runner):
        """Successive elimination over candidate actions with paired simulations."""
        if len(cands) == 1:
            return cands[0]
        t0 = perf_counter()
        self.ndec += 1
        left = v['time_left']
        spend = min(.05, max(
            0., left - (1 - CFG['budget'])) / max(6., 26. - self.ndec))
        spend *= CFG['mul']
        if left < .08:
            spend = 0.
        N = [0] * len(cands)
        S = [0.] * len(cands)
        live = list(range(len(cands)))
        rounds = 0
        while True:
            for _ in range(8):
                f = runner()
                for i in live:
                    S[i] += f(cands[i])
            rounds += 8
            el = perf_counter() - t0
            if rounds >= CFG['sims'] or el >= spend:
                break
            if len(live) > 1 and rounds >= 24:
                m = max(S[i] for i in live) / rounds
                cut = m - .75 / rounds ** .5 * \
                    max(.12, min(.5, (m * (1 - m)) ** .5))
                live = [i for i in live if S[i] / rounds >= cut]
                if len(live) == 1:
                    break
        if CFG['tau'] and len(live) > 1:
            m = max(S[i] for i in live)
            w = [exp((S[i] - m) / rounds / CFG['tau']) for i in live]
            return cands[self.rng.choices(live, w)[0]]
        return cands[max(live, key=lambda i: S[i])]

    # ---- API
    def _safe(self, f, v, default):
        try:
            r = f(v)
            if r in v['legal']:
                return r
        except Exception:
            pass
        return default

    def place(self, v):
        r = self._safe(self._place, v, v['legal'][0])
        self.mine[v['round']] = [r]
        return r

    def _place(self, v):
        self.prep(v)
        self.hadsk[v['round']] = self.havesk
        if len(v['legal']) == 1:
            a = v['legal'][0]
        else:
            self.rc = {}
            self.pl = {}
            self.st = None
            n = self.n
            rnd = self.rng.random
            base = [1 if d else 0 for d in self.discs]
            first = [0.] * n
            for j in self.alive:
                first[j] = 1. if self.discs[j] == 1 else self.P(
                    j, 'F', kF(self.discs[j], self.pts[j], self.dang[j]))

            def runner():
                H = [-2] * n
                for j in self.alive:
                    if j != self.me and rnd() < self.q[j]:
                        H[j] = 0 if rnd() < first[j] else -1

                def f(a):
                    h = list(H)
                    h[self.me] = 0 if a == 'skull' else -1
                    return self.sim(h, list(base), v['starter'], None, 0, None, list(base))
                return f
            a = self.choose(v, list(v['legal']), runner)
        return a

    def act(self, v):
        k = max(1, len(v['my_stack']))
        r = self._safe(self._act, v, k if k in v['legal'] else v['legal'][0])
        self.mine[v['round']] = list(
            v['my_stack']) + ([r] if r.__class__ is str else [])
        return r

    def _act(self, v):
        self.prep(v)
        self.rc = {}
        self.pl = {}
        T = sum(v['stacks'])
        k = len(v['my_stack'])
        c = [a for a in v['legal'] if a.__class__ is str]
        c += sorted({b for b in (1, 2, k - 1, k, k + 1,
                    k + 2, k + 3, T) if 1 <= b <= T})
        inn = [1 if d else 0 for d in self.discs]

        def runner():
            H = self.deal()
            return lambda a: self.sim(list(H), list(self.st), self.me, a, 0, None, list(inn))
        a = self.choose(v, c, runner)
        return a

    def bid(self, v):
        return self._safe(self._bid, v, 'pass')

    def _bid(self, v):
        self.prep(v)
        self.rc = {}
        self.pl = {}
        T = sum(v['stacks'])
        k = len(v['my_stack'])
        b = v['bid']
        c = ['pass'] + sorted({x for x in (b + 1, b + 2,
                              b + 3, k, k + 1, T) if b < x <= T})
        inn = [1 if d else 0 for d in self.discs]
        for j in v['passed']:
            inn[j] = 0

        def runner():
            H = self.deal()
            return lambda a: self.simb(list(H), a, b, v['bidder'], list(inn))
        return self.choose(v, c, runner)

    def simb(self, H, a, b, bidder, inn):
        me = self.me
        if a == 'pass':
            inn[me] = 0
        else:
            b = a
            bidder = me
        return self.sim(H, self.st, me, None, b, bidder, inn)

    def flip(self, v):
        return self._safe(self._flip, v, v['legal'][0])

    def _flip(self, v):
        self.prep(v)
        self.pl = {}
        got = len(v['flips'])
        need = v['bid'] - got
        o = v['legal']
        st = [0] * self.n
        fl = [0] * self.n
        for j, _ in v['flips']:
            fl[j] += 1
        for j in o:
            st[j] = self.st[j] - fl[j]
        self.st = st
        if need < 1 or need > sum(st[j] for j in o):
            return o[0]
        r = self.plan(need, o, st)
        return r[0][0]

    def discard(self, v):
        self.prep(v)
        if len(v['legal']) == 1:
            return v['legal'][0]
        return 'skull' if VAL['nosk'] > 0 else 'rose'

    def game_over(self, v):
        self.sync(v)
