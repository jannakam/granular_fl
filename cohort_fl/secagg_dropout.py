"""
Secure aggregation WITH dropout recovery, to test it against a malicious server.

The aggregator on main (secagg.py) assumes every institution always responds.
Real deployments must handle dropouts: if institution u never sends its masked
vector, its pairwise masks do not cancel, so the server asks the survivors for
u's pairwise secret (Bonawitz et al. 2017 do this with Shamir shares of u's key,
threshold t). That recovery step is what a malicious server can abuse.

Two variants:

  pairwise   y_u = x_u + sum_v +-PRG(s_uv)
             Recovery for a dropped u reveals all of u's pairwise seeds.
             ATTACK: the server receives y_u, then claims u dropped. The
             survivors hand over u's seeds; the server strips u's masks and
             reads x_u in the clear.

  double     y_u = x_u + PRG(b_u) + sum_v +-PRG(s_uv)        (Bonawitz double masking)
             Survivors reveal shares of b_u for survivors and shares of s_u for
             dropped users, and an honest institution never reveals both for
             the same u. Claiming u dropped yields s_u but not b_u, so y_u stays
             masked. To get both, the server must show different institutions
             different dropout lists (a split view) and collect t shares of
             each secret. With h honest share holders and c colluders, that
             succeeds only when h + 2c >= 2t. Bonawitz's consistency check
             round, and t > n/2, block it.

Shamir sharing is simulated abstractly: a secret is recovered exactly when the
server gathers at least t shares of it; an honest institution follows the
reveal rule above, a colluding one hands over everything.
"""
import hashlib
import numpy as np

SCALE = float(2 ** 24)


def _tag_int(tag):
    return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little")


def _prg(seed, tag, n):
    r = np.random.default_rng([seed, _tag_int(tag)])
    return r.integers(0, 2 ** 64, size=n, dtype=np.uint64, endpoint=False)


def encode(v):
    return np.round(np.asarray(v, np.float64) * SCALE).astype(np.int64).view(np.uint64)


def decode(u):
    return u.view(np.int64).astype(np.float64) / SCALE


class DropoutSecAgg:
    def __init__(self, ids, seed=0, double_mask=True, threshold=None, colluders=()):
        self.ids = sorted(ids)
        self.double = double_mask
        self.t = threshold if threshold is not None else len(self.ids) // 2 + 1
        self.colluders = set(colluders)
        rng = np.random.default_rng([seed, 77])
        self._pair = {(i, j): int(rng.integers(0, 2 ** 63)) for a, i in enumerate(self.ids) for j in self.ids[a + 1:]}
        self._self = {i: int(rng.integers(0, 2 ** 63)) for i in self.ids}
        self._revealed = {}      # (holder, tag, u) -> "b" or "s"

    def _pair_seed(self, i, j):
        return self._pair[(min(i, j), max(i, j))]

    def _pair_mask(self, u, tag, n, seeds_of_u):
        m = np.zeros(n, np.uint64)
        for v, s in seeds_of_u.items():
            p = _prg(s, tag, n)
            m = m + p if v > u else m - p
        return m

    # ---------------- institution side
    def mask(self, u, vec, tag):
        flat = np.ravel(vec)
        y = encode(flat)
        if self.double:
            y = y + _prg(self._self[u], "self/" + tag, flat.size)
        return y + self._pair_mask(u, tag, flat.size, {v: self._pair_seed(u, v) for v in self.ids if v != u})

    def respond(self, holder, tag, dropped, survivors):
        """What one institution hands the server in the unmasking round, given the
        dropout list the server showed it. Returns {('s'|'b', u): secret}."""
        out = {}
        for u in self.ids:
            if u == holder:
                continue
            want = "s" if u in dropped else ("b" if u in survivors else None)
            if want is None:
                continue
            if holder in self.colluders:                 # colluders give the server everything
                out[("s", u)] = {v: self._pair_seed(u, v) for v in self.ids if v != u}
                out[("b", u)] = self._self[u]
                continue
            if want == "b" and not self.double:
                continue
            prev = self._revealed.get((holder, tag, u))
            if prev is not None and prev != want:        # never reveal both secrets of one institution
                continue
            self._revealed[(holder, tag, u)] = want
            out[(want, u)] = {v: self._pair_seed(u, v) for v in self.ids if v != u} if want == "s" else self._self[u]
        return out

    # ---------------- server side
    def collect(self, tag, views):
        """views: {holder: (dropped list, survivors list)} shown to each institution.
        Returns {('s'|'b', u): secret} for every secret with >= t shares."""
        counts, secrets = {}, {}
        for holder, (dropped, surv) in views.items():
            for key, val in self.respond(holder, tag, set(dropped), set(surv)).items():
                counts[key] = counts.get(key, 0) + 1
                secrets[key] = val
        return {k: v for k, v in secrets.items() if counts[k] >= self.t}

    def aggregate(self, masked, tag, dropped=()):
        """Honest server: sum the survivors' vectors and remove all masks."""
        surv = [u for u in self.ids if u not in dropped and u in masked]
        rec = self.collect(tag, {h: (list(dropped), surv) for h in surv})
        n = len(next(iter(masked.values())))
        total = np.zeros(n, np.uint64)
        for u in surv:
            total = total + masked[u]
            if self.double:
                total = total - _prg(rec[("b", u)], "self/" + tag, n)
        for d in dropped:                                 # survivors' masks shared with a dropped user
            seeds = rec[("s", d)]
            for u in surv:
                p = _prg(seeds[u], tag, n)
                total = total - p if d > u else total + p   # undo u's +-PRG(s_ud)
        return decode(total)

    # ---------------- attacks
    def dropout_lie(self, masked, victim, tag, split_view=False):
        """Malicious server: it holds the victim's masked vector, then tells the
        other institutions the victim dropped. With split_view it also tells
        some institutions that the victim survived, to try to get b_victim.
        Returns (recovered x_victim or None, what it obtained)."""
        others = [u for u in self.ids if u != victim]
        if split_view:
            honest = [u for u in others if u not in self.colluders]
            half = set(honest[: len(honest) // 2])
            views = {h: ([victim], [u for u in others]) if h not in half else ([], self.ids) for h in others}
        else:
            views = {h: ([victim], others) for h in others}
        rec = self.collect(tag, views)
        got_s, got_b = ("s", victim) in rec, ("b", victim) in rec
        if not got_s or (self.double and not got_b):
            return None, {"pair_seeds": got_s, "self_mask": got_b}
        n = len(masked[victim])
        y = masked[victim] - self._pair_mask(victim, tag, n, rec[("s", victim)])
        if self.double:
            y = y - _prg(rec[("b", victim)], "self/" + tag, n)
        return decode(y), {"pair_seeds": got_s, "self_mask": got_b}
