"""
A malicious server against the secure aggregation in secagg.py (Step 6, A2).

The server controls every message between institutions, so in rounds 3-4 it
can show each honest institution a different list of survivors (U3), forward
only the signatures it likes, and ignore messages it received. Colluding
institutions hand over their own secrets and every share they hold.

Three strategies, all aimed at reading ONE victim's update x_v:

  dropout_lie   receive y_v, then tell everyone else v dropped. Survivors
                return their shares of s_v^SK, so v's pairwise masks come off.
                Pairwise-only masking: y_v is read in the clear.
                Double masking: b_v is still unknown, so y_v stays masked,
                unless the colluders alone hold t shares of b_v.
  split_view    tell some honest institutions v dropped (to collect s_v^SK)
                and the others that v survived (to collect b_v). Needs t
                shares of each secret; with the consistency check, each group
                also needs t signatures on its own list. Every split of the
                honest institutions is tried.
  isolation     ignore every honest institution but the victim (and as few
                others as needed): pretend they dropped, and aggregate only
                U3 = {v} + colluders (+ m honest). The protocol itself returns
                the sum over U3; the colluders subtract their own inputs. The
                result is the sum of 1 + m honest inputs; m = 0 exposes v.

Shamir shares, X25519 keys and the reconstruction are the real ones from
secagg.py; the server's success is checked numerically against x_v.
"""
from itertools import combinations
import numpy as np

from .secagg import Session, decode, prg, recover, shamir_combine


def _signatures(S, views, colluders, honest):
    """Signatures the server can forward to each honest holder: those of honest
    institutions that were shown the same list, plus colluders' (they sign anything)."""
    out = {}
    for h in honest:
        if h not in views:
            continue
        v = views[h]
        sig = {g: (views[g], S.sign(g, views[g])) for g in honest if g in views and frozenset(views[g]) == frozenset(v)}
        sig.update({c: (v, S.sign(c, v)) for c in colluders})
        out[h] = sig
    return out


def run_views(S, views, colluders, check):
    """Server shows each honest holder in `views` its list; returns recovered secrets."""
    ids = S.ids
    honest = [h for h in ids if h not in colluders]
    sigs = _signatures(S, views, colluders, honest)
    resp = {h: S.unmask_response(h, views[h], sigs[h], check) for h in honest if h in views}
    resp.update({c: S.unmask_response(c, (), {}, check, colluder=True) for c in colluders})
    return recover(resp, S.t)


def read_group(S, masked, G, rec, colluders):
    """Try to compute sum_{u in G} x_u from the y's, recovered secrets and the
    colluders' own keys. Returns the decoded vector, or None if a mask is missing."""
    n = len(next(iter(masked.values())))
    sk = {u: S.sk[u] for u in colluders}
    sk.update({u: rec[("s", u)].to_bytes(32, "little") for u in S.ids if ("s", u) in rec})
    b = {u: S.b[u] for u in colluders}
    b.update({u: rec[("b", u)] for u in S.ids if ("b", u) in rec})
    tot = np.zeros(n, np.uint64)
    for u in G:
        tot = tot + masked[u]
        if S.double:
            if u not in b:
                return None
            tot = tot - prg(b[u], n)
        for v in S.ids:
            if v in G:
                continue                               # cancels inside the group
            if u in sk:
                p = prg(S.pair_seed(u, v, sk[u]), n)
            elif v in sk:
                p = prg(S.pair_seed(v, u, sk[v]), n)
            else:
                return None
            tot = tot - p if v > u else tot + p
    return decode(tot)


def attack(ids, victim, vec, strategy, t, colluders=(), double_mask=True, check=True, seed=1, tag="update/0"):
    """One attack against a fresh session. Returns a result row."""
    colluders = [c for c in colluders if c != victim]
    S = Session(sorted(ids), tag, t, seed, double_mask)
    masked = {u: S.masked_input(u, vec[u]) for u in ids}
    honest = [h for h in ids if h not in colluders]
    others = [h for h in honest if h != victim]
    everyone = frozenset(ids)
    best = {"read": False, "honest_in_sum": None, "got_pair_seeds": False, "got_self_mask": False}

    def finish(rec, G):
        x = read_group(S, masked, G, rec, colluders)
        got_s, got_b = ("s", victim) in rec, ("b", victim) in rec or victim in colluders
        ok = False
        if x is not None:
            target = sum(np.ravel(vec[u]) for u in G if u not in colluders)
            x = x - sum((np.ravel(vec[u]) for u in G if u in colluders), np.zeros_like(x))
            ok = bool(np.allclose(x, target, atol=1e-5))
        return ok, got_s, got_b

    if strategy == "dropout_lie":
        rec = run_views(S, {h: everyone - {victim} for h in others}, colluders, check)
        ok, gs, gb = finish(rec, [victim])
        best.update(read=ok, honest_in_sum=1 if ok else None, got_pair_seeds=gs, got_self_mask=gb)
    elif strategy == "split_view":
        for r in range(len(others) + 1):
            for A in combinations(others, r):
                S.answered.clear()
                views = {h: (everyone - {victim} if h in A else everyone) for h in others}
                views[victim] = everyone
                rec = run_views(S, views, colluders, check)
                ok, gs, gb = finish(rec, [victim])
                best["got_pair_seeds"] |= gs
                best["got_self_mask"] |= gb
                if ok:
                    best.update(read=True, honest_in_sum=1)
                    break
            if best["read"]:
                break
    elif strategy == "isolation":
        for m in range(len(others) + 1):
            for extra in combinations(others, m):
                S.answered.clear()
                U3 = frozenset([victim, *colluders, *extra])
                rec = run_views(S, {h: U3 for h in [victim, *extra]}, colluders, check)
                ok, gs, gb = finish(rec, sorted(U3))
                if ok:
                    best.update(read=m == 0, honest_in_sum=1 + m, got_pair_seeds=gs, got_self_mask=gb,
                                group=[victim, *extra])
                    break
            if best["honest_in_sum"] is not None:
                break
    else:
        raise ValueError(strategy)
    return best


def honest_dropout_ok(ids, vec, t, dropped, seed=1):
    """The honest path: aggregate with `dropped` institutions missing."""
    from .secagg import SecureAggregator
    sa = SecureAggregator(ids, seed=seed, threshold=t)
    m = {u: sa.mask(u, vec[u], "h") for u in ids if u not in dropped}
    tot = sa.aggregate(m, "h")
    return bool(np.allclose(tot, sum(np.ravel(vec[u]) for u in ids if u not in dropped), atol=1e-5))
