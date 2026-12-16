"""
Secure aggregation with DOUBLE MASKING (Bonawitz et al., CCS 2017, "Practical
Secure Aggregation for Privacy-Preserving Machine Learning"), the protocol every
value an institution sends now goes through.

One aggregation = one session, identified by its tag (e.g. "update/12"). The
rounds of a session, simulated in one process:

  0  AdvertiseKeys     every institution u draws a fresh X25519 key pair
                       (s_u^SK, s_u^PK) and publishes s_u^PK.
  1  ShareKeys         u draws a fresh self-mask seed b_u and gives every
                       institution v one t-out-of-n Shamir share of s_u^SK and
                       one of b_u. (In a deployment the shares travel through the
                       server encrypted under a second key agreement; here they
                       are delivered straight to v's inbox, so the server never
                       sees them. Same effect.)
  2  MaskedInput       u sends   y_u = x_u + PRG(b_u) + sum_{v>u} PRG(s_uv) - sum_{v<u} PRG(s_uv)
                       (mod 2^64, x_u in fixed point), with s_uv = H(DH(s_u^SK, s_v^PK), tag).
                       Institutions that do not send drop out (set U3 = senders).
  3  ConsistencyCheck  the server announces U3; every u in U3 signs it; the server
                       forwards the signatures. An honest institution aborts unless
                       it sees at least t signatures, all on the list it was shown.
  4  Unmasking         every u in U3 returns its shares of b_v for v in U3 (its own
                       included) and of s_v^SK for v not in U3. An honest institution never reveals
                       both secrets of the same v, and answers once per session.
  server               reconstructs each needed secret by Lagrange interpolation
                       from >= t shares, then
                       sum_{u in U3} y_u - sum_{u in U3} PRG(b_u) -+ PRG(s_uv) for v dropped
                       = sum_{u in U3} x_u.

The self mask b_u is what makes the protocol safe against a server that lies
about dropouts: claiming u dropped reveals s_u^SK (so u's pairwise masks) but
never b_u. Pairwise-only masking (the protocol used before this change) is
kept as `double_mask=False` for the attack comparison in Step 6.

Real cryptography: X25519 key agreement (RFC 7748), Shamir sharing over the
prime field 2^521 - 1, SHA-256 key derivation. Simulated: the encrypted
channel for shares (direct delivery) and signatures (an HMAC under a key only
the signer holds, so the server cannot forge one).
"""
import hashlib, hmac, time
import numpy as np

SCALE = float(2 ** 24)        # fixed-point resolution ~6e-8; |sum| must stay < 2^39
PRIME = 2 ** 521 - 1          # Shamir field (Mersenne prime)

# ------------------------------------------------------------------ X25519 (RFC 7748)
_P25519, _A24 = 2 ** 255 - 19, 121665


def _clamp(k):
    k = bytearray(k)
    k[0] &= 248
    k[31] &= 127
    k[31] |= 64
    return int.from_bytes(k, "little")


def x25519(k_bytes, u_bytes):
    """Scalar multiplication on Curve25519, Montgomery ladder (RFC 7748 sec. 5)."""
    p = _P25519
    k = _clamp(k_bytes)
    x1 = int.from_bytes(u_bytes, "little") & ((1 << 255) - 1)
    x2, z2, x3, z3, swap = 1, 0, x1, 1, 0
    for t in range(254, -1, -1):
        kt = (k >> t) & 1
        swap ^= kt
        if swap:
            x2, x3, z2, z3 = x3, x2, z3, z2
        swap = kt
        A, B = (x2 + z2) % p, (x2 - z2) % p
        AA, BB = A * A % p, B * B % p
        E = (AA - BB) % p
        C, D = (x3 + z3) % p, (x3 - z3) % p
        DA, CB = D * A % p, C * B % p
        x3 = (DA + CB) ** 2 % p
        z3 = x1 * (DA - CB) ** 2 % p
        x2 = AA * BB % p
        z2 = E * (AA + _A24 * E) % p
    if swap:
        x2, x3, z2, z3 = x3, x2, z3, z2
    return (x2 * pow(z2, p - 2, p) % p).to_bytes(32, "little")


_BASE = (9).to_bytes(32, "little")


def keypair(rng):
    sk = bytes(rng.integers(0, 256, 32, dtype=np.uint8))
    return sk, x25519(sk, _BASE)


# ------------------------------------------------------------------ Shamir t-out-of-n
def shamir_split(secret, holders, t, rng):
    """{holder: (x, y)} with x = holder id; any t shares recover the secret."""
    coef = [int(secret) % PRIME] + [int.from_bytes(bytes(rng.integers(0, 256, 66, dtype=np.uint8)), "little") % PRIME
                                    for _ in range(t - 1)]
    out = {}
    for h in holders:
        x, y = int(h), 0
        for c in reversed(coef):
            y = (y * x + c) % PRIME
        out[h] = (x, y)
    return out


def shamir_combine(shares):
    """Lagrange interpolation at 0 from a list of (x, y)."""
    s = 0
    for i, (xi, yi) in enumerate(shares):
        num, den = 1, 1
        for j, (xj, _) in enumerate(shares):
            if i != j:
                num = num * (-xj) % PRIME
                den = den * (xi - xj) % PRIME
        s = (s + yi * num * pow(den, PRIME - 2, PRIME)) % PRIME
    return s


# ------------------------------------------------------------------ helpers
def _tag_int(tag):
    return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little")


def prg(seed, n):
    """Pseudo-random mask in Z_{2^64}^n from an integer seed (any size)."""
    words = [(seed >> (64 * i)) & ((1 << 64) - 1) for i in range(max(1, (int(seed).bit_length() + 63) // 64))]
    return np.random.default_rng(words).integers(0, 2 ** 64, size=n, dtype=np.uint64, endpoint=False)


def encode(v):
    return np.round(np.asarray(v, np.float64) * SCALE).astype(np.int64).view(np.uint64)


def decode(u):
    return u.view(np.int64).astype(np.float64) / SCALE


def pair_seed_from_secret(shared, tag):
    return int.from_bytes(hashlib.sha256(shared + tag.encode()).digest()[:16], "little")


class Aborted(RuntimeError):
    """The protocol stopped: too few survivors, or the consistency check failed."""


# ------------------------------------------------------------------ one session (one aggregation)
class Session:
    def __init__(self, ids, tag, t, seed, double_mask, nonce=0):
        self.ids, self.tag, self.t, self.double = ids, tag, t, double_mask
        self.sk, self.pk, self.b, self.shares = {}, {}, {}, {h: {} for h in ids}
        self.sign_key = {}
        for u in ids:                                   # each institution's own randomness
            rng = np.random.default_rng([seed, nonce, u, _tag_int(tag)])
            self.sk[u], self.pk[u] = keypair(rng)       # round 0
            self.b[u] = int(rng.integers(0, 2 ** 63))
            self.sign_key[u] = bytes(rng.integers(0, 256, 32, dtype=np.uint8))
            for h, sh in shamir_split(int.from_bytes(self.sk[u], "little"), ids, t, rng).items():   # round 1
                self.shares[h][("s", u)] = sh
            if double_mask:
                for h, sh in shamir_split(self.b[u], ids, t, rng).items():
                    self.shares[h][("b", u)] = sh
        self.answered = {}                              # honest holder -> view it answered
        self._pair = {}

    def pair_seed(self, u, v, sk_u=None):
        """s_uv as institution u computes it (from its own secret key and v's public key)."""
        key = (min(u, v), max(u, v))
        if sk_u is None and key in self._pair:
            return self._pair[key]
        s = pair_seed_from_secret(x25519(sk_u or self.sk[u], self.pk[v]), self.tag)
        if sk_u is None:
            self._pair[key] = s
        return s

    def pair_mask(self, u, n, sk_u=None, only=None):
        m = np.zeros(n, np.uint64)
        for v in self.ids:
            if v == u or (only is not None and v not in only):
                continue
            p = prg(self.pair_seed(u, v, sk_u), n)
            m = m + p if v > u else m - p
        return m

    # round 2
    def masked_input(self, u, x):
        y = encode(np.ravel(x))
        if self.double:
            y = y + prg(self.b[u], y.size)
        return y + self.pair_mask(u, y.size)

    # rounds 3-4, institution side
    def sign(self, u, view):
        return hmac.new(self.sign_key[u], repr(sorted(view)).encode(), "sha256").digest()

    def unmask_response(self, holder, view, signatures, consistency_check=True, colluder=False):
        """What `holder` returns in round 4, given the U3 list the server showed it
        and the signatures the server forwarded ({signer: (view, sig)})."""
        if colluder:                                    # hands over every share it holds
            return dict(self.shares[holder])
        view = frozenset(view)
        if holder not in view or len(view) < self.t:
            return {}
        if consistency_check:
            ok = [s for s, (v, sig) in signatures.items()
                  if frozenset(v) == view and hmac.compare_digest(sig, self.sign(s, v))]
            bad = [s for s, (v, _) in signatures.items() if frozenset(v) != view]
            if len(ok) < self.t or bad:
                return {}                               # abort
        if holder in self.answered and self.answered[holder] != view:
            return {}                                   # answers once per session
        self.answered[holder] = view
        out = {}
        for v in self.ids:
            key = ("b", v) if v in view else ("s", v)
            if v == holder and key[0] == "s":
                continue
            if key in self.shares[holder]:
                out[key] = self.shares[holder][key]
        return out


# ------------------------------------------------------------------ the aggregator used by the protocol
class SecureAggregator:
    """Same interface as before (ids, mask, aggregate, encode/decode, log), now
    with double masking, dropout recovery and the consistency check.

    threshold        t, the number of shares needed to rebuild a secret; also the
                     smallest set of survivors the server may aggregate.
                     Default floor(2n/3) + 1 (Bonawitz et al.'s active-security setting).
    double_mask      False = pairwise masks only (the protocol before this change).
    consistency_check  round 3 on or off.
    """

    def __init__(self, client_ids, seed=0, threshold=None, double_mask=True, consistency_check=True):
        self.ids = sorted(client_ids)
        n = len(self.ids)
        self.t = threshold if threshold is not None else min(n, (2 * n) // 3 + 1)
        self.seed, self.double, self.check = seed, double_mask, consistency_check
        self.sessions, self._nonce = {}, 0
        self.log = []          # (tag, n_values, survivors) of every aggregation, for auditing
        self.stats = {"sessions": 0, "seconds": 0.0, "dropped": 0, "aborted": 0}

    encode, decode = staticmethod(encode), staticmethod(decode)

    def session(self, tag):
        if tag not in self.sessions:
            t0 = time.time()
            self._nonce += 1                            # fresh keys and masks for every session
            self.sessions[tag] = Session(self.ids, tag, self.t, self.seed, self.double, self._nonce)
            self.stats["sessions"] += 1
            self.stats["seconds"] += time.time() - t0
        return self.sessions[tag]

    # ---- institution side
    def mask(self, cid, vec, tag):
        S = self.session(tag)
        t0 = time.time()
        y = S.masked_input(cid, vec)
        self.stats["seconds"] += time.time() - t0
        return y

    # ---- honest server
    def aggregate(self, masked, tag, shape=None):
        """masked: list aligned with self.ids (None = that institution dropped out)
        or {id: y}. Returns the decoded sum over the survivors."""
        t0 = time.time()
        if not isinstance(masked, dict):
            masked = {u: m for u, m in zip(self.ids, masked) if m is not None}
        S = self.session(tag)
        U3 = sorted(masked)
        if len(U3) < self.t:
            self.stats["aborted"] += 1
            self.sessions.pop(tag, None)
            raise Aborted(f"{tag}: only {len(U3)} institutions responded, threshold t = {self.t}")
        sigs = {u: (U3, S.sign(u, U3)) for u in U3}
        resp = {u: S.unmask_response(u, U3, sigs, self.check) for u in U3}
        rec = recover(resp, self.t)
        n = len(next(iter(masked.values())))
        total = np.zeros(n, np.uint64)
        for u in U3:
            total = total + masked[u]
            if self.double:
                total = total - prg(rec[("b", u)], n)
        for d in self.ids:
            if d in masked:
                continue
            sk_d = rec[("s", d)].to_bytes(32, "little")
            for u in U3:                                 # undo u's +-PRG(s_ud), rebuilt from d's key
                p = prg(S.pair_seed(d, u, sk_d), n)
                total = total - p if d > u else total + p
        self.log.append((tag, int(n), len(U3)))
        self.stats["dropped"] += len(self.ids) - len(U3)
        self.stats["seconds"] += time.time() - t0
        self.sessions.pop(tag, None)                    # keys are single-use
        out = decode(total)
        return out.reshape(shape) if shape is not None else out


def recover(responses, t):
    """Server side: rebuild every secret for which it holds >= t shares."""
    pool = {}
    for r in responses.values():
        for key, sh in r.items():
            pool.setdefault(key, {})[sh[0]] = sh
    return {k: shamir_combine(list(v.values())[:t]) for k, v in pool.items() if len(v) >= t}


def message_bytes(n_values, n_clients, double_mask=True):
    """Bytes one institution sends per aggregation: public key, encrypted shares
    (2 secrets x n-1 holders, ~ 2 x 66-byte field elements + 16-byte tag each),
    the masked vector, one signature, and its round-4 shares."""
    k = 2 if double_mask else 1
    return 32 + (n_clients - 1) * k * 82 + 8 * n_values + 64 + (n_clients - 1) * 66
