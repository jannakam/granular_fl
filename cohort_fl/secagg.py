"""
Simulated secure aggregation (pairwise additive masking, as in Bonawitz et al. 2017).

Every pair of institutions (i, j) shares a seed. For each message, institution k
encodes its vector in fixed point and adds the pseudo-random masks it shares
with every j > k and subtracts those it shares with every j < k, all modulo
2^64. Each masked vector on its own is uniformly random; the masks cancel only
in the sum, so the server learns the total and nothing else.

Not simulated: key agreement, dropout recovery, malicious clients.
"""
import hashlib
import numpy as np

SCALE = float(2 ** 24)        # fixed-point resolution ~6e-8; |sum| must stay < 2^39


class SecureAggregator:
    def __init__(self, client_ids, seed=0):
        self.ids = sorted(client_ids)
        rng = np.random.default_rng(seed)
        self._pair_seed = {(i, j): int(rng.integers(0, 2 ** 63))
                           for a, i in enumerate(self.ids) for j in self.ids[a + 1:]}
        self.log = []          # (tag, n_values) of every aggregation, for auditing

    @staticmethod
    def _tag_int(tag):
        return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little")

    def _prg(self, i, j, tag, n):
        r = np.random.default_rng([self._pair_seed[(i, j)], self._tag_int(tag)])
        return r.integers(0, 2 ** 64, size=n, dtype=np.uint64, endpoint=False)

    @staticmethod
    def encode(v):
        return np.round(np.asarray(v, np.float64) * SCALE).astype(np.int64).view(np.uint64)

    @staticmethod
    def decode(u):
        return u.view(np.int64).astype(np.float64) / SCALE

    # ---- institution side
    def mask(self, cid, vec, tag):
        flat = np.ravel(vec)
        m = self.encode(flat)
        for j in self.ids:
            if j > cid:
                m = m + self._prg(cid, j, tag, flat.size)
            elif j < cid:
                m = m - self._prg(j, cid, tag, flat.size)
        return m

    # ---- server side
    def aggregate(self, masked, tag, shape=None):
        assert len(masked) == len(self.ids), "every institution must contribute"
        total = np.zeros_like(masked[0])
        for m in masked:
            total = total + m
        self.log.append((tag, int(total.size)))
        out = self.decode(total)
        return out.reshape(shape) if shape is not None else out
