"""Fast checks of the redesign on synthetic data:  python -m pytest tests -q  (or python tests/test_redesign.py)"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cohort_fl import contribution as C
from cohort_fl.scenarios import COHORT_MI_LEVELS, cohort_mi_skew, shuffle_cohorts, train_table
from cohort_fl.secagg_dropout import attack, honest_dropout_ok
from cohort_fl.synthetic import load_synthetic


def test_order_average_is_shapley():
    rng = np.random.default_rng(0)
    v = {S: float(rng.normal()) if S else 0.0 for S in C.COALITIONS}
    avg = np.mean([C.order_marginals(v, o) for o in C.ORDERS], 0)
    assert np.allclose(avg, C.shapley(v))
    assert np.isclose(C.shapley(v).sum(), v[C.ALL])          # efficiency


def test_cohort_mi_skew_hits_targets():
    cl = cohort_mi_skew(load_synthetic("controlled_even"), "moderate")
    t = train_table(cl)
    assert np.allclose(t[:, 1] / t.sum(1), COHORT_MI_LEVELS["moderate"], atol=0.03)


def test_shuffle_keeps_sizes():
    cl = load_synthetic("realistic")
    sh = shuffle_cohorts(cl)
    assert np.allclose(train_table(cl).sum(1), train_table(sh).sum(1))


def test_x25519_rfc7748_vector():
    from cohort_fl.secagg import x25519
    k = bytes.fromhex("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4")
    u = bytes.fromhex("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c")
    assert x25519(k, u).hex() == "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552"


def test_double_masking_sum_and_dropouts():
    from cohort_fl.secagg import Aborted, SecureAggregator, decode
    ids = [1, 2, 3, 4, 5, 6]
    vec = {u: np.random.default_rng(u).normal(0, 50, 200) for u in ids}
    sa = SecureAggregator(ids, seed=3)                            # t = 5
    assert sa.t == 5
    m = [sa.mask(u, vec[u], "a") for u in ids]
    assert np.allclose(sa.aggregate(m, "a"), sum(vec.values()), atol=1e-5)
    assert abs(np.corrcoef(decode(m[0]), vec[1])[0, 1]) < 0.2      # one message looks random
    m = [sa.mask(u, vec[u], "b") if u != 4 else None for u in ids]  # one dropout: recovered
    assert np.allclose(sa.aggregate(m, "b"), sum(vec[u] for u in ids if u != 4), atol=1e-5)
    m = [sa.mask(u, vec[u], "c") if u not in (2, 4) else None for u in ids]
    try:
        sa.aggregate(m, "c")
        assert False, "two dropouts with t = 5 must abort"
    except Aborted:
        pass


def test_secagg_dropout_attacks():
    ids = [1, 2, 3, 4, 5, 6]
    vec = {u: np.random.default_rng(u).normal(size=10) for u in ids}
    for double, expect in ((False, True), (True, False)):           # the dropout lie
        r = attack(ids, 2, vec, "dropout_lie", 4, (), double, True)
        assert r["read"] == expect
    assert attack(ids, 2, vec, "split_view", 2, (), True, True)["read"]        # low t: split view wins
    assert not attack(ids, 2, vec, "split_view", 4, (), True, True)["read"]
    r = attack(ids, 2, vec, "isolation", 5, (), True, True)                    # sums of >= t - c honest
    assert r["honest_in_sum"] == 5 and not r["read"]
    assert attack(ids, 2, vec, "isolation", 5, [1, 3, 4, 5], True, True)["read"]
    assert honest_dropout_ok(ids, vec, 4, [5, 6])


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)


def test_leave_one_out_and_matched_counts():
    v = {S: float(len(S)) for S in C.COALITIONS}                      # additive game: LOO = Shapley = 1 each
    assert np.allclose(C.leave_one_out(v), 1) and np.allclose(C.shapley(v), 1)
    t = train_table(cohort_mi_skew(load_synthetic("demo_severe"), "matched"))
    assert np.all(t == t.min(0))                                       # every cohort: same MI and normal counts


def test_random_one_skewed_has_one_women_only_institution():
    cl = load_synthetic("random_one_skewed")
    coh = lambda k: np.concatenate([cl[k][s]["cohort"] for s in ("train", "val", "test")])
    assert set(np.unique(coh(1))) <= {2, 3}                      # institution 1: women only
    for k in range(2, 7):
        assert set(np.unique(coh(k))) == {0, 1, 2, 3}           # the rest: random mix of everyone
    sizes = np.array([len(coh(k)) for k in range(1, 7)])
    assert sizes.min() > 0.75 * sizes.mean() and sizes.max() < 1.25 * sizes.mean()


def test_hospital_scope_local_only_credits_its_cohorts():
    from cohort_fl.backends import get_backend
    from cohort_fl.protocol import Config
    b = get_backend("numpy")
    cl = load_synthetic("random_one_skewed")
    C.set_class_weight(b, cl)
    cfg = Config(design="random_one_skewed", backend="numpy", seed=0, rounds=3, local_epochs=1, lr=0.05,
                 batch_size=64, noise=0.0, clip=2.0, monitor_every=0)
    t = C.coalition_table(cfg, cl, b, [0], hospital=1, scope="local")
    phi = C.shapley({S: float(t[S]["loss"].mean()) for S in t})
    assert np.allclose(phi[:2], 0)                                # hospital 1 has no men: they add nothing
    assert np.isclose(phi.sum(), t[C.ALL]["loss"].mean())
