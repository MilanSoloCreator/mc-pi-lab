"""Перевірки: g(p) = π, частоти збігаються з p, емпірична дисперсія — з sigma2."""
from math import pi
import numpy as np
import mc_pi


def test_models():
    rng = np.random.default_rng(1)
    for m in mc_pi.MODELS:
        assert abs(m.g(m.p) - pi) < 1e-12, m.key
        n, runs = 4000, 3000
        est = np.array([mc_pi.estimate(m, n, rng) for _ in range(runs)])
        se = np.sqrt(m.p * (1 - m.p) / (n * runs))
        assert abs(est[:, 0].mean() - m.p) < 4.5 * se, m.key
        ratio = n * est[:, 1].var() / m.sigma2
        assert 0.9 < ratio < 1.1, (m.key, ratio)
        print(f"{m.key:8s} z={(est[:,0].mean()-m.p)/se:+.2f}  N*Var/sigma2={ratio:.3f}")


def test_mean_value():
    rng = np.random.default_rng(3)
    n = 4000
    est = np.array([mc_pi.mean_value_estimate(n, rng) for _ in range(3000)])
    assert abs(est.mean() - pi) < 4.5 * np.sqrt(mc_pi.MEAN_S2 / (n * est.size))
    assert 0.9 < n * est.var() / mc_pi.MEAN_S2 < 1.1


def test_upper_bound():
    for m in mc_pi.MODELS:
        if m.key not in ("torus", "buffon"):
            assert m.sample_size() <= mc_pi.n_upper(m.dg(m.p))


def test_bias_matches_second_order_term():
    """Для нелінійних оцінок E(pi_hat) - π ≈ g''(P)P(1-P)/(2N): перевірка симуляцією."""
    rng = np.random.default_rng(5)
    for key, n, runs in [("torus", 400, 60000), ("buffon", 400, 60000)]:
        m = mc_pi.BY_KEY[key]
        p_hat = rng.binomial(n, m.p, runs) / n
        ok = p_hat > 0
        est = m.g(p_hat[ok])
        se = est.std() / np.sqrt(ok.sum())
        assert abs((est.mean() - pi) - m.bias(n)) < 4 * se + 0.1 * abs(m.bias(n)), key


def test_chunked_estimate():
    m = mc_pi.BY_KEY["quarter"]
    a = mc_pi.estimate(m, 30000, np.random.default_rng(1), chunk=7000)[0]
    assert abs(a - m.p) < 5 * (m.p * (1 - m.p) / 30000) ** 0.5


if __name__ == "__main__":
    test_models()
    test_mean_value()
    test_upper_bound()
    test_bias_matches_second_order_term()
    test_chunked_estimate()
    print("OK")
