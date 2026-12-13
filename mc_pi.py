"""Оцінювання числа π методом Монте-Карло: 2D-моделі, голка Бюффона,
тіла обертання в одиничному кубі.

Позначення статті ↔ коду:
  P = μ(A)/μ(Ω) ↔ p;   π_hat = g(P_hat) ↔ g;   s² = N·Var(π_hat) ↔ sigma2;   Q = ∫R² ↔ kappa;
  індикатор влучання ξ ↔ hit.
Для лінійних оцінок π_hat = a·P_hat + b маємо s² = a²P(1-P) (точно),
для нелінійних s² ≈ g'(P)²P(1-P) (дельта-метод).

Запуск:
  python mc_pi.py                              таблиця results.csv (N = 500 000, seed = 2026)
  python mc_pi.py --model con --n 2000000      один запуск однієї моделі
  python mc_pi.py --plan --eps 0.005           обсяги вибірки N(ε, γ) для всіх моделей
"""
import argparse
from dataclasses import dataclass
from math import ceil, pi, sqrt
from statistics import NormalDist
from typing import Callable
import csv

import numpy as np

SEED = 2026
RATIO = 0.8  # L/D для голки Бюффона


@dataclass(frozen=True)
class Model:
    key: str
    name: str
    p: float
    g: Callable
    dg: Callable
    hit: Callable  # (rng, n) -> bool[n]
    d2g: Callable = lambda q: 0.0  # g''(q); для лінійних оцінок 0

    def bias(self, n: int) -> float:
        """Головний член зсуву E(pi_hat) - π ≈ g''(P)·P(1-P)/(2N) (розклад Тейлора 2-го порядку)."""
        return float(self.d2g(self.p)) * self.p * (1 - self.p) / (2 * n)

    @property
    def sigma2(self) -> float:
        return self.dg(self.p) ** 2 * self.p * (1 - self.p)

    def sample_size(self, eps: float = 0.01, gamma: float = 0.95) -> int:
        z = NormalDist().inv_cdf((1 + gamma) / 2)
        return ceil(z * z * self.sigma2 / eps ** 2)


def linear(key, name, p, c, a, hit):
    """pi_hat = c * p_hat + a  (незміщена оцінка)."""
    return Model(key, name, p, lambda q: c * q + a, lambda q: c, hit)


def inverse(key, name, p, c, hit):
    """pi_hat = c / p_hat  (конзистентна, але зміщена при скінченному N)."""
    return Model(key, name, p, lambda q: c / q, lambda q: -c / q ** 2, hit, lambda q: 2 * c / q ** 3)


# ---------- 2D ----------
def hit_quarter(rng, n):
    x, y = rng.random(n), rng.random(n)
    return x * x + y * y <= 1


def hit_lens(rng, n):
    x, y = rng.random(n), rng.random(n)
    return (x * x + y * y <= 1) & ((x - 1) ** 2 + (y - 1) ** 2 <= 1)


def hit_rose(rng, n, k=3):
    x, y = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    return np.hypot(x, y) <= np.abs(np.cos(k * np.arctan2(y, x)))


def hit_rose_classic(rng, n, k=3):
    """Класична троянда ρ <= cos kφ, ρ >= 0 (k пелюсток)."""
    x, y = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    return np.hypot(x, y) <= np.cos(k * np.arctan2(y, x))


def directions(rng, n):
    """(cos θ, sin θ), θ ~ U(0, π), без використання числа π (метод відхилення)."""
    cs, sn, have = [], [], 0
    while have < n:
        m = int(1.35 * (n - have)) + 16
        u, v = rng.uniform(-1, 1, m), rng.random(m)
        r2 = u * u + v * v
        ok = (r2 > 0) & (r2 <= 1)
        r = np.sqrt(r2[ok])
        cs.append(u[ok] / r)
        sn.append(v[ok] / r)
        have += r.size
    return np.concatenate(cs)[:n], np.concatenate(sn)[:n]


def hit_buffon(rng, n):
    _, s = directions(rng, n)
    y = rng.uniform(0, 0.5, n)  # відстань від центра голки до найближчої прямої (d = 1)
    return y <= 0.5 * RATIO * s


# ---------- 3D: куб [-1/2, 1/2]^2 x [0, 1] ----------
def cube(rng, n):
    return rng.uniform(-0.5, 0.5, n), rng.uniform(-0.5, 0.5, n), rng.random(n)


PROFILES = {  # key: (назва, R(z), kappa = ∫_0^1 R(z)^2 dz)
    "cyl": ("Циліндр", lambda z: np.full_like(z, 0.5), 1 / 4),
    "sph": ("Куля", lambda z: np.sqrt(z * (1 - z)), 1 / 6),
    "par": ("Параболоїд", lambda z: 0.5 * np.sqrt(z), 1 / 8),
    "con": ("Конус", lambda z: 0.5 * (1 - z), 1 / 12),
    "horn": ("Ріг", lambda z: 0.5 * z ** 2, 1 / 20),
}


def revolution(key):
    name, R, kappa = PROFILES[key]

    def hit(rng, n):
        x, y, z = cube(rng, n)
        return x * x + y * y <= R(z) ** 2

    return linear(key, name, pi * kappa, 1 / kappa, 0.0, hit)


def hit_torus(rng, n, a=0.25, b=0.25):
    x, y, z = cube(rng, n)
    return (np.hypot(x, y) - a) ** 2 + (z - 0.5) ** 2 <= b * b


STREAM = dict(lens=0, quarter=2, buffon=3, rose=4, cyl=5, torus=6, sph=7, par=8, con=9, horn=10, rose_c=11, mean=12)
r = RATIO
MODELS = [
    linear("lens", "Лінза", pi / 2 - 1, 2, 2, hit_lens),
    linear("quarter", "Чверть круга", pi / 4, 4, 0, hit_quarter),
    inverse("buffon", "Голка Бюффона", 2 * r / pi, 2 * r, hit_buffon),
    linear("rose", "Троянда |cos 3φ|", pi / 8, 8, 0, hit_rose),
    linear("rose_c", "Троянда cos 3φ", pi / 16, 16, 0, hit_rose_classic),
    revolution("cyl"),
    Model("torus", "Тор (a=b=1/4)", pi ** 2 / 32,
          lambda q: np.sqrt(32 * q), lambda q: 16 / np.sqrt(32 * q), hit_torus,
          lambda q: -256 * (32 * q) ** -1.5),
    revolution("sph"),
    revolution("par"),
    revolution("con"),
    revolution("horn"),
]
BY_KEY = {m.key: m for m in MODELS}


def estimate(model, n, rng, chunk=None):
    """(P_hat, pi_hat) для N випробувань. Для дуже великих N можна рахувати порціями по `chunk`
    точок: пам'ять O(chunk) замість O(N). Без `chunk` послідовність випадкових чисел — як раніше."""
    if chunk is None or n <= chunk:
        p_hat = model.hit(rng, n).mean()
    else:
        hits, left = 0, n
        while left > 0:
            m = min(chunk, left)
            hits += int(np.count_nonzero(model.hit(rng, m)))
            left -= m
        p_hat = hits / n
    return float(p_hat), float(model.g(p_hat))


def mean_abs_error(model, sizes, runs=40, seed=SEED):
    """E_M(N) = (1/M) Σ_j |pi_hat_N^(j) - π|."""
    rng = np.random.default_rng(seed)
    return [float(np.mean([abs(estimate(model, n, rng)[1] - pi) for _ in range(runs)])) for n in sizes]


def theory_abs_error(model, n):
    """За ЦГТ E|pi_hat - π| ≈ sigma * sqrt(2 / (π N))."""
    return sqrt(model.sigma2) * sqrt(2 / (pi * n))


# ---------- інтеграл як середнє значення ----------
MEAN_S2 = 32 / 3 - pi ** 2  # Var 4*sqrt(1 - U^2)


def mean_value_estimate(n, rng):
    """π = 4 ∫_0^1 sqrt(1 - x^2) dx = E[4 sqrt(1 - U^2)]."""
    u = rng.random(n)
    return float(np.mean(4 * np.sqrt(1 - u * u)))


# ---------- планування вибірки без знання π ----------
def n_upper(a, eps=0.01, gamma=0.95):
    """Гарантована верхня межа для π_hat = a P_hat + b, бо P(1-P) <= 1/4."""
    z = NormalDist().inv_cdf((1 + gamma) / 2)
    return ceil(z * z * a * a / (4 * eps ** 2))


def n_pilot(model, n0, rng, eps=0.01, gamma=0.95):
    """Оцінка N за пробною вибіркою: s^2 ≈ g'(P_hat)^2 P_hat (1 - P_hat)."""
    z = NormalDist().inv_cdf((1 + gamma) / 2)
    q = float(model.hit(rng, n0).mean())
    s2 = float(model.dg(q)) ** 2 * q * (1 - q)
    return q, s2, ceil(z * z * s2 / eps ** 2)


def run_table(n=500_000, seed=SEED, keys=None, chunk=None, out="results.csv"):
    rows = []
    for m in MODELS:
        if keys and m.key not in keys:
            continue
        rng = np.random.default_rng([seed, STREAM[m.key]])
        p_hat, pi_hat = estimate(m, n, rng, chunk)
        rows.append(dict(key=m.key, model=m.name, p=m.p, N=n, p_hat=p_hat, pi_hat=pi_hat,
                         abs_error=abs(pi_hat - pi), sigma2=m.sigma2, N_eps001=m.sample_size()))
    if out:
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    return rows


def main(n=500_000):
    rows = run_table(n)
    for row in rows:
        print(f"{row['model']:16s} p={row['p']:.4f} p^={row['p_hat']:.4f} pi^={row['pi_hat']:.5f} "
              f"s2={row['sigma2']:.3f} N={row['N_eps001']}")
    est = mean_value_estimate(n, np.random.default_rng([SEED, STREAM["mean"]]))
    print(f"Середнє значення: pi^={est:.5f} s2={MEAN_S2:.4f}")
    q, s2, need = n_pilot(BY_KEY["con"], 1000, np.random.default_rng([SEED, 13]))
    print(f"Пробна вибірка (конус, N0=1000): P^={q:.3f} s2^={s2:.2f} N^={need}; межа={n_upper(12)}")
    return rows


def cli(argv=None):
    ap = argparse.ArgumentParser(description="Оцінювання π методом Монте-Карло: 2D-моделі та тіла обертання")
    ap.add_argument("--n", type=int, default=500_000, help="кількість випробувань N")
    ap.add_argument("--seed", type=int, default=SEED, help="початкове значення генератора")
    ap.add_argument("--model", choices=sorted(BY_KEY), help="одна модель (за замовчуванням усі)")
    ap.add_argument("--chunk", type=int, default=None, help="порція точок для великих N (економія пам'яті)")
    ap.add_argument("--plan", action="store_true", help="лише обсяги вибірки N(eps, gamma)")
    ap.add_argument("--eps", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--no-csv", action="store_true", help="не записувати results.csv")
    a = ap.parse_args(argv)
    if a.plan:
        for m in MODELS:
            if a.model and m.key != a.model:
                continue
            print(f"{m.name:18s} s2={m.sigma2:8.3f}  N={m.sample_size(a.eps, a.gamma):>10d}")
        return None
    if a.model or a.n != 500_000 or a.seed != SEED or a.chunk:
        rows = run_table(a.n, a.seed, {a.model} if a.model else None, a.chunk, None if a.no_csv or a.model else "results.csv")
        for r_ in rows:
            print(f"{r_['model']:16s} N={r_['N']} pi^={r_['pi_hat']:.5f} |err|={r_['abs_error']:.5f} s2={r_['sigma2']:.3f}")
        return rows
    return main(a.n)


if __name__ == "__main__":
    cli()
