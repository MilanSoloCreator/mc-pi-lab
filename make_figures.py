"""Побудова всіх графіків статті та презентації: python make_figures.py"""
from math import pi, sqrt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import mc_pi as mc

OUT = "figures/"
BLUE, GREY, TEAL, ORANGE, RED, VIOLET, INK = "#1D4ED8", "#CBD5E1", "#0F766E", "#D97706", "#E11D48", "#7C3AED", "#0F172A"
plt.rcParams.update({"font.family": "Carlito", "font.size": 14, "mathtext.fontset": "cm",
                     "savefig.dpi": 220, "axes.titlesize": 15})
rng = np.random.default_rng(mc.SEED)


def save(fig, name):
    fig.savefig(OUT + name + ".png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def scatter(ax, x, y, h, color):
    ax.scatter(x[~h], y[~h], s=3, c=GREY)
    ax.scatter(x[h], y[h], s=3, c=color)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$", rotation=0)


def title(ax, name, h, formula):
    n, k = h.size, int(h.sum())
    ax.set_title(f"{name}\n$N={n}$, $H={k}$, " + formula(k / n))



t = np.linspace(0, pi / 2, 300)

# 1. геометрична ймовірність: демонстрація
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.6))
a = axs[0]
a.add_patch(plt.Rectangle((0, 0), 1, 1, fc="#E2E8F0", ec=INK, lw=2))
a.fill_between(np.cos(t), 0, np.sin(t), color="#93C5FD"); a.plot(np.cos(t), np.sin(t), c=BLUE, lw=2)
a.text(.32, .32, "$A$", fontsize=30); a.text(.8, .84, "$\\Omega$", fontsize=30)
a.set_title("$\\mu(\\Omega)=1,\\ \\ \\mu(A)=\\pi/4$"); a.set_xlim(-.05, 1.05); a.set_ylim(-.05, 1.05); a.set_aspect("equal"); a.axis("off")
a = axs[1]; g = np.random.default_rng(1); x, y = g.random(20), g.random(20); h = x*x+y*y <= 1
a.add_patch(plt.Rectangle((0, 0), 1, 1, fc="none", ec=INK, lw=2)); a.plot(np.cos(t), np.sin(t), c=BLUE, lw=2)
a.plot(x[h], y[h], "o", c=BLUE, ms=9); a.plot(x[~h], y[~h], "o", mfc="white", mec=INK, ms=9)
a.set_title(f"$\\bullet\\ \\xi_i=1,\\ \\ \\circ\\ \\xi_i=0$:  $H={h.sum()}$, $N=20$, $\\hat P={h.mean():.2f}$")
a.set_xlim(-.05, 1.05); a.set_ylim(-.05, 1.05); a.set_aspect("equal"); a.axis("off")
fig.tight_layout(w_pad=3); save(fig, "demo_geom")

# 2. більше точок — стабільніша оцінка
g = np.random.default_rng(mc.SEED); x, y = g.random(10000), g.random(10000); h = x*x+y*y <= 1
fig, axs = plt.subplots(1, 3, figsize=(12, 4.5))
for a, n in zip(axs, [100, 1000, 10000]):
    scatter(a, x[:n], y[:n], h[:n], BLUE); a.plot(np.cos(t), np.sin(t), c=INK)
    a.set_title(f"$N={n}$, $H={h[:n].sum()}$\n$\\hat\\pi=4H/N={4*h[:n].mean():.3f}$")
fig.tight_layout(w_pad=2); save(fig, "mc_steps")

# 3. чверть круга і лінза
fig, axs = plt.subplots(1, 2, figsize=(9.6, 5)); n = 3000
x, y = rng.random(n), rng.random(n); h = x*x+y*y <= 1
scatter(axs[0], x, y, h, BLUE); axs[0].plot(np.cos(t), np.sin(t), c=INK)
title(axs[0], "Чверть круга", h, lambda q: f"$\\hat\\pi=4\\hat P={4*q:.3f}$")
x, y = rng.random(n), rng.random(n); h = (x*x+y*y <= 1) & ((x-1)**2+(y-1)**2 <= 1)
scatter(axs[1], x, y, h, TEAL); axs[1].plot(np.cos(t), np.sin(t), c=INK); axs[1].plot(1-np.cos(t), 1-np.sin(t), c=INK)
title(axs[1], "Лінза", h, lambda q: f"$\\hat\\pi=2\\hat P+2={2+2*q:.3f}$")
fig.tight_layout(w_pad=3); save(fig, "quarter_lens")

# 4. троянда: дві моделі, k = 3
fig, axs = plt.subplots(1, 2, figsize=(9.6, 5.1)); ph = np.linspace(0, 2*pi, 3000)
for a, rr, ttl, n_p in [(axs[0], np.maximum(np.cos(3*ph), 0), "$\\rho\\leq\\cos 3\\varphi,\\ \\rho\\geq0$\nкласична: $k=3$, площа $\\pi/4$", 0),
                   (axs[1], np.abs(np.cos(3*ph)), "$\\rho\\leq|\\cos 3\\varphi|$  (з модулем)\n$2k=6$ пелюсток, площа $\\pi/2$", 1)]:
    a.plot([-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1], c="#64748B")
    a.fill(rr*np.cos(ph), rr*np.sin(ph), color=VIOLET, alpha=.35); a.plot(rr*np.cos(ph), rr*np.sin(ph), c=VIOLET)
    if n_p:
        m = np.maximum(-np.cos(3*ph), 0); a.plot(m*np.cos(ph), m*np.sin(ph), c=ORANGE, lw=2.5, ls="--")
    for d in (-pi/6, pi/6):
        a.plot([0, 1.05*np.cos(d)], [0, 1.05*np.sin(d)], ":", c=INK)
    a.text(1.02, .6, "$\\varphi=\\pi/6$", fontsize=12, ha="right"); a.text(1.02, -.66, "$\\varphi=-\\pi/6$", fontsize=12, ha="right")
    a.set_title(ttl); a.set_aspect("equal"); a.axis("off")
fig.tight_layout(w_pad=2); save(fig, "rose_models")
def box(ax):
    for z in (0, 1):
        ax.plot([-.5, .5, .5, -.5, -.5], [-.5, -.5, .5, .5, -.5], [z] * 5, c="#64748B", lw=.8)
    for a in (-.5, .5):
        for b in (-.5, .5):
            ax.plot([a, a], [b, b], [0, 1], c="#64748B", lw=.8)
    ax.plot([0, 0], [0, 0], [0, 1.18], c=RED, lw=1.5)
    ax.plot([0, .68], [0, 0], [0, 0], c=INK, lw=1); ax.plot([0, 0], [0, .68], [0, 0], c=INK, lw=1)
    ax.text(0, 0, 1.24, "$z$", color=RED); ax.text(.74, 0, 0, "$x$"); ax.text(0, .76, 0, "$y$")
    ax.scatter([0], [0], [0], c=INK, s=18)
    ax.set_xlim(-.55, .55); ax.set_ylim(-.55, .55); ax.set_zlim(0, 1.1)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(18, -58); ax.set_axis_off()



# геометрія куба
fig = plt.figure(figsize=(9.6, 4.8))
ax = fig.add_subplot(121, projection="3d"); box(ax)
R = mc.PROFILES["par"][1]
Z, T = np.meshgrid(np.linspace(0, 1, 40), np.linspace(0, 2 * pi, 60))
ax.plot_surface(R(Z) * np.cos(T), R(Z) * np.sin(T), Z, color=ORANGE, alpha=.35, lw=0)
for sx in (-.5, .5):
    ax.text(sx * 1.2, -.62, 0, f"${'-' if sx < 0 else ''}1/2$", fontsize=12, ha="center")
ax.text(.56, .56, 1.0, "$z=1$", fontsize=12); ax.text(.03, -.02, -.1, "$O$")
ax.set_title("$\\Omega=[-1/2,\\,1/2]^2\\times[0,\\,1]$, $|\\Omega|=1$")
a2 = fig.add_subplot(122)
z = np.linspace(0, 1, 300)
a2.fill_between(z, -R(z), R(z), color=ORANGE, alpha=.3); a2.plot(z, R(z), c=ORANGE, lw=2); a2.plot(z, -R(z), c=ORANGE, lw=1)
a2.plot([0, 1, 1, 0, 0], [-.5, -.5, .5, .5, -.5], c="#64748B", lw=1)
a2.annotate("", (.64, R(np.array(.64))), (.64, 0), arrowprops=dict(arrowstyle="<->"))
a2.text(.67, .17, "$R(z)$"); a2.axhline(0, c=RED, lw=1)
a2.set_xlabel("$z$ (вісь обертання)"); a2.set_ylabel("$x$"); a2.set_aspect("equal")
a2.set_title("Переріз площиною $y=0$")
fig.tight_layout()
save(fig, "cube_geom")


# 5. переріз куба на висоті z: пояснення P = pi*Q
R = mc.PROFILES["par"][1]; z0 = .64; r0 = float(R(np.array(z0))); z = np.linspace(0, 1, 300)
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.6))
a = axs[0]; a.fill_between(z, -R(z), R(z), color=ORANGE, alpha=.3); a.plot(z, R(z), c=ORANGE, lw=2); a.plot(z, -R(z), c=ORANGE, lw=2)
a.plot([0, 1, 1, 0, 0], [-.5, -.5, .5, .5, -.5], c="#64748B"); a.plot([z0, z0], [-.5, .5], c=RED, lw=2.5)
a.text(z0-.03, .43, "переріз $Z=z$", color=RED, ha="right"); a.set_xlabel("$z$"); a.set_ylabel("$x$"); a.set_aspect("equal"); a.set_title("Крок 1: фіксуємо висоту")
a = axs[1]; a.add_patch(plt.Rectangle((-.5, -.5), 1, 1, fc="#F1F5F9", ec=RED, lw=2.5)); a.add_patch(plt.Circle((0, 0), r0, fc=ORANGE, alpha=.45, ec=ORANGE, lw=2))
a.annotate("", (r0*.707, r0*.707), (0, 0), arrowprops=dict(arrowstyle="->", lw=2)); a.text(.05, .17, "$R(z)$", fontsize=17); a.plot(0, 0, "ko")
a.set_xlim(-.55, .55); a.set_ylim(-.55, .55); a.set_aspect("equal"); a.set_xlabel("$x$"); a.set_ylabel("$y$")
a.set_title("Крок 2: круг у квадраті площі 1\n$\\mathsf{P}(\\xi=1\\,|\\,Z=z)=\\pi R^2(z)$")
fig.tight_layout(w_pad=3); save(fig, "slice")

# 6. профілі
COL = dict(cyl=BLUE, sph=TEAL, par=ORANGE, con=VIOLET, horn=RED)
LAB = dict(cyl=r"циліндр $R=1/2$", sph=r"куля $R=\sqrt{z(1-z)}$", par=r"параболоїд $R=\sqrt{z}/2$", con=r"конус $R=(1-z)/2$", horn=r"ріг $R=z^2/2$")
fig, ax = plt.subplots(figsize=(6.4, 4.8))
for k, (_, fn, _) in mc.PROFILES.items():
    ax.plot(z, fn(z), c=COL[k], lw=2.4, label=LAB[k])
ax.set_xlabel("$z$"); ax.set_ylabel("$R(z)$"); ax.set_ylim(0, .55); ax.set_xlim(0, 1); ax.grid(alpha=.3)
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=2, frameon=False); save(fig, "profiles")


def cloud(ax, h, x, y, zz, color, ttl):
    box(ax); ax.scatter(x[h], y[h], zz[h], s=2, c=color, alpha=.7); ax.set_title(ttl, y=.97, fontsize=16)


n = 6000; x, y, zz = mc.cube(rng, n)
fig = plt.figure(figsize=(13.5, 3.5))
for i, (k, nm) in enumerate([("cyl", "Циліндр"), ("sph", "Куля"), ("par", "Параболоїд"), ("con", "Конус"), ("horn", "Ріг")]):
    h = x*x+y*y <= mc.PROFILES[k][1](zz)**2
    cloud(fig.add_subplot(1, 5, i+1, projection="3d"), h, x, y, zz, COL[k], f"{nm}\n$H={h.sum()}$, $\\hat\\pi={h.mean()/mc.PROFILES[k][2]:.3f}$")
fig.subplots_adjust(left=0, right=1, bottom=0, top=.86, wspace=-.12); save(fig, "clouds")
h = (np.hypot(x, y)-.25)**2+(zz-.5)**2 <= 1/16
fig = plt.figure(figsize=(4.6, 4.2)); cloud(fig.add_subplot(111, projection="3d"), h, x, y, zz, "#0891B2", f"Тор: $H={h.sum()}$, $\\hat\\pi\\approx{np.sqrt(32*h.mean()):.3f}$"); save(fig, "torus")

# 7. незвичайні випадки: форма опуклості не визначає точність
U = [("$R=0{,}15\\,\\sin\\pi z$: $R''<0$", lambda z: .15*np.sin(pi*z), .01125, RED),
     ("$R=(1-0{,}1z)^2/2$: $R''>0$", lambda z: .5*(1-.1*z)**2, (1-.9**5)/2, BLUE)]
U[1] = (U[1][0], U[1][1], (1-.9**5)/2/1, BLUE)
qq = float(np.mean(U[1][1]((np.arange(200000)+.5)/200000)**2)); U[1] = (U[1][0], U[1][1], qq, BLUE)
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2))
for a, (lab, fn, Q, c) in zip(axs, U):
    a.fill_between(z, -fn(z), fn(z), color=c, alpha=.3); a.plot(z, fn(z), c=c, lw=2); a.plot(z, -fn(z), c=c, lw=2)
    a.plot([0, 1, 1, 0, 0], [-.5, -.5, .5, .5, -.5], c="#64748B"); a.set_aspect("equal"); a.set_xlabel("$z$")
    a.set_title(lab + f"\n$Q={Q:.4f}$, $s^2={pi/Q-pi*pi:.2f}$".replace(".", "{,}"))
fig.tight_layout(w_pad=3); save(fig, "unusual")

# 8. порівняння R^2 та R^3 на одній кривій
P = np.linspace(.045, .9, 400)
fig, ax = plt.subplots(figsize=(7.6, 5))
ax.semilogy(P, pi*pi*(1-P)/P, c=INK, lw=1.8, label=r"$\pi=\hat\pi/\hat P\cdot P$: $s^2=\pi^2(1-P)/P$")
ax.lines[0].set_label(r"лінійні оцінки з $b=0$: $s^2=\pi^2(1-P)/P$")
for nm, p_, off in [("чверть круга = циліндр", pi/4, (-95, -22)), ("троянда |cos| = параболоїд", pi/8, (8, 6))]:
    ax.plot(p_, pi*pi*(1-p_)/p_, "D", c=VIOLET, ms=11); ax.annotate(nm, (p_, pi*pi*(1-p_)/p_), off, textcoords="offset points", ha="center" if off[0] < 0 else "left")
for nm, p_ in [("куля", pi/6), ("конус", pi/12), ("ріг", pi/20)]:
    ax.plot(p_, pi*pi*(1-p_)/p_, "^", c=ORANGE, ms=11); ax.annotate(nm, (p_, pi*pi*(1-p_)/p_), (8, 6), textcoords="offset points")
pl = pi/2-1; ax.plot(pl, 4*pl*(1-pl), "o", c=TEAL, ms=11); ax.annotate("лінза ($b=2$)", (pl, 4*pl*(1-pl)), (10, -4), textcoords="offset points")
ax.plot([], [], "^", c=ORANGE, label="лише $\\mathbb{R}^3$"); ax.plot([], [], "D", c=VIOLET, label="$\\mathbb{R}^2$ і $\\mathbb{R}^3$ з однаковим $P$"); ax.plot([], [], "o", c=TEAL, label="$\\mathbb{R}^2$, $b\\neq0$")
ax.set_xlabel("$P$ — частка області, яку займає фігура чи тіло"); ax.set_ylabel("$s^2$"); ax.set_xlim(0, .95); ax.set_ylim(.6, 250); ax.legend(frameon=False, fontsize=12); ax.grid(alpha=.3); save(fig, "compare")

# 9. N(eps)
ms = sorted([m for m in mc.MODELS if m.key not in ("torus", "buffon")], key=lambda m: m.sigma2)
vals = [m.sample_size()/1000 for m in ms]
fig, ax = plt.subplots(figsize=(7.4, 4.6))
ax.barh([m.name for m in ms], vals, color=[BLUE if m.key in ("lens", "quarter", "rose", "rose_c") else ORANGE for m in ms]); ax.invert_yaxis()
for i, v in enumerate(vals):
    ax.text(v+20, i, f"{v:.1f}".replace(".", ","), va="center", fontsize=12)
ax.set_xlim(0, 2400); ax.set_xlabel(r"$N=\lceil z_\gamma^2 s^2/\varepsilon^2\rceil$, тис. ($\varepsilon=0{,}01$, $\gamma=0{,}95$)"); ax.spines[["top", "right"]].set_visible(False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)], labels=["$\\mathbb{R}^2$", "$\\mathbb{R}^3$"], frameon=False); save(fig, "sample_size")

# 10. збіжність (MAE)
sizes = [1000, 3000, 10000, 30000, 100000, 250000, 500000]
fig, ax = plt.subplots(figsize=(7.2, 5))
for k, c, mk, lab in [("con", VIOLET, "o", "конус"), ("sph", BLUE, "s", "куля"), ("lens", TEAL, "^", "лінза")]:
    m = mc.BY_KEY[k]
    ax.loglog(sizes, mc.mean_abs_error(m, sizes), mk, c=c, ms=8, label=f"{lab}: $E_{{40}}(N)$")
    ax.loglog(sizes, [mc.theory_abs_error(m, v) for v in sizes], "--", c=c, label=f"{lab}: $s\\sqrt{{2/(\\pi N)}}$")
ax.set_xlabel("$N$"); ax.set_ylabel(r"$E_{40}(N)=\frac{1}{40}\sum_{j=1}^{40}|\hat\pi_N^{(j)}-\pi|$"); ax.legend(frameon=False, ncol=2, fontsize=12); ax.grid(which="both", alpha=.25); save(fig, "convergence")

# 11. голка Бюффона (дискусія)
fig, ax = plt.subplots(figsize=(4.6, 4.8)); l = mc.RATIO; n = 150
c, sn = mc.directions(rng, n); cx, cy = rng.uniform(.4, 4.6, n), rng.uniform(.4, 4.6, n)
y1, y2 = cy-l/2*sn, cy+l/2*sn; h = np.floor(y1) != np.floor(y2)
for v in range(6): ax.axhline(v, c=INK, lw=1)
for i in range(n): ax.plot([cx[i]-l/2*c[i], cx[i]+l/2*c[i]], [y1[i], y2[i]], c=ORANGE if h[i] else "#94A3B8", lw=1.3)
ax.set_xlim(0, 5); ax.set_ylim(0, 5); ax.set_aspect("equal"); title(ax, "Голка Бюффона, $L/D=0{,}8$", h, lambda q: f"$\\hat\\pi\\approx{1.6/q:.3f}$"); save(fig, "buffon")
from math import sqrt
# ЦГТ
m = mc.BY_KEY["quarter"]; n, runs = 2000, 20000
nu = np.random.default_rng(7).binomial(n, m.p, runs)
t = np.sqrt(n) * (4 * nu / n - pi) / sqrt(m.sigma2)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
# ширина стовпчика кратна кроку ґратки значень t
step = 4 / n * sqrt(n / m.sigma2); w = 3 * step
edges = np.arange((n * 0 - sqrt(n) * pi / sqrt(m.sigma2)) - step / 2, 4.5, w); edges = edges[edges > -4.5]
ax.hist(t, bins=edges, density=True, color="#93C5FD", label="20 000 незалежних прогонів, $N=2000$")
s = np.linspace(-4, 4, 300); ax.plot(s, np.exp(-s * s / 2) / sqrt(2 * pi), c=RED, lw=2, label="щільність $\\mathcal{N}(0,1)$")
ax.set_xlabel(r"$\sqrt{N}\,(\hat\pi-\pi)/s$"); ax.set_ylim(0, .55); ax.set_xlim(-4, 4); ax.legend(frameon=False, fontsize=12)
save(fig, "clt")
# афінне перетворення: круг -> еліпс
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9)); th_ = np.linspace(0, 2*pi, 400)
g_ = np.random.default_rng(11); u_, v_ = g_.uniform(-1, 1, 1500), g_.uniform(-1, 1, 1500); h_ = u_*u_+v_*v_ <= 1
for a_, (sx, sy, ttl) in zip(axs, [(1, 1, "$\\Omega=[-1,1]^2$, круг"), (1.6, .7, "$T\\Omega$, еліпс: $a=1{,}6$, $b=0{,}7$")]):
    a_.scatter(sx*u_[h_], sy*v_[h_], s=3, c=BLUE); a_.scatter(sx*u_[~h_], sy*v_[~h_], s=3, c="#CBD5E1")
    a_.plot(sx*np.cos(th_), sy*np.sin(th_), c=INK); a_.plot([-sx, sx, sx, -sx, -sx], [-sy, -sy, sy, sy, -sy], c="#64748B")
    a_.set_title(ttl+f"\n$P=\\pi/4$, $H={h_.sum()}$ з $N=1500$"); a_.set_xlim(-1.7, 1.7); a_.set_ylim(-1.15, 1.15); a_.set_aspect("equal"); a_.axis("off")
fig.tight_layout(w_pad=2); save(fig, "affine")
print("figures ready")
