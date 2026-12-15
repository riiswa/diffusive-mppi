# Figure 1: SCHEMATIC of Diffusive-MPPI on a toy scene (illustration, no measured quantities).
# Scene: start dot, wall with a gap, goal region (dashed disc: the only place with reward, i.e. a
# sparse reward). Three steps, top to bottom:
#   1. Vanilla MPPI: K rollouts with action noise only; every one is stopped by the wall, so all
#      returns are equal and the K weights are equal (weight collapse).
#   2. Diffusive-MPPI: noise is also added to the simulated state at every step. The rollouts
#      spread; a few pass the gap and reach the goal region, and they take almost all the weight.
#      The noise scale sigma is set by feedback on the weights (equal weights -> raise sigma).
#   3. The improved plan is executed on the true, noiseless dynamics. The two high-weight
#      rollouts of step 2 are shown faintly behind it.
# Right column: state-noise scale sigma (Gaussian bell) and the K MPPI weights of the same step.
# Rollouts come from one toy simulator (simulate() below): a point mass whose velocity gets the
# action noise, plus the state noise in step 2, at every step. All rollouts start at the same
# point with the same velocity and have the same horizon; a rollout stops at the wall, at the
# arena edge (dot) or once inside the goal region. The seeds are picked so that the drawing is
# readable (successes are rare: 37 of 60,000 draws at this noise level).
# Old version: plot_schematic_orig.py.
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PDF = os.path.join(HERE, '..', 'figures', 'fig1_schematic.pdf')
OUT_PNG = os.path.join(HERE, '..', 'figures', 'fig1_schematic.png')

# ---------------- palette (color-blind safe; light = failed, dark = succeeded) ----------------
BLUE = '#2F6DB0'        # MPPI (text)
ROLL_A = '#7EA3D2'      # MPPI rollouts
ORANGE = '#B85A0D'      # Diffusive-MPPI (text)
ROLL_B = '#F4BE85'      # noisy rollouts that fail
END_B = '#E39A52'
HIT = '#A3460A'         # noisy rollouts that reach the goal
GREEN, GREEN_D = '#14A070', '#0B5E41'
GOAL_FILL = '#DDF2EA'   # goal region
INK, MUTED = '#25282D', '#6B7178'
WALL = '#8E949C'
BASE = '#B4B9C0'
PANEL = '#F2F3F5'       # arena background

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 7, 'mathtext.fontset': 'stixsans',
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': True,
})
FS_HEAD, FS_NOTE, FS_SMALL, FS_MATH = 7.5, 6.8, 6.5, 8

# ---------------- scene (data units) ----------------
W, Hh = 4.0, 1.8
WX, WT = 2.0, 0.09
GAP = (1.04, 1.36)
START = np.array([0.40, 0.42])
GOAL = np.array([3.30, 0.60])
MARG = 0.06
R_GOAL = 0.30            # radius of the goal region


def draw_scene(ax):
    ax.set_xlim(0, W); ax.set_ylim(0, Hh); ax.set_aspect('equal'); ax.axis('off')
    ax.add_patch(FancyBboxPatch((0, 0), W, Hh, boxstyle='round,pad=0,rounding_size=0.06',
                                fc=PANEL, ec='none', zorder=0))
    kw = dict(boxstyle='round,pad=0,rounding_size=%g' % (WT / 2), fc=WALL, ec='none', zorder=6)
    # wall pieces run past the arena edge and are clipped there: flat at the edge, round at the gap
    ax.add_patch(FancyBboxPatch((WX - WT / 2, -0.3), WT, GAP[0] + 0.3, **kw))
    ax.add_patch(FancyBboxPatch((WX - WT / 2, GAP[1]), WT, Hh - GAP[1] + 0.3, **kw))
    # goal region: the only place with reward (sparse reward), drawn as a disc with a crisp edge
    ax.add_patch(Circle(GOAL, R_GOAL, fc=GOAL_FILL, ec=GREEN, lw=0.6, ls=(0, (2.5, 1.5)), zorder=1))
    ax.plot(*GOAL, marker='*', ms=11, color=GREEN, mec=GREEN_D, mew=0.6, zorder=12)
    ax.plot(*START, marker='o', ms=5, mfc=INK, mec='white', mew=0.7, zorder=12)


# ---------------- curve helpers ----------------
def catmull(pts, n=40):
    pts = np.asarray(pts, float)
    P = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(pts[-1:])
    return np.vstack(out)


def arclen(c):
    return float(np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1)))


def resample(c, n):
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    q = np.linspace(0, s[-1], n)
    return np.stack([np.interp(q, s, c[:, k]) for k in range(2)], 1)


XL, XR = WX - WT / 2 - MARG, WX + WT / 2 + MARG     # wall faces, with margin


def in_gap(y):
    return GAP[0] + MARG < y < GAP[1] - MARG


def simulate(seed, sa, sx, T=26, speed=0.125):
    """Toy rollout. Point mass, one step per unit time: v <- v + sa*e_action + sx*e_state,
    p <- p + v. Starts at START moving towards the goal. Stops where it hits the wall (outside
    the gap) or the arena edge, or once it is inside the goal region."""
    e = np.random.default_rng(seed).normal(0, 1, (T, 4))
    d = (GOAL - START) / np.linalg.norm(GOAL - START)
    px, py = float(START[0]), float(START[1]); vx, vy = d[0] * speed, d[1] * speed
    pts = [(px, py)]
    for t in range(T):
        vx += sa * e[t, 0] + sx * e[t, 2]; vy += sa * e[t, 1] + sx * e[t, 3]
        qx, qy = px + vx, py + vy
        for xf in (XL, XR):                                   # crosses a wall face
            if (px - xf) * (qx - xf) < 0:
                yc = py + (xf - px) / (qx - px) * (qy - py)
                if not in_gap(yc):
                    pts.append((xf, yc)); return np.array(pts)
        if XL <= qx <= XR and not in_gap(qy):
            pts.append((XL if px < WX else XR, qy)); return np.array(pts)
        if not (MARG <= qx <= W - MARG and MARG <= qy <= Hh - MARG):      # arena edge
            s = 1.0
            for a, b, lo, hi in ((px, qx, MARG, W - MARG), (py, qy, MARG, Hh - MARG)):
                if b < lo: s = min(s, (lo - a) / (b - a))
                if b > hi: s = min(s, (hi - a) / (b - a))
            pts.append((px + s * (qx - px), py + s * (qy - py))); return np.array(pts)
        px, py = qx, qy; pts.append((px, py))
        if (px - GOAL[0]) ** 2 + (py - GOAL[1]) ** 2 < R_GOAL ** 2:            # goal region
            return np.array(pts)
    return np.array(pts)


def lc(ax, curves, color, lw, z, alpha=1.0):
    ax.add_collection(LineCollection(curves, colors=color, linewidths=lw, alpha=alpha, zorder=z,
                                     capstyle='round', joinstyle='round'))


def ends(ax, curves, color, z, ms=2.2):
    e = np.array([c[-1] for c in curves])
    ax.plot(e[:, 0], e[:, 1], 'o', ms=ms, color=color, mec='none', zorder=z)


def weights(ax, w, colors):
    K = len(w)
    ax.bar(np.arange(K), np.maximum(w, 0.035), width=0.64, color=colors, edgecolor='none',
           zorder=2)
    ax.set_xlim(-0.6, K - 0.4); ax.set_ylim(0, 1.0); ax.axis('off')
    ax.plot([-0.6, K - 0.4], [0, 0], color=BASE, lw=0.6, solid_capstyle='round', zorder=3,
            clip_on=False)


def bell(ax, s, col):
    ax.set_xlim(-1, 1); ax.set_ylim(0, 1.05); ax.axis('off')
    ax.plot([-1, 1], [0, 0], color=BASE, lw=0.6, solid_capstyle='round', clip_on=False)
    x = np.linspace(-1, 1, 200)
    y = np.exp(-x ** 2 / (2 * s ** 2))
    ax.fill_between(x, 0, y, color=col, alpha=0.25, lw=0)
    ax.plot(x, y, color=col, lw=1.0)


# ---------------- figure layout (inches) ----------------
FW = 2.64
SW = 1.80                       # scene width
SH = SW * Hh / W
RX = SW + 0.10                  # right column x
RW = FW - RX                    # right column width
HEAD, TRANS = 0.17, 0.21
FH = 3 * (HEAD + SH) + 2 * TRANS + 0.01
fig = plt.figure(figsize=(FW, FH))


def ax_in(x, y, w, h):
    return fig.add_axes([x / FW, y / FH, w / FW, h / FH])


def text_in(x, y, s, **kw):
    return fig.text(x / FW, y / FH, s, **kw)


def row_top(i):
    return FH - 0.005 - i * (HEAD + SH + TRANS)


def header(i, name, rest, col):
    """Step chip, method name in bold colour, then the descriptor in regular ink."""
    y = row_top(i) - HEAD / 2
    text_in(0.07, y, str(i + 1), fontsize=FS_HEAD, fontweight='bold', color='white', ha='center',
            va='center', bbox=dict(boxstyle='circle,pad=0.18', fc=col, ec='none'))
    t = text_in(0.17, y, name, fontsize=FS_HEAD, fontweight='bold', color=col, ha='left',
                va='center')
    x_end = t.get_window_extent(fig.canvas.get_renderer()).x1 / fig.dpi
    text_in(x_end, y, rest, fontsize=FS_HEAD, color=INK, ha='left', va='center')


def transition(i, s):
    ytop = row_top(i) - HEAD - SH
    y0, y1 = ytop - 0.02, ytop - TRANS + 0.02
    fig.add_artist(FancyArrowPatch((0.07 / FW, y0 / FH), (0.07 / FW, y1 / FH),
                                   transform=fig.transFigure, color=MUTED, lw=0.7,
                                   arrowstyle='-|>,head_length=2.4,head_width=1.4'))
    text_in(0.17, (y0 + y1) / 2, s, fontsize=FS_NOTE, color=MUTED, style='italic', ha='left',
            va='center')


def scene_ax(i, **kw):
    y = row_top(i) - HEAD - SH
    ax = ax_in(0.0, y, SW, SH)
    draw_scene(ax, **kw)
    return ax


def right_col(i, sig, sig_col, w=None, wcol=None, note=None, sig_y=0.72):
    y = row_top(i) - HEAD - SH
    lab = RX + 0.07
    gx, gw = RX + 0.16, RW - 0.18
    # sigma
    if sig is None:
        text_in(gx + gw / 2 - 0.08, y + SH * sig_y, r'$\sigma = 0$', fontsize=FS_MATH, color=INK,
                ha='center', va='center')
    else:
        axs = ax_in(gx, y + SH * 0.60, gw, SH * 0.34)
        bell(axs, sig, sig_col)
        text_in(lab, y + SH * 0.66, r'$\sigma$', fontsize=FS_MATH, color=INK, ha='center',
                va='center')
    if w is not None:
        axw = ax_in(gx, y + SH * 0.20, gw, SH * 0.30)
        weights(axw, w, wcol)
        text_in(lab, y + SH * 0.25, r'$w_k$', fontsize=FS_MATH, color=INK, ha='center', va='center')
    if note:
        text_in(gx + gw / 2, y + 0.035, note, fontsize=FS_SMALL, color=MUTED, ha='center',
                va='center')


K = 8
SA = 0.008               # action noise (velocity change per step)
SX = 0.025               # state noise of step 2 (velocity change per step)
SEEDS_1 = (282, 225, 153, 534, 388, 9, 161, 241)     # step 1: evenly spaced wall hits
SEEDS_2 = (9217, 17668, 323, 214, 359, 14)         # step 2 failures: edge, wall above / below
HIT_SEEDS = (3359, 6105)                            # step 2: two of the rare goal-reaching draws

# ---- 1. Vanilla MPPI: K smooth rollouts, all stopped by the wall ----
header(0, 'Vanilla MPPI', ': action noise only', BLUE)
ax = scene_ax(0)
ra = [simulate(s, SA, 0.0) for s in SEEDS_1]
lc(ax, ra, ROLL_A, 0.8, 3); ends(ax, ra, BLUE, 4)
ax.text(START[0], START[1] - 0.17, 'start', fontsize=FS_SMALL, color=INK, ha='center', va='top')
ax.text(GOAL[0], GOAL[1] - R_GOAL - 0.05, 'goal', fontsize=FS_SMALL, color=GREEN_D, ha='center', va='top')
right_col(0, None, BLUE, np.full(K, 0.5), [ROLL_A] * K, note='all equal')
transition(0, r'equal weights $\Rightarrow$ raise the state noise $\sigma$')

# ---- 2. Diffusive-MPPI: noise on the simulated state ----
header(1, 'Diffusive-MPPI', ': noisy simulated states', ORANGE)
ax = scene_ax(1)
rb = [simulate(s, SA, SX) for s in SEEDS_2]
lc(ax, rb, ROLL_B, 0.8, 3); ends(ax, rb, END_B, 4)
hits = [simulate(s, SA, SX) for s in HIT_SEEDS]
lc(ax, hits, 'white', 2.4, 5)
lc(ax, hits, HIT, 1.25, 5.1)
w = np.zeros(K); col = [ROLL_B] * K
for k, h in ((2, 0.92), (5, 0.78)):
    w[k] = h; col[k] = HIT
right_col(1, 0.42, ORANGE, w, col, note='a few large')
transition(1, r'a few large weights $\Rightarrow$ update the plan, lower $\sigma$')

# ---- 3. Executed on the true, noiseless dynamics ----
header(2, 'Execution', ': true, noiseless dynamics', INK)
ax = scene_ax(2)
lc(ax, hits, HIT, 0.7, 3, alpha=0.35)                   # the high-weight rollouts of step 2
# executed path: smooth (no noise on the true dynamics), between the two high-weight rollouts;
# like the rollouts, it ends once it is inside the goal region
wh = np.array([0.92, 0.78])
mean = sum(w_ * resample(h, 60) for w_, h in zip(wh, hits)) / wh.sum()
ex = catmull(np.vstack([mean[:-1:8], mean[-1]]))
ax.plot(ex[:, 0], ex[:, 1], color='white', lw=3.4, zorder=8, solid_capstyle='round')
ax.plot(ex[:, 0], ex[:, 1], color=INK, lw=1.8, zorder=9, solid_capstyle='round',
        solid_joinstyle='round')
right_col(2, None, INK, sig_y=0.5)

os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
fig.savefig(OUT_PDF, metadata={'CreationDate': None})   # no timestamp in the PDF
fig.savefig(OUT_PNG, dpi=300)
print('saved', os.path.normpath(OUT_PDF), FW, 'x', round(FH, 2), 'in')
