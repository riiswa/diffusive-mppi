"""make_table.py — build the high-dimensional results table (LaTeX) from results/*/costs_*.npy.

Usage: python make_table.py [--results results] [--out results_table.tex]

Per task and method: SR = % of seeds that ever reach the goal (min cost <= 0),
CC = 100 * cumulative cost / episode length (mean ± std over seeds).
Bold = best mean per metric, plus methods not significantly worse than the best
(paired one-sided test over seeds, alpha=0.05, Holm correction over the 3 comparisons):
exact McNemar test for SR, Wilcoxon signed-rank test for CC.
Wins/losses vs MPPI: strictly better/worse after rounding to the displayed precision.
"""
import argparse, os
import numpy as np
from scipy.stats import binom, wilcoxon

METHODS = [('vanilla', 'MPPI'), ('dni', 'Diffusive-MPPI*'),
           ('lf_mppi', 'LF-MPPI'), ('lf_dni', 'Diffusive LF-MPPI*')]
GROUPS = [
    ('mujoco-playground', [('PointMass', 'point-mass'), ('ReacherEasy', 'reacher-easy'),
        ('ReacherHard', 'reacher-hard'), ('BallInCup', 'ball-in-cup'), ('FingerSpin', 'finger-spin'),
        ('CheetahRun', 'cheetah-run'), ('SwimmerSwimmer6', 'swimmer-swimmer6'),
        ('HopperStand', 'hopper-stand'), ('HopperHop', 'hopper-hop'), ('WalkerStand', 'walker-stand'),
        ('WalkerWalk', 'walker-walk'), ('WalkerRun', 'walker-run'), ('FishSwim', 'fish-swim'),
        ('HumanoidStand', 'humanoid-stand'), ('HumanoidWalk', 'humanoid-walk'),
        ('HumanoidRun', 'humanoid-run')]),
    ('JaxGCRL', [('ant', 'ant'), ('ant_ball', 'ant-ball'), ('ant_u_maze', 'ant-u-maze'),
        ('ant_big_maze', 'ant-big-maze')]),
]
ALPHA = 0.05


def p_sr(best, m):          # H1: best succeeds more often than m (exact McNemar, one-sided)
    b = int(np.sum(best & ~m)); c = int(np.sum(~best & m)); n = b + c
    return 1.0 if n == 0 else float(binom.sf(b - 1, n, 0.5))


def p_cc(best, m):          # H1: best has lower cost than m (Wilcoxon, one-sided)
    d = m - best
    if np.allclose(d, 0): return 1.0
    return float(wilcoxon(d, alternative='greater').pvalue)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i]); adj[i] = min(1., run)
    return adj


def bold_set(values, series, higher_better, test):
    """indices of best method and of methods not significantly worse than it."""
    key = np.round(values, 1)
    best = int(np.argmax(key) if higher_better else np.argmin(key))
    others = [i for i in range(len(values)) if i != best and key[i] != key[best]]
    out = {i for i in range(len(values)) if key[i] == key[best]}
    if others:
        adj = holm(np.array([test(series[best], series[i]) for i in others]))
        out |= {i for i, a in zip(others, adj) if a >= ALPHA}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--out', default='results_table.tex')
    a = ap.parse_args()
    wins = np.zeros((4, 2), int); losses = np.zeros((4, 2), int)
    store = []
    rows = []
    for gname, envs in GROUPS:
        rows.append(f'\\multicolumn{{9}}{{@{{}}l}}{{\\textit{{{gname}}}}} \\\\[2pt]')
        for env, label in envs:
            costs = []
            for m, _ in METHODS:
                f = os.path.join(a.results, env, f'costs_{m}.npy')
                if not os.path.exists(f): raise SystemExit(f'missing {f}')
                costs.append(np.load(f))
            succ = [c.min(1) <= 0. for c in costs]
            cc = [100. * c.sum(1) / c.shape[1] for c in costs]
            store.append((succ, cc))
            sr = np.array([s.mean() * 100 for s in succ]); ccm = np.array([x.mean() for x in cc])
            ccs = np.array([x.std() for x in cc])
            bs = bold_set(sr, succ, True, p_sr); bc = bold_set(ccm, cc, False, p_cc)
            cells = []
            for i in range(4):
                s = f'{sr[i]:.1f}'; c = f'{ccm[i]:.1f} {{\\footnotesize $\\pm{ccs[i]:.1f}$}}'
                cells.append(f'\\textbf{{{s}}}' if i in bs else s)
                cells.append(f'\\textbf{{{c}}}' if i in bc else c)
            for i in range(1, 4):
                for j, (v, better) in enumerate([(np.round(sr, 1), lambda x, y: x > y),
                                                  (np.round(ccm, 1), lambda x, y: x < y)]):
                    wins[i, j] += better(v[i], v[0]); losses[i, j] += better(v[0], v[i])
            rows.append(f'{label} & ' + ' & '.join(cells) + ' \\\\')
        rows.append('\\midrule')
    n = sum(len(e) for _, e in GROUPS)
    # significant wins / losses vs MPPI: one-sided paired tests per task (exact McNemar for SR,
    # Wilcoxon signed-rank for CC), Holm-corrected over the n tasks, alpha = 0.05
    sw = np.zeros((4, 2), int); sl = np.zeros((4, 2), int)
    for i in range(1, 4):
        for j, (tw, key) in enumerate([(p_sr, 0), (p_cc, 1)]):
            pw = [tw(t[key][i], t[key][0]) for t in store]
            pl = [tw(t[key][0], t[key][i]) for t in store]
            sw[i, j] = int((holm(np.array(pw)) < ALPHA).sum()); sl[i, j] = int((holm(np.array(pl)) < ALPHA).sum())
    dash = '\\multicolumn{1}{c}{---}'
    def cnt(M): return ' & '.join([dash, dash] + [f'{M[i, j]}/{n}' for i in range(1, 4) for j in range(2)])
    head = r'''\begin{table*}[!tb]\centering\small
\renewcommand{\arraystretch}{1.2}
\begin{tabular*}{\textwidth}{@{}l@{\extracolsep{\fill}}rrrrrrrr@{}}
\toprule
& \multicolumn{2}{c}{\normalsize MPPI} & \multicolumn{2}{c}{\normalsize Diffusive-MPPI*} & \multicolumn{2}{c}{\normalsize LF-MPPI} & \multicolumn{2}{c}{\normalsize Diffusive LF-MPPI*} \\
\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9}
& \footnotesize SR$\uparrow$ & \footnotesize CC$\downarrow$ & \footnotesize SR$\uparrow$ & \footnotesize CC$\downarrow$ & \footnotesize SR$\uparrow$ & \footnotesize CC$\downarrow$ & \footnotesize SR$\uparrow$ & \footnotesize CC$\downarrow$ \\
\midrule
'''
    tail = f'''\\textit{{Significant wins vs MPPI}} & {cnt(sw)} \\\\
\\textit{{Significant losses vs MPPI}} & {cnt(sl)} \\\\
\\bottomrule
\\end{{tabular*}}
\\caption{{
High-dimensional sparse-reward benchmarks. \\textbf{{SR}}: success rate (\\%); \\textbf{{CC}}: cumulative cost (\\% of the episode); mean $\\pm$ standard deviation over 16 seeds. Asterisks: our methods.
Bold: best method per metric, and methods not significantly worse than it (one-sided tests paired by initial state, exact McNemar for SR, Wilcoxon signed-rank for CC; \\(\\alpha=0.05\\), Holm correction over the comparisons with the best method in each row).
Last rows: tasks where a method is significantly better or worse than vanilla \\texttt{{MPPI}} (same tests, Holm over the 20 tasks).
}}
\\label{{tab:main_results}}
\\end{{table*}}
'''
    open(a.out, 'w').write(head + '\n'.join(rows) + '\n' + tail)
    print('wins  (SR,CC) dni/lf/lfdni:', wins[1:].tolist()); print('losses:', losses[1:].tolist())
    print('significant wins:', sw[1:].tolist()); print('significant losses:', sl[1:].tolist())
    print('wrote', a.out)

if __name__ == '__main__':
    main()
