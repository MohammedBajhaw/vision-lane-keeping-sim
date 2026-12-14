#!/usr/bin/env python3
"""Plot a run log written by lane_evaluator.

  python3 tools/plot_run.py                     # newest log in ~/.ros/lane_keeping_logs
  python3 tools/plot_run.py run.csv -o run.png
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TRUTH = '#2a78d6'
ESTIMATE = '#eb6834'
INK = '#1b2733'
MUTED = '#5a6878'
GRID = '#d3dae2'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='?')
    ap.add_argument('-o', '--output')
    ap.add_argument('--departure', type=float, default=0.75)
    args = ap.parse_args()
    path = args.csv or max(glob.glob(os.path.expanduser('~/.ros/lane_keeping_logs/*.csv')), key=os.path.getmtime)
    d = np.genfromtxt(path, delimiter=',', names=True)
    m = d['speed'] > 0.3
    t = d['t'] - d['t'][0]

    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': INK,
                         'xtick.color': MUTED, 'ytick.color': MUTED})
    fig = plt.figure(figsize=(12, 8), constrained_layout=True)
    gs = fig.add_gridspec(4, 2, width_ratios=[2.2, 1])

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(t, d['cte_true'], color=TRUTH, lw=1.6, label='ground truth')
    ax.plot(t, d['offset_estimated'], color=ESTIMATE, lw=1.2, label='vision estimate')
    for s in (-1, 1):
        ax.axhline(s * args.departure, color=MUTED, lw=0.8, ls='--')
    ax.set_ylabel('lateral offset [m]')
    ax.set_ylim(-1.0, 1.0)
    ax.legend(loc='lower right', frameon=False, ncol=2)
    ax.grid(color=GRID, lw=0.6)

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(t, d['lane_y10_est'] - d['lane_y10_true'], color=ESTIMATE, lw=1.0)
    ax.set_ylabel('perception error\nat 10 m [m]')
    ax.set_ylim(-0.5, 0.5)
    ax.grid(color=GRID, lw=0.6)

    ax = fig.add_subplot(gs[2, 0])
    ax.plot(t, d['speed'] * 3.6, color=INK, lw=1.4)
    ax.set_ylabel('speed [km/h]')
    ax.grid(color=GRID, lw=0.6)

    ax = fig.add_subplot(gs[3, 0])
    ax.plot(t, np.degrees(d['steer_cmd']), color=INK, lw=1.0)
    ax.set_ylabel('steering [deg]')
    ax.set_xlabel('time [s]')
    ax.grid(color=GRID, lw=0.6)

    ax = fig.add_subplot(gs[:, 1])
    sc = ax.scatter(d['x'][m], d['y'][m], c=np.abs(d['cte_true'][m]), s=3, cmap='Blues', vmin=0, vmax=0.5)
    ax.set_aspect('equal')
    ax.set_title('trajectory, coloured by |error|', color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(sc, ax=ax, shrink=0.6, label='|cross-track error| [m]')

    cte = d['cte_true'][m]
    e10 = (d['lane_y10_est'] - d['lane_y10_true'])[m]
    e10 = e10[~np.isnan(e10)]
    fig.suptitle(f'{os.path.basename(path)}   RMS error {np.sqrt(np.mean(cte ** 2)):.3f} m   '
                 f'max {np.max(np.abs(cte)):.2f} m   perception RMS @10 m {np.sqrt(np.mean(e10 ** 2)):.3f} m',
                 color=INK)
    out = args.output or os.path.splitext(path)[0] + '.png'
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == '__main__':
    main()
