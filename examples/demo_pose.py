#!/usr/bin/env python3
"""Radar signal, point cloud and predicted pose side by side, as an animation.

    python examples/demo_pose.py --save outputs/pose.gif
    python examples/demo_pose.py --recording 0 --model pulse_kf --save outputs/squats.gif

The released weights (at most 25 MB) are downloaded once.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

import radarhpe
from radarhpe.basics import RadarConfig, detect_points, power_db
from radarhpe.data.mmradpose_dataset import BONES, describe

FPS = 15  # frame rate of mmRadPose


def front_view(ax, pose, **style):
    """Skeleton as the radar sees it. In mmRadPose, x points to the right and z up, in mm."""
    for i, (a, b) in enumerate(BONES):
        ax.plot(pose[[a, b], 0] / 1000, pose[[a, b], 2] / 1000, solid_capstyle='round',
                label=style.get('label') if i == 0 else None, **{k: v for k, v in style.items() if k != 'label'})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--recording', type=int, default=1, choices=(0, 1), help='0: squats, 1: lifting both arms')
    parser.add_argument('--model', default='pulse_1f', help='any model of the toolbox')
    parser.add_argument('--weights', default=True, help='checkpoint file or name of released weights')
    parser.add_argument('--save', default='outputs/pose.gif')
    args = parser.parse_args()

    sample, cfg = radarhpe.load_sample(), RadarConfig.mmradpose()
    model = radarhpe.create_model(args.model, pretrained=args.weights)
    predicted, true = (p.numpy() for p in radarhpe.predict(model, sample)[args.recording])
    frames = np.flatnonzero(sample.recording_of(range(len(sample))) == args.recording)
    radar = [sample.range_doppler(i) for i in frames]
    maps = [np.sqrt((np.abs(rd) ** 2).mean(0)) for rd in radar]
    clouds = [detect_points(rd, cfg)[0] for rd in radar]
    peak = max(m.max() for m in maps)
    r, v = cfg.range_axis(), cfg.doppler_axis()

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.1), layout='constrained')
    fig.suptitle(describe(sample.recordings[args.recording]).capitalize(), fontsize=11)

    def draw(t):
        for ax in axes:
            ax.clear()
        axes[0].imshow(power_db(np.append(maps[t].ravel(), peak), -35)[:-1].reshape(maps[t].shape), origin='lower',
                       aspect='auto', vmin=-35, vmax=0, extent=[v[0], v[-1], r[0], r[-1]])
        axes[0].set(title='Radar: distance and velocity', xlabel='Velocity (m/s), + away', ylabel='Distance (m)',
                    xlim=(-1.5, 1.5))
        for age in range(min(t, 4), -1, -1):  # the last five frames; older points are paler
            cloud = clouds[t - age]
            axes[1].scatter(-cloud.xyz[:, 1], cloud.xyz[:, 2], c=cloud.dopplers, cmap='coolwarm', vmin=-0.8, vmax=0.8,
                            s=26, alpha=1 - 0.18 * age, edgecolors='#52514e', linewidths=0.3)
        axes[1].set(title='Point cloud (CFAR)', xlabel='Right of the radar (m)', ylabel='Above the radar (m)')
        front_view(axes[2], true[t], color='#a5a49e', lw=2, ls='--', label='motion capture')
        front_view(axes[2], predicted[t], color='#2a78d6', lw=2.5, label=f'{args.model}, from radar only')
        axes[2].legend(loc='lower center', ncols=2, fontsize=8, frameon=False, columnspacing=1, handlelength=1.5)
        axes[2].set(title='Pose', xlabel='Right of the hips (m)', ylabel='Above the hips (m)')
        for ax in axes[1:]:
            ax.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.2), aspect='equal')
            ax.grid(color='#e1e0d9', lw=0.6)
            ax.set_axisbelow(True)

    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, draw, frames=len(frames)).save(args.save, writer=PillowWriter(fps=FPS), dpi=75)
    print(f'saved {args.save}')


if __name__ == '__main__':
    main()
