#!/usr/bin/env python3
"""From heatmaps to a point cloud with CFAR.

    python examples/demo_cfar_pointcloud.py --save outputs/pointcloud.png             # a real mmRadPose frame (default)
    python examples/demo_cfar_pointcloud.py --frame 82 --pfa 1e-3                     # another frame, more detections
    python examples/demo_cfar_pointcloud.py --hori data/two_radars/hori/000000000.npy --save outputs/two_radars.png
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

import radarhpe
from radarhpe.basics import (
    RadarConfig, detect_points, heatmap_to_pointcloud, load_heatmap, plot_overview, plot_radar_frame,
)
from radarhpe.data.mmradpose_dataset import describe


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--frame', type=int, default=71, help='frame of the sample, 0 to 119')
    parser.add_argument('--hori', help='heatmap .npy of a horizontal radar instead of the mmRadPose sample')
    parser.add_argument('--vert', help='heatmap .npy of a second, vertical radar')
    parser.add_argument('--mode', choices=('os', 'ca'), default='os', help='CFAR variant')
    parser.add_argument('--pfa', type=float, help='false-alarm probability; higher values give more points')
    parser.add_argument('--top-k', type=int, default=64, help='keep at most this many points')
    parser.add_argument('--save', help='write the figure to this file instead of showing it')
    args = parser.parse_args()

    if args.hori:
        cfg = RadarConfig()
        hori = load_heatmap(args.hori)
        cloud, _ = heatmap_to_pointcloud(hori, cfg, args.mode, pfa=args.pfa or 1e-3, top_k=args.top_k)
        fig = plot_overview(hori, load_heatmap(args.vert) if args.vert else None, cloud, cfg)
    else:
        cfg, sample = RadarConfig.mmradpose(), radarhpe.load_sample()
        print(f'{describe(sample[args.frame]["recording"])}, frame {sample[args.frame]["frame"]}')
        rd = sample.range_doppler(args.frame)
        cloud, _ = detect_points(rd, cfg, args.mode, pfa=args.pfa or 1e-6, top_k=args.top_k)
        fig = plot_radar_frame(rd, cfg, cloud, sample.pose[args.frame], cloud.indices)
    print(f'{len(cloud.xyz)} points')
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=110, bbox_inches='tight')
        print(f'saved {args.save}')
    else:
        plt.show()


if __name__ == '__main__':
    main()
