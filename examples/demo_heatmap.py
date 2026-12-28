#!/usr/bin/env python3
"""From raw radar samples to heatmaps.

    python examples/demo_heatmap.py --save outputs/heatmap.png                 # a real mmRadPose frame (default)
    python examples/demo_heatmap.py --synthetic --save outputs/known.png       # two targets with known positions
    python examples/demo_heatmap.py --input data/two_radars/hori/000000000.npy --save outputs/two_radars.png
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import radarhpe
from radarhpe.basics import (
    RadarConfig, as_complex, crop, doppler_fft, load_heatmap, plot_ra_heatmap, plot_rd_heatmap, power_db, range_fft,
    remove_static, synthesize_adc,
)

TARGETS = [
    dict(range_m=2.0, velocity_mps=0.6, azimuth_deg=20),
    dict(range_m=3.5, velocity_mps=-0.4, azimuth_deg=-30, amplitude=0.6),
]


def plot_chain(adc):
    """The first steps of the processing, for one antenna."""
    cfg = RadarConfig.mmradpose()
    ranges = range_fft(adc)
    before, after = (np.abs(crop(doppler_fft(x), cfg)[0]) for x in (ranges, remove_static(ranges)))
    r, v = cfg.range_axis(), cfg.doppler_axis()

    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    axes[0].plot(adc[0, :, 0].real, color='#2a78d6')
    axes[0].set(title='1. Samples of one chirp', xlabel='Sample', ylabel='Signal (real part)')
    axes[1].plot(r, power_db(np.abs(ranges[0, :len(r), 0]), -50), color='#2a78d6')
    axes[1].set(title='2. Range FFT', xlabel='Range (m)', ylabel='Power (dB)')
    for ax, image, title in ((axes[2], before, '3. Doppler FFT'), (axes[3], after, '4. Without static objects')):
        im = ax.imshow(power_db(image, -40), origin='lower', aspect='auto', extent=[v[0], v[-1], r[0], r[-1]])
        fig.colorbar(im, ax=ax, label='Power (dB)')
        ax.set(title=title, xlabel='Velocity (m/s), + away', ylabel='Range (m)')
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', help='heatmap .npy of another radar instead of the mmRadPose sample')
    parser.add_argument('--synthetic', action='store_true', help='simulated echoes of two known targets')
    parser.add_argument('--save', help='write the figure to this file instead of showing it')
    args = parser.parse_args()

    if args.input:
        heatmap = load_heatmap(args.input)
        print(f'{args.input}: shape {heatmap.shape}')
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        plot_ra_heatmap(heatmap, ax=axes[0])
        plot_rd_heatmap(heatmap, ax=axes[1])
    else:
        if args.synthetic:
            adc = synthesize_adc(TARGETS)
            print('targets:', *TARGETS, sep='\n  ')
        else:
            adc = as_complex(np.load(radarhpe.load_sample().root / 'adc_frame.npy'))
        print(f'one frame: {adc.shape[0]} antennas x {adc.shape[1]} samples x {adc.shape[2]} chirps')
        fig = plot_chain(adc)
    fig.tight_layout()
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=110, bbox_inches='tight')
        print(f'saved {args.save}')
    else:
        plt.show()


if __name__ == '__main__':
    main()
