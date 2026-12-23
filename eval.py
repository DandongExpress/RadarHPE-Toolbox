#!/usr/bin/env python
"""Compare models on the same data with the same metrics.

    python eval.py --sample --models pulse_1f pulse_kf agile_hpe       # 120 real frames, no download of the dataset
    python eval.py --root data/mmradpose_prepared --models pulse_1f simple_cnn=checkpoints/simple_cnn_mmradpose/last.pth

A model is given as NAME (released weights) or NAME=WEIGHTS. WEIGHTS is a file or the name of released weights, such as
mmradpose_seed1. The test split contains participants 1, 2 and 12, who are not used for training.
"""
import argparse
import json

import torch

import radarhpe


def average_pose(dataset, mean):
    """Predictions of a "model" that ignores the radar and always returns the same pose. Real models must be better."""
    recording = dataset.recording_of(range(len(dataset)))
    true = torch.from_numpy(dataset.pose[dataset.index])
    sequences = [true[recording == r] for r in sorted(set(recording))]
    return [(torch.from_numpy(mean).expand_as(s), s) for s in sequences]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--root', help='folder of the prepared dataset')
    source.add_argument('--sample', action='store_true', help='use the small sample of the repository')
    parser.add_argument('--models', nargs='+', default=['pulse_1f', 'pulse_kf', 'agile_hpe'], metavar='NAME[=WEIGHTS]')
    parser.add_argument('--dataset', default='mmradpose')
    parser.add_argument('--split', default='test')
    parser.add_argument('--save', help='also write the results to this JSON file')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    if args.sample:
        data = radarhpe.load_sample()
    else:
        data = radarhpe.create_dataset(args.dataset, root=args.root, split=args.split)
    rows = {}
    if args.dataset == 'mmradpose' and not args.sample:
        training = radarhpe.create_dataset(args.dataset, root=args.root, split='train')
        if len(training):
            constant = average_pose(data, training.pose_stats()[0])
            rows['average pose, no radar'] = radarhpe.evaluate(None, data, results=constant)
    for item in args.models:
        print(f'testing {item} on {len(data)} frames ...', flush=True)
        name, _, weights = item.partition('=')
        model = radarhpe.create_model(name, pretrained=weights or True, device=args.device)
        rows[item] = radarhpe.evaluate(model, data, args.device)

    first = next(iter(rows.values()))
    print(f"\n{first['frames']} frames. MPJPE and PA-MPJPE in mm, MPJVE and AKV in mm per frame; "
          f"AKV of the true motion: {first['AKV of the true motion']:.2f}")
    if args.sample:
        print('The sample is only a demonstration; use the full test split to compare models.')
    width = max(map(len, rows)) + 2
    print('\n' + 'model'.ljust(width) + ''.join(f'{m:>10}' for m in ('MPJPE', 'PA-MPJPE', 'MPJVE', 'AKV')))
    for name, r in rows.items():
        print(name.ljust(width) + ''.join(f'{r[m]:>10.2f}' for m in ('MPJPE', 'PA-MPJPE', 'MPJVE', 'AKV')))
    if args.save:
        with open(args.save, 'w') as f:
            json.dump(rows, f, indent=1)


if __name__ == '__main__':
    main()
