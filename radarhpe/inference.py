"""Predict poses from the command line.

    python -m radarhpe.inference -m pulse_1f --save outputs/pose.gif              # the sample recordings
    python -m radarhpe.inference -m pulse_1f -r rad.npy --save outputs/pose.npy   # own frames [T, 64, 64, 16]
    python -m radarhpe.inference --list
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import radarhpe


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-m', '--model', default='pulse_1f', help='name of the model')
    parser.add_argument('-r', '--rad', help='.npy file with consecutive frames from `to_rad`, see docs/ModelCard.md')
    parser.add_argument('--weights', default=True, help='checkpoint file or name of released weights')
    parser.add_argument('--save', help='output file: .npy for the poses, .gif for an animation')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--list', action='store_true', help='list the models')
    args = parser.parse_args(argv)
    if args.list:
        print('\n'.join(radarhpe.list_models()))
        return

    model = radarhpe.create_model(args.model, pretrained=args.weights, device=args.device)
    if args.rad:
        rad = torch.from_numpy(np.load(args.rad)).float().to(args.device)
        pred, true = model.predict_sequence(rad).cpu(), None
    else:
        results = radarhpe.predict(model, radarhpe.load_sample(), args.device)
        pred, true = (torch.cat(poses) for poses in zip(*results))
        print(f"MPJPE on the sample: {radarhpe.create_metric('mpjpe')(pred, true).item():.1f} mm")
    print(f'{len(pred)} poses with {pred.shape[1]} joints, in mm relative to the hips')
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        if args.save.endswith('.gif'):
            from radarhpe.basics import animate_poses
            animate_poses(pred.numpy(), None if true is None else true.numpy(), args.save, title=args.model)
        else:
            np.save(args.save, pred.numpy())
        print(f'saved {args.save}')


if __name__ == '__main__':
    main()
