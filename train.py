#!/usr/bin/env python
"""Train a model of the toolbox.

    python train.py --config options/train/simple_cnn_mmradpose.yml
    python train.py --config options/train/simple_cnn_mmradpose.yml --set train.epochs=5 model.options.width=64

After every epoch the model is tested on the validation split and saved as <out>/last.pth; run the same command again to
continue an interrupted training. Test the result with eval.py. PULSE and Agile are trained in their own
repositories, see docs/ModelCard.md.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler

import radarhpe
from radarhpe.evaluation import load_batch, to_rad


class Batches(Dataset):
    """Lets a DataLoader fetch whole batches at once."""

    def __init__(self, dataset, k_frames):
        self.dataset, self.k_frames = dataset, k_frames

    def __getitem__(self, positions):
        return load_batch(self.dataset, positions, self.k_frames)


def load_config(path, changes=()):
    """YAML file -> dict. ``changes`` are strings such as ``train.epochs=5``."""
    with open(path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    for change in changes:
        key, value = change.split('=', 1)
        *sections, name = key.split('.')
        section = cfg
        for s in sections:
            section = section.setdefault(s, {})
        section[name] = yaml.safe_load(value)
    return cfg


def train(cfg, out, device):
    data, options = cfg['dataset'], cfg['train']
    torch.manual_seed(options.get('seed', 0))
    train_set, val_set = (
        radarhpe.create_dataset(data['name'], root=data['root'], split=data.get(key, default))
        for key, default in (('train_split', 'train'), ('val_split', 'val'))
    )
    model = radarhpe.create_model(cfg['model']['name'], device=device, **cfg['model'].get('options', {}))
    if hasattr(model, 'set_pose_stats') and hasattr(train_set, 'pose_stats'):
        model.set_pose_stats(*train_set.pose_stats())
    print(f'{len(train_set)} training frames, {len(val_set)} validation frames, '
          f'{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters', flush=True)

    sampler = BatchSampler(RandomSampler(train_set), options.get('batch_size', 64), drop_last=True)
    loader = DataLoader(Batches(train_set, model.k_frames), sampler=sampler, batch_size=None,
                        num_workers=options.get('workers', 4), pin_memory=device.startswith('cuda'))
    epochs = options.get('epochs', 10)
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=options.get('weight_decay', 0.01))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, options.get('lr', 1e-3),
                                                   total_steps=epochs * len(sampler), pct_start=0.1)
    mpjpe = radarhpe.create_metric('mpjpe')

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    last, history = out / 'last.pth', []
    if last.is_file():
        saved = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(saved['state_dict'])
        optimizer.load_state_dict(saved['optimizer'])
        schedule.load_state_dict(saved['schedule'])
        history = saved['history']
        print(f'continuing after epoch {len(history)}')

    for epoch in range(len(history), epochs):
        model.train()
        start, total = time.time(), torch.zeros((), device=device)
        for radar, pose in loader:
            loss = mpjpe(model(to_rad(train_set, radar.to(device), model)), pose.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.detach()
        val = radarhpe.evaluate(model, val_set, device)
        history.append({'epoch': epoch + 1, 'train MPJPE': total.item() / len(sampler), **val})
        torch.save({'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'schedule': schedule.state_dict(), 'history': history, 'model': cfg['model']}, last)
        (out / 'history.json').write_text(json.dumps(history, indent=1))
        print(f"epoch {epoch + 1}/{epochs}  train MPJPE {history[-1]['train MPJPE']:.1f}  "
              f"validation MPJPE {val['MPJPE']:.1f} mm  {time.time() - start:.0f} s", flush=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', help='output folder, by default checkpoints/<name of the configuration>')
    parser.add_argument('--set', nargs='+', default=[], metavar='KEY=VALUE', help='change settings of the config')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    train(load_config(args.config, args.set), args.out or f'checkpoints/{Path(args.config).stem}', args.device)


if __name__ == '__main__':
    main()
