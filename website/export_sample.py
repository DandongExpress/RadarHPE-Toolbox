"""Data for the interactive figures of the website: python website/export_sample.py

Reads the mmRadPose sample and the released PULSE weights, writes sample.json and maps.png to website/static.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

import radarhpe
from radarhpe.basics import RadarConfig, detect_points

OUT = Path(__file__).parent / 'static'
PFA = (1e-3, 1e-6, 1e-10)

sample, cfg = radarhpe.load_sample(), RadarConfig.mmradpose()
results = radarhpe.predict(radarhpe.create_model('pulse_1f', pretrained=True), sample)
frames = [sample.range_doppler(i) for i in range(len(sample))]

# One grey picture, 12 x 10 tiles of 48 x 48: range upwards, velocity to the right, 0 to 255 for -35 to 0 dB
maps = np.stack([np.sqrt((np.abs(f) ** 2).mean(0)) for f in frames])
level = []
for start in (0, 60):  # relative to the strongest echo of each recording
    part = maps[start:start + 60]
    level.append(np.clip(20 * np.log10(np.maximum(part / part.max(), 1e-9)) / 35 + 1, 0, 1))
tiles = (np.concatenate(level) * 255).round().astype(np.uint8)[:, ::-1]
tiles = tiles.reshape(10, 12, 48, 48).transpose(0, 2, 1, 3).reshape(480, 576)
Image.fromarray(tiles).save(OUT / 'maps.png', optimize=True)

points = []  # points[pfa][frame] = [right, up, away in cm, velocity in cm/s, ...]
for pfa in PFA:
    clouds = [detect_points(f, cfg, pfa=pfa)[0] for f in frames]
    points.append([(100 * np.column_stack([-c.xyz[:, 1], c.xyz[:, 2], c.xyz[:, 0], c.dopplers])).round().astype(int)
                   .ravel().tolist() for c in clouds])
pose = {k: (np.concatenate([r[i].numpy() for r in results]) / 10).round(1).reshape(120, -1).tolist()
        for i, k in enumerate(('predicted', 'true'))}
data = {'range': float(cfg.range_axis()[-1]), 'velocity': float(-cfg.doppler_axis()[0]), 'bones': sample.bones,
        'pfa': PFA, 'points': points, **pose}
(OUT / 'sample.json').write_text(json.dumps(data, separators=(',', ':')))
print({p.name: p.stat().st_size for p in OUT.iterdir()}, [int(np.mean([len(f) / 4 for f in p])) for p in points])
