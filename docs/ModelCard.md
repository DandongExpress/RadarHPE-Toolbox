# Models

`radarhpe.list_models()` prints the names.

| Name | Input | Parameters | Weights |
|---|---|---|---|
| [`pulse_1f`](#pulse) | current frame | 12.4 M | released, 3 seeds |
| [`pulse_kf`](#pulse) | last 9 frames | 12.4 M | released, 3 seeds |
| [`simple_cnn`](#simple_cnn) | current frame | 2.2 M | train it yourself in a few minutes |

All models take `[batch, 64 range, 64 angle, 16 Doppler]` (with a window axis after `batch` if they use several frames) and return `[batch, 26, 3]`, joints in mm relative to the hips.

---

## PULSE

*Doppler Prompting for Stable mmWave-based Human Pose Estimation*, ICML 2026 · [Paper](https://arxiv.org/abs/2605.13233) · [Code](https://github.com/DandongExpress/Doppler-Prompting-for-Stable-mmWave-based-Human-Pose-Estimation)

Doppler velocities tell how something moves, but not whether it is a person. PULSE uses them as a *prompt*: a gate gives every Doppler cue a confidence, and each part of the scene only looks at cues in its neighbourhood. A small temporal stabiliser then uses the previous output to give smooth movement.

```python
import radarhpe

model = radarhpe.create_model('pulse_1f', pretrained=True)
model = radarhpe.create_model('pulse_1f', pretrained='mmradpose_seed1')   # another training with a different seed
```

| `pretrained=` | File in the PULSE repository |
|---|---|
| `True` or `'mmradpose_seed0'` | `PULSE-1F-stab-…_seed0.pt`, `PULSE-KF9-stab-…_seed0.pt` |
| `'mmradpose_seed1'` | `…_seed1.pt` |
| `'mmradpose_seed2'` | `…_seed2.pt` |

The weights were trained on mmRadPose; participants 1, 2, 3 and 12 were not used for training. The files are downloaded from the PULSE repository to `~/.cache/radarhpe` (or the folder in the environment variable `RADARHPE_CACHE_DIR`) and compared with a checksum.

**A whole recording:** `model.predict_sequence(rad)` with `rad` of the shape `[T, 64, 64, 16]`.

**Frame by frame, as in a live system:**

```python
import torch
import radarhpe

sample = radarhpe.load_sample()
model = radarhpe.create_model('pulse_1f', pretrained=True)
previous = None                                  # start of a recording
with torch.no_grad():
    for i in range(60):
        rad = sample[i]['rad'][None]             # [1, 64, 64, 16]
        previous = model(rad, previous)          # [1, 26, 3]
```

**Training and ablations:** use the [PULSE repository](https://github.com/DandongExpress/Doppler-Prompting-for-Stable-mmWave-based-Human-Pose-Estimation), which contains the training of both stages. Its checkpoints can be loaded here with `pretrained='path/to/file.pt'`. The results of the paper are listed there, too.

---

## simple_cnn

Three convolutions and two linear layers, as a start for your own work. It has no paper. Training: [step 6 of the tutorial](Tutorials.md#step-6-train-your-first-network).

---

## Related work by the same authors

These models are not in the toolbox yet. `create_model` tells you where to find them.

| Name | Paper | Code |
|---|---|---|
| `agile_hpe` | *Why Learn What Physics Already Knows? Realizing Agile mmWave-based Human Pose Estimation via Physics-Guided Preprocessing*, ICME 2026 ([arXiv](https://arxiv.org/abs/2603.08236)) | [Agile-MmWave-Hpe](https://github.com/DandongExpress/Agile-MmWave-Hpe) |
| `pppr` | *Person Parametric Physics-informed Representation for mmWave-based Human Pose Estimation*, ACM IMWUT / UbiComp 2026 ([arXiv](https://arxiv.org/abs/2512.23054)) | [PPPR](https://github.com/DandongExpress/PPPR) |

---

## Add your model

See [step 7 of the tutorial](Tutorials.md#step-7-write-your-own-model) and [Add your own model, dataset or metric](Instruction.md).
