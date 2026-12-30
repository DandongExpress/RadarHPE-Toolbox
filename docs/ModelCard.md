# Models

`radarhpe.list_models()` prints the names.

| Name | Input | Parameters | Weights |
|---|---|---|---|
| [`pulse_1f`](#pulse) | current frame | 12.4 M | released, 3 seeds |
| [`pulse_kf`](#pulse) | last 9 frames | 12.4 M | released, 3 seeds |
| [`agile_hpe`](#agile) | current frame | 5.1 M | released, 3 seeds |
| [`simple_cnn`](#simple_cnn) | current frame | 2.2 M | train it yourself in a few minutes |

All models take `[batch, 64 range, 64 angle, 16 Doppler]` (with a window axis after `batch` if they use several frames) and return `[batch, 26, 3]`, joints in mm relative to the hips. `agile_hpe` uses the same axes, but its own radar processing, see [below](#agile). `radarfieldkit` reads the range-Doppler data directly, see [below](#radarfieldkit). `radarhpe.predict` and `radarhpe.evaluate` choose the right one.

**Hugging Face.** The same weights are also on Hugging Face: [PULSE](https://huggingface.co/shuntian-zheng/PULSE-mmWave-HPE) and [Agile](https://huggingface.co/shuntian-zheng/Agile-mmWave-HPE). To load them from there, install `huggingface_hub` (`pip install huggingface_hub`) and give the name of the repository:

```python
import radarhpe

model = radarhpe.create_model('pulse_1f', pretrained='shuntian-zheng/PULSE-mmWave-HPE')
```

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

## Agile

*Why Learn What Physics Already Knows? Realizing Agile mmWave-based Human Pose Estimation via Physics-Guided Preprocessing*, ICME 2026 · [Paper](https://arxiv.org/abs/2603.08236) · [Code](https://github.com/DandongExpress/Agile-MmWave-Hpe)

Many networks spend most of their parameters on reading the radar signal. Agile does this with fixed operations from radar physics and human kinematics: it keeps the region where a person can be and the velocities a body can have, and pools the result at three scales (torso, limbs, joints). Only a small regressor with two hidden layers is learned.

```python
import radarhpe

model = radarhpe.create_model('agile_hpe', pretrained=True)                       # one frame at a time, as in the paper
model = radarhpe.create_model('agile_hpe', pretrained=True, motion_filter=True)   # smooth movement
```

`motion_filter=True` applies the causal filter of the Agile repository to the poses of a recording. It has no learned parameters, is not part of the paper, and uses the previous output, so its results are not single-frame results.

`pretrained=` accepts `True`, `'mmradpose_seed0'`, `'mmradpose_seed1'` and `'mmradpose_seed2'`, as for PULSE. The files (10 MB each) come from the Agile repository. Participants 1, 2, 3 and 12 were not used for training.

**Your own loop:** the input comes from `model.to_rad`, not from the `rad` entry of the dataset:

```python
import radarhpe

sample = radarhpe.load_sample()
model = radarhpe.create_model('agile_hpe', pretrained=True)
radar, true = sample.load(range(60, 120))        # the second recording
poses = model.predict(model.to_rad(radar))       # [60, 26, 3]
```

**Training:** use the [Agile repository](https://github.com/DandongExpress/Agile-MmWave-Hpe). Its checkpoints can be loaded here with `pretrained='path/to/file.pt'`, and it reads the same prepared data.

---

## RadarFieldKit

*Physics-Bounded mmWave Sensing for Schedulable, Privacy-Preserving Human Pose Estimation*, preprint · [Paper](https://arxiv.org/abs/2608.14176) (the method is called PRISM there) · [Code](https://github.com/DandongExpress/RadarFieldKit) · [Website](https://dandongexpress.github.io/RadarFieldKit/)

This is the model of a deployment kit for professional developers. The other models on this page are made for learning and for comparison; RadarFieldKit is made for convenient use in a real place, with affordable hardware, no GPU, and a known worst-case time for every frame. Fixed rules find the moving person, box sums read a bounded part of the signal around it, and a small network of linear layers gives the pose. Five profiles read more or less of the signal.

```python
import radarhpe

model = radarhpe.create_model('radarfieldkit', pretrained=True)              # the profile 'balanced'
model = radarhpe.create_model('radarfieldkit', pretrained='ultra-precise')
```

`pretrained=` accepts `'ultra-light'`, `'light'`, `'balanced'`, `'precise'` and `'ultra-precise'`, from the fastest to the most accurate. The files (14 MB each) come from the RadarFieldKit repository. Participants 1, 2, 3 and 12 were not used for training.

The model always runs on the CPU, one frame after the other, with the same NumPy code as on the device. If no person is found in a frame, it returns the average pose.

**Training, timing and deadlines:** use the [RadarFieldKit repository](https://github.com/DandongExpress/RadarFieldKit). Its networks can be loaded here with `pretrained='path/to/2_balanced.npz', profile='balanced'`. It reads the same prepared data. Its [guide](https://dandongexpress.github.io/RadarFieldKit/raspberry-pi.html) explains how to run it on a Raspberry Pi.

---

## simple_cnn

Three convolutions and two linear layers, as a start for your own work. It has no paper. Training: [step 6 of the tutorial](Tutorials.md#step-6-train-your-first-network).

---

## Related work by the same authors

This model is not in the toolbox yet. `create_model` tells you where to find it.

| Name | Paper | Code |
|---|---|---|
| `pppr` | *Person Parametric Physics-informed Representation for mmWave-based Human Pose Estimation*, ACM IMWUT / UbiComp 2026 ([arXiv](https://arxiv.org/abs/2512.23054)) | [PPPR](https://github.com/DandongExpress/PPPR), [interactive demo](https://dandongexpress.github.io/PPPR/) |

---

## Add your model

See [step 7 of the tutorial](Tutorials.md#step-7-write-your-own-model) and [Add your own model, dataset or metric](Instruction.md).
