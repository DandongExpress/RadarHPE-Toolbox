# Changelog

## 0.4.0

- One loader for recordings that you converted yourself: `create_dataset('custom', root=...)`. It replaces three loaders that ran the same code under different names. The layouts of the files are the same.
- Functions of `radarhpe.basics` with more general names: `load_two_radar_frame`, `list_two_radar_frames`, `canonicalize_heatmap`, `synthesize_frame` and `plot_overview`.

## 0.3.0

- `radarfieldkit` is the system of the [RadarFieldKit repository](https://github.com/DandongExpress/RadarFieldKit), made for sensing in the field, with its released weights, in five profiles from `ultra-light` to `ultra-precise`. It runs on the CPU.
- Tutorial: a third model in step 3, and a new [step 9](Tutorials.md#step-9-take-it-into-the-field) about deadlines and the Raspberry Pi.

## 0.2.0

**PULSE and Agile are integrated**

- `pulse_1f` and `pulse_kf` are the real networks of the [PULSE repository](https://github.com/DandongExpress/Doppler-Prompting-for-Stable-mmWave-based-Human-Pose-Estimation) with its released weights (`pretrained=True`).
- `agile_hpe` is the network of the [Agile repository](https://github.com/DandongExpress/Agile-MmWave-Hpe) (ICME 2026) with its released weights and its optional motion filter. Models can bring their own radar processing (`to_rad`).
- Weights can be loaded from Hugging Face: `pretrained='shuntian-zheng/PULSE-mmWave-HPE'` or `'shuntian-zheng/Agile-mmWave-HPE'`.
- mmRadPose: preparation script, split by person, windows of several frames, and a sample of 120 real frames in `samples/mmradpose`.
- `radarhpe.predict` and `radarhpe.evaluate`; `eval.py` compares several models in one table.

**Tutorial**

- [Step-by-step tutorial](Tutorials.md) from the raw radar signal to your own model, and a notebook for Colab. It is also a [website](https://dandongexpress.github.io/RadarHPE-Toolbox/) with interactive figures.
- The complete signal processing in `radarhpe.basics`: range FFT, removal of static objects, Doppler FFT, beamforming, 3D point clouds, and simulated targets to check it.
- The demos use real data by default. New: `examples/demo_pose.py`.
- `simple_cnn`, a small network to start from, and a simpler `train.py`.

**Corrections**

- CFAR works on power instead of magnitude, so the false-alarm rate is the one that was asked for. OS-CFAR accepts `pfa`.
- `pa_mpjpe` uses a rigid alignment, as in the PULSE paper; the former behaviour is `scale=True`.
- `akv` is implemented.
- Bin `k` of a range FFT is at `k` times the range resolution (was half a bin further away).
- mmRadPose was recorded with an IWR6843AOP radar and has 26 joints; the documentation said otherwise.

**Removed**

- The placeholder `pppr`, which could not be run, and its configuration. `create_model` now names the repository of this paper.
- The options `--config` of `eval.py` and `--ckpt` of `radarhpe.inference`; use `--models NAME=FILE` and `--weights`.

## 0.1.0

- First version: registries for models, datasets and metrics, dataset loaders, MPJPE, PA-MPJPE and MPJVE.
- `radarhpe.basics` with radar formulas, heatmaps, CFAR, point clouds and plots.
