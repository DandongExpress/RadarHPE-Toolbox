# RadarHPE-Toolbox

### The open entry point for mmWave radar Human Pose Estimation

**Learn the signal. Train the model. Benchmark fairly. Contribute your method.**

RadarHPE-Toolbox takes you from the raw signal of a **millimetre-wave (mmWave) radar** to a **3D human pose**. Newcomers follow a [step-by-step tutorial](https://dandongexpress.github.io/RadarHPE-Toolbox/) with real data. Researchers get data preparation, a fair split, metrics and released models such as [PULSE](https://github.com/DandongExpress/Doppler-Prompting-for-Stable-mmWave-based-Human-Pose-Estimation) (ICML 2026) and [Agile](https://github.com/DandongExpress/Agile-MmWave-Hpe) (ICME 2026) behind one interface.

<p align="center">
  <img src="docs/assets/step3_pose.gif" alt="Radar signal, point cloud, and the pose predicted by PULSE next to motion capture" width="92%"/>
  <br/>
  <em>A real recording: radar signal, point cloud, and the pose that PULSE predicts from the radar alone. You can make this animation yourself, see <a href="#start-here">below</a>.</em>
</p>

Developed by [Shuntian Zheng](https://zhengshuntian.github.io/), University of Warwick.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DandongExpress/RadarHPE-Toolbox/blob/main/notebooks/radar_to_pose.ipynb)
[![Tutorial](https://img.shields.io/badge/website-Tutorial-0A66C2)](https://dandongexpress.github.io/RadarHPE-Toolbox/)
[![Paper](https://img.shields.io/badge/PULSE-arXiv%3A2605.13233-b31b1b)](https://arxiv.org/abs/2605.13233)
[![Paper](https://img.shields.io/badge/Agile-arXiv%3A2603.08236-b31b1b)](https://arxiv.org/abs/2603.08236)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-models-ffb000)](https://huggingface.co/shuntian-zheng)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](pyproject.toml)
[![CI](https://github.com/DandongExpress/RadarHPE-Toolbox/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

---

## Start here

**Without installation:** open the [notebook in Colab](https://colab.research.google.com/github/DandongExpress/RadarHPE-Toolbox/blob/main/notebooks/radar_to_pose.ipynb) and run the cells from top to bottom. It takes about five minutes.

**On your computer** (Python 3.9 or newer, no GPU needed):

```bash
git clone https://github.com/DandongExpress/RadarHPE-Toolbox.git
cd RadarHPE-Toolbox
pip install -e .
```

Then run these three commands one after another. Each one writes a picture to `outputs/`:

```bash
python examples/demo_heatmap.py --save outputs/heatmap.png
python examples/demo_cfar_pointcloud.py --save outputs/pointcloud.png
python examples/demo_pose.py --save outputs/pose.gif
```

The first shows how a raw radar signal becomes a map of distance and velocity, the second makes a point cloud, and the third predicts the pose with the released PULSE weights (downloaded once, 25 MB). They use a small sample of real recordings that comes with the toolbox. What you see in the pictures is explained in the [tutorial](docs/Tutorials.md).

---

## Learning path

| | Read or run | You learn |
|---|---|---|
| 1 | [Tutorial, steps 1 and 2](docs/Tutorials.md#step-1-look-at-a-radar-signal) | how a radar signal becomes a heatmap and a point cloud |
| 2 | [Tutorial, steps 3 and 4](docs/Tutorials.md#step-3-predict-a-pose-with-pulse) | how a network predicts a pose, and how to measure its quality |
| 3 | [Fundamentals](docs/MmWave_Fundamentals.md) | the formulas behind it |
| 4 | [Tutorial, steps 5 and 6](docs/Tutorials.md#step-5-get-the-full-dataset) | how to get the full dataset and train a first network |
| 5 | [Tutorial, steps 7 and 8](docs/Tutorials.md#step-7-write-your-own-model) | how to write your own model, compare it with PULSE and Agile, and improve it |

---

## Use it in Python

```python
import radarhpe

sample = radarhpe.load_sample()                             # two real recordings
model = radarhpe.create_model('pulse_1f', pretrained=True)  # downloads the weights once
poses = radarhpe.predict(model, sample)                     # (predicted, true) for every recording
print(radarhpe.evaluate(model, sample))                     # MPJPE, PA-MPJPE, MPJVE, AKV
```

Compare models on the full test set ([preparation](docs/Dataset_Preparation.md#mmradpose)):

```bash
python eval.py --root data/mmradpose_prepared --models pulse_1f pulse_kf agile_hpe
```

---

## Models

| Name | Method | Weights |
|---|---|---|
| `pulse_1f` | [PULSE](https://github.com/DandongExpress/Doppler-Prompting-for-Stable-mmWave-based-Human-Pose-Estimation), single frame ([ICML 2026](https://arxiv.org/abs/2605.13233)) | released |
| `pulse_kf` | PULSE, window of 9 frames | released |
| `agile_hpe` | [Agile mmWave HPE](https://github.com/DandongExpress/Agile-MmWave-Hpe), fixed physics-guided front end and a small regressor ([ICME 2026](https://arxiv.org/abs/2603.08236)) | released |
| `simple_cnn` | a small network to start from | train it in a few minutes |

The weights are also on Hugging Face: [PULSE](https://huggingface.co/shuntian-zheng/PULSE-mmWave-HPE), [Agile](https://huggingface.co/shuntian-zheng/Agile-mmWave-HPE). Details: [docs/ModelCard.md](docs/ModelCard.md). Not in the toolbox yet: [PPPR](https://github.com/DandongExpress/PPPR) ([IMWUT / UbiComp 2026](https://arxiv.org/abs/2512.23054), [interactive demo](https://dandongexpress.github.io/PPPR/)).

## Datasets

**mmRadPose** is ready to use: a sample is included, and one command prepares the full dataset. Loaders for your own converted versions of **HuPR**, **XRF55** and **MMVR** are included as well. See [docs/Dataset_Preparation.md](docs/Dataset_Preparation.md).

**More data without a radar:** [VideoRadarSim](https://github.com/DandongExpress/VideoRadarSim) turns videos of people or built-in movements into simulated radar recordings with 3D poses. `videoradar dataset` writes them in the layout of mmRadPose, which the toolbox opens directly. [RadarSceneStudio](https://github.com/DandongExpress/RadarSceneStudio) builds whole scenes for it from a sentence or a few lines of text: rooms, and people who walk, sit and lie down.

---

## Why mmWave — and why this toolbox matters

<p align="center">
  <img src="docs/assets/teaser.png" alt="mmWave radar enables privacy-preserving, through-obstacle, low-cost human sensing" width="92%"/>
  <br/>
  <em>Privacy-preserving · works in the dark · sees through soft obstacles · runs on low-cost radar chips</em>
</p>

Cameras dominate human sensing research, but they break the moment privacy, darkness, occlusion, or cost become first-class constraints. **mmWave FMCW radar** is different:

| Challenge in the wild | What cameras struggle with | What mmWave offers |
|---|---|---|
| Privacy in homes / clinics / workplaces | Identity-rich RGB imagery | Geometric motion cues without faces or appearance |
| Darkness, glare, smoke, privacy curtains | Lighting-dependent | Illumination-invariant RF sensing |
| Soft occlusion (drywall, clothing, some furniture) | Line-of-sight only | Partial through-obstacle sensing |
| Edge / large-scale deployment | Costly multi-camera setups | Compact, commodity TI radar boards |

The scientific opportunity is real — but the **engineering barrier** has been too high. Each paper typically ships a standalone repo with its own radar tensor layout, training loop, and evaluation script. Beginners cannot learn the signal path; researchers cannot compare methods without rewriting glue code.

**RadarHPE-Toolbox exists to close that gap:** one package for fundamentals → datasets → models → metrics, with a plugin API so the community can grow a shared model zoo instead of a pile of one-off repositories.

---

## Repository structure

```text
RadarHPE-Toolbox/
├── notebooks/           # the first steps in the browser
├── examples/            # demos: heatmap, point cloud, pose
├── docs/                # tutorial, fundamentals, datasets, models
├── samples/mmradpose/   # 120 real frames
├── radarhpe/
│   ├── basics/          # signal processing, CFAR, point clouds, plots
│   ├── archs/           # models
│   ├── data/            # datasets and their preparation
│   ├── metrics/         # MPJPE, PA-MPJPE, MPJVE, AKV
│   └── evaluation.py
├── options/train/       # training settings
├── train.py
├── eval.py
└── tests/
```

---

## Call for contributors

If you work on mmWave / RF human sensing, **we want your method in the zoo**.

Useful contributions include:

- adding the model of a paper to `radarhpe/archs/`
- adding a dataset loader under `radarhpe/data/`
- improving CFAR / preprocessing / visualisation in `radarhpe.basics`
- tutorials, bug fixes, and evaluation scripts

Start with [docs/Instruction.md](docs/Instruction.md). Open an issue before a large PR so we can align on API shape. Stars, citations, and PRs all help this become a shared community resource — not another one-off paper repo.

---

## Updates

See [docs/history_changelog.md](docs/history_changelog.md).

---

## Citation

If the tutorial, the toolbox or PULSE helped your work, please cite:

```bibtex
@article{zheng2026doppler,
  title={Doppler Prompting for Stable mmWave-based Human Pose Estimation},
  author={Zheng, Shuntian and Li, Jiaqi and Lu, Xiaoman and He, Shuai and Guan, Yu},
  journal={arXiv preprint arXiv:2605.13233},
  year={2026}
}
```

If you use Agile (`agile_hpe`):

```bibtex
@article{zheng2026learn,
  title={Why Learn What Physics Already Knows? Realizing Agile mmWave-based Human Pose Estimation via Physics-Guided Preprocessing},
  author={Zheng, Shuntian and Li, Jiaqi and Ni, Minzhe and Lu, Xiaoman and Guan, Yu},
  journal={arXiv preprint arXiv:2603.08236},
  year={2026}
}
```

If you use PPPR:

```bibtex
@article{zheng2025person,
  title={Person Parametric Physics-informed Representation for mmWave-based Human Pose Estimation},
  author={Zheng, Shuntian and Li, Jiaqi and Wang, Guangming and Ni, Minzhe and Palit, Arnad and Montana, Giovanni and Guan, Yu},
  journal={arXiv preprint arXiv:2512.23054},
  year={2025}
}
```

The sample data and the full dataset are the work of the mmRadPose authors. Please cite them, too, if you use the data:

```bibtex
@article{engel2025mmradpose,
  title={Advanced Millimeter Wave Radar-Based Human Pose Estimation Enabled by a Deep Learning Neural Network Trained With Optical Motion Capture Ground Truth Data},
  author={Engel, Lukas and Mueller, Jonas and Feria Rendon, Eduardo Javier and Dorschky, Eva and Krauss, Daniel and Ullmann, Ingrid and Eskofier, Bjoern M. and Vossiek, Martin},
  journal={IEEE Journal of Microwaves},
  volume={5},
  number={2},
  pages={373--387},
  year={2025},
  doi={10.1109/JMW.2025.3535525}
}
```

## License

The code is released under the [MIT License](LICENSE). The data in `samples/` are part of mmRadPose and have the licence CC BY-SA 4.0, see [NOTICE](NOTICE).
