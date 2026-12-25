# From radar signal to human pose, step by step

This tutorial starts with the raw signal of a real radar and ends with your own model, compared with PULSE (ICML 2026) and Agile (ICME 2026). You do not need to know anything about radar. Basic Python is enough for steps 1 to 5; steps 6 to 8 also use PyTorch.

| Step | What you do | You need |
|---|---|---|
| [0](#step-0-install) | Install the toolbox | 5 minutes |
| [1](#step-1-look-at-a-radar-signal) | Turn a raw radar signal into heatmaps | any computer |
| [2](#step-2-make-a-point-cloud) | Find the person and draw a point cloud | any computer |
| [3](#step-3-predict-a-pose-with-pulse) | Predict the 3D pose with released weights | any computer |
| [4](#step-4-measure-how-good-a-pose-is) | Understand and compute the metrics | any computer |
| [5](#step-5-get-the-full-dataset) | Get the full dataset and test the released models on it | 170 GB of disk space while preparing, a GPU is useful |
| [6](#step-6-train-your-first-network) | Train a small network | a GPU is useful |
| [7](#step-7-write-your-own-model) | Write your own model | |
| [8](#step-8-compare-and-improve) | Compare it with PULSE and Agile, and improve it | |

Steps 1 to 4 use a small sample of real recordings that comes with the toolbox. The same four steps are also in a [notebook](../notebooks/radar_to_pose.ipynb) that runs in the browser, without any installation: [open it in Colab](https://colab.research.google.com/github/DandongExpress/RadarHPE-Toolbox/blob/main/notebooks/radar_to_pose.ipynb).

---

## Step 0: Install

You need Python 3.9 or newer and Git. Open a terminal and run these commands one after another:

```bash
git clone https://github.com/DandongExpress/RadarHPE-Toolbox.git
cd RadarHPE-Toolbox
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

Check that it works:

```bash
python -m radarhpe.inference --list
```

It prints the names of the models: `agile_hpe`, `pulse_1f`, `pulse_kf` and `simple_cnn`.

All commands below are run in the folder `RadarHPE-Toolbox`. If you open a new terminal later, go to this folder and run the `activate` line again.

---

## Step 1: Look at a radar signal

```bash
python examples/demo_heatmap.py --save outputs/heatmap.png
```

Open `outputs/heatmap.png`. It shows one frame (32 ms) of a person doing squats about 3.5 m in front of the radar:

![Four steps from the raw signal to a range-velocity map](assets/step1_heatmap.png)

1. **Samples of one chirp.** The radar sends a short tone with rising frequency, a *chirp*, and mixes the echo with it. The result is this curve. You cannot see a person in it yet.
2. **Range FFT.** An echo from further away gives a faster oscillation. The Fourier transform (FFT) separates the oscillations, so its horizontal axis is a distance. The peaks are walls, furniture and the person.
3. **Doppler FFT.** The radar sends 128 chirps per frame. If something moves, its echo changes a little from chirp to chirp. A second FFT over the chirps turns this change into a velocity. Nearly everything is at velocity zero, because walls do not move.
4. **Without static objects.** After subtracting the average over the chirps, the walls are gone and the moving person remains.

**Try this.** Check the processing with a signal whose answer you know:

```bash
python examples/demo_heatmap.py --synthetic --save outputs/known.png
```

The command prints the distance and velocity of two simulated targets. Find both in the last picture. Then change `TARGETS` at the top of [`examples/demo_heatmap.py`](../examples/demo_heatmap.py) and predict what will move before you run it again.

<!-- figure: simulator -->

The formulas behind these pictures are in [mmWave radar fundamentals](MmWave_Fundamentals.md).

---

## Step 2: Make a point cloud

```bash
python examples/demo_cfar_pointcloud.py --save outputs/pointcloud.png
```

![Heatmaps, detections, point cloud and true pose of one frame](assets/step2_pointcloud.png)

This person lifts both arms. From left to right:

1. **Range and velocity**, as in step 1. The white circles are the cells that stand out from their surroundings. They are found with **CFAR** (constant false alarm rate): each cell is compared with the noise level measured around it.
2. **Range and azimuth.** The radar has 12 virtual antennas. An echo from the side reaches them at slightly different times, which gives its direction. With 12 antennas this is not sharp: the person is a wide blob.
3. **Point cloud.** For every detected cell we know distance, velocity and direction, so we can place it in space. The colour is the velocity. You can recognise the stretched arms.
4. **Motion capture.** The true pose, measured with markers on the body.

This is the difficulty of radar pose estimation: a few noisy points instead of a clear picture. A single frame often misses whole body parts. [PPPR](https://dandongexpress.github.io/PPPR/) is one answer: it describes each joint as one Gaussian and fits these to the radar signal. Its page shows radar recordings as heatmap, point cloud and PPPR side by side.

**Try this.** CFAR has one main setting, the accepted rate of false alarms:

```bash
python examples/demo_cfar_pointcloud.py --pfa 1e-3 --save outputs/more_points.png
python examples/demo_cfar_pointcloud.py --pfa 1e-10 --save outputs/fewer_points.png
```

More points show more of the body, but also more noise. `--frame 0` to `--frame 119` shows other moments: 0 to 59 are the squats, 60 to 119 the arms.

<!-- figure: points -->

---

## Step 3: Predict a pose with PULSE

A neural network can learn to read the full signal instead of a few points. PULSE does this with the released weights, which are downloaded on first use (25 MB):

```bash
python examples/demo_pose.py --save outputs/pose.gif
```

It takes about half a minute without a GPU. Open `outputs/pose.gif` in a browser:

![Radar signal, point cloud and predicted pose](assets/step3_pose.gif)

<!-- figure: pose -->

Blue is the prediction from the radar signal, the grey dashed line is motion capture. PULSE was not trained with this person.

`--recording 0` shows the squats, `--model pulse_kf` uses the variant that looks at the last nine frames.

The same in Python, in five lines:

```python
import radarhpe

sample = radarhpe.load_sample()                             # two real recordings, 60 frames each
model = radarhpe.create_model('pulse_1f', pretrained=True)  # PULSE with the released weights
for predicted, true in radarhpe.predict(model, sample):     # one pair for every recording
    print(predicted.shape, true.shape)                      # 60 frames, 26 joints, x y z in mm
```

**How PULSE works, in short.** Two kinds of information are in the signal: *where* something is (strength of the echo at every distance and angle) and *how it moves* (Doppler velocity). The movement is useful, but not everything that moves is the person: reflections and noise look like movement, too. PULSE therefore gives every movement cue a confidence between 0 and 1 (the *gate*), and lets each place in the scene look only at the cues close to it. The movement works as a prompt for the pose network. See the [paper](https://arxiv.org/abs/2605.13233) and [`radarhpe/archs/pulse/model.py`](../radarhpe/archs/pulse/model.py).

### A second model: Agile

[Agile mmWave HPE](https://github.com/DandongExpress/Agile-MmWave-Hpe) (ICME 2026) asks a different question: how much does a network still have to learn if we already know the physics?

```bash
python examples/demo_pose.py --model agile_hpe --save outputs/agile.gif
```

Fixed rules without any training do most of the work. They keep the region where a person can stand, keep the velocities that a body can have, and summarise the signal at three sizes: torso, limbs and joints. Only the small network at the end is learned. Agile has 5.1 million parameters, PULSE 12.4 million. See the [paper](https://arxiv.org/abs/2603.08236) and [`radarhpe/archs/agile/physics.py`](../radarhpe/archs/agile/physics.py).

Agile looks at one frame and has no memory, so the skeleton trembles. An optional filter gives smooth movement:

```python
import radarhpe

model = radarhpe.create_model('agile_hpe', pretrained=True, motion_filter=True)
predicted, true = radarhpe.predict(model, radarhpe.load_sample())[1]
```

The other steps work with both models: write `agile_hpe` where you see `pulse_1f`.

---

## Step 4: Measure how good a pose is

```bash
python eval.py --sample --models pulse_1f pulse_kf agile_hpe
```

This prints a table with four metrics:

| Metric | Question it answers | Unit | Good is |
|---|---|---|---|
| **MPJPE** | How far are the joints from their true position? | mm | low |
| **PA-MPJPE** | The same after rotating and moving the whole skeleton onto the true one. Is the *shape* of the pose right? | mm | low |
| **MPJVE** | How different is the movement from one frame to the next? | mm per frame | low |
| **AKV** | How fast do the predicted joints move? | mm per frame | see below |

Two warnings that save you time later:

- **One metric is not enough.** A network that always predicts the same average pose has an AKV of 0, a low MPJVE when the person hardly moves, and is useless. Always read the velocity metrics together with MPJPE. AKV has no fixed best value: jitter raises it, too much smoothing lowers it. Compare it with the AKV of the true motion, which `eval.py` prints as well. `agile_hpe` is a good example: without its motion filter, every frame is predicted on its own. MPJPE does not show the trembling, MPJVE and AKV do.
- **The sample is only for practice.** It has two recordings. Which model is better can only be answered on the whole test set, in the next step.

The metrics are a few lines each in [`radarhpe/metrics/pose_metrics.py`](../radarhpe/metrics/pose_metrics.py). You can use them for any prediction:

```python
import radarhpe

mpjpe = radarhpe.create_metric('mpjpe')
sample = radarhpe.load_sample()
model = radarhpe.create_model('pulse_1f', pretrained=True)
predicted, true = radarhpe.predict(model, sample)[1]
print('PULSE:', mpjpe(predicted, true).item(), 'mm')
print('always the first pose:', mpjpe(true[:1], true).item(), 'mm')
```

---

## Step 5: Get the full dataset

[mmRadPose](https://zenodo.org/records/14738837) contains 12 people doing 12 exercises, with motion capture. It is free under the licence CC BY-SA 4.0.

1. Download `mmRadPose_rawdata.tar` (71 GB) from [Zenodo](https://zenodo.org/records/14738837) and save it in the folder `RadarHPE-Toolbox`.
2. Unpack it and prepare it for training. The second command takes about 15 minutes and writes 22 GB:

    ```bash
    mkdir -p data
    tar -xf mmRadPose_rawdata.tar -C data/
    python -m radarhpe.data.prepare_mmradpose --data data/mmRadPose_rawdata --out data/mmradpose_prepared
    ```

    Afterwards the `.tar` file and `data/mmRadPose_rawdata` are no longer needed.
3. Test the released models on the test people:

    ```bash
    python eval.py --root data/mmradpose_prepared --models pulse_1f pulse_kf agile_hpe
    ```

    This takes a few minutes, mostly for reading 11 GB from the disk.

The first line of the table is the *average pose*: a "model" that ignores the radar. Every useful model must be clearly better.

**The split is by person.** Participants 1, 2 and 12 are the test set, participant 3 is for validation, the other eight are for training. Never split radar recordings by random frames: neighbouring frames are almost identical, so the network would see nearly the same frame in training and test, and the result would look far too good.

Did you already prepare the data with the repository of [PULSE](https://github.com/DandongExpress/Doppler-Prompting-for-Stable-mmWave-based-Human-Pose-Estimation) or [Agile](https://github.com/DandongExpress/Agile-MmWave-Hpe)? The format is the same: give that folder to `--root` and skip the preparation.

---

## Step 6: Train your first network

`simple_cnn` treats the radar data like an image with 16 colour channels, one for every range of velocities. It is defined in about 50 lines in [`radarhpe/archs/simple_cnn_arch.py`](../radarhpe/archs/simple_cnn_arch.py).

```bash
python train.py --config options/train/simple_cnn_mmradpose.yml
```

One epoch takes about 10 seconds on an RTX 4090, the whole training has 10 epochs. After each one you see the error on the training people and on the validation person. The first keeps falling; when the second stops falling, the network starts to memorise the training people (*overfitting*).

Compare the result with PULSE and Agile:

```bash
python eval.py --root data/mmradpose_prepared --models simple_cnn=checkpoints/simple_cnn_mmradpose/last.pth pulse_1f agile_hpe
```

**Try this.** Settings can be changed without editing a file:

```bash
python train.py --config options/train/simple_cnn_mmradpose.yml --out checkpoints/wide --set model.options.width=64
```

If a training is interrupted, run the same command again: it continues after the last finished epoch. To start from the beginning, delete the output folder.

---

## Step 7: Write your own model

Create the file `radarhpe/archs/my_model_arch.py`. The name must end with `_arch.py`; the toolbox finds it by itself.

```python
import torch.nn as nn

from radarhpe.archs.base_model import BaseRadarHPEModel
from radarhpe.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register(name='my_model')
class MyModel(BaseRadarHPEModel):
    num_joints = 26

    def __init__(self, width=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(16, width, 5, stride=4), nn.ReLU(),
            nn.Conv2d(width, width, 5, stride=4), nn.ReLU(),
            nn.Flatten(), nn.Linear(width * 3 * 3, 26 * 3),
        )

    def forward(self, rad):
        # rad: [batch, 64 range, 64 angle, 16 Doppler]  ->  joints: [batch, 26, 3] in mm
        x = rad.permute(0, 3, 1, 2)     # the Doppler bands become the channels of an image
        return self.net(x).view(-1, 26, 3) * 100
```

Copy `options/train/simple_cnn_mmradpose.yml` to `options/train/my_model.yml` and change the section `model`:

```yaml
model:
  name: my_model
  options: {width: 64}
```

Then train and compare:

```bash
python train.py --config options/train/my_model.yml
python eval.py --root data/mmradpose_prepared --models my_model=checkpoints/my_model/last.pth simple_cnn=checkpoints/simple_cnn_mmradpose/last.pth pulse_1f agile_hpe
```

A model that needs several frames sets `k_frames`, for example `k_frames = 9`. Its input is then `[batch, 9, 64, 64, 16]`, and the last frame is the current one. More: [Add your own model, dataset or metric](Instruction.md).

---

## Step 8: Compare and improve

You now have everything for a small research project: a dataset, a fair test, a simple baseline and two published models. Some questions to start with:

- **How much does the movement help?** Average the 16 Doppler bands in `forward` (`rad = rad.mean(-1, keepdim=True).expand_as(rad)`) and train again. What happens to MPJPE, and what to MPJVE?
- **Which exercises are difficult?** Look at the error for each recording: `radarhpe.predict` returns one pair per recording, and `describe` in `radarhpe.data.mmradpose_dataset` gives the name of the exercise.
- **Do more frames help?** Give your model nine frames instead of one.
- **What does the gate of PULSE do?** The [PULSE repository](https://github.com/DandongExpress/Doppler-Prompting-for-Stable-mmWave-based-Human-Pose-Estimation) can train PULSE without the gate, without the local attention or without Doppler.
- **How much has to be learned?** Agile replaces the first layers by fixed rules. Try some of them in front of your own network. The [Agile repository](https://github.com/DandongExpress/Agile-MmWave-Hpe) trains Agile in one or two minutes on an RTX 4090, so many experiments fit into one afternoon.
- **What should the network read?** [PPPR](https://github.com/DandongExpress/PPPR) replaces the radar tensor by one Gaussian per joint. A [notebook](https://colab.research.google.com/github/DandongExpress/PPPR/blob/main/notebooks/heatmap_to_pppr.ipynb) computes it for the sample of this tutorial, without a GPU.
- **Does simulated data help?** [VideoRadarSim](https://github.com/DandongExpress/VideoRadarSim) simulates the radar signal of a moving person, from a built-in movement or from your own video. `videoradar dataset` writes recordings that this toolbox opens. Change the radar or the room and watch the heatmap.

Use the validation person (`--split val`) for all decisions and the test people only once at the end. Train each variant with several seeds (`--set train.seed=1`), because small differences are often chance.

If you have a model that others should know, open a [pull request](Instruction.md).

---

## If something does not work

| Message or problem | What to do |
|---|---|
| `No module named 'radarhpe'` | Activate the environment (`source .venv/bin/activate`) and run `pip install -e .` in the folder `RadarHPE-Toolbox`. |
| `could not download …` | The message names the address and the place for the file. Download it with a browser and save it there. |
| `… is damaged` | A download was interrupted. Delete the named file and try again. |
| `no prepared mmRadPose data in …` | Give the folder that contains `spec.npy` and `info.json` to `--root`, see step 5. |
| `CUDA out of memory` | Add `--set train.batch_size=32` to `train.py`, or `--device cpu` to run without a GPU. |
| Training is slow | The prepared data should be on an SSD. |
| Something else | [Open an issue](https://github.com/DandongExpress/RadarHPE-Toolbox/issues) with the command and the full message. |

---

## Citing

If this tutorial or the models helped your work, please cite the papers you used. The entries are in the [README](../README.md#citation).
