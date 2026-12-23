# mmWave radar fundamentals

How a radar signal becomes a heatmap and a point cloud: the ideas, the formulas, and the function of the toolbox for each step. You can read this page next to steps 1 and 2 of the [tutorial](Tutorials.md), or later, when you want to know why something works.

The examples use **mmRadPose** (Texas Instruments IWR6843AOP radar), because a sample of it comes with the toolbox. The last section explains the format of **HuPR** (two IWR1843 radars).

---

## 1. Why radar for human sensing?

Millimetre-wave (mmWave) radar works at 60 GHz or at 76 to 81 GHz, where a wavelength is about 4 to 5 mm. Therefore

- it measures distances with a resolution of centimetres,
- it notices movements far below one millimetre,
- its antennas fit on a small circuit board,
- it does not depend on light and records no image of the person.

The price is a coarse picture: a single small radar separates directions much worse than a camera.

---

## 2. One chirp measures distance

The radar sends a tone whose frequency rises linearly by the bandwidth $B$ during the time $T_c$. This is a **chirp**, and its slope is $S = B / T_c$.

The echo of an object at distance $d$ arrives after $\tau = 2d / c$. Meanwhile the transmitted frequency has risen by $S \tau$. The radar mixes both signals, and the result oscillates with exactly this difference:

$$f = S \tau = \frac{2 S d}{c}$$

So **distance becomes frequency**, and a Fourier transform over the samples of one chirp separates objects at different distances. Two objects can be separated if they are at least one range resolution apart:

$$d_\text{res} = \frac{c}{2B}$$

Only the bandwidth matters. In code: `range_fft(adc)`.

---

## 3. Many chirps measure velocity

Within a frame the radar sends many chirps, one every $T$ seconds. If the object moves by a fraction of the wavelength $\lambda$ between two chirps, the frequency hardly changes, but the **phase** of the oscillation does:

$$\Delta\varphi = \frac{4 \pi v T}{\lambda}$$

A second Fourier transform, now over the chirps, separates the velocities. For $N$ chirps:

$$v_\text{res} = \frac{\lambda}{2 N T}, \qquad v_\text{max} = \frac{\lambda}{4 T}$$

This velocity is **radial**: it only contains movement towards the radar or away from it. An arm that moves sideways at the same distance is nearly invisible in it. In this toolbox, positive means away from the radar.

In code: `doppler_fft(...)`. Before it, `remove_static(...)` subtracts the mean over the chirps, which removes walls and furniture.

---

## 4. Several antennas measure direction

An echo from the side reaches neighbouring antennas one after the other. With a distance $l$ between the antennas, the phase differs by

$$\Delta\varphi = \frac{2 \pi l \sin\theta}{\lambda}$$

Radars use several transmitters and receivers. Every pair acts like one *virtual antenna*: 3 transmitters and 4 receivers give 12 of them. In mmRadPose they form part of a 4 × 4 grid, so azimuth (left and right) and elevation (up and down) can both be measured. For half a wavelength between neighbours, $N$ antennas in a row have a resolution of about $2 / N$ radians straight ahead. For $N = 4$ this is roughly 30°, which explains the wide blobs in the pictures.

`beamform(...)` tests many directions: for each one it shifts the antenna signals so that an echo from there would add up, and records the strength.

### The numbers for mmRadPose

| Quantity | Value |
|---|---|
| Frequency, bandwidth | 60 GHz, 1.02 GHz |
| Range resolution | about 15 cm |
| Chirps per frame, duration of a frame | 128, 32 ms |
| Velocity resolution | 0.08 m/s |
| Largest unambiguous velocity | ± 5 m/s |
| Angular resolution | about 30° |
| Frames per second | 15 |

```python
from radarhpe.basics import RadarConfig, summarize_resolutions
print(summarize_resolutions(RadarConfig.mmradpose()))
```

---

## 5. The whole chain in code

```python
import numpy as np
import radarhpe
from radarhpe.basics import (
    RadarConfig, as_complex, beamform, crop, detect_points, doppler_fft, range_fft, remove_static,
)

adc = as_complex(np.load(radarhpe.load_sample().root / 'adc_frame.npy'))   # 12 antennas, 64 samples, 128 chirps
cfg = RadarConfig.mmradpose()

x = range_fft(adc)            # samples -> distance
x = remove_static(x)          # without walls and furniture
x = doppler_fft(x)            # chirps -> velocity
rd = crop(x, cfg)             # only distances and velocities where a person can be: (12, 48, 48)

cube = beamform(rd, cfg)      # antennas -> direction: (Doppler, range, azimuth, elevation)
cloud, _ = detect_points(rd, cfg)
print(cube.shape, cloud.xyz.shape)
```

The sample and the prepared dataset already contain `rd` for every frame; `sample.range_doppler(i)` returns it.

---

## 6. CFAR: from a heatmap to points

Which cells of a heatmap are objects, and which are noise? A fixed threshold fails, because noise and reflections differ from place to place. **CFAR** (constant false alarm rate) sets the threshold for each cell from its surroundings:

1. Look at the *training cells* around the cell, but leave out its direct neighbours (*guard cells*), because a strong object leaks into them.
2. Estimate the noise power $P_n$ from the training cells.
3. Report a detection if the cell is stronger than $\alpha P_n$. The factor $\alpha$ follows from the accepted probability of a false alarm, `pfa`.

| Variant | Noise estimate | Good for |
|---|---|---|
| **CA-CFAR** (`mode='ca'`, cell averaging) | mean of the training cells | single objects |
| **OS-CFAR** (`mode='os'`, ordered statistic) | a high rank, here the 75th percentile, of the sorted training cells | several objects close together, such as the parts of a body |

CFAR needs the **power** of the signal, the squared magnitude; the formulas for $\alpha$ do not hold for the magnitude. The code is in [`radarhpe/basics/cfar.py`](../radarhpe/basics/cfar.py).

`detect_points` runs CFAR on the range-velocity map, looks for the best direction of every detected cell, and converts distance $r$, azimuth $\theta$ and elevation $\phi$ to coordinates:

$$x = r \cos\phi \cos\theta, \qquad y = r \cos\phi \sin\theta, \qquad z = r \sin\phi$$

The radar is the origin. $x$ points away from it, $y$ to the left and $z$ up.

---

## 7. What the pose networks see

Points are few and noisy, so recent networks use the whole **RAD tensor** (range, angle, Doppler). For mmRadPose, `MMRadPoseDataset.to_rad` makes it from the range-Doppler data:

1. remove static objects,
2. form 8 azimuth × 8 elevation beams, 64 directions in total,
3. group the Doppler bins into 16 bands,
4. take the logarithm, because echoes differ by several orders of magnitude, and normalise.

The result has the shape `(64 range, 64 angle, 16 Doppler)`. All models of the toolbox take this tensor and return joints in millimetres:

```python
import radarhpe
item = radarhpe.load_sample()[70]
print(item['rad'].shape, item['pose'].shape)   # (64, 64, 16) and (26, 3)
```

---

## 8. HuPR heatmaps

[HuPR](https://github.com/robert80203/HuPR-A-Benchmark-for-Human-Pose-Estimation-Using-Millimeter-Wave-Radar) uses two radars, one of them rotated by 90°, so that one measures azimuth well (`hori`) and the other elevation (`vert`). After the preprocessing of the HuPR repository, each frame is a complex array of the shape `(16 Doppler, 64 range, 64 azimuth, 8 elevation)`.

| Function | Result |
|---|---|
| `load_heatmap(path)` | the complex array |
| `to_ra_map(heatmap)` | range and azimuth `(64, 64)` |
| `to_rd_map(heatmap)` | range and Doppler `(64, 16)` |
| `to_rad_magnitude(heatmap)` | magnitude `(64 range, 64 azimuth, 16 Doppler)` |
| `heatmap_to_pointcloud(heatmap)` | CFAR point cloud |

```bash
python examples/demo_heatmap.py --input data/HuPR/single_1/hori/000000000.npy --save outputs/hupr.png
python examples/demo_cfar_pointcloud.py --hori data/HuPR/single_1/hori/000000000.npy --vert data/HuPR/single_1/vert/000000000.npy --save outputs/hupr_points.png
```

Without the dataset, `synthesize_hupr_frame()` returns an artificial frame in the same format.

---

## References

1. Texas Instruments, *The fundamentals of millimeter wave radar sensors* ([PDF](https://www.ti.com/lit/pdf/spyy005)), and the [TI Radar Academy](https://dev.ti.com/tirex/explore/node?node=A__ABXnTSsO03lbOuTTMnyueg__RADAR-ACADEMY__GwxShWe__LATEST).
2. M. A. Richards, *Fundamentals of Radar Signal Processing*, the chapter on CFAR detection.
3. L. Engel et al., *Advanced Millimeter Wave Radar-Based Human Pose Estimation Enabled by a Deep Learning Neural Network Trained With Optical Motion Capture Ground Truth Data*, IEEE Journal of Microwaves, 2025 ([paper](https://doi.org/10.1109/JMW.2025.3535525), [dataset](https://zenodo.org/records/14738837)).
4. S.-P. Lee et al., *HuPR: A Benchmark for Human Pose Estimation Using Millimeter Wave Radar*, WACV 2023 ([paper](https://arxiv.org/abs/2210.12564)).
