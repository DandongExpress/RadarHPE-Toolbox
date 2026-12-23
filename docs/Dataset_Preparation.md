# Datasets

| Dataset | `create_dataset` | In the toolbox |
|---|---|---|
| [mmRadPose](#mmradpose) | `'mmradpose'` | sample included, preparation script, split, released PULSE and Agile weights |
| [HuPR](#hupr) | `'hupr'` | heatmap tools and plots; training data after your own conversion |
| [XRF55](#xrf55-and-mmvr) | `'xrf55'` | after your own conversion |
| [MMVR](#xrf55-and-mmvr) | `'mmvr'` | after your own conversion |

Start with mmRadPose. Except for its small sample, the toolbox contains no data: download each dataset from its authors and follow its licence.

---

## mmRadPose

12 people, 12 exercises, three orientations to the radar (0°, 45°, 90°), 26 joints from motion capture. Radar: TI IWR6843AOP, 60 GHz. Licence: CC BY-SA 4.0.

[Dataset](https://zenodo.org/records/14738837) · [Paper](https://doi.org/10.1109/JMW.2025.3535525)

**Sample.** `radarhpe.load_sample()` returns 120 frames without any download of the dataset, see [`samples/mmradpose`](../samples/mmradpose/README.md).

**Full dataset.** Download `mmRadPose_rawdata.tar` (71 GB), then:

```bash
mkdir -p data
tar -xf mmRadPose_rawdata.tar -C data/
python -m radarhpe.data.prepare_mmradpose --data data/mmRadPose_rawdata --out data/mmradpose_prepared
```

The preparation reads the raw files once and writes 22 GB. It takes about 15 minutes. You need 71 GB for the unpacked files, and an SSD is recommended. Data prepared with the PULSE repository have the same format and can be used directly.

```python
import radarhpe

train = radarhpe.create_dataset('mmradpose', root='data/mmradpose_prepared', split='train')
item = train[0]
item['rad']     # [64 range, 64 angle, 16 Doppler], the 64 angles are 8 azimuth x 8 elevation beams
item['pose']    # [26, 3] in mm, relative to the hips
```

With `k_frames=9`, `rad` gets a leading axis with the last nine frames.

**Split.** By person: participants 1, 2 and 12 for testing, 3 for validation, the other eight for training. It is the split of the released PULSE and Agile weights. If you change it (`test_people`, `val_people`), these weights have seen some of your test people.

**Axes of the joints.** Room coordinates: $x$ to the right (seen from the radar), $y$ away from the radar, $z$ up. The names of the joints and the bones are `JOINTS` and `BONES` in [`radarhpe/data/mmradpose_dataset.py`](../radarhpe/data/mmradpose_dataset.py).

---

## HuPR

Two TI IWR1843BOOST radars, one horizontal and one vertical. Licence and access: request the data on [Hugging Face](https://huggingface.co/datasets/nirajpkini/HuPR); code in the [HuPR repository](https://github.com/robert80203/HuPR-A-Benchmark-for-Human-Pose-Estimation-Using-Millimeter-Wave-Radar).

After the preprocessing of that repository, the files are heatmaps:

```
data/HuPR/
├── single_1/
│   ├── hori/000000000.npy   # complex, (16 Doppler, 64 range, 64 azimuth, 8 elevation)
│   └── vert/000000000.npy
├── single_2/
└── hrnet_annot_{train,val,test}.json
```

Look at them with the demos, see [HuPR heatmaps](MmWave_Fundamentals.md#8-hupr-heatmaps). To train a model, convert them with `radarhpe.basics.to_rad_magnitude` and save them in one of the layouts below. The published labels are 2D keypoints, so 3D joints have to come from another source.

---

## XRF55 and MMVR

- **XRF55**: [repository](https://github.com/aiotgroup/XRF55-repo) with download links; range-angle and range-Doppler maps.
- **MMVR**: [paper](https://arxiv.org/abs/2406.10708) with links to the data; heatmaps from two views.

There is no conversion script for them yet. Save your converted data in one of the layouts below.

---

## Layouts for your own data

`create_dataset('hupr' | 'xrf55' | 'mmvr', root=..., split=...)` reads three layouts and recognises them by itself:

```
<root>/train.npz                    # rad [N, 64, 64, 16] and joints [N, J, 3]

<root>/train/seq_0000/rad.npy       # [T, 64, 64, 16], one folder per recording
<root>/train/seq_0000/pose.npy      # [T, J, 3]

<root>/train/rad/000000.npy         # [64, 64, 16]
<root>/train/pose/000000.npy        # [J, 3], same file names
```

The axes of `rad` are range, angle, Doppler. Joints are in mm, relative to the hips. Complex values are converted to their magnitude. `val` and `test` look the same.

These layouts do not mark where a recording starts, so `radarhpe.evaluate` treats a split as one sequence. For correct velocity metrics, add a method `recording_of(positions)` to your dataset class, as in `MMRadPoseDataset`.
