# Add your own model, dataset or metric

The toolbox finds new parts by itself: put a file into the right folder and give the class or function a name with `register`. No other file has to be changed.

## A model

1. Create `radarhpe/archs/<name>_arch.py`.
2. Derive a class from `BaseRadarHPEModel` and write `forward`. A complete example is in [step 7 of the tutorial](Tutorials.md#step-7-write-your-own-model).

| Class attribute | Meaning | Default |
|---|---|---|
| `num_joints` | number of output joints | 17 |
| `k_frames` | number of frames in the input window | 1 |
| `paper`, `datasets`, `metrics` | information for `model_info()` | |

These methods work without further code and can be replaced:

| Method | What it does |
|---|---|
| `predict_sequence(rad)` | poses for a whole recording; replace it if your model uses its previous output |
| `load_checkpoint(checkpoint)` | loads a dictionary from `torch.load` |
| `to_rad(radar)` | optional; own radar processing, used instead of that of the dataset. `agile_arch.py` shows how |
| `set_pose_stats(mean, std)` | optional; `train.py` calls it with the mean and standard deviation of the training poses |

To publish weights, add an entry with address and SHA-256 to `radarhpe/default_model_configs.yml`. Then `create_model('<name>', pretrained=True)` downloads them.

You can also keep them in your own Hugging Face repository. Add a `config.json` that names the files, the first one is the default:

```json
{"checkpoints": {"my_model": ["my_model_seed0.pth", "my_model_seed1.pth"]}}
```

Then everybody can load them with `create_model('my_model', pretrained='<user>/<repository>')`.

## A dataset

Create `radarhpe/data/<name>_dataset.py`. For files in one of the [standard layouts](Dataset_Preparation.md#layouts-for-your-own-data) this is enough:

```python
from radarhpe.data.base_radar_dataset import BaseRadarPoseDataset
from radarhpe.utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register(name='my_dataset')
class MyDataset(BaseRadarPoseDataset):
    dataset_name = 'My dataset'
```

Otherwise write a normal PyTorch dataset with the arguments `root` and `split` whose items are dictionaries with `rad` and `pose`. Two optional additions:

- `recording_of(positions)` returns the number of the recording for every position, so that velocities are never computed across two recordings.
- `load(positions, k_frames)` and `to_rad(radar)` load whole batches and finish the processing on the GPU. `MMRadPoseDataset` shows how.

## A metric

Add a function to `radarhpe/metrics/pose_metrics.py`:

```python
@METRIC_REGISTRY.register(name='my_metric')
def my_metric(pred, gt):
    """pred and gt: [..., joints, 3] in mm."""
    return (pred - gt).abs().mean()
```

It is then available as `radarhpe.create_metric('my_metric')`.

## Before a pull request

```bash
pip install -e ".[dev]"
flake8 radarhpe
pytest
```

- Add a small test to `tests/` that needs no download of a dataset.
- Describe the model in [Models](ModelCard.md) or the dataset in [Datasets](Dataset_Preparation.md).
- If you copy code from another project, keep its licence header and add it to `NOTICE`.
- For a larger change, please open an issue first.
