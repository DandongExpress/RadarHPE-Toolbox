"""Download released weights and the small data sample."""
import hashlib
import json
import os
from pathlib import Path
from typing import Union

import yaml

CACHE_DIR = Path(os.environ.get('RADARHPE_CACHE_DIR', Path.home() / '.cache' / 'radarhpe'))
PACKAGE_DIR = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, path: Path, checksum: str) -> Path:
    """Return ``path``; download it first if it is missing."""
    path = Path(path)
    if not path.is_file():
        import torch
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f'downloading {path.name}', flush=True)
        try:
            torch.hub.download_url_to_file(url, str(path), hash_prefix=checksum, progress=False)
        except OSError as error:
            raise OSError(f'could not download {url} ({error}). Download it by hand and save it as {path}') from error
    elif sha256(path) != checksum:
        raise RuntimeError(f'{path} is damaged. Delete it and try again.')
    return path


def model_registry() -> dict:
    """``radarhpe/default_model_configs.yml``: released weights, papers and repositories of the models."""
    with open(PACKAGE_DIR / 'default_model_configs.yml', encoding='utf-8') as f:
        return yaml.safe_load(f)


def saved_options(source: Union[str, Path]) -> dict:
    """Model options stored in a checkpoint of ``train.py``; empty for all other weights."""
    if not Path(source).is_file() or str(source).endswith('.npz'):
        return {}
    import torch
    checkpoint = torch.load(source, map_location='cpu', weights_only=True)
    model = checkpoint.get('model') if 'state_dict' in checkpoint else None
    return (model or {}).get('options') or {}


def resolve_weights(model: str, source: Union[bool, str, Path]) -> Path:
    """Local path of the weights described by ``source``, see ``BaseRadarHPEModel.load_pretrained``."""
    if source is not True and Path(source).is_file():
        return Path(source)
    released = model_registry().get(model, {}).get('checkpoints') or {}
    if source is True:
        if not released:
            raise ValueError(f"there are no released weights for '{model}'; give the path of a checkpoint")
        source = next(iter(released))
    if source in released:
        entry = released[source]
        return download(entry['url'], CACHE_DIR / 'weights' / entry['url'].rsplit('/', 1)[1], entry['sha256'])
    source = str(source)
    if source.count('/') != 1 or source.endswith(('.pt', '.pth', '.npz')):
        names = ', '.join(released) or 'none'
        raise FileNotFoundError(f"no file '{source}'. Released weights of '{model}': {names}")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise ImportError('downloads from Hugging Face need `pip install huggingface_hub`') from error

    def fetch(name):
        return Path(hf_hub_download(repo_id=source, filename=name, cache_dir=str(CACHE_DIR / 'huggingface')))

    # config.json: {"checkpoints": {"<model of the toolbox>": ["<file>", ...]}}
    files = json.loads(fetch('config.json').read_text(encoding='utf-8')).get('checkpoints', {})
    if model not in files:
        names = ', '.join(files) or 'no model of the toolbox'
        raise ValueError(f"{source} has no weights for '{model}', only for: {names}")
    return fetch(files[model][0])


SAMPLE_URL = 'https://raw.githubusercontent.com/DandongExpress/RadarHPE-Toolbox/main/samples/mmradpose'
SAMPLE_FILES = {
    'spec.npy': '288aba6478fa615ae8600fe5867a918264e32c22875747f27872e00e8c571557',
    'pose.npy': 'ef4d575b8bf6958273f663d38d241340d144b119e4093f3306121f953c3eafb9',
    'rec.npy': '216ffbd447388399a5481d193ad6e50ee19095131a897740f34610037f9fed0b',
    'frame.npy': '169f804c512edd666b77ae578bb675b826740b9828329ee454c1705d502ffa06',
    'info.json': '79cd5a67b8469c8404d6dd762c5cb38de06d33b4947c53df9daf5cb24fbdfcbd',
    'adc_frame.npy': 'fa7b7c3e1a9a9ac7f232798153c6a229045c7b472020ad03d210228b9d668330',
}


def sample_dir() -> Path:
    """Folder of the mmRadPose sample: the one of the cloned repository, otherwise a download (13 MB)."""
    local = PACKAGE_DIR.parent / 'samples' / 'mmradpose'
    if all((local / name).is_file() for name in SAMPLE_FILES):
        return local
    for name, checksum in SAMPLE_FILES.items():
        download(f'{SAMPLE_URL}/{name}', CACHE_DIR / 'samples' / 'mmradpose' / name, checksum)
    return CACHE_DIR / 'samples' / 'mmradpose'
