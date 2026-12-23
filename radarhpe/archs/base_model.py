"""Common interface of all models: a RAD tensor in, 3D joints in millimetres out."""
from pathlib import Path
from typing import ClassVar, Tuple, Union

import torch
import torch.nn as nn


class BaseRadarHPEModel(nn.Module):
    """Subclasses implement ``forward`` and set the class attributes below."""

    #: Name under which the model is registered; filled in by ``radarhpe.create_model``.
    name: str = ''
    #: Citation of the paper.
    paper: ClassVar[str] = ''
    #: Datasets with released weights or a ready training configuration.
    datasets: ClassVar[Tuple[str, ...]] = ()
    #: Metrics reported in the paper.
    metrics: ClassVar[Tuple[str, ...]] = ('MPJPE', 'PA-MPJPE')
    #: Number of output joints.
    num_joints: int = 17
    #: Number of radar frames the model sees at once. The last one is the current frame.
    k_frames: int = 1

    def forward(self, rad: torch.Tensor) -> torch.Tensor:
        """``[B, range, angle, Doppler]``, or ``[B, K, range, angle, Doppler]`` for windows, -> ``[B, joints, 3]``."""
        raise NotImplementedError(f'{type(self).__name__} must implement forward()')

    @torch.no_grad()
    def predict(self, rad: torch.Tensor) -> torch.Tensor:
        """``forward`` in evaluation mode without gradients."""
        was_training = self.training
        self.eval()
        try:
            return self(rad)
        finally:
            self.train(was_training)

    def windows(self, rad: torch.Tensor, batch_size: int = 64):
        """Batches of model inputs for consecutive frames ``[T, range, angle, Doppler]``.

        A window ends at the current frame. At the start of a recording, the first frame is repeated.
        """
        for start in range(0, len(rad), batch_size):
            now = torch.arange(start, min(start + batch_size, len(rad)), device=rad.device)
            if self.k_frames == 1:
                yield rad[now]
            else:
                back = torch.arange(self.k_frames - 1, -1, -1, device=rad.device)
                yield rad[(now[:, None] - back).clamp(min=0)]

    def predict_sequence(self, rad: torch.Tensor, batch_size: int = 64) -> torch.Tensor:
        """Poses ``[T, joints, 3]`` of one recording, from its consecutive frames ``[T, range, angle, Doppler]``."""
        return torch.cat([self.predict(w) for w in self.windows(rad, batch_size)])

    def load_pretrained(self, source: Union[bool, str, Path] = True) -> None:
        """Load weights.

        Args:
            source: True for the released weights, the name of one of several released files (``docs/ModelCard.md``), a
                local file, or a Hugging Face repository such as ``shuntian-zheng/PULSE-mmWave-HPE``.
        """
        from radarhpe.utils.download_util import resolve_weights
        path = resolve_weights(self.name, source)
        self.load_checkpoint(torch.load(path, map_location='cpu', weights_only=True))

    def load_checkpoint(self, checkpoint: dict) -> None:
        self.load_state_dict(checkpoint.get('state_dict', checkpoint))

    @classmethod
    def model_info(cls) -> dict:
        return {key: getattr(cls, key) for key in ('paper', 'datasets', 'metrics', 'num_joints', 'k_frames')}
