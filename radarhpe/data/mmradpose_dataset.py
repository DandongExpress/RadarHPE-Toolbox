"""mmRadPose: 60 GHz radar with motion-capture ground truth (Engel et al., IEEE Journal of Microwaves 2025).

Download and preparation: ``docs/Dataset_Preparation.md``.
"""
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from radarhpe.archs.pulse.features import spectrum
from radarhpe.utils.registry import DATASET_REGISTRY

JOINTS = (
    'hips',
    'right hip', 'right knee', 'right ankle', 'right toes', 'right toe tip',
    'left hip', 'left knee', 'left ankle', 'left toes', 'left toe tip',
    'spine', 'chest',
    'right collar', 'right shoulder', 'right elbow', 'right wrist', 'right hand tip',
    'left collar', 'left shoulder', 'left elbow', 'left wrist', 'left hand tip',
    'neck', 'head', 'head top',
)
BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5),
    (0, 6), (6, 7), (7, 8), (8, 9), (9, 10),
    (0, 11), (11, 12), (12, 23), (23, 24), (24, 25),
    (23, 13), (13, 14), (14, 15), (15, 16), (16, 17),
    (23, 18), (18, 19), (19, 20), (20, 21), (21, 22),
)
ACTIONS = (
    'T-pose', 'left arm extension', 'right arm extension', 'extension of both arms', 'bicep curls',
    'front arm rotation', 'forward bending', 'left front lunge', 'right front lunge', 'squats',
    'side leg extension', 'front leg extension',
)


@DATASET_REGISTRY.register(name='mmradpose')
class MMRadPoseDataset(Dataset):
    """Frames of the prepared dataset (``python -m radarhpe.data.prepare_mmradpose``).

    The split is by person, as for the released PULSE weights: participants 1, 2 and 12 are the test set, 3 is the
    validation set, all others are the training set. A random split of the frames would put almost identical neighbours
    into training and test, and the errors would look far too low.

    Args:
        root: folder of the prepared data.
        split: 'train', 'val', 'test' or 'all'.
        k_frames: length of the input window. It ends at the current frame; at the start of a recording the first frame
            is repeated.

    Each item is a dict with ``rad`` ``[64 range, 64 angle, 16 Doppler]`` (with a leading K for windows; the 64 angles
    are 8 azimuth x 8 elevation beams), ``pose`` ``[26, 3]`` in mm relative to the hips, ``recording`` and ``frame``.
    """

    joints, bones, num_joints = JOINTS, BONES, len(JOINTS)

    def __init__(self, root, split='train', k_frames=1, val_people=(3,), test_people=(1, 2, 12)):
        self.root, self.k_frames = Path(root), k_frames
        if not (self.root / 'info.json').is_file():
            raise FileNotFoundError(f'no prepared mmRadPose data in {self.root}, see docs/Dataset_Preparation.md')
        self.recordings = json.loads((self.root / 'info.json').read_text())['recordings']
        self.recording, self.frame, self.pose = (np.load(self.root / f'{n}.npy') for n in ('rec', 'frame', 'pose'))
        person = np.array([int(re.match(r'p(\d+)_', name).group(1)) for name in self.recordings])[self.recording]
        val, test = np.isin(person, val_people), np.isin(person, test_people)
        rows = {'train': ~val & ~test, 'val': val, 'test': test, 'all': val | ~val}
        if split not in rows:
            raise ValueError(f'split must be one of {list(rows)}')
        self.index = np.flatnonzero(rows[split])
        self._radar = None  # opened on first use, so that every worker process has its own file handle

    def __len__(self):
        return len(self.index)

    def load(self, positions, k_frames=1):
        """Range-Doppler cubes ``[N, (K,) 12 antennas, 48 range, 48 Doppler, 2]`` and poses ``[N, 26, 3]``."""
        if self._radar is None:
            self._radar = np.load(self.root / 'spec.npy', mmap_mode='r')
        rows = self.index[np.asarray(positions)]
        if k_frames > 1:
            back = np.arange(k_frames - 1, -1, -1)
            window = rows[:, None] - np.minimum(back, self.frame[rows][:, None])
        else:
            window = rows
        radar = np.stack([self._radar[r] for r in window.reshape(-1)]).reshape(*window.shape, *self._radar.shape[1:])
        return torch.from_numpy(radar), torch.from_numpy(self.pose[rows])

    @staticmethod
    def to_rad(radar):
        """Range-Doppler cubes from :meth:`load` -> ``[..., 64 range, 64 angle, 16 Doppler]``, the input of the models.

        Removes static objects, forms 8 x 8 beams, groups the Doppler bins into 16 bands and takes the logarithm.
        """
        return spectrum(radar).flatten(-2).movedim(-3, -1)

    def __getitem__(self, i):
        radar, pose = self.load([i], self.k_frames)
        row = self.index[i]
        return {
            'rad': self.to_rad(radar)[0],
            'pose': pose[0],
            'recording': self.recordings[self.recording[row]],
            'frame': int(self.frame[row]),
        }

    def range_doppler(self, i):
        """One frame for the functions of ``radarhpe.basics``: complex ``[12 antennas, 48 range, 48 Doppler]``.

        Static objects (velocity zero) are removed and a Hann window over the chirps is applied.
        """
        z = torch.view_as_complex(self.load([i])[0][0].float().contiguous()).numpy().copy()
        z[..., z.shape[-1] // 2] = 0
        return 0.5 * z - 0.25 * (np.roll(z, 1, -1) + np.roll(z, -1, -1))

    def recording_of(self, positions):
        """Number of the recording of every position."""
        return self.recording[self.index[np.asarray(positions)]]

    def pose_stats(self):
        """Mean and standard deviation of the poses of this split, in mm."""
        pose = self.pose[self.index]
        return pose.mean(0), pose.std(0) + 1e-3  # the hips are always at 0


def describe(recording):
    """'p1_an0_ac9_r0' -> 'participant 1, squats, 0 degrees to the radar'."""
    person, angle, action = map(int, re.match(r'p(\d+)_an(\d)_ac(\d+)_r\d+', recording).groups())
    return f'participant {person}, {ACTIONS[action]}, {45 * angle} degrees to the radar'


def load_sample(k_frames=1):
    """Two recordings of 60 frames (4 s) from test participants: squats, and lifting both arms.

    They are part of mmRadPose and have its licence (CC BY-SA 4.0), see ``samples/mmradpose/README.md``.
    """
    from radarhpe.utils.download_util import sample_dir
    return MMRadPoseDataset(sample_dir(), split='all', k_frames=k_frames)
