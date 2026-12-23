"""Pose metrics. Joints are tensors ``[..., joints, 3]`` in millimetres; sequences are ``[..., T, joints, 3]``."""
import torch

from radarhpe.utils.registry import METRIC_REGISTRY


@METRIC_REGISTRY.register(name='mpjpe')
def mpjpe(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Mean per-joint position error: average distance between predicted and true joints."""
    return torch.norm(pred - gt, dim=-1).mean()


@METRIC_REGISTRY.register(name='pa_mpjpe')
def pa_mpjpe(pred: torch.Tensor, gt: torch.Tensor, scale: bool = False) -> torch.Tensor:
    """MPJPE after moving every predicted pose onto the true one (Procrustes alignment).

    The alignment is rigid (rotation and translation), as in the PULSE paper. With ``scale=True`` the size of the
    pose is adapted too, as in some other papers; those errors are lower and must not be compared with rigid ones.
    """
    joints = gt.shape[-2]
    p, g = pred.reshape(-1, joints, 3).double(), gt.reshape(-1, joints, 3).double()
    mean = g.mean(1, keepdim=True)
    p, g = p - p.mean(1, keepdim=True), g - mean
    u, s, vt = torch.linalg.svd(p.transpose(1, 2) @ g)
    sign = torch.ones_like(s)
    sign[:, -1] = torch.sign(torch.linalg.det(u @ vt))  # a rotation, never a mirror image
    aligned = p @ (u * sign[:, None]) @ vt
    if scale:
        aligned = aligned * ((s * sign).sum(1) / p.pow(2).sum((1, 2)).clamp(min=1e-12))[:, None, None]
    return mpjpe(aligned, g).to(pred.dtype)


@METRIC_REGISTRY.register(name='mpjve')
def mpjve(pred_seq: torch.Tensor, gt_seq: torch.Tensor) -> torch.Tensor:
    """Mean per-joint velocity error: MPJPE of the movement from frame to frame. High for jittery predictions."""
    return mpjpe(pred_seq.diff(dim=-3), gt_seq.diff(dim=-3))


@METRIC_REGISTRY.register(name='akv')
def akv(pred_seq: torch.Tensor, gt_seq: torch.Tensor = None) -> torch.Tensor:
    """Average keypoint velocity: mean speed of the predicted joints (the true poses are not used).

    Neither high nor low is good in itself: jitter raises it, a frozen pose has 0. Compare it with the value of the true
    motion, ``akv(gt_seq)``, and read it together with MPJPE.
    """
    return torch.norm(pred_seq.diff(dim=-3), dim=-1).mean()
