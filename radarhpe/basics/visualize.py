"""Matplotlib visualisers for heatmaps and radar point clouds."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np

from radarhpe.basics.io import power_db, to_ra_map, to_rd_map
from radarhpe.basics.physics import RadarConfig
from radarhpe.basics.pointcloud import PointCloud

PathLike = Union[str, Path]


def _require_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            'matplotlib is required for radarhpe.basics.visualize — '
            'install it with `pip install matplotlib`.'
        ) from exc
    return plt


def plot_ra_heatmap(
    heatmap: np.ndarray,
    cfg: Optional[RadarConfig] = None,
    ax=None,
    title: str = 'Range–Azimuth heatmap',
    db: bool = True,
    reduce: str = 'max',
    cmap: str = 'viridis',
    detections: Optional[np.ndarray] = None,
    save_path: Optional[PathLike] = None,
    show: bool = False,
):
    """Plot a range-azimuth map; optionally overlay CFAR peak indices."""
    plt = _require_matplotlib()
    cfg = cfg or RadarConfig()
    ra = to_ra_map(heatmap, reduce=reduce)
    img = power_db(ra) if db else ra

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.figure

    extent = [
        np.rad2deg(cfg.azimuth_axis()[0]),
        np.rad2deg(cfg.azimuth_axis()[-1]),
        cfg.range_axis()[0],
        cfg.range_axis()[-1],
    ]
    im = ax.imshow(img, origin='lower', aspect='auto', extent=extent, cmap=cmap)
    if detections is not None and len(detections):
        az = np.rad2deg(cfg.azimuth_axis()[np.clip(detections[:, 1], 0, cfg.num_azimuth_bins - 1)])
        rng = cfg.range_axis()[np.clip(detections[:, 0], 0, cfg.num_range_bins - 1)]
        ax.scatter(az, rng, s=18, c='cyan', marker='x', linewidths=1.2, label='CFAR')
        ax.legend(loc='upper right', fontsize=8)
    ax.set_xlabel('Azimuth (deg)')
    ax.set_ylabel('Range (m)')
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='dB' if db else 'mag')
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    return fig, ax


def plot_rd_heatmap(
    heatmap: np.ndarray,
    cfg: Optional[RadarConfig] = None,
    ax=None,
    title: str = 'Range–Doppler heatmap',
    db: bool = True,
    reduce: str = 'max',
    cmap: str = 'magma',
    save_path: Optional[PathLike] = None,
    show: bool = False,
):
    """Plot a range-Doppler map."""
    plt = _require_matplotlib()
    cfg = cfg or RadarConfig()
    rd = to_rd_map(heatmap, reduce=reduce)
    img = power_db(rd) if db else rd

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.figure

    extent = [
        cfg.doppler_axis()[0],
        cfg.doppler_axis()[-1],
        cfg.range_axis()[0],
        cfg.range_axis()[-1],
    ]
    im = ax.imshow(img, origin='lower', aspect='auto', extent=extent, cmap=cmap)
    ax.set_xlabel('Radial velocity (m/s)')
    ax.set_ylabel('Range (m)')
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='dB' if db else 'mag')
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    return fig, ax


def plot_pointcloud(
    cloud: PointCloud,
    ax=None,
    title: str = 'Radar point cloud',
    color_by: str = 'intensity',
    elev: float = 20.0,
    azim: float = -60.0,
    save_path: Optional[PathLike] = None,
    show: bool = False,
):
    """3-D scatter of a :class:`PointCloud`."""
    plt = _require_matplotlib()
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    created = ax is None
    if created:
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111, projection='3d')
    else:
        fig = ax.figure

    if len(cloud.xyz) == 0:
        ax.set_title(title + ' (empty)')
        return fig, ax

    if color_by == 'doppler' and np.isfinite(cloud.dopplers).any():
        c = cloud.dopplers
        limit = max(float(np.nanmax(np.abs(c))), 1e-6)
        style = dict(cmap='coolwarm', vmin=-limit, vmax=limit)  # grey: not moving
        cbar_label = 'Velocity (m/s), + away'
    else:
        c = power_db(np.sqrt(cloud.intensities)) if color_by == 'power' else cloud.intensities
        style = dict(cmap='viridis')
        cbar_label = 'Power (dB)' if color_by == 'power' else 'Intensity'

    sc = ax.scatter(
        cloud.xyz[:, 0], cloud.xyz[:, 1], cloud.xyz[:, 2],
        c=c, s=18, depthshade=False, **style,
    )
    fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.16, label=cbar_label)
    ax.set_xlabel('X forward (m)')
    ax.set_ylabel('Y left (m)')
    ax.set_zlabel('Z up (m)')
    ax.set_title(title)
    ax.view_init(elev=elev, azim=azim)
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    return fig, ax


def _to_radar_axes(pose: np.ndarray) -> np.ndarray:
    """mmRadPose joints (room axes, mm) -> x away from the radar, y left, z up, in metres, as in the point clouds."""
    pose = np.asarray(pose, dtype=np.float64) / 1000.0
    return np.stack([pose[..., 1], -pose[..., 0], pose[..., 2]], axis=-1)


def _style_pose_axes(ax, elev: float, azim: float):
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)
    ax.set_xticks((-1, 0, 1))
    ax.set_yticks((-1, 0, 1))
    ax.set_zticks((-1, -0.5, 0, 0.5, 1))
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel('X away (m)')
    ax.set_ylabel('Y left (m)')
    ax.set_zlabel('Z up (m)')
    ax.view_init(elev=elev, azim=azim)


def plot_skeleton(
    pose: np.ndarray,
    bones=None,
    ax=None,
    color: str = '#2a78d6',
    label: Optional[str] = None,
    linestyle: str = '-',
    elev: float = 12.0,
    azim: float = -160.0,
    title: Optional[str] = None,
):
    """Draw one pose ``[joints, 3]`` (mm, relative to the hips) from behind the radar. Default ``bones``: mmRadPose."""
    plt = _require_matplotlib()
    if bones is None:
        from radarhpe.data.mmradpose_dataset import BONES as bones
    if ax is None:
        ax = plt.figure(figsize=(5, 5)).add_subplot(111, projection='3d')
    xyz = _to_radar_axes(pose)
    for i, (a, b) in enumerate(bones):
        ax.plot(*xyz[[a, b]].T, color=color, lw=2, ls=linestyle, label=label if i == 0 else None)
    ax.scatter(*xyz.T, color=color, s=8, depthshade=False)
    _style_pose_axes(ax, elev, azim)
    if title:
        ax.set_title(title)
    if label:
        ax.legend(loc='upper left', fontsize=8)
    return ax.figure, ax


def animate_poses(
    pred: np.ndarray,
    true: Optional[np.ndarray] = None,
    save_path: Optional[PathLike] = None,
    fps: int = 15,
    bones=None,
    title: str = '',
):
    """Animation of poses ``[T, joints, 3]``; the true motion is drawn as a dashed grey skeleton.

    Returns the Matplotlib animation, or writes a GIF if ``save_path`` is given.
    """
    plt = _require_matplotlib()
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig = plt.figure(figsize=(4.5, 4.5))
    ax = fig.add_subplot(111, projection='3d')

    def draw(t):
        ax.clear()
        if true is not None:
            plot_skeleton(true[t], bones, ax, color='#8a8984', label='motion capture', linestyle='--')
        plot_skeleton(pred[t], bones, ax, label='predicted from radar')
        ax.set_title(f'{title}  {t / fps:.1f} s', fontsize=10)

    animation = FuncAnimation(fig, draw, frames=len(pred), interval=1000 / fps)
    if save_path is None:
        return animation
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    animation.save(str(save_path), writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
    return Path(save_path)


def plot_radar_frame(
    rd: np.ndarray,
    cfg: RadarConfig,
    cloud: Optional[PointCloud] = None,
    pose: Optional[np.ndarray] = None,
    cfar: Optional[np.ndarray] = None,
    save_path: Optional[PathLike] = None,
):
    """One mmRadPose frame: range-velocity map, range-azimuth map, point cloud and true pose, both seen from the radar.

    Args:
        rd: complex ``[12, range, Doppler]``, e.g. ``dataset.range_doppler(i)``.
        cloud: point cloud, e.g. from ``detect_points``.
        pose: true pose ``[26, 3]`` in mm.
        cfar: detected cells ``[N, 2]`` (range, Doppler) to mark, e.g. ``cloud.indices``.
    """
    plt = _require_matplotlib()
    from radarhpe.basics.processing import beamform
    cube = np.abs(beamform(rd, cfg)) ** 2
    maps = (
        (np.sqrt((np.abs(rd) ** 2).mean(0)), cfg.doppler_axis(), 'Velocity (m/s), + away', 'Range and velocity'),
        (np.sqrt(cube.mean(axis=(0, 3)))[:, ::-1], -np.rad2deg(cfg.azimuth_axis())[::-1], 'Azimuth (deg), + right',
         'Range and azimuth'),
    )
    fig, axes = plt.subplots(1, 4 if pose is not None else 3, figsize=(17 if pose is not None else 13, 3.8))
    ranges = cfg.range_axis()
    for ax, (image, x, label, title) in zip(axes, maps):
        im = ax.imshow(power_db(image, -30), origin='lower', aspect='auto', cmap='viridis',
                       extent=[x[0], x[-1], ranges[0], ranges[-1]])
        fig.colorbar(im, ax=ax, label='Power (dB)')
        ax.set_xlabel(label)
        ax.set_ylabel('Range (m)')
        ax.set_title(title)
    if cfar is not None and len(cfar):
        axes[0].scatter(cfg.doppler_axis()[cfar[:, 1]], ranges[cfar[:, 0]], s=14, facecolors='none', edgecolors='white',
                        linewidths=0.8, label='CFAR detections')
        axes[0].legend(loc='upper right', fontsize=8)
    if cloud is not None:
        limit = max(float(np.abs(cloud.dopplers).max()), 1e-6) if len(cloud.dopplers) else 1.0
        points = axes[2].scatter(-cloud.xyz[:, 1], cloud.xyz[:, 2], c=cloud.dopplers, cmap='coolwarm', vmin=-limit,
                                 vmax=limit, s=22, edgecolors='#52514e', linewidths=0.3)
        fig.colorbar(points, ax=axes[2], label='Velocity (m/s), + away')
    axes[2].set_title('Point cloud, seen from the radar')
    if pose is not None:
        from radarhpe.data.mmradpose_dataset import BONES
        xyz = _to_radar_axes(pose)
        for a, b in BONES:
            axes[3].plot(-xyz[[a, b], 1], xyz[[a, b], 2], color='#2a78d6', lw=2)
        axes[3].set_title('Motion capture, seen from the radar')
    for ax in axes[2:]:
        ax.set(xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), aspect='equal', xlabel='Right (m)', ylabel='Up (m)')
        ax.grid(color='#e1e0d9', lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=110, bbox_inches='tight')
    return fig


def plot_hupr_overview(
    hori: np.ndarray,
    vert: Optional[np.ndarray] = None,
    cloud: Optional[PointCloud] = None,
    cfg: Optional[RadarConfig] = None,
    save_path: Optional[PathLike] = None,
    show: bool = False,
):
    """One-page overview: hori RA, vert RA (optional), RD, and point cloud."""
    plt = _require_matplotlib()
    cfg = cfg or RadarConfig()
    ncols = 3 if cloud is not None else 2
    fig = plt.figure(figsize=(4.2 * ncols, 4))

    ax0 = fig.add_subplot(1, ncols, 1)
    plot_ra_heatmap(hori, cfg=cfg, ax=ax0, title='Horizontal RA',
                    detections=None if cloud is None else cloud.indices)

    ax1 = fig.add_subplot(1, ncols, 2)
    if vert is not None:
        plot_ra_heatmap(vert, cfg=cfg, ax=ax1, title='Vertical RA')
    else:
        plot_rd_heatmap(hori, cfg=cfg, ax=ax1, title='Range–Doppler')

    if cloud is not None:
        ax2 = fig.add_subplot(1, ncols, 3, projection='3d')
        plot_pointcloud(cloud, ax=ax2, title='CFAR point cloud')

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    return fig
