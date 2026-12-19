"""3D articulated hand-landmark simulator for synthetic vision training and temporal testing.

Generates anatomically grounded 21-point MediaPipe-topology hand landmarks in camera
image coordinates ``(x, y, z)`` for:
- Static classes: ``NONE`` (driving grip, relaxed, ambiguous), ``OPEN_PALM``,
  ``CLOSED_FIST``, ``THUMBS_UP``, ``PEACE_SIGN``.
- Dynamic trajectories: ``SWIRL`` (CW/CCW full circular hand motion) as well as
  partial arcs, steering oscillations, and tracking dropouts for false-positive testing.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from shared.config import STATIC_GESTURES
from shared.messages import HandLandmarkFrameMessage


def _rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


@dataclass(frozen=True)
class HandPoseParams:
    """Articulated joint angles (radians) and 3D hand orientation for one pose."""

    # (mcp_flex, pip_flex, dip_flex, abduction) for index, middle, ring, pinky
    index: tuple[float, float, float, float]
    middle: tuple[float, float, float, float]
    ring: tuple[float, float, float, float]
    pinky: tuple[float, float, float, float]
    # (cmc_abd, mcp_flex, ip_flex, palm_cross) for thumb
    thumb: tuple[float, float, float, float]
    # 3D hand orientation in camera frame (radians)
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0


def _build_finger_chain(
    mcp_pos: np.ndarray,
    lengths: tuple[float, float, float],
    angles: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build PIP, DIP, TIP 3D positions from MCP base using cumulative flexion + abduction."""
    mcp_flex, pip_flex, dip_flex, abd = angles
    # Base direction points upward (-Y) with lateral splay (abd around Z)
    base_dir = np.array([np.sin(abd), -np.cos(abd), 0.0], dtype=np.float64)

    # Flexion rotates -Y toward -Z (palm side) and then +Y (curled into palm)
    d1 = _rot_x(mcp_flex) @ base_dir
    pip = mcp_pos + lengths[0] * d1

    d2 = _rot_x(mcp_flex + pip_flex) @ base_dir
    dip = pip + lengths[1] * d2

    d3 = _rot_x(mcp_flex + pip_flex + dip_flex) @ base_dir
    tip = dip + lengths[2] * d3
    return pip, dip, tip


def synthesize_hand_landmarks(
    pose: HandPoseParams,
    handedness: str = "Right",
    center_xy: tuple[float, float] = (0.5, 0.62),
    palm_scale_img: float = 0.14,
    bone_scale: np.ndarray | None = None,
    noise_std: float = 0.003,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize a ``(21, 3)`` MediaPipe-topology hand landmark array in image coordinates."""
    if rng is None:
        rng = np.random.default_rng(0)

    b_scale = np.ones(5, dtype=np.float64) if bone_scale is None else bone_scale

    pts = np.zeros((21, 3), dtype=np.float64)
    pts[0] = [0.0, 0.0, 0.0]  # WRIST
    pts[1] = [-0.26, -0.22, -0.04]  # THUMB_CMC
    pts[5] = [-0.36, -0.95, 0.0]  # INDEX_MCP
    pts[9] = [-0.08, -1.02, 0.0]  # MIDDLE_MCP
    pts[13] = [0.20, -0.96, 0.0]  # RING_MCP
    pts[17] = [0.46, -0.84, 0.0]  # PINKY_MCP

    # Finger bone lengths (normalized to palm width ~ 1.0)
    pts[6], pts[7], pts[8] = _build_finger_chain(
        pts[5], (0.46 * b_scale[1], 0.30 * b_scale[1], 0.22 * b_scale[1]), pose.index
    )
    pts[10], pts[11], pts[12] = _build_finger_chain(
        pts[9], (0.52 * b_scale[2], 0.34 * b_scale[2], 0.24 * b_scale[2]), pose.middle
    )
    pts[14], pts[15], pts[16] = _build_finger_chain(
        pts[13], (0.48 * b_scale[3], 0.31 * b_scale[3], 0.22 * b_scale[3]), pose.ring
    )
    pts[18], pts[19], pts[20] = _build_finger_chain(
        pts[17], (0.38 * b_scale[4], 0.24 * b_scale[4], 0.19 * b_scale[4]), pose.pinky
    )

    # Thumb kinematics: starts from CMC pointing outward (-X) and upward (-Y)
    cmc_abd, t_mcp_flex, t_ip_flex, palm_cross = pose.thumb
    t_dir0 = np.array([-np.sin(cmc_abd), -np.cos(cmc_abd), -0.12], dtype=np.float64)
    t_dir0 /= np.linalg.norm(t_dir0)
    pts[2] = pts[1] + 0.34 * b_scale[0] * t_dir0

    # Thumb flexion bends across the palm (+X and -Z)
    cross_rot = _rot_y(-palm_cross) @ _rot_x(t_mcp_flex)
    t_dir1 = cross_rot @ t_dir0
    pts[3] = pts[2] + 0.30 * b_scale[0] * t_dir1

    t_dir2 = _rot_y(-palm_cross * 1.2) @ _rot_x(t_mcp_flex + t_ip_flex) @ t_dir0
    pts[4] = pts[3] + 0.26 * b_scale[0] * t_dir2

    # Apply 3D hand orientation
    rot = _rot_z(pose.roll) @ _rot_y(pose.yaw) @ _rot_x(pose.pitch)
    pts = pts @ rot.T

    # Mirror X for Left hand in camera coordinates
    if handedness == "Left":
        pts[:, 0] *= -1.0

    # Scale to camera image coordinates and translate wrist/palm center
    pts_img = pts * palm_scale_img
    pts_img[:, 0] += center_xy[0]
    pts_img[:, 1] += center_xy[1]

    if noise_std > 0.0:
        pts_img += rng.normal(0.0, noise_std, size=pts_img.shape)

    return pts_img.astype(np.float32)


def sample_pose_params(label: str, rng: np.random.Generator, handedness: str = "Right") -> HandPoseParams:
    """Sample realistic articulated joint angles and 3D orientation for a static gesture class."""
    deg = np.deg2rad
    if label == "OPEN_PALM":
        return HandPoseParams(
            index=(deg(rng.uniform(0, 14)), deg(rng.uniform(0, 14)), deg(rng.uniform(0, 10)), deg(rng.uniform(-18, -6))),
            middle=(deg(rng.uniform(0, 12)), deg(rng.uniform(0, 12)), deg(rng.uniform(0, 10)), deg(rng.uniform(-4, 4))),
            ring=(deg(rng.uniform(0, 14)), deg(rng.uniform(0, 14)), deg(rng.uniform(0, 10)), deg(rng.uniform(5, 15))),
            pinky=(deg(rng.uniform(0, 16)), deg(rng.uniform(0, 16)), deg(rng.uniform(0, 12)), deg(rng.uniform(14, 28))),
            thumb=(deg(rng.uniform(38, 62)), deg(rng.uniform(0, 14)), deg(rng.uniform(0, 12)), deg(rng.uniform(-5, 10))),
            pitch=deg(rng.uniform(-22, 22)),
            yaw=deg(rng.uniform(-28, 28)),
            roll=deg(rng.uniform(-25, 25)),
        )

    if label == "CLOSED_FIST":
        return HandPoseParams(
            index=(deg(rng.uniform(82, 105)), deg(rng.uniform(92, 115)), deg(rng.uniform(55, 85)), deg(rng.uniform(-4, 4))),
            middle=(deg(rng.uniform(85, 108)), deg(rng.uniform(95, 118)), deg(rng.uniform(55, 85)), deg(rng.uniform(-3, 3))),
            ring=(deg(rng.uniform(85, 108)), deg(rng.uniform(95, 118)), deg(rng.uniform(55, 85)), deg(rng.uniform(-2, 4))),
            pinky=(deg(rng.uniform(82, 105)), deg(rng.uniform(90, 115)), deg(rng.uniform(55, 85)), deg(rng.uniform(0, 6))),
            thumb=(deg(rng.uniform(18, 38)), deg(rng.uniform(35, 65)), deg(rng.uniform(30, 60)), deg(rng.uniform(45, 80))),
            pitch=deg(rng.uniform(-25, 25)),
            yaw=deg(rng.uniform(-30, 30)),
            roll=deg(rng.uniform(-28, 28)),
        )

    if label == "THUMBS_UP":
        # Hand rotated sideways so thumb points upward (-Y in image)
        # For Right hand, thumb is on -X, so rotating +75..+105 deg around Z points thumb UP (-Y)!
        # Wait: R_z(+90) maps [-1, 0, 0] -> [0, -1, 0] (UP!).
        # Note: handedness mirroring happens after 3D rotation, so roll=+85 works identically for Left & Right!
        return HandPoseParams(
            index=(deg(rng.uniform(82, 105)), deg(rng.uniform(92, 115)), deg(rng.uniform(55, 85)), deg(rng.uniform(-3, 3))),
            middle=(deg(rng.uniform(85, 108)), deg(rng.uniform(95, 118)), deg(rng.uniform(55, 85)), deg(rng.uniform(-3, 3))),
            ring=(deg(rng.uniform(85, 108)), deg(rng.uniform(95, 118)), deg(rng.uniform(55, 85)), deg(rng.uniform(-3, 3))),
            pinky=(deg(rng.uniform(82, 105)), deg(rng.uniform(90, 115)), deg(rng.uniform(55, 85)), deg(rng.uniform(0, 5))),
            thumb=(deg(rng.uniform(55, 82)), deg(rng.uniform(0, 12)), deg(rng.uniform(0, 12)), deg(rng.uniform(-10, 10))),
            pitch=deg(rng.uniform(-20, 20)),
            yaw=deg(rng.uniform(-45, 45)),
            roll=deg(rng.uniform(62, 112)),
        )

    if label == "PEACE_SIGN":
        return HandPoseParams(
            index=(deg(rng.uniform(0, 14)), deg(rng.uniform(0, 14)), deg(rng.uniform(0, 10)), deg(rng.uniform(-22, -10))),
            middle=(deg(rng.uniform(0, 14)), deg(rng.uniform(0, 14)), deg(rng.uniform(0, 10)), deg(rng.uniform(8, 20))),
            ring=(deg(rng.uniform(82, 105)), deg(rng.uniform(92, 115)), deg(rng.uniform(55, 85)), deg(rng.uniform(-2, 4))),
            pinky=(deg(rng.uniform(82, 105)), deg(rng.uniform(90, 115)), deg(rng.uniform(55, 85)), deg(rng.uniform(0, 6))),
            thumb=(deg(rng.uniform(15, 35)), deg(rng.uniform(35, 65)), deg(rng.uniform(30, 60)), deg(rng.uniform(45, 78))),
            pitch=deg(rng.uniform(-22, 22)),
            yaw=deg(rng.uniform(-28, 28)),
            roll=deg(rng.uniform(-25, 25)),
        )

    if label == "NONE":
        submode = rng.choice(["driving_grip", "relaxed", "pointing_or_partial"], p=[0.55, 0.25, 0.20])
        if submode == "driving_grip":
            # Two-handed landscape phone grip: fingers semi-curled around phone edge, steering roll
            return HandPoseParams(
                index=(deg(rng.uniform(35, 68)), deg(rng.uniform(45, 80)), deg(rng.uniform(25, 55)), deg(rng.uniform(-6, 4))),
                middle=(deg(rng.uniform(38, 70)), deg(rng.uniform(48, 82)), deg(rng.uniform(25, 55)), deg(rng.uniform(-4, 4))),
                ring=(deg(rng.uniform(40, 72)), deg(rng.uniform(50, 85)), deg(rng.uniform(25, 55)), deg(rng.uniform(-2, 6))),
                pinky=(deg(rng.uniform(38, 70)), deg(rng.uniform(45, 80)), deg(rng.uniform(25, 55)), deg(rng.uniform(2, 10))),
                thumb=(deg(rng.uniform(22, 48)), deg(rng.uniform(18, 45)), deg(rng.uniform(15, 40)), deg(rng.uniform(15, 45))),
                pitch=deg(rng.uniform(-30, 30)),
                yaw=deg(rng.uniform(-35, 35)),
                roll=deg(rng.uniform(-45, 45)),
            )
        if submode == "relaxed":
            return HandPoseParams(
                index=(deg(rng.uniform(22, 48)), deg(rng.uniform(25, 55)), deg(rng.uniform(15, 35)), deg(rng.uniform(-8, 2))),
                middle=(deg(rng.uniform(24, 50)), deg(rng.uniform(28, 58)), deg(rng.uniform(15, 35)), deg(rng.uniform(-4, 4))),
                ring=(deg(rng.uniform(28, 55)), deg(rng.uniform(32, 62)), deg(rng.uniform(18, 40)), deg(rng.uniform(0, 8))),
                pinky=(deg(rng.uniform(30, 58)), deg(rng.uniform(35, 65)), deg(rng.uniform(18, 40)), deg(rng.uniform(4, 14))),
                thumb=(deg(rng.uniform(25, 45)), deg(rng.uniform(15, 35)), deg(rng.uniform(10, 30)), deg(rng.uniform(10, 35))),
                pitch=deg(rng.uniform(-25, 25)),
                yaw=deg(rng.uniform(-30, 30)),
                roll=deg(rng.uniform(-30, 30)),
            )
        # Ambiguous / partial poses (e.g. index pointing only, or 3 fingers up, or thumb sideways)
        variant = rng.choice(["index_point", "three_fingers", "side_fist"])
        if variant == "index_point":
            return HandPoseParams(
                index=(deg(rng.uniform(0, 15)), deg(rng.uniform(0, 15)), deg(rng.uniform(0, 10)), deg(rng.uniform(-8, 4))),
                middle=(deg(rng.uniform(80, 105)), deg(rng.uniform(90, 115)), deg(rng.uniform(55, 85)), deg(rng.uniform(-3, 3))),
                ring=(deg(rng.uniform(82, 105)), deg(rng.uniform(92, 115)), deg(rng.uniform(55, 85)), deg(rng.uniform(-2, 4))),
                pinky=(deg(rng.uniform(82, 105)), deg(rng.uniform(90, 115)), deg(rng.uniform(55, 85)), deg(rng.uniform(0, 6))),
                thumb=(deg(rng.uniform(20, 40)), deg(rng.uniform(30, 55)), deg(rng.uniform(25, 50)), deg(rng.uniform(35, 65))),
                pitch=deg(rng.uniform(-20, 20)),
                yaw=deg(rng.uniform(-25, 25)),
                roll=deg(rng.uniform(-25, 25)),
            )
        if variant == "three_fingers":
            return HandPoseParams(
                index=(deg(rng.uniform(0, 15)), deg(rng.uniform(0, 15)), deg(rng.uniform(0, 10)), deg(rng.uniform(-15, -5))),
                middle=(deg(rng.uniform(0, 15)), deg(rng.uniform(0, 15)), deg(rng.uniform(0, 10)), deg(rng.uniform(-3, 3))),
                ring=(deg(rng.uniform(0, 15)), deg(rng.uniform(0, 15)), deg(rng.uniform(0, 10)), deg(rng.uniform(5, 15))),
                pinky=(deg(rng.uniform(82, 105)), deg(rng.uniform(90, 115)), deg(rng.uniform(55, 85)), deg(rng.uniform(0, 6))),
                thumb=(deg(rng.uniform(20, 40)), deg(rng.uniform(30, 55)), deg(rng.uniform(25, 50)), deg(rng.uniform(35, 65))),
                pitch=deg(rng.uniform(-20, 20)),
                yaw=deg(rng.uniform(-25, 25)),
                roll=deg(rng.uniform(-25, 25)),
            )
        # Sideways fist (thumb tucked, NOT thumbs up)
        return HandPoseParams(
            index=(deg(rng.uniform(82, 105)), deg(rng.uniform(92, 115)), deg(rng.uniform(55, 85)), deg(rng.uniform(-3, 3))),
            middle=(deg(rng.uniform(85, 108)), deg(rng.uniform(95, 118)), deg(rng.uniform(55, 85)), deg(rng.uniform(-3, 3))),
            ring=(deg(rng.uniform(85, 108)), deg(rng.uniform(95, 118)), deg(rng.uniform(55, 85)), deg(rng.uniform(-3, 3))),
            pinky=(deg(rng.uniform(82, 105)), deg(rng.uniform(90, 115)), deg(rng.uniform(55, 85)), deg(rng.uniform(0, 5))),
            thumb=(deg(rng.uniform(18, 35)), deg(rng.uniform(40, 65)), deg(rng.uniform(35, 60)), deg(rng.uniform(45, 75))),
            pitch=deg(rng.uniform(-20, 20)),
            yaw=deg(rng.uniform(-30, 30)),
            roll=deg(rng.uniform(65, 105)),
        )

    raise ValueError(f"Unknown static gesture label: {label!r}")


def generate_static_session(
    session_id: int,
    label: str,
    n_frames: int = 45,
    fps: float = 30.0,
    seed: int = 42,
    handedness: str | None = None,
    source: str = "synthetic",
) -> list[tuple[HandLandmarkFrameMessage, str]]:
    """Generate one temporally coherent synthetic session for a single static gesture."""
    if label not in STATIC_GESTURES:
        raise ValueError(f"label must be one of {STATIC_GESTURES}, got {label!r}")
    rng = np.random.default_rng(seed)
    hand = handedness or str(rng.choice(["Right", "Left"]))
    base_pose = sample_pose_params(label, rng, handedness=hand)
    bone_scale = rng.uniform(0.90, 1.10, size=5)
    base_cx = float(rng.uniform(0.25, 0.75))
    base_cy = float(rng.uniform(0.35, 0.78))
    base_scale = float(rng.uniform(0.08, 0.20))
    noise_std = float(rng.uniform(0.0015, 0.0055))
    det_conf = float(rng.uniform(0.86, 0.99))

    frames: list[tuple[HandLandmarkFrameMessage, str]] = []
    t0 = 1790000000.0 + session_id * 10.0
    for i in range(n_frames):
        t = t0 + i / fps
        # Smooth natural hand sway & breathing drift within the take
        phase = 2.0 * np.pi * (i / max(1, n_frames))
        cx = base_cx + 0.015 * np.sin(phase)
        cy = base_cy + 0.012 * np.cos(phase * 1.3)
        sc = base_scale * (1.0 + 0.04 * np.sin(phase * 0.7))
        pose = HandPoseParams(
            index=base_pose.index,
            middle=base_pose.middle,
            ring=base_pose.ring,
            pinky=base_pose.pinky,
            thumb=base_pose.thumb,
            pitch=base_pose.pitch + np.deg2rad(4.0 * np.sin(phase)),
            yaw=base_pose.yaw + np.deg2rad(5.0 * np.cos(phase)),
            roll=base_pose.roll + np.deg2rad(4.0 * np.sin(phase * 1.5)),
        )
        pts = synthesize_hand_landmarks(
            pose=pose,
            handedness=hand,
            center_xy=(cx, cy),
            palm_scale_img=sc,
            bone_scale=bone_scale,
            noise_std=noise_std,
            rng=rng,
        )
        msg = HandLandmarkFrameMessage(
            device_id=f"cam-syn-{session_id:03d}",
            sequence=i + 1,
            timestamp=t,
            source=source,
            hand_present=True,
            handedness=hand,
            detector_confidence=float(np.clip(det_conf + rng.normal(0.0, 0.01), 0.70, 0.999)),
            landmarks=tuple((float(p[0]), float(p[1]), float(p[2])) for p in pts),
        )
        frames.append((msg, label))
    return frames


def generate_continuous_vision_session(
    seed: int = 100,
    fps: float = 30.0,
    source: str = "synthetic",
    include_swirl: bool = True,
    include_false_circles: bool = True,
    include_dropouts: bool = True,
) -> list[tuple[HandLandmarkFrameMessage, str]]:
    """Generate a realistic multi-gesture continuous session for temporal & E2E testing.

    Sequence includes:
    - ``NONE`` driving grip (with steering-like lateral sway)
    - ``OPEN_PALM`` activation hold
    - ``NONE`` driving grip
    - ``THUMBS_UP`` nitro hold
    - ``NONE`` driving grip
    - ``PEACE_SIGN`` drift hold
    - ``NONE`` driving grip
    - Optional partial/false circle (must remain ``NONE``)
    - Optional full ``SWIRL`` (CW) circular trajectory
    - ``NONE`` driving grip
    - ``CLOSED_FIST`` deactivation hold
    - Optional brief tracking dropout (``hand_present=False``)
    """
    rng = np.random.default_rng(seed)
    hand = "Right"
    bone_scale = np.ones(5, dtype=np.float64)
    base_scale = 0.13
    base_cx, base_cy = 0.50, 0.62

    segments: list[tuple[str, float, str]] = [
        ("NONE", 0.8, "steady"),
        ("OPEN_PALM", 0.6, "steady"),
        ("NONE", 0.8, "steer_sway"),
        ("THUMBS_UP", 0.6, "steady"),
        ("NONE", 0.8, "steady"),
        ("PEACE_SIGN", 0.6, "steady"),
        ("NONE", 0.7, "steady"),
    ]
    if include_false_circles:
        segments.append(("NONE", 0.7, "partial_arc"))
        segments.append(("NONE", 0.5, "steady"))
    if include_swirl:
        segments.append(("SWIRL", 0.9, "swirl_cw"))
        segments.append(("NONE", 0.8, "steady"))
    if include_dropouts:
        segments.append(("NONE", 0.3, "dropout"))
        segments.append(("NONE", 0.5, "steady"))
    segments.append(("CLOSED_FIST", 0.5, "steady"))
    segments.append(("NONE", 0.5, "steady"))

    frames: list[tuple[HandLandmarkFrameMessage, str]] = []
    seq = 0
    t = 1790001000.0
    dt = 1.0 / fps

    for seg_label, dur_s, motion_kind in segments:
        n_seg = max(2, int(round(dur_s * fps)))
        pose_label = "NONE" if seg_label == "SWIRL" else seg_label
        pose = sample_pose_params(pose_label, rng, handedness=hand)
        for k in range(n_seg):
            seq += 1
            t += dt
            u = k / max(1, n_seg - 1)
            if motion_kind == "dropout":
                msg = HandLandmarkFrameMessage(
                    device_id="cam-syn-stream",
                    sequence=seq,
                    timestamp=t,
                    source=source,
                    hand_present=False,
                    handedness="Unknown",
                    detector_confidence=0.0,
                    landmarks=(),
                )
                frames.append((msg, "NONE"))
                continue

            cx, cy = base_cx, base_cy
            if motion_kind == "steer_sway":
                cx = base_cx + 0.10 * np.sin(2.0 * np.pi * u)
                cy = base_cy + 0.02 * np.cos(2.0 * np.pi * u)
            elif motion_kind == "partial_arc":
                # Only 140 degrees of an arc — must NOT trigger SWIRL
                ang = np.deg2rad(140.0) * u
                r = 0.11
                cx = base_cx + r * np.cos(ang)
                cy = base_cy + r * np.sin(ang)
            elif motion_kind == "swirl_cw":
                # Full 380-degree circle with radius ~ 0.95 palm scales
                ang = 2.0 * np.pi * 1.06 * u
                r = 0.12
                cx = base_cx + r * np.cos(ang)
                cy = base_cy + r * np.sin(ang)

            pts = synthesize_hand_landmarks(
                pose=pose,
                handedness=hand,
                center_xy=(cx, cy),
                palm_scale_img=base_scale,
                bone_scale=bone_scale,
                noise_std=0.0025,
                rng=rng,
            )
            msg = HandLandmarkFrameMessage(
                device_id="cam-syn-stream",
                sequence=seq,
                timestamp=t,
                source=source,
                hand_present=True,
                handedness=hand,
                detector_confidence=0.95,
                landmarks=tuple((float(p[0]), float(p[1]), float(p[2])) for p in pts),
            )
            frames.append((msg, seg_label))
    return frames
