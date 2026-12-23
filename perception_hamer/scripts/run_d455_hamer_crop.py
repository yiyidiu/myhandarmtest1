#!/usr/bin/env python3
"""Live D455 RGB -> ROI -> HaMeR -> MANO mesh display and palm frames.

The capture worker owns a one-element overwrite mailbox.  If HaMeR is slower
than the D455, old frames are dropped before inference instead of queued.
Normal live mode never saves images. An optional diagnostic directory saves
one exact RGB-D inference frame per second after C, in the background.
``--experiment`` explicitly enables the
requested RGB/aligned-depth/JSONL/overlay-video development recording.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Optional, Sequence

import cv2
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = SCRIPT_DIR.parent
REPOSITORY_ROOT = PACKAGE_DIR.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

MEDIAPIPE_ENV_PREFIX = Path(os.environ.get(
    "MEDIAPIPE_ENV_PREFIX",
    Path.home() / "anaconda3/envs/mediapipe_env",
))
DEFAULT_MEDIAPIPE_PYTHON = os.environ.get(
    "MEDIAPIPE_PYTHON", str(MEDIAPIPE_ENV_PREFIX / "bin/python")
)
DEFAULT_REALSENSE_SITE_PACKAGES = os.environ.get(
    "REALSENSE_SITE_PACKAGES",
    str(MEDIAPIPE_ENV_PREFIX / "lib/python3.10/site-packages"),
)

from perception_hamer.src.d455_capture import D455Capture
from perception_hamer.src.active_hand_selector import AutomaticActiveHandSelector
from perception_hamer.src.confirmed_wrist_so3_filter import ConfirmedWristSO3Filter
from perception_hamer.src.causal_wrist_so3_filter import (
    CausalWristSO3Filter,
    CausalWristSO3FilterConfig,
)
from perception_hamer.src.crop_quality import bbox_crop_quality
from perception_hamer.src.forearm_fusion import (
    ForearmFusionConfig,
    LatestOnlyForearmEstimator,
    apply_forearm_fusion_to_packet,
)
from perception_hamer.src.hamer_crop_inference import HamerCropInference
from perception_hamer.src.hand_detection_gate import (
    ConsecutiveHandDetectionGate,
    ContinuousHandPresenceGate,
)
from perception_hamer.src.hand_pose_overlay import (
    RelativeWristPoseDisplay,
    draw_hand_pose_panel,
    draw_reference_hand_box,
    draw_wrist_axes_diagnostic,
)
from perception_hamer.src.hamer_palm_frame import (
    RobustBetasCalibrator, build_hamer_five_point_palm_frame,
)
from perception_hamer.src.live_display import LiveDisplay, write_all
from perception_hamer.src.mano_wrist_reference import (
    build_mano_wrist_definition,
    estimate_hamer_root_wrist_frame, estimate_mano_wrist_frame,
    HAMER_ROOT_WRIST,
)
from perception_hamer.src.palm_frame import rotation_matrix_to_quaternion_xyzw
from perception_hamer.src.realtime_hamer_pipeline import (
    LatestFrameSlot,
    LiveFramePacket,
    build_live_palm_estimates,
    draw_mano_mesh_overlay,
    hand_bbox_alignment,
    normalized_crop_points_to_original,
    project_hamer_vertices_to_original,
    remap_points_between_bboxes,
)
from perception_hamer.src.roi_provider import KLTTrackerROIProvider
from perception_hamer.src.teleop_pose_packet import (
    ProximalWristDepthFilter,
    CameraViewBiasCorrection,
    build_invalid_teleop_packet,
    build_live_teleop_packet,
    invalidate_stale_teleop_observation,
)
from perception_hamer.src.teleop_control_gate import TeleopControlGate
from perception_hamer.src.rgbd_fingers import open_rgbd_reference
from perception_hamer.src.imu_calibrated_palm import ImuCalibratedPalmCorrector
from perception_hamer.src.teleoperation_core_mano_renderer import (
    TeleoperationCoreRenderFrame,
    render_inference_frame,
)


def save_observation_frame(directory, packet):
    """Preserve the actual sensor input needed to diagnose persistent wrong digits."""
    frame = packet.frame
    folder = directory / str(packet.capture_sequence)
    folder.mkdir()
    if not cv2.imwrite(str(folder / "rgb.png"), cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)):
        raise RuntimeError("observation RGB write failed")
    if not cv2.imwrite(str(folder / "aligned_depth.png"), frame.aligned_depth_raw):
        raise RuntimeError("observation depth write failed")
    metadata = dict(
        capture_sequence=packet.capture_sequence,
        color_frame_number=frame.color_frame_number,
        depth_frame_number=frame.depth_frame_number,
        color_timestamp_ms=frame.color_timestamp_ms,
        depth_timestamp_ms=frame.depth_timestamp_ms,
        capture_monotonic_ns=frame.host_monotonic_ns_alignment_completed,
        color_intrinsics=frame.color_intrinsics,
        depth_scale_m_per_unit=frame.depth_scale_m_per_unit,
        bbox=np.asarray(packet.roi.bbox).tolist(),
        is_right=None if packet.roi.is_right is None else bool(packet.roi.is_right),
    )
    (folder / "frame.json").write_text(json.dumps(metadata, ensure_ascii=False))


EXPERIMENTS = (
    "DEV_HAMER_STATIC",
    "DEV_HAMER_TRANSLATION",
    "DEV_HAMER_OPEN_CLOSE",
    "DEV_HAMER_6DOF_OBSERVATION",
)
SKELETON = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)


class ProcessSingleton:
    """Prevent a second HaMeR checkpoint from exhausting the 6 GiB GPU."""

    def __init__(self, name: str = "handarm_d455_hamer_live") -> None:
        self.path = Path("/tmp") / "{}_uid{}.lock".format(name, os.getuid())
        self._file = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._file.seek(0)
            existing_pid = self._file.read().strip() or "unknown"
            self._file.close()
            raise RuntimeError(
                "another RealSense/HaMeR live process is already running (pid={}); "
                "use its existing window/terminal instead of loading a second model".format(
                    existing_pid
                )
            )
        self._file.seek(0)
        self._file.truncate()
        self._file.write(str(os.getpid()))
        self._file.flush()

    def close(self) -> None:
        if self._file.closed:
            return
        try:
            fcntl.flock(self._file.fileno(), fcntl.LOCK_UN)
        finally:
            self._file.close()


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _write_json_marker(path: Path, payload: Dict[str, Any]) -> None:
    """Atomically publish a small persistent inter-process event marker."""

    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(str(temporary), str(path))


def _hand_preflight_timeout_diagnostics(
    last_reason: str,
    attempts: int,
    detection_results: int,
    wait_for_hand_s: float,
) -> Dict[str, Any]:
    """Describe a bounded hand-presence wait without relying on a seed ROI."""
    return {
        "valid": False,
        "reason": str(last_reason),
        "attempts": int(attempts),
        "detection_results": int(detection_results),
        "wait_for_hand_s": float(wait_for_hand_s),
    }


def _percentile(values: Sequence[float], percentile: float) -> Optional[float]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return None if len(finite) == 0 else float(np.percentile(finite, percentile))


def _gpu_identity() -> Dict[str, Any]:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3.0,
        )
        name, total_mib, driver = [
            part.strip() for part in output.splitlines()[0].split(",")
        ]
        return {
            "name": name,
            "memory_total_mib": float(total_mib),
            "driver_version": driver,
        }
    except Exception as exc:
        return {"available": False, "error": "{}:{}".format(type(exc).__name__, exc)}


class GPUMemorySampler:
    def __init__(self, period_s: float = 0.2) -> None:
        self.period_s = float(period_s)
        self.peak_used_mib: Optional[int] = None
        self.samples = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._process: Optional[subprocess.Popen] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        process = None
        try:
            # Reuse one read-only monitor. Forking the large CUDA/Python
            # process every 200 ms added avoidable work during live inference.
            process = subprocess.Popen(
                ["nvidia-smi", "--id=0", "--query-gpu=memory.used",
                 "--format=csv,noheader,nounits",
                 "--loop-ms={}".format(max(1, round(self.period_s * 1000)))],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, bufsize=1,
            )
            self._process = process
            while not self._stop.is_set():
                line = process.stdout.readline()
                if not line:
                    break
                try:
                    used = int(line.strip())
                except ValueError:
                    continue
                self.peak_used_mib = (
                    used if self.peak_used_mib is None else max(self.peak_used_mib, used)
                )
                self.samples += 1
        except (OSError, subprocess.SubprocessError):
            pass
        finally:
            if process is not None:
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2.0)
                process.stdout.close()

    def stop(self) -> None:
        self._stop.set()
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
        if self._thread is not None:
            self._thread.join(timeout=3.0)


class PendingReinitialization:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value: Optional[tuple] = None

    def set(self, bbox: Sequence[float], is_right: Optional[bool] = None) -> None:
        with self._lock:
            self._value = (
                "seed",
                np.asarray(bbox, dtype=np.float64).copy(),
                None if is_right is None else bool(is_right),
            )

    def request_reset(self) -> None:
        """Make the next camera frame explicitly lose its ROI."""

        with self._lock:
            self._value = ("reset", None, None)

    def pop(self) -> Optional[tuple]:
        with self._lock:
            value = self._value
            self._value = None
            return value


class LatestDisplayOverlay:
    """Thread-safe latest HaMeR result and its exact inference RGB frame."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value = (
            None, None, 0.0, "HaMeR initializing", None, None, None, 0,
            None, -1,
        )

    def update(
        self, result: Any, estimates: Any, processed_fps: float,
        failure_reason: str, mano_faces: Any, projection_source_bbox: Any,
        teleoperation_core_render: Optional[TeleoperationCoreRenderFrame],
        presence_generation: int,
        inference_rgb: Optional[np.ndarray] = None,
        capture_sequence: int = -1,
    ) -> None:
        with self._lock:
            self._value = (
                result, estimates, float(processed_fps), str(failure_reason), mano_faces,
                (
                    None
                    if projection_source_bbox is None
                    else np.asarray(projection_source_bbox, dtype=np.float64).copy()
                ),
                teleoperation_core_render,
                int(presence_generation),
                inference_rgb,
                int(capture_sequence),
            )

    def snapshot(self) -> tuple:
        with self._lock:
            return self._value


def _capture_worker(
    capture: D455Capture,
    tracker: KLTTrackerROIProvider,
    slot: LatestFrameSlot,
    preview_slot: Optional[LatestFrameSlot],
    pending: PendingReinitialization,
    async_detector: Optional["AsyncMediaPipeDetection"],
    stop: threading.Event,
    cpu_affinity: str = "",
) -> None:
    sequence = 0
    last_detector_confirmation_serial = -1
    try:
        _apply_thread_cpu_affinity(cpu_affinity)
        while not stop.is_set():
            frame = capture.wait_for_frame()
            presence = None
            if async_detector is not None:
                async_detector.submit(frame.rgb, frame.color_frame_number)
                presence = async_detector.presence_snapshot()
            fresh_seed = pending.pop()
            if presence is not None and not presence["valid"]:
                # A KLT box is never evidence of a hand.  Fail closed even if
                # an older main-loop reinitialization request races with the
                # newest MediaPipe no-hand result.
                tracker.reset()
                roi = tracker.update(frame.rgb)
            elif fresh_seed is not None:
                action, fresh_bbox, fresh_is_right = fresh_seed
                if action == "reset":
                    tracker.reset()
                    roi = tracker.update(frame.rgb)
                else:
                    try:
                        roi = tracker.reinitialize(
                            frame.rgb, fresh_bbox, fresh_is_right
                        )
                    except Exception:
                        # Reacquisition must fail closed without killing the D455
                        # capture thread.  The main loop will run the detector again.
                        roi = tracker.update(frame.rgb)
            elif (
                presence is not None
                and presence.get("confirmed_detection") is not None
                and int(presence.get("confirmation_serial", -1))
                > last_detector_confirmation_serial
            ):
                # Continuously anchor optical flow to the independently
                # detected hand.  Without this correction KLT can remain
                # numerically valid while drifting to a face/background, which
                # made HaMeR draw a hand in empty image space.
                confirmed = presence["confirmed_detection"]
                last_detector_confirmation_serial = int(
                    presence["confirmation_serial"]
                )
                try:
                    roi = tracker.reinitialize(
                        frame.rgb,
                        confirmed["bbox"],
                        bool(confirmed["is_right"]),
                    )
                except Exception:
                    roi = tracker.update(frame.rgb)
            else:
                roi = tracker.update(frame.rgb)
            packet = LiveFramePacket(frame=frame, roi=roi, capture_sequence=sequence)
            slot.publish(packet)
            if preview_slot is not None:
                preview_slot.publish(packet)
            sequence += 1
    except BaseException as exc:
        if not stop.is_set():
            slot.close(exc)
            if preview_slot is not None:
                preview_slot.close(exc)
    finally:
        slot.close()
        if preview_slot is not None:
            preview_slot.close()


def _select_bbox(rgb: np.ndarray) -> np.ndarray:
    helper = SCRIPT_DIR / "manual_select_roi_once.py"
    completed = subprocess.run(
        [DEFAULT_MEDIAPIPE_PYTHON, str(helper), "--width", str(rgb.shape[1]),
         "--height", str(rgb.shape[0])],
        input=rgb.tobytes(), capture_output=True, timeout=120.0,
    )
    try:
        payload = json.loads(completed.stdout.decode("utf-8").strip().splitlines()[-1])
    except Exception as exc:
        raise RuntimeError("manual ROI sidecar returned invalid output") from exc
    if completed.returncode != 0 or not payload.get("valid"):
        raise RuntimeError("manual ROI selection was cancelled")
    return np.asarray(payload["bbox"], dtype=np.float64)


def _detect_bbox_with_mediapipe_sidecar(
    rgb: np.ndarray, minimum_detection_confidence: float = 0.45
) -> Dict[str, Any]:
    helper = SCRIPT_DIR / "mediapipe_detect_roi_once.py"
    completed = subprocess.run(
        [DEFAULT_MEDIAPIPE_PYTHON, str(helper), "--width", str(rgb.shape[1]),
         "--height", str(rgb.shape[0]), "--min-detection-confidence",
         str(float(minimum_detection_confidence))],
        input=rgb.tobytes(), capture_output=True, timeout=15.0,
    )
    try:
        payload = json.loads(completed.stdout.decode("utf-8").strip().splitlines()[-1])
    except Exception as exc:
        raise RuntimeError(
            "MediaPipe ROI sidecar returned invalid output: "
            + completed.stderr.decode("utf-8", errors="replace")[-500:]
        ) from exc
    if completed.returncode not in (0, 2):
        raise RuntimeError("MediaPipe ROI sidecar failed: " + repr(payload))
    return payload


class MediaPipeDetectionSidecar:
    """Persistent 2-D detector; avoids reloading MediaPipe for every frame."""

    def __init__(
        self,
        width: int,
        height: int,
        minimum_confidence: float,
        cpu_affinity: str = "",
        fixed_left_hand: bool = False,
        finger_shapes: bool = False,
    ) -> None:
        helper = SCRIPT_DIR / "mediapipe_detect_roi_once.py"
        self.width = int(width)
        self.height = int(height)
        command = [
            DEFAULT_MEDIAPIPE_PYTHON, "-u", str(helper), "--width",
            str(self.width), "--height", str(self.height),
            "--min-detection-confidence", str(float(minimum_confidence)),
            "--stream",
        ]
        if fixed_left_hand:
            command.append("--fixed-left-hand")
        if finger_shapes:
            command.append("--finger-shapes")
        if str(cpu_affinity).strip():
            command = ["taskset", "-c", str(cpu_affinity).strip()] + command
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )

    def detect(self, rgb: np.ndarray) -> Dict[str, Any]:
        frame = np.asarray(rgb)
        if frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
            raise ValueError("MediaPipe sidecar requires uint8 RGB frame")
        process = self._process
        if process.poll() is not None or process.stdin is None or process.stdout is None:
            raise RuntimeError("persistent MediaPipe sidecar exited")
        try:
            write_all(process.stdin, np.ascontiguousarray(frame).tobytes())
            line = process.stdout.readline()
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError("persistent MediaPipe sidecar pipe failed") from exc
        if not line:
            raise RuntimeError("persistent MediaPipe sidecar returned EOF")
        return json.loads(line.decode("utf-8"))

    def close(self) -> None:
        process = self._process
        if process.stdin is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2.0)


class AsyncMediaPipeDetection:
    """Latest-only worker so 2-D detection never blocks the camera preview."""

    def __init__(
        self,
        sidecar: MediaPipeDetectionSidecar,
        hand_presence_timeout_s: float = 0.25,
        confirmation_frames: int = 2,
        negative_grace_frames: int = 1,
        negative_grace_s: float = 0.08,
        fixed_left_hand: bool = False,
    ) -> None:
        self._sidecar = sidecar
        self._condition = threading.Condition()
        self._frame = None
        self._frame_number = None
        self._pair_inference_frames = False
        self._frame_results = deque(maxlen=12)
        self._input_version = 0
        self._consumed_version = 0
        self._result_version = 0
        self._result = None
        self._result_monotonic: Optional[float] = None
        self._presence_timeout_s = float(hand_presence_timeout_s)
        self._confirmation_frames = max(2, int(confirmation_frames))
        self._presence = ContinuousHandPresenceGate(
            required_frames=self._confirmation_frames,
            minimum_iou=0.25,
            timeout_s=self._presence_timeout_s,
            negative_grace_frames=int(negative_grace_frames),
            negative_grace_s=float(negative_grace_s),
        )
        self._active_hand_selector = AutomaticActiveHandSelector(
            switch_frames=3,
            fixed_is_right=False if fixed_left_hand else None,
            maximum_continuity_gap_s=self._presence_timeout_s,
        )
        self._stopping = False
        self._thread = threading.Thread(
            target=self._run, name="mediapipe-latest-only", daemon=True
        )
        self._thread.start()

    def submit(self, rgb: np.ndarray, frame_number=None, *, inference_frame=False) -> int:
        frame = np.asarray(rgb)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("MediaPipe input must be uint8 RGB")
        with self._condition:
            # Once finger control starts, both estimators must consume the
            # exposure selected by HaMeR. A newer preview frame used to replace
            # that pending exposure, silently discarding its finger witness.
            if inference_frame:
                self._pair_inference_frames = True
            elif self._pair_inference_frames:
                return self._input_version
            # RealSense-backed arrays must not be read after their next SDK
            # frame replaces the underlying buffer.
            self._frame = np.ascontiguousarray(frame).copy()
            self._frame_number = frame_number
            self._input_version += 1
            self._condition.notify_all()
            return self._input_version

    def detection_for_frame(self, frame_number, timeout_s=0.):
        deadline = time.monotonic() + max(0., timeout_s)
        with self._condition:
            while True:
                result = next((result for number, result in reversed(self._frame_results)
                               if number == frame_number), None)
                remaining = deadline - time.monotonic()
                if result is not None or remaining <= 0. or self._stopping:
                    return result
                self._condition.wait(remaining)

    def latest_after(self, previous_version: int) -> tuple:
        with self._condition:
            if self._result_version <= int(previous_version):
                return int(previous_version), None, None
            return (
                self._result_version,
                self._result,
                self._result_monotonic,
            )

    def presence_snapshot(self) -> Dict[str, Any]:
        """Return current fail-closed presence state, applying timeout."""

        with self._condition:
            state = self._presence.snapshot()
            state["detector_result_version"] = int(self._result_version)
            state["detector_result_monotonic"] = self._result_monotonic
            state["active_hand_is_right"] = (
                self._active_hand_selector.active_is_right
            )
            state["active_hand_generation"] = int(
                self._active_hand_selector.active_hand_generation
            )
            return state

    def _run(self) -> None:
        while True:
            with self._condition:
                while (self._input_version <= self._consumed_version
                       and not self._stopping):
                    self._condition.wait()
                if self._stopping:
                    return
                frame = self._frame
                frame_number = self._frame_number
                version = self._input_version
                self._consumed_version = version
            try:
                result = self._sidecar.detect(frame)
            except Exception as exc:
                result = {
                    "valid": False,
                    "reason": "detector_sidecar_error:{}:{}".format(
                        type(exc).__name__, exc
                    ),
                }
            result_monotonic = time.monotonic()
            with self._condition:
                result = self._active_hand_selector.select(result, result_monotonic)
                if frame_number is not None:
                    self._frame_results.append((frame_number, result))
                self._result = result
                self._result_version = version
                self._result_monotonic = result_monotonic
                self._presence.observe(result, result_monotonic)
                self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        self._thread.join(timeout=3.0)


def _draw_axes(
    image: np.ndarray, origin: Sequence[float], rotation: Any, label: str, y_offset: int
) -> None:
    matrix = np.asarray(rotation, dtype=np.float64)
    point = np.asarray(origin, dtype=np.float64)
    if matrix.shape != (3, 3) or point.shape != (2,) or not np.all(np.isfinite(matrix)):
        return
    colors = ((0, 0, 255), (0, 255, 0), (255, 0, 0))
    start = tuple(np.rint(point).astype(int))
    for axis, color in enumerate(colors):
        direction = np.array([matrix[0, axis], matrix[1, axis]])
        norm = float(np.linalg.norm(direction))
        if norm > 1e-8:
            end = tuple(np.rint(point + 32.0 * direction / norm).astype(int))
            cv2.arrowedLine(image, start, end, color, 2, tipLength=0.25)
    cv2.putText(image, label, (8, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (255, 255, 255), 1, cv2.LINE_AA)


def _draw_user_palm_axes(image, result, control, panel_offsets=(0,)):
    """Project the actual control axes at wrist joint 0, including depth sign."""
    rotation = np.asarray(control["rotation"], dtype=float)
    wrist = np.asarray(result.pred_keypoints_3d_source_camera_axes[0], dtype=float)
    source_points = np.vstack((wrist, wrist[None, :] + .055 * rotation.T))
    restore = np.asarray(result.quality.get("camera_from_virtual_rotation", np.eye(3)))
    canonical = source_points @ restore
    if not result.is_right:
        canonical[:, 0] *= -1
    pixels, _ = project_hamer_vertices_to_original(
        canonical, result.hamer_crop_projection_translation,
        result.hamer_nominal_crop_focal_length,
        result.quality["affine_original_to_crop"], 256)
    for offset in panel_offsets:
        points = np.asarray(pixels) + [offset, 0]
        start = tuple(np.rint(points[0]).astype(int))
        cv2.circle(image, start, 4, (255, 255, 255), -1)
        for axis, color in enumerate(((0, 0, 255), (0, 255, 0), (255, 80, 0))):
            end = tuple(np.rint(points[axis+1]).astype(int))
            if np.linalg.norm(points[axis+1] - points[0]) < 7:
                cv2.circle(image, start, 7, color, 2)
                if rotation[2, axis] < 0:
                    cv2.circle(image, start, 2, color, -1)  # toward viewer
                else:
                    cv2.line(image, (start[0]-4,start[1]-4), (start[0]+4,start[1]+4), color, 1)
                    cv2.line(image, (start[0]-4,start[1]+4), (start[0]+4,start[1]-4), color, 1)
                end = (start[0]+10, start[1]-10)
            else:
                cv2.arrowedLine(image, start, end, color, 2, tipLength=.22)
            cv2.putText(image, '+'+'XYZ'[axis], (end[0]+4,end[1]-4),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2, cv2.LINE_AA)


def _roi_detector_alignment(roi: Any, presence: Dict[str, Any]) -> dict:
    if not presence.get("valid"):
        return {
            "valid": False,
            "iou": 0.0,
            "normalized_center_distance": float("inf"),
            "reason": "no_real_hand",
        }
    confirmed = presence.get("confirmed_detection")
    if roi.lost or roi.bbox is None or confirmed is None:
        return {
            "valid": False,
            "iou": 0.0,
            "normalized_center_distance": float("inf"),
            "reason": "roi_or_confirmed_detection_missing",
        }
    return hand_bbox_alignment(
        roi.bbox,
        confirmed.get("bbox"),
        minimum_iou=0.05,
        maximum_normalized_center_distance=0.75,
    )


def _make_teleoperation_core_overlay(
    rgb: np.ndarray,
    roi: Any,
    result: Any,
    estimates: Optional[Dict[str, Any]],
    processed_fps: float,
    failure_reason: str,
    mano_faces: Optional[np.ndarray],
    reference_render: Optional[TeleoperationCoreRenderFrame],
    hand_presence_valid: bool,
    roi_matches_detected_hand: bool,
    active_hand_is_right: Optional[bool],
    ignored_non_active_hand_count: int,
) -> np.ndarray:
    """Compose the archive's exact inference-frame source/MANO pair.

    Both panels come from the same frame that produced ``pred_vertices``.
    Before the first valid inference, and immediately after the independent
    presence gate becomes invalid, two copies of the current D455 image are
    shown with no synthetic hand.  No old mesh is warped onto a new frame.
    """

    live_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    can_show_reference = bool(
        hand_presence_valid
        and roi_matches_detected_hand
        and result is not None
        and reference_render is not None
    )
    if can_show_reference:
        canvas = reference_render.side_by_side_bgr().copy()
    else:
        source_panel = live_bgr.copy()
        overlay_panel = live_bgr.copy()
        if (
            hand_presence_valid
            and roi_matches_detected_hand
            and not roi.lost
            and roi.bbox is not None
        ):
            x1, y1, x2, y2 = np.rint(roi.bbox).astype(int)
            for panel in (source_panel, overlay_panel):
                cv2.rectangle(panel, (x1, y1), (x2, y2), (70, 255, 70), 2)
        canvas = np.hstack((source_panel, overlay_panel))

    control_reference_label = "UNAVAILABLE"
    if estimates is not None:
        control = estimates.get("control_wrist_frame")
        if control is not None:
            control_reference_label = str(
                control.get("reference_kind", "MANO_JOINT_0_PALM_FRAME_LEGACY")
            )
        if (
            can_show_reference
            and control is not None
            and control.get("valid")
            and control_reference_label == "MANO_WRIST_RING_16"
        ):
            try:
                loop = np.asarray(
                    control["quality"]["wrist_loop_vertex_indices"],
                    dtype=np.int64,
                )
                canonical_ring = result.pred_vertices_mano_right_canonical[loop]
                center_pixel, _ = project_hamer_vertices_to_original(
                    canonical_ring.mean(axis=0, keepdims=True),
                    result.hamer_crop_projection_translation,
                    result.hamer_nominal_crop_focal_length,
                    result.quality["affine_original_to_crop"],
                    256,
                )
                center = np.asarray(center_pixel[0], dtype=np.float64)
                rotation = np.asarray(control["rotation"], dtype=np.float64)
                colors = ((0, 0, 255), (0, 255, 0), (255, 0, 0))
                for panel_offset in (0, int(rgb.shape[1])):
                    origin = center + np.asarray([panel_offset, 0.0])
                    start = tuple(np.rint(origin).astype(int))
                    cv2.circle(canvas, start, 5, (255, 255, 255), -1)
                    cv2.circle(canvas, start, 7, (0, 0, 0), 1)
                    for axis, color in enumerate(colors):
                        direction = rotation[:2, axis]
                        norm = float(np.linalg.norm(direction))
                        if norm > 1.0e-8:
                            end = tuple(np.rint(
                                origin + 35.0 * direction / norm
                            ).astype(int))
                            cv2.arrowedLine(
                                canvas, start, end, color, 2, tipLength=0.24
                            )
                    cv2.putText(
                        canvas,
                        "16-point wrist centre",
                        (start[0] + 8, start[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
            except Exception:
                # Display diagnostics never bypass the control packet's strict
                # validation and never keep a stale reference marker.
                pass
        if (hand_presence_valid and roi_matches_detected_hand and result is not None
                and control is not None and control.get("valid")
                and control_reference_label == "MANO_FIVE_POINT_PALM_USER_XYZ"):
            try:
                _draw_user_palm_axes(canvas, result, control, (0, int(rgb.shape[1])))
            except (ValueError, IndexError, FloatingPointError):
                pass

    panel_width = int(rgb.shape[1])
    cv2.putText(
        canvas,
        ("Camera + new palm axes" if control_reference_label == "MANO_FIVE_POINT_PALM_USER_XYZ"
         else "HaMeR inference RGB"),
        (8, canvas.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        ("New palm control axes" if control_reference_label == "MANO_FIVE_POINT_PALM_USER_XYZ"
         else "teleoperation_ubuntu_core MANO 778 vertices / 1538 faces"),
        (panel_width + 8, canvas.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    inference_ms = (
        0.0 if result is None else 1000.0 * float(result.inference_time_s)
    )
    status_lines = [
        "renderer=TELEOPERATION_CORE_EXACT_FRAME (no KLT mesh warp)",
        "REAL HAND presence={}  ROI/detector match={}".format(
            "YES" if hand_presence_valid else "NO",
            "YES" if roi_matches_detected_hand else "NO",
        ),
        "ACTIVE HAND={} other_hand_ignored={}".format(
            (
                "AUTO/UNKNOWN"
                if active_hand_is_right is None
                else ("RIGHT" if active_hand_is_right else "LEFT")
            ),
            int(ignored_non_active_hand_count),
        ),
        "HaMeR valid={} {:.1f} ms  mesh Hz={:.2f}".format(
            result is not None, inference_ms, float(processed_fps)
        ),
        "MANO mesh={} vertices={} faces={}".format(
            "ON" if can_show_reference else "OFF",
            0 if result is None else len(result.pred_vertices_mano_right_canonical),
            0 if mano_faces is None else len(mano_faces),
        ),
        "CONTROL REF={} (white point; RGB axes)".format(
            control_reference_label
        ),
    ]
    if control_reference_label == "MANO_FIVE_POINT_PALM_USER_XYZ":
        header = canvas[:115, :min(canvas.shape[1], 640)].copy()
        cv2.rectangle(canvas, (0, 0), (min(canvas.shape[1], 640)-1, 114), (0, 0, 0), -1)
        cv2.addWeighted(header, .20, canvas[:115, :header.shape[1]], .80, 0,
                        canvas[:115, :header.shape[1]])
        spatial_translation = os.environ.get("TELEOP_MAPPING_PROFILE") == "palm_axes_base_translation"
        status_lines = [
            "NEW PALM AXES | LEFT HAND | red X, green Y, blue Z",
            "X: palm-out   Y: index-to-little   Z: wrist-to-fingers",
            ("MOVE: hand forward -> robot forward | hand up -> robot up"
             if spatial_translation else "MOVE: hand +X -> tool +X | +Y -> -Y | +Z -> +Z"),
            ("TURN: hand +X -> tool -X | +Y -> -Y | +Z -> +Z"
             if os.environ.get("TELEOP_REVERSE_PALM_TURN") == "true"
             else "TURN: hand +X -> tool +X | +Y -> -Y | +Z -> +Z"),
            "C: set new zero   Q: quit | HaMeR {:.1f} Hz".format(processed_fps),
        ]
    if estimates is not None and control_reference_label != "MANO_FIVE_POINT_PALM_USER_XYZ":
        filter_diagnostics = estimates.get("palm_orientation_filter") or {}
        innovation = filter_diagnostics.get("innovation_deg")
        status_lines.append(
            "SO3 {} status={} innovation={} gain={:.2f}".format(
                str(filter_diagnostics.get(
                    "large_angle_mode", "unknown"
                )).upper(),
                str(filter_diagnostics.get("status", "unavailable")),
                (
                    "n/a"
                    if innovation is None
                    else "{:.1f}deg".format(float(innovation))
                ),
                float(filter_diagnostics.get("gain", 0.0)),
            )
        )
    if failure_reason:
        status_lines.append("failure=" + failure_reason[:100])
    for index, line in enumerate(status_lines):
        error_line = (
            "mesh=OFF" in line
            or line.startswith("failure=")
            or "presence=NO" in line
            or "match=NO" in line
        )
        cv2.putText(
            canvas,
            line,
            (8, 22 + index * 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0, 100, 255) if error_line else (80, 255, 80),
            1,
            cv2.LINE_AA,
        )
    return canvas


def make_overlay(
    rgb: np.ndarray,
    roi: Any,
    result: Any,
    estimates: Optional[Dict[str, Any]],
    processed_fps: float,
    failure_reason: str,
    mano_faces: Optional[np.ndarray] = None,
    projection_source_bbox: Optional[np.ndarray] = None,
    hand_presence_valid: bool = True,
    roi_matches_detected_hand: bool = True,
    active_hand_is_right: Optional[bool] = None,
    ignored_non_active_hand_count: int = 0,
    teleoperation_core_render: Optional[TeleoperationCoreRenderFrame] = None,
    mesh_renderer: str = "teleoperation-core",
) -> np.ndarray:
    if not hand_presence_valid or not roi_matches_detected_hand:
        # Never reuse a previously inferred mesh or an optical-flow crop when
        # the independent MediaPipe presence detector says the image has no
        # real hand.
        result = None
        estimates = None
        teleoperation_core_render = None
    if mesh_renderer == "teleoperation-core":
        return _make_teleoperation_core_overlay(
            rgb,
            roi,
            result,
            estimates,
            processed_fps,
            failure_reason,
            mano_faces,
            teleoperation_core_render,
            hand_presence_valid,
            roi_matches_detected_hand,
            active_hand_is_right,
            ignored_non_active_hand_count,
        )
    if mesh_renderer != "legacy-depth":
        raise ValueError("unknown mesh renderer: " + str(mesh_renderer))

    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if hand_presence_valid and roi_matches_detected_hand and roi.bbox is not None:
        x1, y1, x2, y2 = np.rint(roi.bbox).astype(int)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 255), 2)
    joints_px = None
    mesh_drawn = False
    render_failure = ""
    if result is not None:
        try:
            if mano_faces is not None:
                vertices_px, vertex_depth = project_hamer_vertices_to_original(
                    result.pred_vertices_mano_right_canonical,
                    result.hamer_crop_projection_translation,
                    result.hamer_nominal_crop_focal_length,
                    result.quality["affine_original_to_crop"],
                    256,
                )
                if projection_source_bbox is not None and roi.bbox is not None:
                    vertices_px = remap_points_between_bboxes(
                        vertices_px, projection_source_bbox, roi.bbox
                    )
                canvas = draw_mano_mesh_overlay(
                    canvas, vertices_px, vertex_depth, mano_faces)
                mesh_drawn = True
            joints_px = normalized_crop_points_to_original(
                result.pred_keypoints_2d_crop_normalized,
                result.quality["affine_original_to_crop"],
                256,
            )
            if projection_source_bbox is not None and roi.bbox is not None:
                joints_px = remap_points_between_bboxes(
                    joints_px, projection_source_bbox, roi.bbox
                )
            for first, second in SKELETON:
                cv2.line(canvas, tuple(np.rint(joints_px[first]).astype(int)),
                         tuple(np.rint(joints_px[second]).astype(int)), (255, 210, 0), 1)
            for point in joints_px:
                cv2.circle(canvas, tuple(np.rint(point).astype(int)), 2, (255, 255, 0), -1)
        except Exception as exc:
            joints_px = None
            render_failure = "{}:{}".format(type(exc).__name__, exc)
    if estimates is not None and joints_px is not None:
        origin = joints_px[0]
        raw = estimates["raw_global_orient"]
        control = estimates.get(
            "control_wrist_frame", estimates["mano_joint_palm_frame"]
        )
        if control.get("reference_kind") == "MANO_WRIST_RING_16":
            try:
                loop = np.asarray(
                    control["quality"]["wrist_loop_vertex_indices"],
                    dtype=np.int64,
                )
                ring = result.pred_vertices_mano_right_canonical[loop]
                projected_center, _ = project_hamer_vertices_to_original(
                    ring.mean(axis=0, keepdims=True),
                    result.hamer_crop_projection_translation,
                    result.hamer_nominal_crop_focal_length,
                    result.quality["affine_original_to_crop"],
                    256,
                )
                origin = projected_center[0]
            except Exception:
                pass
        if raw.get("valid"):
            _draw_axes(
                canvas, origin, raw["rotation"], "raw global_orient axes",
                canvas.shape[0] - 58,
            )
        if control.get("valid"):
            shifted = origin + np.array([0.0, 45.0])
            _draw_axes(
                canvas,
                shifted,
                control["rotation"],
                "CONTROL " + str(control.get("reference_kind", "legacy")),
                canvas.shape[0] - 37,
            )
    inference_ms = 0.0 if result is None else 1000.0 * result.inference_time_s
    status_lines = [
        "REAL HAND presence={}".format("YES" if hand_presence_valid else "NO"),
        "ACTIVE HAND={} other_hand_ignored={}".format(
            (
                "AUTO/UNKNOWN"
                if active_hand_is_right is None
                else ("RIGHT" if active_hand_is_right else "LEFT")
            ),
            int(ignored_non_active_hand_count),
        ),
        "ROI matches detected hand={}".format(
            "YES" if roi_matches_detected_hand else "NO"
        ),
        f"ROI {roi.source} valid={hand_presence_valid and roi_matches_detected_hand and not roi.lost} age={roi.age} conf={roi.confidence:.2f}",
        f"HaMeR valid={result is not None} {inference_ms:.1f} ms  FPS={processed_fps:.2f}",
        "MANO mesh={} vertices={} faces={}".format(
            "ON" if mesh_drawn else "OFF",
            0 if result is None else len(result.pred_vertices_mano_right_canonical),
            0 if mano_faces is None else len(mano_faces),
        ),
    ]
    if render_failure:
        status_lines.append("MANO render error=" + render_failure[:70])
    if failure_reason:
        status_lines.append("failure=" + failure_reason[:75])
    for index, line in enumerate(status_lines):
        line_reports_error = (
            "mesh=OFF" in line or "error=" in line or line.startswith("failure=")
        )
        color = (
            (80, 255, 80)
            if not failure_reason and not render_failure and not line_reports_error
            else (0, 100, 255)
        )
        cv2.putText(canvas, line, (8, 22 + index * 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)
    return canvas


def _request_camera_zero(gate, pose_display):
    gate.request_confirmation(pose_display.snapshot().sequence)
    pose_display.clear_zero("operator_reference_requested")
    print("C 已收到。请让掌面或手背朝向镜头，自然张开并静止两秒。", flush=True)


def _draw_calibration_notice(image, text):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.68
    (width, height), baseline = cv2.getTextSize(text, font, scale, 2)
    cv2.rectangle(image, (5, 5), (21 + width, 17 + height + baseline), (20, 20, 20), -1)
    cv2.putText(image, text, (13, 12 + height), font, scale, (40, 230, 255), 2, cv2.LINE_AA)


def _display_worker(
    display: LiveDisplay,
    preview_slot: LatestFrameSlot,
    overlay_state: LatestDisplayOverlay,
    pose_display: RelativeWristPoseDisplay,
    teleop_control_gate: TeleopControlGate,
    async_detector: Optional[AsyncMediaPipeDetection],
    stop: threading.Event,
    mesh_renderer: str,
    maximum_display_rate_hz: float,
    show_wrist_axes: bool = False,
    live_rgb_preview: bool = False,
    single_camera_preview: bool = False,
    control_reference: str = "mano-wrist-ring",
) -> None:
    last_version = 0
    displayed = 0
    started = time.monotonic()
    rendered_capture_sequence = -1
    rendered_reference: Optional[TeleoperationCoreRenderFrame] = None
    minimum_display_period_s = 1.0 / float(maximum_display_rate_hz)
    last_display_monotonic = -float("inf")
    while not stop.is_set():
        try:
            last_version, packet = preview_slot.get_after(last_version, timeout_s=1.0)
        except TimeoutError:
            continue
        except RuntimeError as exc:
            print("HaMeR preview stopped: {}".format(exc), file=sys.stderr, flush=True)
            break
        if packet is None:
            break
        display_now = time.monotonic()
        if display_now - last_display_monotonic < minimum_display_period_s:
            continue
        last_display_monotonic = display_now
        (
            result, estimates, processed_fps, failure_reason, mano_faces,
            projection_source_bbox, teleoperation_core_render,
            overlay_presence_generation,
            inference_rgb, inference_capture_sequence,
        ) = overlay_state.snapshot()
        hand_presence_valid = True
        roi_matches_detected_hand = True
        active_hand_is_right = None
        active_hand_generation = 0
        ignored_non_active_hand_count = 0
        if async_detector is not None:
            presence = async_detector.presence_snapshot()
            hand_presence_valid = bool(presence["valid"])
            active_hand_is_right = presence.get("active_hand_is_right")
            active_hand_generation = int(
                presence.get("active_hand_generation", 0)
            )
            confirmed_for_status = presence.get("confirmed_detection") or {}
            ignored_non_active_hand_count = int(
                confirmed_for_status.get("ignored_non_active_hand_count", 0)
            )
            alignment = _roi_detector_alignment(packet.roi, presence)
            roi_matches_detected_hand = bool(alignment["valid"])
            if not hand_presence_valid:
                result = None
                estimates = None
                projection_source_bbox = None
                teleoperation_core_render = None
                failure_reason = "no_real_hand:" + str(presence["reason"])
            elif int(overlay_presence_generation) != int(presence["generation"]):
                # The mesh belongs to an earlier continuous hand-presence
                # interval.  Keep it hidden until a new HaMeR result arrives.
                result = None
                estimates = None
                projection_source_bbox = None
                teleoperation_core_render = None
                failure_reason = "hand_reacquiring:new_presence_generation"
            elif not roi_matches_detected_hand:
                result = None
                estimates = None
                projection_source_bbox = None
                teleoperation_core_render = None
                failure_reason = (
                    "roi_detector_mismatch:iou={:.3f},center={:.3f}".format(
                        alignment["iou"],
                        alignment["normalized_center_distance"],
                    )
                )
        if (
            not show_wrist_axes
            and mesh_renderer == "teleoperation-core"
            and result is not None
            and mano_faces is not None
            and inference_rgb is not None
            and teleoperation_core_render is None
        ):
            if int(inference_capture_sequence) != rendered_capture_sequence:
                try:
                    rendered_reference = render_inference_frame(
                        inference_rgb,
                        result,
                        mano_faces,
                    )
                    rendered_capture_sequence = int(inference_capture_sequence)
                except Exception as exc:
                    rendered_reference = None
                    rendered_capture_sequence = int(inference_capture_sequence)
                    render_reason = "display_render:{}:{}".format(
                        type(exc).__name__, exc
                    )
                    failure_reason = (
                        render_reason
                        if not failure_reason
                        else failure_reason + ";" + render_reason
                    )
            teleoperation_core_render = rendered_reference
        if show_wrist_axes:
            visible = result is not None and estimates is not None and inference_rgb is not None
            canvas = draw_wrist_axes_diagnostic(
                inference_rgb if visible else packet.frame.rgb,
                estimates.get("control_wrist_frame_raw") if visible else None,
                estimates.get("wrist_axes_observation") if visible else None,
                result.requested_bbox_xyxy if visible else None,
                live_rgb=packet.frame.rgb if live_rgb_preview else None,
                live_bbox=(packet.roi.bbox if live_rgb_preview and hand_presence_valid
                           and roi_matches_detected_hand and not packet.roi.lost else None),
                single_panel=single_camera_preview,
            )
        else:
            canvas = make_overlay(
                packet.frame.rgb, packet.roi, result, estimates,
                processed_fps, failure_reason, mano_faces,
                projection_source_bbox, hand_presence_valid,
                roi_matches_detected_hand,
                active_hand_is_right,
                ignored_non_active_hand_count,
                teleoperation_core_render,
                mesh_renderer,
            )
        pose_matches_visible_hand = bool(
            result is not None
            and estimates is not None
            and hand_presence_valid
            and roi_matches_detected_hand
        )
        # Display freshness is not a control measurement.  The main inference
        # loop independently validates MediaPipe presence, ROI alignment,
        # identity and orientation before every UDP packet.  Invalidating the
        # shared C gate here used to create a race: a harmless stale display
        # overlay could disarm a valid control packet between inference and
        # serialization.  Keep this thread read-only except for an explicit C.
        if display.pop_confirm_request():
            # C is the only live-teleoperation enable/re-zero action. Lock
            # first so an invalid visible pose cannot leave an older robot
            # reference active.
            _request_camera_zero(teleop_control_gate, pose_display)
        pose_delta = pose_display.snapshot(
            "display_pose_not_current:" + str(failure_reason or "invalid")
            if not pose_matches_visible_hand
            else ""
        )
        control_enabled = teleop_control_gate.enabled
        draw_reference_hand_box(
            canvas, pose_display.reference_hand_bbox() if control_enabled else None,
            packet.frame.rgb.shape[1], packet.frame.rgb.shape[0],
        )
        # Append, rather than overlay, so the existing exact-frame RGB/MANO
        # rendering remains pixel-for-pixel visible.
        canvas = draw_hand_pose_panel(canvas, pose_delta, control_reference=control_reference,
                                      control_enabled=control_enabled)
        c_countdown = teleop_control_gate.confirmation_countdown_s()
        if c_countdown is not None:
            _draw_calibration_notice(canvas, (
                "C RECEIVED - hold open hand {:.1f}s".format(c_countdown)
                if c_countdown > 0.0 else "C RECEIVED - checking wrist and open hand"))
        elif teleop_control_gate.lock_reason == "C_REFERENCE_NOT_STABLE_RETRY":
            _draw_calibration_notice(canvas, "ZERO NOT SET - show open hand, then press C")
        displayed += 1
        display_hz = displayed/max(1.0e-9, time.monotonic()-started)
        cv2.putText(
            canvas, (
                "Camera + control axes: {:.1f} Hz (new pose={:.1f} Hz)"
                if show_wrist_axes and single_camera_preview else
                "LIVE image={:.1f} Hz  POSE={:.1f} Hz"
                if show_wrist_axes and live_rgb_preview else
                "exact-pair display loop={:.1f} Hz (new MANO={:.1f} Hz)"
                if mesh_renderer == "teleoperation-core"
                else "RealSense display={:.1f} Hz (HaMeR mesh={:.1f} Hz)"
            ).format(display_hz, processed_fps),
            (8, canvas.shape[0]-12), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
            (255, 255, 0), 1, cv2.LINE_AA,
        )
        if not display.show(canvas):
            print("HaMeR display sidecar exited.", file=sys.stderr, flush=True)
            display.stop_requested = True
            stop.set()
            break
        if display.stop_requested:
            stop.set()
            break


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bbox", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--auto-roi-mediapipe", action="store_true",
                        help="continuous presence plus bbox/handedness preflight")
    parser.add_argument("--wait-for-hand-s", type=float, default=0.0,
                        help="maximum preflight wait; 0 waits until q/Esc")
    parser.add_argument(
        "--mediapipe-min-detection-confidence", type=float, default=0.65,
        help="continuous 2-D hand detector threshold",
    )
    parser.add_argument(
        "--hand-confirm-frames", type=int, default=3,
        help="consistent MediaPipe detections required before HaMeR is enabled",
    )
    parser.add_argument(
        "--hand-presence-timeout-s", type=float, default=0.25,
        help="hide ROI/MANO and stop output when MediaPipe has no fresh result",
    )
    parser.add_argument(
        "--hand-miss-grace-frames",
        type=int,
        default=8,
        help=(
            "maximum consecutive MediaPipe misses treated as a suspended "
            "same-hand interval; robot output is zero during the suspension"
        ),
    )
    parser.add_argument(
        "--hand-miss-grace-s",
        type=float,
        default=0.35,
        help=(
            "maximum same-hand suspension duration before presence identity "
            "is lost and a new C is required"
        ),
    )
    parser.add_argument(
        "--auto-confirm-hand", action="store_true",
        help="legacy alias; stable hand detection now starts automatically",
    )
    parser.add_argument(
        "--require-hand-confirmation", action="store_true",
        help="optional manual C/Enter gate; default automatically selects one active hand",
    )
    parser.add_argument(
        "--roi-reacquire-period-s", type=float, default=0.60,
        help="minimum time between MediaPipe ROI reacquisition attempts",
    )
    parser.add_argument(
        "--roi-smoothing-alpha", type=float, default=1.0,
        help=(
            "new-frame weight for causal KLT bbox smoothing; live teleoperation "
            "defaults to 1.0 (direct, no ROI smoothing)"
        ),
    )
    parser.add_argument(
        "--orientation-filter-time-constant-s", type=float, default=0.08,
        help="stationary causal SO(3) time constant; motion-adaptive gain preserves response",
    )
    parser.add_argument(
        "--orientation-filter-min-gain", type=float, default=0.08,
        help="minimum new-frame gain for noisy/low-quality stationary orientation",
    )
    parser.add_argument(
        "--orientation-filter-max-gain", type=float, default=1.0,
        help="maximum new-frame gain during clear intentional rotation",
    )
    parser.add_argument(
        "--orientation-filter-motion-start-deg", type=float, default=1.5,
        help="innovation where responsive motion gain starts",
    )
    parser.add_argument(
        "--orientation-filter-motion-full-deg", type=float, default=8.0,
        help="innovation where responsive motion gain reaches its quality-scaled maximum",
    )
    parser.add_argument(
        "--orientation-filter-soft-deg", type=float, default=25.0,
        help="SO(3) innovation above this angle receives a smaller gain",
    )
    parser.add_argument(
        "--orientation-filter-hard-deg", type=float, default=45.0,
        help=(
            "large-angle diagnostic threshold; follow mode passes it through, "
            "reject mode restores the former hard rejection"
        ),
    )
    parser.add_argument(
        "--orientation-filter-large-angle-mode",
        choices=("follow", "reject", "confirm"),
        default="reject",
        help=(
            "reject fails closed on discontinuous MANO orientation jumps "
            "(default); confirm recovers consistent fresh poses at a bounded rate; follow passes jumps through"
        ),
    )
    parser.add_argument(
        "--wrist-depth-mode",
        choices=("wrist-center-offset", "visible-surface", "proximal-surface", "joint0-surface", "palm-skin"),
        default=os.environ.get("TELEOP_WRIST_DEPTH_MODE", "wrist-center-offset"),
        help=(
            "wrist-center-offset estimates ring-centre Z using same-pixel measured "
            "depth minus the surface-to-centre Z difference in D455 axes; "
            "palm-skin uses direct measured palm skin depth for either reference, "
            "without model offsets or temporal depth filling; "
            "joint0-surface estimates joint 0 from local real depth plus a "
            "model surface-to-joint offset, without a wrist ring; "
            "visible-surface preserves the previous wrist-depth estimator; "
            "proximal-surface uses a confirmed 2-D palm region to associate "
            "depth near the wrist, preserving the same wrist-ring reference"
        ),
    )
    parser.add_argument(
        "--control-reference",
        choices=("mano-wrist-ring", "mano-joint-palm", "mano-five-point-palm"),
        default="mano-wrist-ring",
        help=(
            "mano-wrist-ring aligns the 16-vertex wrist ring in palm-skin mode "
            "and uses HaMeR root rotation times the neutral wrist basis in "
            "wrist-center-offset mode. mano-joint-palm uses the former joint-0 "
            "and MCP-axis baseline; mano-five-point-palm uses left-hand "
            "X=palm-out, Y=index-to-little, Z=wrist-to-mean-MCPs"
        ),
    )
    parser.add_argument(
        "--forearm-fusion-max-weight",
        type=float,
        default=0.20,
        help=(
            "maximum RGB-D forearm weight in the diagnostic candidate; "
            "the live control orientation remains MANO-derived"
        ),
    )
    parser.add_argument(
        "--disable-forearm-fusion",
        action="store_true",
        default=os.environ.get("TELEOP_FOREARM_FUSION", "false").lower() != "true",
        help=("skip forearm diagnostic estimation; TELEOP_FOREARM_FUSION=true "
              "enables diagnostics only, never a live orientation source switch"),
    )
    parser.add_argument(
        "--forearm-maximum-source-age-s",
        type=float,
        default=0.20,
        help=(
            "maximum capture age for the asynchronous RGB-D forearm anchor; "
            "older results fall back to MANO without blocking HaMeR"
        ),
    )
    parser.add_argument(
        "--forearm-rate-hz",
        type=float,
        default=8.0,
        help=(
            "maximum asynchronous RGB-D forearm fit rate; the low-weight "
            "anchor is latest-only and does not need to run at HaMeR rate"
        ),
    )
    parser.add_argument("--left-hand", action="store_true")
    parser.add_argument("--fixed-left-hand", action="store_true",
                        help="lock all live detection, inference and pose identity to the known left hand")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument(
        "--display-backend", choices=("auto", "local", "sidecar"), default="auto",
        help="auto uses a GUI sidecar when HaMeR OpenCV is headless",
    )
    parser.add_argument(
        "--display-helper-python",
        default=DEFAULT_MEDIAPIPE_PYTHON,
        help="Python with a GUI-enabled OpenCV build for the display sidecar",
    )
    parser.add_argument(
        "--display-rate-hz",
        type=float,
        default=15.0,
        help="maximum camera-window refresh rate; key polling uses the same rate",
    )
    parser.add_argument(
        "--inference-cpu-affinity",
        default="",
        help="optional taskset CPU list reserved for HaMeR threads",
    )
    parser.add_argument(
        "--capture-cpu-affinity",
        default="",
        help="optional CPU list for RealSense recording/alignment and ROI capture",
    )
    parser.add_argument(
        "--sidecar-cpu-affinity",
        default="",
        help="optional taskset CPU list for MediaPipe and GUI helper processes",
    )
    parser.add_argument("--no-mesh-overlay", action="store_true",
                        help="disable the MANO mesh overlay")
    parser.add_argument("--show-wrist-axes", action="store_true",
                        help="exact-frame raw/processed wrist axes and fixed-origin orientation views")
    parser.add_argument("--live-rgb-preview", action="store_true",
                        default=os.environ.get("TELEOP_LIVE_RGB_PREVIEW", "false").lower() == "true",
                        help="current camera image beside the exact-frame pose diagnostic; no old axes on new RGB")
    parser.add_argument("--single-camera-preview", action="store_true",
                        default=os.environ.get("TELEOP_SINGLE_CAMERA_PREVIEW", "false").lower() == "true",
                        help="show only the inference camera image with the actual control axes")
    parser.add_argument(
        "--mesh-renderer",
        choices=("teleoperation-core", "legacy-depth"),
        default="teleoperation-core",
        help=(
            "teleoperation-core uses the supplied archive's complete exact-frame "
            "MANO pair (default); legacy-depth keeps the former cross-frame display"
        ),
    )
    parser.add_argument("--duration-s", type=float, default=0.0,
                        help="0 means run until q/ESC outside experiment mode")
    parser.add_argument("--positive-view-bias-gain", type=float,
                        default=float(os.environ.get("TELEOP_POSITIVE_VIEW_BIAS_GAIN", "0")),
                        help="optional calibrated horizontal-view correction; zero preserves the previous estimator")
    parser.add_argument("--imu-calibrated-pose", action="store_true",
                        default=os.environ.get("TELEOP_IMU_CALIBRATED_POSE", "false").lower() == "true",
                        help="opt-in RGB-D pose correction calibrated offline against IMU; no runtime IMU input")
    parser.add_argument("--precise-orientation", action="store_true",
                        default=os.environ.get("TELEOP_PRECISE_ORIENTATION", "false").lower() == "true",
                        help="reduce noisy orientation updates; responsive gain requires a consistent recent turn")
    parser.add_argument("--camera-resolution", choices=("640x480", "1280x720"),
                        default=os.environ.get("TELEOP_CAMERA_RESOLUTION", "640x480"),
                        help="native color and depth profile at 30 Hz; 1280x720 is an observation-quality trial")
    parser.add_argument("--countdown-s", type=float, default=1.0)
    parser.add_argument("--experiment", choices=EXPERIMENTS)
    parser.add_argument(
        "--experiment-jsonl-only",
        action="store_true",
        help=(
            "record exact MANO/pose/timing JSONL without synchronous RGB, "
            "depth PNG, or overlay-video writes"
        ),
    )
    parser.add_argument(
        "--record-after-control-enabled",
        action="store_true",
        help=(
            "with --experiment, begin evidence rows only on the first valid "
            "camera C reference and continue through temporary tracking loss"
        ),
    )
    parser.add_argument("--output-root", default=str(
        REPOSITORY_ROOT / "datasets/development_usb2/hamer_palm_stability"))
    parser.add_argument("--checkpoint", default=str(
        PACKAGE_DIR / "_DATA/hamer_ckpts/checkpoints/hamer.ckpt"))
    parser.add_argument("--data-root", default=str(PACKAGE_DIR / "_DATA"))
    parser.add_argument(
        "--realsense-sdk-site-packages",
        default=DEFAULT_REALSENSE_SITE_PACKAGES,
    )
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--pure-view-correction", action="store_true",
                        help="frozen calibrated perspective crop and full camera-axis restoration; no learned correction")
    parser.add_argument("--teleop-udp-host", default="",
                        help="optional handarm_hamer_pose_v1 destination; empty disables UDP")
    parser.add_argument("--teleop-udp-port", type=int, default=5010)
    parser.add_argument("--palm-hull-depth", action="store_true", help="Recover sparse centre depth from measured pixels inside the same palm.")
    parser.add_argument("--finger-surface-library", help="Measure MANO distal-surface gaps with this FCL library")
    parser.add_argument("--finger-landmarks", action="store_true",
                        help="transmit same-frame wrist-local OpenPose landmarks and bind C to one hand")
    parser.add_argument(
        "--teleop-maximum-pipeline-latency-s",
        type=float,
        default=0.20,
        help=(
            "producer freshness ceiling; overdue poses become identity-preserving "
            "invalid heartbeats and never re-zero control"
        ),
    )
    return parser.parse_args()


def _apply_process_cpu_affinity(cpu_affinity: str) -> None:
    affinity = str(cpu_affinity).strip()
    if not affinity:
        return
    completed = subprocess.run(
        ["taskset", "-apc", affinity, str(os.getpid())],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if completed.returncode != 0:
        raise SystemExit(
            "cannot apply HaMeR CPU affinity {}: {}".format(
                affinity, completed.stdout.strip()
            )
        )
    print("HaMeR/capture CPU affinity: {}".format(affinity), flush=True)


def _apply_thread_cpu_affinity(cpu_affinity: str) -> None:
    if not str(cpu_affinity).strip():
        return
    result = subprocess.run(
        ["taskset", "-pc", str(cpu_affinity), str(threading.get_native_id())],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        raise RuntimeError("cannot set capture thread affinity: " + result.stdout)


def _prepare_live_model(runner, args, ring_orientation_source):
    """Prepare the model and wrist geometry before using a hand ROI for inference."""
    runner.load()
    warmup_s = runner.warmup()
    print(
        "HaMeR/MANO warm-up complete in {:.1f} ms".format(1000.0 * warmup_s),
        flush=True,
    )
    mano_topology = runner.mano_faces()
    wrist_definitions = {}
    if (args.finger_landmarks or args.control_reference == "mano-wrist-ring" or
            (args.control_reference == "mano-five-point-palm" and
             args.wrist_depth_mode not in ("joint0-surface", "palm-skin"))):
        for physical_is_right in (False, True):
            neutral_vertices, neutral_joints = runner.neutral_mano_geometry(
                physical_is_right
            )
            wrist_definitions[physical_is_right] = build_mano_wrist_definition(
                neutral_vertices,
                neutral_joints,
                mano_topology,
                physical_is_right,
            )
    if args.control_reference in ("mano-wrist-ring", "mano-five-point-palm"):
        print(
            ("control reference: MANO FIVE-POINT PALM, wrist joint 0 origin; "
             "X=palm-out, Y=index-to-little, Z=wrist-to-MCP-mean; "
             + ("joint-0 local RGB-D + model surface offset; no wrist ring"
              if args.wrist_depth_mode == "joint0-surface" else
              "direct measured palm skin depth; no internal model offset"
              if args.wrist_depth_mode == "palm-skin" else
              "wrist loop used only for shared depth positioning")
             if args.control_reference == "mano-five-point-palm" else
             "control reference: MANO 16-vertex wrist ring, " + ring_orientation_source),
            flush=True,
        )
    else:
        print(
            "control reference: legacy MANO joint 0 + MCP palm axes",
            flush=True,
        )
    surface_meter = runner.distal_surface_meter(
        args.finger_surface_library, include_little=os.environ.get("US_INCLUDE_LITTLE") == "1") if args.finger_surface_library else None
    return warmup_s, mano_topology, wrist_definitions, surface_meter


def main() -> int:
    args = _parse_args()
    ring_orientation_source = (
        HAMER_ROOT_WRIST if args.wrist_depth_mode == "wrist-center-offset"
        else "HAMER_MANO_WRIST_RING_16_IRLS_KABSCH"
    )
    if args.wrist_depth_mode == "wrist-center-offset" and args.control_reference != "mano-wrist-ring":
        raise SystemExit("wrist-center-offset requires --control-reference mano-wrist-ring")
    if args.pure_view_correction:
        if (not args.fixed_left_hand or args.control_reference != "mano-wrist-ring"
                or args.wrist_depth_mode != "wrist-center-offset" or not args.show_wrist_axes):
            raise SystemExit("pure view correction live mode requires fixed left hand, wrist-center-offset and wrist-axis display; use run.sh")
        if args.imu_calibrated_pose or args.precise_orientation or args.positive_view_bias_gain != 0.0:
            raise SystemExit("pure view correction cannot be combined with learned or legacy orientation corrections")
    if args.wrist_depth_mode == "joint0-surface" and args.control_reference != "mano-five-point-palm":
        raise SystemExit("--wrist-depth-mode joint0-surface requires --control-reference mano-five-point-palm")
    if args.imu_calibrated_pose and args.positive_view_bias_gain != 0.0:
        raise SystemExit("--imu-calibrated-pose cannot be stacked with --positive-view-bias-gain")
    if args.precise_orientation and (args.imu_calibrated_pose or args.positive_view_bias_gain != 0.0):
        raise SystemExit("--precise-orientation uses the unfused wrist measurement; disable experimental view/depth corrections")
    if args.imu_calibrated_pose and args.camera_resolution != "640x480":
        raise SystemExit("the experimental RGB-D calibration is only defined for 640x480")
    _apply_process_cpu_affinity(args.inference_cpu_affinity)
    # Capture, display and GPU submission share this Python process. The
    # default 5 ms interpreter handoff repeatedly delayed GPU submissions
    # under the recorded concurrent workload. Bound that wait without
    # changing inference, frame freshness or any motion/filter parameter.
    sys.setswitchinterval(min(sys.getswitchinterval(), 0.001))
    # KLT runs beside inference on the same small CPU set. OpenCV's default
    # 12-worker pool was competing with HaMeR and increasing frame-age tails.
    # The same image operations remain in place; only CPU scheduling changes.
    cv2.setNumThreads(1)
    if not 0.0 < args.roi_smoothing_alpha <= 1.0:
        raise SystemExit("--roi-smoothing-alpha must be in (0, 1]")
    if args.orientation_filter_time_constant_s <= 0.0:
        raise SystemExit("--orientation-filter-time-constant-s must be > 0")
    if not (
        0.0 <= args.orientation_filter_min_gain
        <= args.orientation_filter_max_gain <= 1.0
    ):
        raise SystemExit(
            "orientation filter gains must satisfy 0 <= min <= max <= 1")
    if not (
        0.0 < args.orientation_filter_soft_deg
        < args.orientation_filter_hard_deg
        < 180.0
    ):
        raise SystemExit(
            "orientation filter thresholds must satisfy "
            "0 < soft-deg < hard-deg < 180"
        )
    if not (
        0.0 <= args.orientation_filter_motion_start_deg
        < args.orientation_filter_motion_full_deg
        < args.orientation_filter_hard_deg
    ):
        raise SystemExit(
            "orientation motion thresholds must satisfy "
            "0 <= start < full < hard-deg")
    if not 0.0 <= args.forearm_fusion_max_weight <= 0.35:
        raise SystemExit("--forearm-fusion-max-weight must be in [0, 0.35]")
    if not 0.05 <= args.forearm_maximum_source_age_s <= 0.50:
        raise SystemExit(
            "--forearm-maximum-source-age-s must be in [0.05, 0.50]"
        )
    if not 1.0 <= args.forearm_rate_hz <= 15.0:
        raise SystemExit("--forearm-rate-hz must be in [1, 15]")
    if not 0 <= args.hand_miss_grace_frames <= 30:
        raise SystemExit("--hand-miss-grace-frames must be in [0, 30]")
    if not 0.0 <= args.hand_miss_grace_s <= 1.0:
        raise SystemExit("--hand-miss-grace-s must be in [0, 1]")
    if not 1.0 <= args.display_rate_hz <= 30.0:
        raise SystemExit("--display-rate-hz must be in [1, 30]")
    if not 0.05 <= args.teleop_maximum_pipeline_latency_s <= 1.0:
        raise SystemExit(
            "--teleop-maximum-pipeline-latency-s must be in [0.05, 1.0]"
        )
    if args.teleop_udp_host and args.no_display:
        raise SystemExit(
            "live teleoperation requires the camera window because C is the "
            "only control-enable/reference action"
        )
    ready_file = os.environ.get("US_CAMERA_READY_FILE")
    robot_ready_path = Path(ready_file) if ready_file else None
    if robot_ready_path is not None and (not args.auto_roi_mediapipe or args.no_display):
        raise SystemExit("Teleoperation startup requires the interactive camera preflight")
    try:
        process_singleton = ProcessSingleton()
    except RuntimeError as exc:
        raise SystemExit("HaMeR live startup refused: {}".format(exc))
    sdk_path = Path(args.realsense_sdk_site_packages)
    if sdk_path.is_dir() and str(sdk_path) not in sys.path:
        sys.path.append(str(sdk_path))
    if args.experiment and args.duration_s <= 0.0:
        args.duration_s = 25.0
    if args.experiment_jsonl_only and not args.experiment:
        raise SystemExit("--experiment-jsonl-only requires --experiment")
    if args.record_after_control_enabled and (
        not args.experiment or not args.teleop_udp_host
    ):
        raise SystemExit(
            "--record-after-control-enabled requires --experiment and live UDP"
        )
    is_right = False if args.fixed_left_hand else not args.left_hand
    if args.fixed_left_hand:
        print("Hand identity: FIXED LEFT (other hands excluded; label flips require fresh spatial continuity).", flush=True)
    runner = HamerCropInference(
        args.checkpoint,
        data_root=args.data_root,
        device="cuda:0",
        precision=args.precision,
        perspective_correction=args.pure_view_correction,
        freeze_betas=False,
        source_frame="camera_color_optical_frame",
        timestamp_clock_domain="d455_device_global_time_ms",
    )
    if args.pure_view_correction:
        print("模式：纯视角矫正；原始 HaMeR 权重；每帧只运行一次模型。", flush=True)
    asset_status = runner.asset_status()
    if not all(asset_status[key] for key in (
        "checkpoint_exists", "model_config_exists", "mano_right_exists",
        "mano_mean_params_exists")):
        raise SystemExit("HaMeR assets are incomplete: " + repr(asset_status))

    camera_width, camera_height = map(int, args.camera_resolution.split("x"))
    capture = D455Capture(width=camera_width, height=camera_height, fps=30, require_superspeed=False,
                         record_path=os.environ.get("TELEOP_RGBD_RECORDING_FILE"))
    output_dir: Optional[Path] = None
    records_file = None
    video = None
    full_experiment_recording = False
    experiment_recording_active = not args.record_after_control_enabled
    experiment_recording_started_wall_ns: Optional[int] = None
    experiment_reference_token = ""
    latest_reference_token = ""
    pre_c_finger_samples = []
    measurement_ready_announced = False
    stop = threading.Event()
    worker: Optional[threading.Thread] = None
    display_worker: Optional[threading.Thread] = None
    display: Optional[LiveDisplay] = None
    detector_sidecar: Optional[MediaPipeDetectionSidecar] = None
    async_detector: Optional[AsyncMediaPipeDetection] = None
    gpu_sampler = GPUMemorySampler()
    slot = LatestFrameSlot()
    preview_slot = LatestFrameSlot()
    overlay_state = LatestDisplayOverlay()
    pose_display = RelativeWristPoseDisplay()
    # C is an operator clutch.  Perception dropouts produce invalid/zero
    # heartbeats but may never cancel or silently replace the captured robot
    # reference; only another C or camera shutdown changes that reference.
    teleop_control_gate = TeleopControlGate(
        retain_reference_until_operator_action=True,
        confirmation_delay_s=2.0,
        require_hand_landmarks=args.finger_landmarks,
    )
    view_bias_correction = CameraViewBiasCorrection(args.positive_view_bias_gain)
    imu_calibrated_pose = ImuCalibratedPalmCorrector(
        REPOSITORY_ROOT / "perception_hamer/config/imu_guided_palm_20260912.json",
        enabled=args.imu_calibrated_pose,
    )
    pending = PendingReinitialization()
    # Full frames already stream to JSONL. Keeping their meshes and nested
    # diagnostics alive only to count them made memory/GC work grow per run.
    session_record_count = 0
    session_timing_records = []
    previous_joint_quaternion = None
    previous_control_quaternion = None
    # Keep translation alive when only the monocular MANO orientation channel
    # fails its innovation gate.  This state is cleared on every real
    # no-hand/ROI discontinuity, so a held rotation never crosses a reacquire.
    last_valid_control_rotation = None
    previous_control_depth_m = None
    previous_control_depth_monotonic = None
    previous_quality_bbox = None
    wrist_depth_filter = (
        ProximalWristDepthFilter()
        if args.wrist_depth_mode == "proximal-surface" else None
    )
    confirm_large_turns = args.orientation_filter_large_angle_mode == "confirm"
    filter_type = ConfirmedWristSO3Filter if confirm_large_turns else CausalWristSO3Filter
    orientation_filter = filter_type(
        CausalWristSO3FilterConfig(
            time_constant_s=.40 if args.precise_orientation else args.orientation_filter_time_constant_s,
            motion_consistency_window_s=.40 if args.precise_orientation else 0.0,
            minimum_gain=args.orientation_filter_min_gain,
            maximum_gain=args.orientation_filter_max_gain,
            motion_gain_start_deg=args.orientation_filter_motion_start_deg,
            motion_gain_full_deg=args.orientation_filter_motion_full_deg,
            innovation_soft_deg=args.orientation_filter_soft_deg,
            innovation_hard_deg=args.orientation_filter_hard_deg,
            large_angle_mode=("reject" if confirm_large_turns else args.orientation_filter_large_angle_mode),
        )
    )
    print(
        "MANO wrist SO(3) large-angle mode: {}{}".format(
            args.orientation_filter_large_angle_mode.upper(),
            {"follow": " (pass through)", "reject": " (hard rejection)",
             "confirm": " (recover after consistent fresh measurements)"}[args.orientation_filter_large_angle_mode],
        ),
        flush=True,
    )
    forearm_fusion_config = ForearmFusionConfig(
        maximum_fusion_weight=float(args.forearm_fusion_max_weight)
    )
    forearm_estimator = (
        None
        if args.disable_forearm_fusion
        else LatestOnlyForearmEstimator(
            forearm_fusion_config,
            maximum_rate_hz=args.forearm_rate_hz,
            use_process=True,
        )
    )
    forearm_context_generation = 0
    calibrator = RobustBetasCalibrator(required_samples=30, maximum_samples=60)
    processed = 0
    valid_count = 0
    valid_control_packets = 0
    last_processed_capture_sequence: Optional[int] = None
    started_monotonic = 0.0
    teleop_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if args.teleop_udp_host else None
    teleop_session_id = "hamer-live-{}-{}".format(os.getpid(), int(time.time()))
    if teleop_socket is not None:
        print(
            "Gazebo teleoperation is LOCKED. Hold the hand at the desired "
            "zero pose and press C in the camera window to enable control.",
            flush=True,
        )
    teleop_skipped_since_report = 0
    teleop_last_warning_at = 0.0
    last_roi_reacquire_at = -float("inf")
    last_preflight_reason = "starting"
    warmup_s = 0.0
    model_worker = None
    model_startup = None
    observation_worker = None
    observation_future = None
    observation_directory = os.environ.get("TELEOP_OBSERVATION_DIRECTORY")
    last_observation_saved = -float("inf")
    try:
        if observation_directory:
            observation_directory = Path(observation_directory)
            observation_directory.mkdir(parents=True, exist_ok=True)
            observation_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sensor-snapshot")
        if robot_ready_path is None:
            warmup_s, mano_topology, wrist_definitions, surface_meter = _prepare_live_model(
                runner, args, ring_orientation_source)
        # Native RealSense/SQLite workers inherit the calling thread's CPU
        # set. Keep them off the inference cores, then restore only this
        # thread; do not repin all the newly created SDK workers afterward.
        inference_cpus = os.sched_getaffinity(0)
        try:
            _apply_thread_cpu_affinity(args.capture_cpu_affinity)
            capture.start()
        finally:
            os.sched_setaffinity(0, inference_cpus)
        seed_frame = capture.wait_for_stable_frames(consecutive=8)
        if not args.no_display:
            display = LiveDisplay(
                ("HaMeR Q_t B0 - RealSense wrist centre" if args.pure_view_correction
                 else "RealSense HaMeR/MANO | " + os.environ.get("TELEOP_LABEL","TELEOP")),
                args.display_helper_python,
                SCRIPT_DIR / "display_frame_stream.py",
                backend=args.display_backend,
                cpu_affinity=args.sidecar_cpu_affinity,
            )
        if robot_ready_path is not None:
            # The same D455 and window are used throughout. Only the model
            # worker touches HaMeR until its result is collected below.
            model_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hamer-startup")
            model_startup = model_worker.submit(_prepare_live_model, runner, args, ring_orientation_source)
        seed_validation: Dict[str, Any]
        if args.auto_roi_mediapipe:
            detector_sidecar = MediaPipeDetectionSidecar(
                seed_frame.rgb.shape[1], seed_frame.rgb.shape[0],
                args.mediapipe_min_detection_confidence,
                cpu_affinity=args.sidecar_cpu_affinity,
                fixed_left_hand=args.fixed_left_hand,
                finger_shapes=args.finger_landmarks,
            )
            async_detector = AsyncMediaPipeDetection(
                detector_sidecar,
                hand_presence_timeout_s=args.hand_presence_timeout_s,
                confirmation_frames=2,
                negative_grace_frames=args.hand_miss_grace_frames,
                negative_grace_s=args.hand_miss_grace_s,
                fixed_left_hand=args.fixed_left_hand,
            )
            preflight_gate = ConsecutiveHandDetectionGate(
                required_frames=max(2, int(args.hand_confirm_frames)),
                minimum_iou=0.40,
            )
            wait_for_hand_s = float(args.wait_for_hand_s)
            deadline = None
            attempts = 0
            detection_results = 0
            last_detection_version = 0
            stable_detection = None
            preflight_started_at = time.monotonic()
            last_wait_log_at = -float("inf")
            early_c_notice_until = -float("inf")
            last_preflight_reason = "waiting_for_first_detection"
            while True:
                attempts += 1
                if model_startup is not None and model_startup.done():
                    warmup_s, mano_topology, wrist_definitions, surface_meter = model_startup.result()
                    model_startup = None
                robot_ready = robot_ready_path is None or robot_ready_path.is_file()
                startup_ready = robot_ready and model_startup is None
                if startup_ready and deadline is None and wait_for_hand_s > 0.0:
                    deadline = time.monotonic() + wait_for_hand_s
                async_detector.submit(seed_frame.rgb)
                (
                    last_detection_version, detection, _detection_monotonic,
                ) = async_detector.latest_after(
                    last_detection_version
                )
                if detection is not None:
                    detection_results += 1
                    confirmed_detection = preflight_gate.observe(detection)
                    if detection.get("valid"):
                        last_preflight_reason = "confirming {}/{}".format(
                            preflight_gate.count, preflight_gate.required_frames
                        )
                    else:
                        last_preflight_reason = str(
                            detection.get("reason", "not_valid")
                        )
                        stable_detection = None
                    if confirmed_detection is not None and startup_ready:
                        stable_detection = confirmed_detection
                        last_preflight_reason = "stable active hand - auto starting"
                if display is not None:
                    preview = cv2.cvtColor(seed_frame.rgb, cv2.COLOR_RGB2BGR)
                    cv2.putText(
                        preview,
                        "Show the complete hand and wrist inside the image",
                        (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 255, 255), 2, cv2.LINE_AA,
                    )
                    cv2.putText(
                        preview,
                        "Recommended distance: 0.45 - 0.80 m",
                        (18, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 255), 1, cv2.LINE_AA,
                    )
                    cv2.putText(
                        preview,
                        "Detector: {}".format(last_preflight_reason),
                        (18, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.50,
                        (0, 180, 255), 1, cv2.LINE_AA,
                    )
                    cv2.putText(
                        preview,
                        "Preflight display/detect loop: {:.1f} Hz".format(
                            attempts/max(1.0e-9, time.monotonic()-preflight_started_at)
                        ),
                        (18, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.50,
                        (255, 255, 0), 1, cv2.LINE_AA,
                    )
                    if stable_detection is not None:
                        x1, y1, x2, y2 = np.rint(
                            stable_detection["bbox"]
                        ).astype(int)
                        cv2.rectangle(preview, (x1, y1), (x2, y2), (80, 255, 80), 2)
                        cv2.putText(
                            preview,
                            (
                                "C / Enter / Space / double-click to confirm"
                                if args.require_hand_confirmation
                                else "AUTO START - active hand selected"
                            ),
                            (18, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (80, 255, 80), 2, cv2.LINE_AA,
                        )
                    if robot_ready_path is not None:
                        status = "Robot: {}   HaMeR: {}".format(
                            "ready" if robot_ready else "moving to start pose",
                            "loading" if model_startup is not None else "ready")
                        cv2.putText(preview, status, (18, 164), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.55, (0, 255, 255), 2, cv2.LINE_AA)
                        if time.monotonic() < early_c_notice_until:
                            _draw_calibration_notice(preview, "C received early - press C when wrist tracking is ready")
                    else:
                        cv2.putText(preview, "PREFLIGHT ONLY - HaMeR / MANO IS OFF", (18, 164),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 255), 2, cv2.LINE_AA)
                    if not display.show(preview) or display.stop_requested:
                        return 0
                    if attempts == 1 and robot_ready_path is not None:
                        print("RealSense 首帧已送入实时预览。机械臂和模型就绪后可标定。", flush=True)
                confirmed_by_user = bool(
                    args.auto_confirm_hand or not args.require_hand_confirmation
                )
                if display is not None and display.pop_confirm_request():
                    confirmed_by_user = True
                    if robot_ready_path is not None and teleop_socket is not None:
                        if startup_ready and stable_detection is not None:
                            _request_camera_zero(teleop_control_gate, pose_display)
                        else:
                            early_c_notice_until = time.monotonic() + 2.0
                            print("C 已收到。正在等待臂手、模型或左手检测就绪；看到 C = SET ZERO 后再按一次。", flush=True)
                if startup_ready and confirmed_by_user and stable_detection is not None:
                    seed_validation = dict(stable_detection)
                    seed_validation["attempts"] = attempts
                    seed_validation["detection_results"] = detection_results
                    seed_validation["explicit_user_confirmation"] = not bool(
                        args.auto_confirm_hand or not args.require_hand_confirmation
                    )
                    seed_validation["automatic_active_hand_selection"] = not bool(
                        args.require_hand_confirmation
                    )
                    break
                if display is None and args.require_hand_confirmation:
                    raise RuntimeError(
                        "headless preflight cannot use --require-hand-confirmation"
                    )
                if deadline is not None and time.monotonic() >= deadline:
                    raise RuntimeError(
                        "MediaPipe hand-presence preflight timed out: "
                        + repr(_hand_preflight_timeout_diagnostics(
                            last_preflight_reason,
                            attempts,
                            detection_results,
                            wait_for_hand_s,
                        ))
                    )
                log_now = time.monotonic()
                if log_now - last_wait_log_at >= 2.0:
                    print("Waiting for a visible hand in the RealSense image...",
                          file=sys.stderr, flush=True)
                    last_wait_log_at = log_now
                seed_frame = capture.wait_for_frame()
            bbox = np.asarray(seed_validation["bbox"], dtype=np.float64)
            is_right = bool(seed_validation["is_right"])
        elif args.bbox:
            bbox = np.asarray(args.bbox, dtype=np.float64)
            seed_validation = {
                "valid": True,
                "hand_presence_validated": False,
                "source": "unverified_cli_bbox",
            }
        else:
            bbox = _select_bbox(seed_frame.rgb)
            seed_validation = {
                "valid": True,
                "hand_presence_validated": True,
                "source": "human_mouse_selection",
            }
        # Wrist depth uses the MANO surface even when the preview hides the mesh.
        mano_faces = None if args.no_mesh_overlay else mano_topology
        tracker = KLTTrackerROIProvider(
            initial_bbox=bbox,
            is_right=is_right,
            bbox_smoothing_alpha=args.roi_smoothing_alpha,
            minimum_visible_fraction=0.35,
        )
        # Initialize inside the capture worker on the exact frame it publishes.
        # The sidecar can take hundreds of milliseconds; using its older input
        # as KLT's previous frame caused an immediate loss followed by permanent
        # not_initialized results.
        pending.set(bbox, is_right)
        worker = threading.Thread(
            target=_capture_worker,
            args=(capture, tracker, slot, preview_slot if display is not None else None,
                  pending, async_detector, stop, args.capture_cpu_affinity),
            daemon=True,
        )
        worker.start()
        gpu_sampler.start()
        if display is not None:
            display_worker = threading.Thread(
                target=_display_worker,
                args=(
                    display,
                    preview_slot,
                    overlay_state,
                    pose_display,
                    teleop_control_gate,
                    async_detector,
                    stop,
                    args.mesh_renderer,
                    args.display_rate_hz,
                    args.show_wrist_axes,
                    args.live_rgb_preview,
                    args.single_camera_preview,
                    args.control_reference,
                ),
                name="hamer-live-preview",
                daemon=True,
            )
            display_worker.start()

        if args.experiment:
            output_root = Path(args.output_root).resolve()
            suffix = time.strftime("%Y%m%dT%H%M%S")
            output_dir = output_root / f"{args.experiment}_{suffix}"
            output_dir.mkdir(parents=True, exist_ok=False)
            records_file = (output_dir / "frames.jsonl").open("x", encoding="utf-8")
            full_experiment_recording = not args.experiment_jsonl_only
            if full_experiment_recording:
                (output_dir / "rgb").mkdir()
                (output_dir / "aligned_depth").mkdir()
                video = cv2.VideoWriter(
                    str(output_dir / "axes_overlay.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    20.0,
                    (1280, 480) if args.mesh_renderer == "teleoperation-core"
                    else (640, 480),
                )
                if not video.isOpened():
                    raise RuntimeError("failed to open OpenCV overlay video")

        last_version = 0
        presence_state: Dict[str, Any] = {
            "valid": True,
            "reason": "manual_presence_contract",
            "generation": 0,
            "active_hand_generation": 0,
            "active_hand_is_right": bool(is_right),
            "detection_age_s": 0.0,
            "confirmed_detection": None,
        }
        if async_detector is not None:
            presence_state = async_detector.presence_snapshot()
        last_presence_valid = bool(presence_state["valid"])
        last_presence_generation = int(presence_state["generation"])
        countdown_started = time.monotonic()
        last_packet = None
        while time.monotonic() - countdown_started < args.countdown_s:
            last_version, packet = slot.get_after(last_version)
            if packet is None:
                continue
            last_packet = packet
            if async_detector is not None:
                presence_state = async_detector.presence_snapshot()
                if not presence_state["valid"] and not packet.roi.lost:
                    pending.request_reset()
                last_presence_valid = bool(presence_state["valid"])
                last_presence_generation = int(presence_state["generation"])
            remaining = max(0.0, args.countdown_s - (time.monotonic() - countdown_started))
            overlay_state.update(
                None, None, 0.0,
                "{} starts in {:.1f}s".format(args.experiment or "LIVE", remaining),
                mano_faces, None, None, int(presence_state["generation"]),
            )
            pose_display.invalidate(
                "live_countdown", int(presence_state["generation"])
            )
            if display is not None and display.stop_requested:
                break
        started_monotonic = time.monotonic()

        while args.duration_s <= 0.0 or time.monotonic() - started_monotonic < args.duration_s:
            if display is not None and display.stop_requested:
                break
            last_version, packet = slot.get_after(last_version)
            if packet is None:
                break
            sample_loop_started_monotonic = time.monotonic()
            if args.finger_landmarks and async_detector is not None:
                async_detector.submit(packet.frame.rgb, packet.frame.color_frame_number,
                                      inference_frame=True)
            capture_monotonic_s = (
                float(packet.frame.host_monotonic_ns_alignment_completed)
                / 1.0e9
            )
            inference_call_started_monotonic = None
            inference_call_completed_monotonic = None
            last_packet = packet
            processed += 1
            result = None
            estimates = None
            failure_reason = ""
            projection_source_bbox = None
            teleoperation_core_render = None
            pose_packet_payload = None
            pose_failure_reason = ""
            forearm_observation = None
            forearm_async_diagnostics = {
                "usable": False,
                "reason": (
                    "forearm_fusion_disabled"
                    if forearm_estimator is None
                    else "no_forearm_job_submitted"
                ),
            }
            crop_quality_score = 0.0
            timestamp_s = packet.frame.color_timestamp_ms / 1000.0
            if async_detector is not None:
                presence_state = async_detector.presence_snapshot()
            else:
                presence_state = {
                    "valid": True,
                    "reason": "manual_presence_contract",
                    "generation": 0,
                    "active_hand_generation": 0,
                    "active_hand_is_right": bool(is_right),
                    "detection_age_s": 0.0,
                    "confirmed_detection": None,
                }
            presence_valid = bool(presence_state["valid"])
            presence_generation = int(presence_state["generation"])
            active_hand_generation = int(
                presence_state.get("active_hand_generation", 0)
            )
            presence_interval_changed = (
                presence_generation != last_presence_generation
            )
            if presence_interval_changed:
                orientation_filter.reset()
                previous_joint_quaternion = None
                previous_control_quaternion = None
                last_valid_control_rotation = None
                previous_control_depth_m = None
                previous_control_depth_monotonic = None
                previous_quality_bbox = None
                forearm_context_generation += 1
            confirmed_detection = presence_state.get("confirmed_detection")
            roi_alignment = (
                {"valid": True, "iou": 1.0,
                 "normalized_center_distance": 0.0, "reason": "manual"}
                if async_detector is None
                else _roi_detector_alignment(packet.roi, presence_state)
            )
            if not presence_valid:
                failure_reason = "no_real_hand:" + str(presence_state["reason"])
                # KLT is only a fast interpolation mechanism.  It must not
                # survive independent evidence that the real hand disappeared.
                if last_presence_valid or not packet.roi.lost:
                    pending.request_reset()
            elif presence_interval_changed:
                # Never resume from the old background/hand track.  A new
                # continuous presence interval always starts from MediaPipe's
                # newly confirmed bbox and produces a new HaMeR result.
                if confirmed_detection is not None:
                    detected_is_right = bool(confirmed_detection["is_right"])
                    if detected_is_right != is_right:
                        is_right = detected_is_right
                        orientation_filter.reset()
                        previous_joint_quaternion = None
                        previous_control_quaternion = None
                        last_valid_control_rotation = None
                        previous_control_depth_m = None
                        previous_control_depth_monotonic = None
                        calibrator.reset()
                        runner.reset_shape()
                        runner.freeze_betas = False
                    pending.set(confirmed_detection["bbox"], detected_is_right)
                    failure_reason = "hand_reacquiring:new_presence_interval"
                else:
                    pending.request_reset()
                    failure_reason = "hand_reacquiring:awaiting_confirmed_bbox"
            elif packet.roi.lost or packet.roi.bbox is None:
                forearm_context_generation += 1
                previous_control_depth_m = None
                previous_control_depth_monotonic = None
                previous_quality_bbox = None
                failure_reason = "roi_lost:" + packet.roi.reason
                reacquire_now = time.monotonic()
                if reacquire_now - last_roi_reacquire_at >= max(
                    0.2, float(args.roi_reacquire_period_s)
                ):
                    last_roi_reacquire_at = reacquire_now
                    if confirmed_detection is not None:
                        detected_is_right = bool(confirmed_detection["is_right"])
                        if detected_is_right != is_right:
                            is_right = detected_is_right
                            orientation_filter.reset()
                            previous_joint_quaternion = None
                            previous_control_quaternion = None
                            last_valid_control_rotation = None
                            previous_control_depth_m = None
                            previous_control_depth_monotonic = None
                            calibrator.reset()
                            runner.reset_shape()
                            runner.freeze_betas = False
                        pending.set(confirmed_detection["bbox"], detected_is_right)
                        failure_reason = "roi_reacquiring:mediapipe_bbox"
            elif not roi_alignment["valid"]:
                forearm_context_generation += 1
                # A real hand elsewhere in the image does not validate this
                # crop.  Block HaMeR and force a detector-anchored correction.
                previous_control_depth_m = None
                previous_control_depth_monotonic = None
                previous_quality_bbox = None
                if confirmed_detection is not None:
                    pending.set(
                        confirmed_detection["bbox"],
                        bool(confirmed_detection["is_right"]),
                    )
                failure_reason = (
                    "roi_detector_mismatch:iou={:.3f},center={:.3f}".format(
                        roi_alignment["iou"],
                        roi_alignment["normalized_center_distance"],
                    )
                )
            else:
                try:
                    inference_call_started_monotonic = time.monotonic()
                    try:
                        geometry_arguments = ({"camera_intrinsics": packet.frame.color_intrinsics}
                                              if args.pure_view_correction else {})
                        candidate_result = runner.infer(
                            packet.frame.rgb,
                            packet.roi.bbox,
                            is_right,
                            timestamp_s,
                            **geometry_arguments,
                        )
                    finally:
                        inference_call_completed_monotonic = time.monotonic()
                    post_presence = (
                        None
                        if async_detector is None
                        else async_detector.presence_snapshot()
                    )
                    if (
                        post_presence is not None
                        and (
                            not post_presence["valid"]
                            or int(post_presence["generation"])
                            != presence_generation
                        )
                    ):
                        # HaMeR is slower than MediaPipe.  A disappearance can
                        # therefore be detected while inference is in flight;
                        # discard that result before calibration, display and
                        # UDP rather than leaking one final ghost-hand packet.
                        presence_state = post_presence
                        presence_valid = bool(post_presence["valid"])
                        post_presence_generation = int(
                            post_presence["generation"]
                        )
                        post_generation_changed = bool(
                            post_presence_generation != presence_generation
                        )
                        presence_generation = post_presence_generation
                        active_hand_generation = int(
                            post_presence.get("active_hand_generation", 0)
                        )
                        presence_interval_changed = bool(
                            presence_interval_changed
                            or post_generation_changed
                        )
                        confirmed_detection = post_presence.get(
                            "confirmed_detection"
                        )
                        if not presence_valid:
                            forearm_context_generation += 1
                            previous_control_depth_m = None
                            previous_control_depth_monotonic = None
                            previous_quality_bbox = None
                            pending.request_reset()
                            failure_reason = "no_real_hand:" + str(
                                post_presence["reason"]
                            )
                        elif confirmed_detection is not None:
                            detected_is_right = bool(
                                confirmed_detection["is_right"]
                            )
                            if detected_is_right != is_right:
                                is_right = detected_is_right
                                orientation_filter.reset()
                                previous_joint_quaternion = None
                                previous_control_quaternion = None
                                last_valid_control_rotation = None
                                previous_control_depth_m = None
                                previous_control_depth_monotonic = None
                                calibrator.reset()
                                runner.reset_shape()
                                runner.freeze_betas = False
                            pending.set(
                                confirmed_detection["bbox"], detected_is_right
                            )
                            failure_reason = (
                                "hand_reacquiring:presence_changed_during_inference"
                            )
                        else:
                            pending.request_reset()
                            failure_reason = (
                                "hand_reacquiring:no_confirmed_bbox_after_inference"
                            )
                    else:
                        result = candidate_result
                        valid_count += 1
                        just_frozen = calibrator.add(result.betas, timestamp_s)
                        if just_frozen:
                            runner.set_frozen_betas(
                                is_right, calibrator.betas_user
                            )
                        estimates = build_live_palm_estimates(
                            result, previous_joint_quaternion
                        )
                        raw_joint = dict(estimates["mano_joint_palm_frame"])
                        estimates["mano_joint_palm_frame_raw"] = raw_joint
                        if raw_joint.get("valid"):
                            previous_joint_quaternion = np.asarray(
                                raw_joint["quaternion_xyzw"], dtype=np.float64
                            )
                        else:
                            previous_joint_quaternion = None
                        if args.control_reference == "mano-wrist-ring":
                            definition = wrist_definitions[bool(result.is_right)]
                            if args.wrist_depth_mode == "wrist-center-offset":
                                raw_control = estimate_hamer_root_wrist_frame(
                                    result, definition, previous_control_quaternion).as_dict()
                            else:
                                raw_control = estimate_mano_wrist_frame(
                                    result.pred_vertices_source_camera_axes, definition, previous_control_quaternion).as_dict()
                        elif args.control_reference == "mano-five-point-palm":
                            raw_control = build_hamer_five_point_palm_frame(
                                result.pred_keypoints_3d_source_camera_axes,
                                bool(result.is_right), previous_control_quaternion,
                            ).as_dict()
                            raw_control["reference_kind"] = "MANO_FIVE_POINT_PALM_USER_XYZ"
                            # Only the explicit legacy depth modes need a ring
                            # anchor; local joint-0 depth has no ring geometry.
                            if args.wrist_depth_mode not in ("joint0-surface", "palm-skin"):
                                raw_control["quality"]["wrist_loop_vertex_indices"] = (
                                    wrist_definitions[False].wrist_loop.tolist())
                        else:
                            raw_control = {
                                **raw_joint,
                                "reference_kind": "MANO_JOINT_0_PALM_FRAME_LEGACY",
                            }
                        estimates["control_wrist_frame_raw"] = dict(raw_control)
                        if args.finger_landmarks and args.wrist_depth_mode != "wrist-center-offset":
                            estimates["finger_wrist_frame_raw"] = estimate_hamer_root_wrist_frame(
                                result, wrist_definitions[bool(result.is_right)]).as_dict()
                        crop_quality_score = bbox_crop_quality(
                            packet.roi.bbox,
                            previous_quality_bbox,
                            packet.frame.rgb.shape[1],
                            packet.frame.rgb.shape[0],
                        )
                        finger_presence = post_presence or presence_state
                        finger_hand_visible = bool(
                            finger_presence["valid"]
                            and not finger_presence.get("consecutive_negative_results", 0)
                            and _roi_detector_alignment(packet.roi, finger_presence)["valid"]
                            and (finger_presence.get("confirmed_detection") or {}).get(
                                "landmarks_inside_image", False)
                        )
                        estimates["teleop_finger_crop_quality"] = bbox_crop_quality(
                            packet.roi.bbox, previous_quality_bbox,
                            packet.frame.rgb.shape[1], packet.frame.rgb.shape[0],
                            content_fully_visible=finger_hand_visible,
                        )
                        estimates["teleop_finger_visible_fraction"] = (
                            1.0 if finger_hand_visible else result.quality.get(
                                "bbox_visible_fraction", 0.0)
                        )
                        if (finger_presence.get("confirmed_detection") or {}).get(
                                "fingers_inside_image") is False:
                            # A visible palm can still provide a fresh arm
                            # pose. Clipped fingers must not open/close the
                            # gripper from the model's unobserved completion.
                            estimates["teleop_finger_visible_fraction"] = 0.0
                            estimates["teleop_fingers_visible"] = False
                        previous_quality_bbox = np.asarray(
                            packet.roi.bbox, dtype=np.float64
                        ).copy()
                        roi_quality = float(np.clip(
                            getattr(packet.roi, "confidence", 0.0), 0.0, 1.0
                        ))
                        visible_quality = float(np.clip(
                            result.quality.get("bbox_visible_fraction", 0.0),
                            0.0,
                            1.0,
                        ))
                        measurement_quality = (
                            roi_quality * visible_quality * crop_quality_score
                        )
                        measurement_quality *= float(np.clip(
                            raw_control.get("quality", {}).get(
                                "geometric_confidence", 1.0
                            ),
                            0.0,
                            1.0,
                        ))
                        if raw_control.get("valid"):
                            filtered_control = orientation_filter.update(
                                timestamp_s,
                                raw_control["rotation"],
                                measurement_quality,
                            )
                            estimates["palm_orientation_filter"] = (
                                filtered_control.as_dict()
                            )
                            estimates["teleop_crop_quality"] = crop_quality_score
                            if filtered_control.valid:
                                control = dict(raw_control)
                                control["rotation"] = filtered_control.rotation.tolist()
                                control["quaternion_xyzw"] = (
                                    filtered_control.quaternion_xyzw.tolist()
                                )
                                control["orientation_source"] = (
                                    ring_orientation_source + "_QUALITY_ADAPTIVE_CAUSAL_SO3"
                                    if args.control_reference == "mano-wrist-ring"
                                    else
                                    "HAMER_MANO_JOINT_PALM_FRAME_"
                                    "QUALITY_ADAPTIVE_CAUSAL_SO3"
                                )
                                if args.control_reference == "mano-five-point-palm":
                                    control["orientation_source"] = "HAMER_FIVE_POINT_PALM_USER_XYZ_CAUSAL_SO3"
                                control["raw_rotation_preserved_in"] = (
                                    "control_wrist_frame_raw"
                                )
                                control["filter_confidence"] = float(
                                    filtered_control.confidence
                                )
                                control["filter_status"] = filtered_control.status
                                control["quality"] = {
                                    **dict(raw_control.get("quality", {})),
                                    "crop_quality": crop_quality_score,
                                    "measurement_quality": measurement_quality,
                                    "filter_gain": filtered_control.gain,
                                    "filter_innovation_deg": (
                                        filtered_control.innovation_deg
                                    ),
                                }
                                estimates["control_wrist_frame"] = control
                                last_valid_control_rotation = (
                                    filtered_control.rotation.copy()
                                )
                                previous_control_quaternion = (
                                    filtered_control.quaternion_xyzw
                                )
                                if args.control_reference == "mano-joint-palm":
                                    estimates["mano_joint_palm_frame"] = control
                            else:
                                filter_reason = (
                                    "causal_so3_filter:"
                                    + filtered_control.reason
                                )
                                if last_valid_control_rotation is not None:
                                    # A MANO root-orientation failure must not
                                    # suppress an otherwise valid D455 metric
                                    # wrist position.  Emit the last trusted
                                    # SO(3) value with zero rotational
                                    # confidence; ROS therefore keeps the
                                    # orientation target fixed while position
                                    # continues to update.
                                    held_rotation = (
                                        last_valid_control_rotation.copy()
                                    )
                                    held_quaternion = (
                                        rotation_matrix_to_quaternion_xyzw(
                                            held_rotation
                                        )
                                    )
                                    estimates["control_wrist_frame"] = {
                                        **raw_control,
                                        "valid": True,
                                        "rotation": held_rotation.tolist(),
                                        "quaternion_xyzw": (
                                            held_quaternion.tolist()
                                        ),
                                        "failure_reason": filter_reason,
                                        "filter_confidence": 0.0,
                                        "filter_status": (
                                            filtered_control.status
                                        ),
                                        "orientation_channel_valid": False,
                                        "orientation_held": True,
                                        "orientation_source": (
                                            "HELD_LAST_TRUSTED_MANO_"
                                            "ORIENTATION"
                                        ),
                                    }
                                    previous_control_quaternion = (
                                        held_quaternion
                                    )
                                else:
                                    estimates["control_wrist_frame"] = {
                                        **raw_control,
                                        "valid": False,
                                        "rotation": None,
                                        "quaternion_xyzw": None,
                                        "origin": None,
                                        "failure_reason": filter_reason,
                                        "filter_confidence": 0.0,
                                        "filter_status": (
                                            filtered_control.status
                                        ),
                                        "orientation_channel_valid": False,
                                        "orientation_held": False,
                                    }
                                    previous_control_quaternion = None
                                if args.control_reference == "mano-joint-palm":
                                    estimates["mano_joint_palm_frame"] = dict(
                                        estimates["control_wrist_frame"]
                                    )
                                failure_reason = (
                                    "orientation_filter:"
                                    + filtered_control.reason
                                )
                        else:
                            previous_control_depth_m = None
                            previous_control_depth_monotonic = None
                            estimates["control_wrist_frame"] = dict(raw_control)
                            estimates["palm_orientation_filter"] = {
                                "valid": False,
                                "status": "raw_control_frame_invalid",
                                "reason": raw_control.get(
                                    "failure_reason", "invalid_raw_control_frame"
                                ),
                            }
                            estimates["teleop_crop_quality"] = crop_quality_score
                            failure_reason = "control_reference:" + str(
                                raw_control.get(
                                    "failure_reason", "invalid_raw_control_frame"
                                )
                            )
                        projection_source_bbox = np.asarray(
                            packet.roi.bbox, dtype=np.float64
                        ).copy()
                except Exception as exc:
                    failure_reason = f"{type(exc).__name__}:{exc}"
            if (
                full_experiment_recording
                and args.mesh_renderer == "teleoperation-core"
                and result is not None
                and mano_faces is not None
            ):
                try:
                    teleoperation_core_render = render_inference_frame(
                        packet.frame.rgb,
                        result,
                        mano_faces,
                    )
                except Exception as exc:
                    render_reason = (
                        "teleoperation_core_render:"
                        + type(exc).__name__
                        + ":"
                        + str(exc)
                    )
                    failure_reason = (
                        render_reason
                        if not failure_reason
                        else failure_reason + ";" + render_reason
                    )
            confirmed_identity = presence_state.get("confirmed_detection")
            identity_hand_is_right = (
                bool(is_right)
                if async_detector is None
                else (
                    None
                    if confirmed_identity is None
                    else bool(confirmed_identity["is_right"])
                )
            )
            if presence_valid and identity_hand_is_right is not None:
                teleop_control_gate.observe_identity(
                    presence_generation,
                    active_hand_generation,
                    identity_hand_is_right,
                )
            # A rejected SO(3) innovation is local to the orientation
            # measurement channel.  The packet builder already substitutes
            # the last trusted rotation with zero rotational confidence, so
            # position can continue causally.  Invalidating the operator's C
            # token here used to strand the whole arm after one noisy HaMeR
            # frame even though the D455 wrist position remained valid.
            if (
                result is not None
                and identity_hand_is_right is not None
                and bool(result.is_right) != identity_hand_is_right
            ):
                failure_reason = "hamer_result_identity_mismatch"
                pose_failure_reason = failure_reason
                pose_delta = pose_display.invalidate(
                    pose_failure_reason, presence_generation
                )
                result = None
                estimates = None

            if result is not None and estimates is not None:
                try:
                    depth_palm_pixels = None
                    depth_detection = presence_state.get("confirmed_detection") or {}
                    if (
                        args.wrist_depth_mode == "proximal-surface"
                        and presence_state.get("valid")
                        and not presence_state.get("transient_miss", False)
                        and float(presence_state.get("detection_age_s", float("inf"))) <= 0.10
                        and depth_detection.get("is_right") == bool(result.is_right)
                        and depth_detection.get("palm_inside_image",
                                                depth_detection.get("landmarks_inside_image", False))
                    ):
                        # A detector observation seeds only the depth ROI.
                        # Neither its 2-D wrist location nor KLT extrapolation
                        # replaces the control reference or creates motion.
                        try:
                            anchors = np.asarray([
                                depth_detection["wrist_pixel"],
                                *depth_detection["palm_mcp_pixels"],
                            ], dtype=np.float64)
                            if anchors.shape == (5, 2) and np.all(np.isfinite(anchors)):
                                depth_palm_pixels = anchors
                        except (KeyError, TypeError, ValueError):
                            pass
                    if args.finger_landmarks and async_detector is not None:
                        witness = async_detector.detection_for_frame(packet.frame.color_frame_number,
                                                                     timeout_s=.020)
                        matched = (witness and witness.get("valid")
                                   and witness.get("is_right") == bool(result.is_right)
                                   and witness.get("active_hand_generation") == active_hand_generation)
                        palm_visible = matched and witness.get("palm_inside_image", witness.get("fingers_inside_image"))
                        estimates["wrist_image_landmarks_px"] = witness.get("hand_landmarks_pixels") if palm_visible else None
                        matched = matched and witness.get("fingers_inside_image")
                        estimates["finger_image_landmarks_px"] = witness.get("hand_landmarks_pixels") if matched else None
                        estimates["finger_shape_signature"] = witness.get("finger_shape_signature") if matched else None
                        estimates["independent_tip_gaps"] = witness.get("independent_tip_gaps") if matched else None
                    depth_now_monotonic = time.monotonic()
                    reference_depth_age_s = (
                        None
                        if previous_control_depth_monotonic is None
                        else max(
                            0.0,
                            depth_now_monotonic
                            - previous_control_depth_monotonic,
                        )
                    )
                    reference_hand = (teleop_control_gate.reference_pose or {}).get("hand_landmarks", {})
                    reference_rgbd = reference_hand.get("rgbd_fingers") or {}
                    pose_packet_payload = build_live_teleop_packet(
                        result,
                        estimates,
                        packet.frame,
                        packet.roi,
                        teleop_session_id,
                        processed - 1,
                        presence_generation,
                        active_hand_generation,
                        reference_depth_m=previous_control_depth_m,
                        reference_depth_age_s=reference_depth_age_s,
                        required_reference_kind=(
                            "MANO_WRIST_RING_16"
                            if args.control_reference == "mano-wrist-ring"
                            else ("MANO_FIVE_POINT_PALM_USER_XYZ"
                                  if args.control_reference == "mano-five-point-palm"
                                  else "MANO_JOINT_0_PALM_FRAME_LEGACY")
                        ),
                        palm_anchor_pixels=depth_palm_pixels,
                        depth_filter=wrist_depth_filter,
                        wrist_depth_mode=args.wrist_depth_mode,
                        include_hand_landmarks=args.finger_landmarks,
                        surface_meter=surface_meter,
                        finger_colour_reference=reference_rgbd.get("colour_reference"),
                        allow_palm_hull_depth=args.palm_hull_depth,
                        mano_faces=mano_topology,
                    )
                    diagnostics = pose_packet_payload.get(
                        "position_diagnostics"
                    )
                    if args.imu_calibrated_pose:
                        depth_skew_ms = packet.frame.device_timestamp_skew_ms
                        if (packet.frame.depth_timestamp_domain != packet.frame.color_timestamp_domain
                                or depth_skew_ms > 1000.0 / (2.0 * capture.fps)):
                            surface_observation = {"valid": False, "reason": "RGB_DEPTH_PAIR_TIME_MISMATCH"}
                        else:
                            surface_observation = imu_calibrated_pose.measure(
                                packet.frame.aligned_depth_raw,
                                packet.frame.depth_scale_m_per_unit,
                                packet.frame.color_intrinsics,
                                presence_state.get("confirmed_detection"),
                                float(presence_state.get("detection_age_s", float("inf"))),
                            )
                        surface_observation["rgb_depth_skew_ms"] = depth_skew_ms
                        pose_packet_payload["palm_surface_observation"] = surface_observation
                    if diagnostics is not None:
                        diagnostics["requested_depth_mode"] = args.wrist_depth_mode
                        diagnostics["palm_seed_supplied"] = depth_palm_pixels is not None
                        diagnostics["palm_seed_age_s"] = presence_state.get("detection_age_s")
                    if (
                        diagnostics is not None
                        and not diagnostics.get(
                            "depth_reference_hold_used", False
                        )
                    ):
                        previous_control_depth_m = float(
                            diagnostics["depth_m"]
                        )
                        previous_control_depth_monotonic = depth_now_monotonic
                    if (
                        forearm_estimator is not None
                        and presence_state.get("confirmed_detection") is not None
                    ):
                        forearm_wrist_position = (diagnostics or {}).get(
                            "legacy_wrist_position_m",
                            pose_packet_payload["wrist_position_m"],
                        )
                        forearm_identity = (
                            presence_generation,
                            active_hand_generation,
                            bool(result.is_right),
                            forearm_context_generation,
                        )
                        forearm_estimator.submit(
                            packet.frame.aligned_depth_raw,
                            packet.frame.depth_scale_m_per_unit,
                            packet.frame.color_intrinsics,
                            forearm_wrist_position,
                            presence_state.get("confirmed_detection"),
                            detection_age_s=float(
                                presence_state.get("detection_age_s", float("inf"))
                            ),
                            identity=forearm_identity,
                            source_capture_sequence=packet.capture_sequence,
                            source_monotonic_s=capture_monotonic_s,
                        )
                        (
                            forearm_observation,
                            forearm_async_diagnostics,
                        ) = forearm_estimator.latest(
                            forearm_identity,
                            args.forearm_maximum_source_age_s,
                        )
                    pose_packet_payload = apply_forearm_fusion_to_packet(
                        pose_packet_payload,
                        forearm_observation,
                        forearm_fusion_config,
                        diagnostic_only=True,
                    )
                    pose_packet_payload["forearm_fusion"][
                        "async_runtime"
                    ] = forearm_async_diagnostics
                    estimates["forearm_fusion"] = pose_packet_payload.get(
                        "forearm_fusion"
                    )
                    if (
                        not teleop_control_gate.enabled
                        and not measurement_ready_announced
                    ):
                        fingers = pose_packet_payload.get(
                            "finger_observation", {}
                        )
                        flexion = np.asarray(
                            fingers.get("flexion", []), dtype=np.float64
                        )
                        open_finger_sample = bool(
                            fingers.get("valid") is True
                            and flexion.shape == (5,)
                            and np.all(np.isfinite(flexion))
                            # The live retargeter uses four-finger closure;
                            # a naturally bent thumb is not a closed hand.
                            and np.all(flexion[1:] <= 0.40)
                            and float(fingers.get("confidence", 0.0)) >= 0.55
                        )
                        if open_finger_sample:
                            pre_c_finger_samples.append(flexion.copy())
                            pre_c_finger_samples = pre_c_finger_samples[-4:]
                        else:
                            pre_c_finger_samples = []
                        if (
                            len(pre_c_finger_samples) == 4
                            and (surface_meter is None or open_rgbd_reference(pose_packet_payload.get("hand_landmarks")))
                            and float(
                                np.max(
                                    np.ptp(
                                        np.asarray(pre_c_finger_samples),
                                        axis=0,
                                    )
                                )
                            ) <= 0.08
                        ):
                            measurement_ready_announced = True
                            readiness = {
                                "event": "LIVE_MEASUREMENT_READY_FOR_C",
                                "wall_time_ns": time.time_ns(),
                                "source_timestamp": timestamp_s,
                                "capture_sequence": packet.capture_sequence,
                                "presence_generation": presence_generation,
                                "active_hand_generation": active_hand_generation,
                                "hand_is_right": bool(result.is_right),
                                "finger_flexion_median": np.median(
                                    np.asarray(pre_c_finger_samples), axis=0
                                ).tolist(),
                                "finger_flexion_peak_to_peak": np.ptp(
                                    np.asarray(pre_c_finger_samples), axis=0
                                ).tolist(),
                                "finger_tracking_confidence": float(
                                    fingers.get("confidence", 0.0)
                                ),
                            }
                            if output_dir is not None:
                                _write_json_marker(
                                    output_dir / "measurement_ready.json",
                                    readiness,
                                )
                            print(
                                "LIVE_MEASUREMENT_READY_FOR_C "
                                + json.dumps(
                                    readiness, separators=(",", ":")
                                ),
                                flush=True,
                            )
                except Exception as exc:
                    pose_failure_reason = "metric_6d_pose:{}:{}".format(
                        type(exc).__name__, exc
                    )
                    pose_delta = pose_display.invalidate(
                        pose_failure_reason, presence_generation
                    )
            else:
                pose_failure_reason = failure_reason or "hamer_pose_unavailable"
                pose_delta = pose_display.invalidate(
                    pose_failure_reason, presence_generation
                )
            last_presence_valid = presence_valid
            last_presence_generation = presence_generation
            elapsed = max(1e-9, time.monotonic() - started_monotonic)
            hamer_fps = valid_count / elapsed
            overlay = None
            if full_experiment_recording:
                # The teleoperation-core pair has already been rendered once
                # on the exact inference frame; this only adds the HUD/video.
                overlay = make_overlay(
                    packet.frame.rgb, packet.roi, result, estimates,
                    hamer_fps, failure_reason, mano_faces,
                    projection_source_bbox, presence_valid,
                    bool(roi_alignment["valid"]),
                    presence_state.get("active_hand_is_right"),
                    int((presence_state.get("confirmed_detection") or {}).get(
                        "ignored_non_active_hand_count", 0
                    )),
                    teleoperation_core_render,
                    args.mesh_renderer,
                )
            publish_ready_monotonic = time.monotonic()
            dropped_capture_frames = (
                0
                if last_processed_capture_sequence is None
                else max(
                    0,
                    int(packet.capture_sequence)
                    - int(last_processed_capture_sequence)
                    - 1,
                )
            )
            last_processed_capture_sequence = int(packet.capture_sequence)
            inference_executed = bool(
                inference_call_started_monotonic is not None
                and inference_call_completed_monotonic is not None
            )
            inference_call_s = (
                0.0
                if not inference_executed
                else max(
                    0.0,
                    inference_call_completed_monotonic
                    - inference_call_started_monotonic,
                )
            )
            postprocess_started_monotonic = (
                inference_call_completed_monotonic
                if inference_executed
                else sample_loop_started_monotonic
            )
            timing_payload = {
                "contract_version": 1,
                "capture_sequence": int(packet.capture_sequence),
                "dropped_capture_frames": int(dropped_capture_frames),
                "capture_to_loop_start_s": max(
                    0.0,
                    sample_loop_started_monotonic - capture_monotonic_s,
                ),
                "capture_to_publish_s": max(
                    0.0, publish_ready_monotonic - capture_monotonic_s
                ),
                "inference_executed": inference_executed,
                "inference_call_s": inference_call_s,
                "model_inference_s": (
                    0.0
                    if result is None
                    else float(result.inference_time_s)
                ),
                "postprocess_s": max(
                    0.0,
                    publish_ready_monotonic - postprocess_started_monotonic,
                ),
            }
            # Display and C calibration must use the same final observation
            # as the controller. Previously the panel announced VALID before
            # the latency check discarded that very pose for UDP.
            udp_payload = pose_packet_payload
            if udp_payload is None:
                udp_payload = build_invalid_teleop_packet(
                    teleop_session_id,
                    processed - 1,
                    timestamp_s,
                    pose_failure_reason or failure_reason
                    or "HAMER_POSE_UNAVAILABLE",
                    presence_generation,
                    active_hand_generation,
                    hand_is_right=(
                        identity_hand_is_right if presence_valid else None
                    ),
                )
            udp_payload["timing"] = dict(timing_payload)
            if args.finger_landmarks:
                udp_payload["capture_monotonic_s"] = capture_monotonic_s
            udp_payload = invalidate_stale_teleop_observation(
                udp_payload, args.teleop_maximum_pipeline_latency_s
            )
            udp_payload = view_bias_correction.apply(udp_payload, teleop_control_gate.reference_pose)
            udp_payload = imu_calibrated_pose.apply(udp_payload, teleop_control_gate.reference_pose)
            if args.imu_calibrated_pose:
                publish_ready_monotonic = time.monotonic()
                timing_payload["capture_to_publish_s"] = max(0.0, publish_ready_monotonic-capture_monotonic_s)
                timing_payload["postprocess_s"] = max(0.0, publish_ready_monotonic-postprocess_started_monotonic)
                udp_payload["timing"] = dict(timing_payload)
                udp_payload = invalidate_stale_teleop_observation(
                    udp_payload, args.teleop_maximum_pipeline_latency_s
                )
            if args.show_wrist_axes and estimates is not None:
                confidence = np.asarray(udp_payload.get("confidence", [0.]*6))
                estimates["wrist_axes_observation"] = {
                    "center_m": udp_payload.get("wrist_position_m"),
                    "imu_calibrated_pose": bool(args.imu_calibrated_pose),
                    "processed_rotation": (
                        np.asarray(udp_payload["palm_rotation_row_major"]).reshape(3, 3)
                        if udp_payload.get("palm_rotation_row_major") is not None else None
                    ),
                    "processed_valid": bool(udp_payload.get("valid") and np.all(confidence[3:] > 0)),
                    "intrinsics": packet.frame.color_intrinsics,
                    "capture_sequence": packet.capture_sequence,
                }
            overlay_state.update(
                result, estimates, hamer_fps, failure_reason, mano_faces,
                projection_source_bbox, teleoperation_core_render,
                presence_generation,
                packet.frame.rgb if result is not None else None,
                packet.capture_sequence if result is not None else -1,
            )
            if udp_payload.get("valid") is True:
                pose_delta = pose_display.update_from_packet(
                    udp_payload, presence_generation
                )
            else:
                pose_failure_reason = str(udp_payload["invalid_reason"])
                pose_delta = pose_display.invalidate(
                    pose_failure_reason, presence_generation
                )
            confirmation_was_pending = teleop_control_gate.confirmation_pending
            reference_epoch = teleop_control_gate.confirm_packet(
                udp_payload,
                lambda: pose_display.calibrate_from_latest(
                    expected_presence_generation=presence_generation,
                    reference_bbox=(
                        result.requested_bbox_xyxy if result is not None else None
                    ),
                ),
                source_monotonic_s=(
                    float(packet.frame.host_monotonic_ns_before_wait) / 1.0e9
                ),
            )
            if reference_epoch is not None:
                pose_delta = pose_display.snapshot()
                print("C标定完成：已记录倒计时后的手位，可以开始控制。", flush=True)
                print(
                    "C accepted on the same displayed/control frame: epoch {}, sequence {}".format(
                        reference_epoch, udp_payload["sequence"]
                    ), flush=True,
                )
            elif confirmation_was_pending and not teleop_control_gate.confirmation_pending:
                detail = udp_payload.get("invalid_reason") or "需同时看清稳定的腕部和张开的手形"
                print("C 标定未完成（{}）。请将张开的手和手腕放在视野内，稳住后再按 C。".format(detail),
                      flush=True)
            record: Dict[str, Any] = {
                "inference_ms": None if result is None else 1000.0 * result.inference_time_s,
                "timing": timing_payload,
            }
            if output_dir is not None:
                record.update({
                    "index": processed - 1,
                    "capture_sequence": packet.capture_sequence,
                    "timestamp": timestamp_s,
                    "timestamp_ms": packet.frame.color_timestamp_ms,
                    "timestamp_domain": packet.frame.color_timestamp_domain,
                    "frame_number": packet.frame.color_frame_number,
                    "roi": packet.roi.as_dict(),
                    "roi_detector_alignment": _json_safe(roi_alignment),
                    "crop_quality": float(crop_quality_score),
                    "mano_renderer": args.mesh_renderer,
                    "mano_render_exact_inference_frame": bool(
                        teleoperation_core_render is not None
                    ),
                    "hand_presence": _json_safe(presence_state),
                    "valid": result is not None and estimates is not None,
                    "failure_reason": failure_reason,
                    "hand_pose_6d": pose_delta.as_dict(),
                    "published_pose": _json_safe(udp_payload),
                    "hand_pose_6d_failure_reason": pose_failure_reason,
                    "forearm_fusion": (
                        None
                        if pose_packet_payload is None
                        else _json_safe(
                            pose_packet_payload.get("forearm_fusion")
                        )
                    ),
                    "betas_calibration": calibrator.as_dict(),
                    "gpu_system_peak_used_mib_so_far": (
                        gpu_sampler.peak_used_mib
                    ),
                })
            if result is not None and output_dir is not None:
                record.update({
                    "bbox": result.requested_bbox_xyxy,
                    "mano_vertices": result.pred_vertices_source_camera_axes,
                    "mano_joints": result.pred_keypoints_3d_source_camera_axes,
                    "mano_joints_2d_crop_normalized": result.pred_keypoints_2d_crop_normalized,
                    "hamer_crop_projection_translation": result.hamer_crop_projection_translation,
                    "hamer_nominal_crop_focal_length": result.hamer_nominal_crop_focal_length,
                    "global_orient": result.global_orient,
                    "hand_pose": result.hand_pose,
                    "betas": result.betas,
                    "betas_user": calibrator.betas_user,
                    "palm_frames": estimates,
                    "hamer_quality": result.quality,
                })
            if teleop_socket is not None:
                try:
                    teleop_packet = teleop_control_gate.decorate(
                        udp_payload, teleop_session_id
                    )
                    udp_send_started_monotonic = time.monotonic()
                    teleop_socket.sendto(
                        json.dumps(
                            _json_safe(teleop_packet),
                            separators=(",", ":"),
                        ).encode("utf-8"),
                        (args.teleop_udp_host, int(args.teleop_udp_port)),
                    )
                    udp_send_completed_monotonic = time.monotonic()
                    record["timing"]["udp_serialize_send_s"] = max(
                        0.0,
                        udp_send_completed_monotonic
                        - udp_send_started_monotonic,
                    )
                    record["timing"]["capture_to_send_complete_s"] = max(
                        0.0,
                        udp_send_completed_monotonic - capture_monotonic_s,
                    )
                    if bool(teleop_packet.get("valid", False)):
                        valid_control_packets += 1
                    record["teleop_udp"] = {
                        "valid": bool(teleop_packet.get("valid", False)),
                        "control_enabled": bool(
                            teleop_packet.get("control_enabled", False)
                        ),
                        "control_reference_token": str(
                            teleop_packet.get("control_reference_token", "")
                        ),
                        "invalid_reason": str(
                            teleop_packet.get("invalid_reason", "")
                        ),
                    }
                    current_reference_token = str(
                        teleop_packet.get("control_reference_token", "")
                    )
                    reference_is_accepted = bool(
                        teleop_packet.get("valid", False)
                        and teleop_packet.get("control_enabled", False)
                        and current_reference_token
                    )
                    if (
                        output_dir is not None
                        and reference_is_accepted
                        and current_reference_token != latest_reference_token
                    ):
                        reference_wall_ns = time.time_ns()
                        reference_event = {
                            "event": "CAMERA_C_REFERENCE_ACCEPTED",
                            "wall_time_ns": reference_wall_ns,
                            "source_timestamp": timestamp_s,
                            "capture_sequence": packet.capture_sequence,
                            "control_reference_epoch": int(
                                teleop_packet.get("control_reference_epoch", 0)
                            ),
                            "presence_generation": presence_generation,
                            "active_hand_generation": active_hand_generation,
                            "hand_is_right": identity_hand_is_right,
                            "control_reference_token": current_reference_token,
                        }
                        latest_reference_token = current_reference_token
                        _write_json_marker(
                            output_dir / "latest_control_reference.json",
                            reference_event,
                        )
                        with (output_dir / "control_reference_events.jsonl").open(
                            "a", encoding="utf-8"
                        ) as reference_events_file:
                            reference_events_file.write(
                                json.dumps(
                                    _json_safe(reference_event),
                                    separators=(",", ":"),
                                )
                                + "\n"
                            )
                        if not experiment_recording_active:
                            experiment_recording_active = True
                            experiment_recording_started_wall_ns = reference_wall_ns
                            experiment_reference_token = current_reference_token
                            _write_json_marker(
                                output_dir / "recording_started.json",
                                reference_event,
                            )
                except Exception as exc:
                    teleop_skipped_since_report += 1
                    warning_now = time.monotonic()
                    if warning_now - teleop_last_warning_at >= 1.0:
                        print(
                            "teleop UDP heartbeat failed: {} ({} frame(s) since last report)".format(
                                exc, teleop_skipped_since_report
                            ),
                            file=sys.stderr,
                            flush=True,
                        )
                        teleop_skipped_since_report = 0
                        teleop_last_warning_at = warning_now
            if observation_worker is not None:
                if observation_future is not None and observation_future.done():
                    try:
                        observation_future.result()
                    except Exception as exc:
                        print("RGB-D diagnostic snapshot failed: {}".format(exc), file=sys.stderr, flush=True)
                        observation_directory = None
                    observation_future = None
                # No queue of old images, no wait for compression on the control
                # path, and only one input frame/second after the operator's C.
                if (observation_directory is not None and teleop_control_gate.enabled
                        and capture_monotonic_s-last_observation_saved >= 1.
                        and (observation_future is None or observation_future.done())):
                    observation_future = observation_worker.submit(save_observation_frame, observation_directory, packet)
                    last_observation_saved = capture_monotonic_s
            if output_dir is not None and experiment_recording_active:
                if full_experiment_recording:
                    rgb_name = f"rgb/{processed - 1:06d}.png"
                    depth_name = f"aligned_depth/{processed - 1:06d}.png"
                    if not cv2.imwrite(str(output_dir / rgb_name), cv2.cvtColor(
                        packet.frame.rgb, cv2.COLOR_RGB2BGR)):
                        raise RuntimeError("failed to write RGB frame")
                    if not cv2.imwrite(
                        str(output_dir / depth_name), packet.frame.aligned_depth_raw
                    ):
                        raise RuntimeError("failed to write aligned depth frame")
                    record["rgb_path"] = rgb_name
                    record["aligned_depth_path"] = depth_name
                records_file.write(json.dumps(_json_safe(record), separators=(",", ":")) + "\n")
                records_file.flush()
                if full_experiment_recording:
                    if overlay is None:
                        raise RuntimeError("experiment overlay was not rendered")
                    video.write(overlay)
                session_record_count += 1
            session_timing_records.append({
                **dict(record["timing"]),
                "capture_monotonic_s": capture_monotonic_s,
                "publish_monotonic_s": publish_ready_monotonic,
                "valid_hamer": bool(result is not None),
                "valid_pose_packet": bool(pose_packet_payload is not None),
            })
            if (display is not None and display.pop_reinitialize_request()
                    and last_packet is not None):
                pending.set(_select_bbox(last_packet.frame.rgb), is_right)
        if output_dir is not None and experiment_recording_active:
            _write_json_marker(
                output_dir / "recording_stopped.json",
                {
                    "event": (
                        "CAMERA_Q_OR_ESCAPE"
                        if display is not None and display.stop_requested
                        else "CAMERA_LOOP_STOPPED"
                    ),
                    "wall_time_ns": time.time_ns(),
                    "processed_frames": processed,
                    "recorded_frames": session_record_count,
                    "first_control_reference_token": experiment_reference_token,
                    "latest_control_reference_token": latest_reference_token,
                },
            )
        elapsed = max(1e-9, time.monotonic() - started_monotonic)
        inference_times = [
            1000.0 * item["model_inference_s"]
            for item in session_timing_records
            if item["valid_hamer"]
        ]
        inference_call_times = [
            1000.0 * item["inference_call_s"]
            for item in session_timing_records
            if item["inference_executed"]
        ]
        capture_to_publish_times = [
            1000.0 * item["capture_to_publish_s"]
            for item in session_timing_records
        ]
        capture_to_loop_start_times = [
            1000.0 * item["capture_to_loop_start_s"]
            for item in session_timing_records
        ]
        postprocess_times = [
            1000.0 * item["postprocess_s"]
            for item in session_timing_records
        ]
        valid_publish_times = [
            item["publish_monotonic_s"]
            for item in session_timing_records
            if item["valid_pose_packet"]
        ]
        measurement_intervals_ms = (
            1000.0 * np.diff(np.asarray(valid_publish_times, dtype=np.float64))
            if len(valid_publish_times) >= 2
            else np.asarray([], dtype=np.float64)
        )
        summary = {
            "schema_version": 2,
            "experiment": args.experiment,
            "profile": "{} color RGB8 + aligned depth Z16, {}@30".format(
                capture.device_metadata.get("device_model", "RealSense"), args.camera_resolution
            ),
            "usb_type_descriptor": capture.device_metadata["usb_type_descriptor"],
            "device": capture.device_metadata,
            "gpu": _gpu_identity(),
            "precision": args.precision,
            "batch_size": 1,
            "vitdet_enabled": False,
            "vitpose_enabled": False,
            "pyrender_enabled": False,
            "mano_renderer": args.mesh_renderer,
            "mano_render_contract": (
                "same_hamer_inference_rgb_no_cross_frame_mesh_warp"
                if args.mesh_renderer == "teleoperation-core"
                else "legacy_latest_rgb_with_klt_bbox_mesh_remap"
            ),
            "opencv_mano_mesh_overlay_enabled": not args.no_mesh_overlay,
            "obj_export_enabled": False,
            "hand_pose_6d_display_enabled": not args.no_display,
            "hand_pose_6d_reference": (
                ring_orientation_source if args.control_reference == "mano-wrist-ring" else args.control_reference
            ),
            "forearm_fusion_enabled": False,
            "imu_calibrated_pose_enabled": bool(args.imu_calibrated_pose),
            "precise_orientation_enabled": bool(args.precise_orientation),
            "imu_pose_calibration": "imu_guided_palm_20260912.json" if args.imu_calibrated_pose else None,
            "forearm_estimation_for_diagnostics_enabled": not args.disable_forearm_fusion,
            "wrist_depth_mode": args.wrist_depth_mode,
            "forearm_fusion_max_weight": float(
                args.forearm_fusion_max_weight
            ),
            "forearm_maximum_source_age_s": float(
                args.forearm_maximum_source_age_s
            ),
            "forearm_rate_hz": float(args.forearm_rate_hz),
            "forearm_async_runtime": (
                None
                if forearm_estimator is None
                else forearm_estimator.statistics
            ),
            "live_mesh_render_execution": (
                "synchronous_exact_frame_experiment_recording"
                if full_experiment_recording
                else "display_worker_off_control_path"
            ),
            "experiment_jsonl_only": bool(args.experiment_jsonl_only),
            "record_after_control_enabled": bool(
                args.record_after_control_enabled
            ),
            "experiment_recording_started": bool(
                experiment_recording_started_wall_ns is not None
                or (
                    output_dir is not None
                    and not args.record_after_control_enabled
                )
            ),
            "experiment_recording_started_wall_ns": (
                experiment_recording_started_wall_ns
            ),
            "experiment_reference_token": experiment_reference_token,
            "experiment_recorded_frames": session_record_count,
            "orientation_filter_large_angle_mode": (
                args.orientation_filter_large_angle_mode
            ),
            "orientation_filter_maximum_gain": float(
                args.orientation_filter_max_gain
            ),
            "duration_s": elapsed,
            "processed_frames": processed,
            "valid_frames": valid_count,
            "valid_coverage": valid_count / max(processed, 1),
            "experiment_usable": bool(
                processed > 0
                and valid_count / processed >= 0.80
                and calibrator.frozen
                and seed_validation.get("valid")
            ),
            "actual_hamer_hz": valid_count / elapsed,
            "processed_sample_hz": processed / elapsed,
            "valid_pose_packet_hz": (
                sum(item["valid_pose_packet"] for item in session_timing_records)
                / elapsed
            ),
            "valid_control_udp_hz": valid_control_packets / elapsed,
            "valid_pose_packet_interval_ms": {
                "mean": (
                    None
                    if len(measurement_intervals_ms) == 0
                    else float(np.mean(measurement_intervals_ms))
                ),
                "median": _percentile(measurement_intervals_ms, 50),
                "p95": _percentile(measurement_intervals_ms, 95),
                "maximum": (
                    None
                    if len(measurement_intervals_ms) == 0
                    else float(np.max(measurement_intervals_ms))
                ),
                "over_250_ms_fraction": (
                    None
                    if len(measurement_intervals_ms) == 0
                    else float(np.mean(measurement_intervals_ms > 250.0))
                ),
            },
            "inference_ms": {
                "mean": None if not inference_times else float(np.mean(inference_times)),
                "median": _percentile(inference_times, 50),
                "p95": _percentile(inference_times, 95),
            },
            "inference_call_ms": {
                "mean": (
                    None
                    if not inference_call_times
                    else float(np.mean(inference_call_times))
                ),
                "median": _percentile(inference_call_times, 50),
                "p95": _percentile(inference_call_times, 95),
            },
            "capture_to_publish_ms": {
                "mean": (
                    None
                    if not capture_to_publish_times
                    else float(np.mean(capture_to_publish_times))
                ),
                "median": _percentile(capture_to_publish_times, 50),
                "p95": _percentile(capture_to_publish_times, 95),
                "maximum": (
                    None
                    if not capture_to_publish_times
                    else float(np.max(capture_to_publish_times))
                ),
            },
            "capture_to_loop_start_ms": {
                "mean": (
                    None
                    if not capture_to_loop_start_times
                    else float(np.mean(capture_to_loop_start_times))
                ),
                "median": _percentile(capture_to_loop_start_times, 50),
                "p95": _percentile(capture_to_loop_start_times, 95),
            },
            "postprocess_ms": {
                "mean": (
                    None
                    if not postprocess_times
                    else float(np.mean(postprocess_times))
                ),
                "median": _percentile(postprocess_times, 50),
                "p95": _percentile(postprocess_times, 95),
            },
            "capture_frames_dropped_before_processing": int(sum(
                item["dropped_capture_frames"]
                for item in session_timing_records
            )),
            "hamer_warmup_ms": 1000.0 * warmup_s,
            "latest_frame_scheduler": slot.statistics,
            "roi_seed": _json_safe(seed_validation),
            "roi_seed_hand_presence_validated": bool(
                seed_validation.get("hand_presence_validated",
                                    seed_validation.get("valid", False)
                                    and args.auto_roi_mediapipe)
            ),
            "betas_calibration": calibrator.as_dict(),
            "gpu_system_peak_used_mib": gpu_sampler.peak_used_mib,
            "gpu_memory_samples": gpu_sampler.samples,
            "development_limitation": (
                "当前相机链路为USB {}；最终真人遥操作结论仍需在C-to-Q同步"
                "视频、ROS与GPU数据复验后给出。".format(
                    capture.device_metadata["usb_type_descriptor"]
                )
            ),
        }
        if output_dir is not None:
            (output_dir / "summary.json").write_text(
                json.dumps(_json_safe(summary), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(json.dumps({"output_dir": str(output_dir), **summary}, ensure_ascii=False))
        else:
            print(json.dumps(summary, ensure_ascii=False))
        return 0 if valid_count > 0 else 2
    finally:
        if teleop_socket is not None:
            try:
                teleop_control_gate.invalidate(
                    "CAMERA_STREAM_STOPPED_REQUIRES_NEW_C"
                )
                shutdown_packet = teleop_control_gate.decorate(
                    build_invalid_teleop_packet(
                        teleop_session_id,
                        processed,
                        time.time(),
                        "CAMERA_STREAM_STOPPED_REQUIRES_NEW_C",
                        0,
                        0,
                    ),
                    teleop_session_id,
                )
                shutdown_packet["timing"] = {
                    "contract_version": 1,
                    "capture_sequence": int(
                        last_processed_capture_sequence or 0
                    ),
                    "dropped_capture_frames": 0,
                    "capture_to_loop_start_s": 0.0,
                    "capture_to_publish_s": 0.0,
                    "inference_executed": False,
                    "inference_call_s": 0.0,
                    "model_inference_s": 0.0,
                    "postprocess_s": 0.0,
                }
                teleop_socket.sendto(
                    json.dumps(
                        _json_safe(shutdown_packet), separators=(",", ":")
                    ).encode("utf-8"),
                    (args.teleop_udp_host, int(args.teleop_udp_port)),
                )
            except Exception as exc:
                print(
                    "teleop UDP shutdown heartbeat failed: {}".format(exc),
                    file=sys.stderr,
                    flush=True,
                )
        stop.set()
        slot.close()
        preview_slot.close()
        if forearm_estimator is not None:
            forearm_estimator.close()
        if worker is not None:
            worker.join(timeout=5.0)
        if display_worker is not None:
            display_worker.join(timeout=3.0)
        gpu_sampler.stop()
        if records_file is not None:
            records_file.close()
        if video is not None:
            video.release()
        if teleop_socket is not None:
            teleop_socket.close()
        capture.stop()
        if display is not None:
            display.close()
        if async_detector is not None:
            async_detector.close()
        if detector_sidecar is not None:
            detector_sidecar.close()
        if model_worker is not None:
            model_worker.shutdown(wait=True)
        if observation_worker is not None:
            observation_worker.shutdown(wait=True)
            if observation_future is not None:
                try:
                    observation_future.result()
                except Exception as exc:
                    print("RGB-D diagnostic snapshot failed: {}".format(exc), file=sys.stderr, flush=True)
        process_singleton.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(0)
