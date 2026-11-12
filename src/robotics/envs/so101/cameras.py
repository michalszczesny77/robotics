import json
import logging
import subprocess
import threading
import time
import unicodedata
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)

BACKEND = cv2.CAP_AVFOUNDATION
USB_UNIQUE_ID_PREFIX = "0x"
PERMISSION_HINT = (
    "macOS camera permission is probably missing for this terminal app: System Settings -> "
    "Privacy & Security -> Camera, enable it for the terminal, then restart the terminal."
)


@dataclass
class CameraInfo:
    index: int
    name: str | None
    unique_id: str | None
    model_id: str | None = None

    @property
    def is_usb(self) -> bool | None:
        # macOS USB (UVC) unique ids are "0x" + location id + vendor id + product id.
        if self.unique_id is None:
            return None
        return self.unique_id.startswith(USB_UNIQUE_ID_PREFIX)


# Same device query as OpenCV's AVFoundation backend; enumerating devices opens none of them.
AVFOUNDATION_LIST_SWIFT = r"""
import AVFoundation
let devices = AVCaptureDevice.devices(for: .video) + AVCaptureDevice.devices(for: .muxed)
for d in devices { print("\(d.uniqueID)\t\(d.localizedName)\t\(d.modelID)") }
"""


def avfoundation_cameras() -> list[dict] | None:
    try:
        result = subprocess.run(
            ["swift", "-suppress-warnings", "-"],
            input=AVFOUNDATION_LIST_SWIFT,
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as e:
        log.info("swift AVFoundation listing unavailable (%s), falling back to system_profiler", e)
        return None
    devices = []
    for line in result.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) == 3:
            devices.append({"unique_id": parts[0], "name": parts[1], "model_id": parts[2]})
    return devices


def system_cameras() -> list[dict] | None:
    try:
        result = subprocess.run(
            ["system_profiler", "SPCameraDataType", "-json"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        entries = json.loads(result.stdout).get("SPCameraDataType", [])
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, AttributeError) as e:
        log.warning("system_profiler SPCameraDataType failed: %s", e)
        return None
    return [
        {
            "name": entry.get("_name"),
            "unique_id": entry.get("spcamera_unique-id"),
            "model_id": entry.get("spcamera_model-id"),
        }
        for entry in entries
    ]


def detected_cameras() -> list[CameraInfo] | None:
    # OpenCV (>= 4.x, incl. 5.0) indexes AVFoundation devices (Video + Muxed) sorted by
    # uniqueID, so sorting the same list gives every OpenCV index without opening a device.
    # None = the mapping cannot be trusted.
    devices = avfoundation_cameras()
    if devices is None:
        devices = system_cameras()
    if devices is None or not all(dev["unique_id"] for dev in devices):
        return None
    devices.sort(key=lambda dev: dev["unique_id"])
    return [
        CameraInfo(index, dev["name"], dev["unique_id"], dev["model_id"])
        for index, dev in enumerate(devices)
    ]


def probe_indices(max_index: int = 10) -> list[int]:
    found = []
    for index in range(max_index):
        cap = cv2.VideoCapture(index, BACKEND)
        try:
            if cap.isOpened():
                found.append(index)
        finally:
            cap.release()
    return found


def list_cameras(max_index: int = 10, include_builtin: bool = False) -> list[CameraInfo]:
    # Default: USB cameras only, nothing is opened. include_builtin adds built-in/iPhone
    # cameras and, if the index mapping is unknown, probes (opens) every index.
    cams = detected_cameras()
    if cams is not None:
        return cams if include_builtin else [cam for cam in cams if cam.is_usb]
    if not include_builtin:
        log.warning(
            "cannot map OpenCV indices to devices without opening them; refusing to probe "
            "(include_builtin probes every index, including built-in/iPhone cameras)"
        )
        return []
    log.warning("device mapping unknown: probing every OpenCV index, names not attached")
    return [CameraInfo(index, None, None) for index in probe_indices(max_index)]


def resolve_cameras(cfg_cameras: dict | None, available: list[CameraInfo] | None = None) -> dict:
    cfg_cameras = cfg_cameras or {}
    if available is None and any((cfg or {}).get("unique_id") for cfg in cfg_cameras.values()):
        available = detected_cameras()
        if available is None:
            log.warning("camera unique ids cannot be resolved, using configured indices")
    index_by_uid = {cam.unique_id: cam.index for cam in available or [] if cam.unique_id}

    resolved = {}
    for name, cfg in cfg_cameras.items():
        cfg = cfg or {}
        uid = cfg.get("unique_id")
        if uid and index_by_uid:
            if uid not in index_by_uid:
                log.warning("camera %s (unique_id %s) not connected, skipping", name, uid)
                continue
            index = index_by_uid[uid]
            if cfg.get("index") is not None and index != cfg["index"]:
                log.info("camera %s moved from index %s to %d", name, cfg["index"], index)
        elif cfg.get("index") is not None:
            index = int(cfg["index"])
        else:
            log.warning("camera %s has neither a matching unique_id nor an index, skipping", name)
            continue
        resolved[name] = {
            "name": name,
            "index": index,
            "width": int(cfg.get("width", 640)),
            "height": int(cfg.get("height", 480)),
            "fps": int(cfg.get("fps", 30)),
        }

    used: dict[int, str] = {}
    for name, cfg in resolved.items():
        if cfg["index"] in used:
            raise ValueError(f"cameras {used[cfg['index']]} and {name} map to index {cfg['index']}")
        used[cfg["index"]] = name
    return resolved


def configure_capture(cap, width: int, height: int, fps: int, fourcc: str | None = "MJPG"):
    # AVFoundation ignores FOURCC (it negotiates pixel format itself); kept for other backends.
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)


def grab_frame(
    index: int,
    width: int = 640,
    height: int = 480,
    warmup_frames: int = 10,
    timeout_s: float = 3.0,
) -> tuple[bool, np.ndarray | None]:
    # Reads several frames so auto exposure settles; returns (opened, last rgb frame or None).
    cap = cv2.VideoCapture(index, BACKEND)
    try:
        if not cap.isOpened():
            return False, None
        configure_capture(cap, width, height, 30)
        frame = None
        deadline = time.monotonic() + timeout_s
        for _ in range(warmup_frames):
            ok, bgr = cap.read()
            if ok and bgr is not None:
                frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if time.monotonic() > deadline:
                break
        return True, frame
    finally:
        cap.release()


def ascii_label(text: str) -> str:
    text = text.replace("ł", "l").replace("Ł", "L")
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def contact_sheet(
    tiles: list[tuple[str, np.ndarray | None]],
    tile_size: tuple[int, int] = (480, 360),
    columns: int = 3,
) -> np.ndarray:
    # Returns an RGB image with one labelled tile per (label, rgb frame or None).
    tile_w, tile_h = tile_size
    columns = max(1, min(columns, len(tiles)))
    rows = max(1, -(-len(tiles) // columns))
    sheet = np.zeros((rows * tile_h, columns * tile_w, 3), dtype=np.uint8)
    for i, (label, frame) in enumerate(tiles):
        top, left = (i // columns) * tile_h, (i % columns) * tile_w
        tile = np.full((tile_h, tile_w, 3), 40, dtype=np.uint8)
        if frame is not None:
            tile = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        else:
            cv2.putText(
                tile,
                "NO FRAME",
                (tile_w // 4, tile_h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (255, 80, 80),
                2,
                cv2.LINE_AA,
            )
        cv2.rectangle(tile, (0, 0), (tile_w, 30), (0, 0, 0), -1)
        cv2.putText(
            tile,
            ascii_label(label),
            (8, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )
        sheet[top : top + tile_h, left : left + tile_w] = tile
    return sheet


class CameraStream:
    def __init__(
        self,
        name: str,
        index: int,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        fourcc: str = "MJPG",
        disconnect_after_s: float = 3.0,
    ):
        self.name = name
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self.fourcc = fourcc
        self.disconnect_after_s = disconnect_after_s
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._timestamp = 0.0
        self._stamps: deque[float] = deque(maxlen=30)
        self._connected = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "CameraStream":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"camera-{self.name}", daemon=True)
        self._thread.start()
        return self

    def latest(self) -> tuple[np.ndarray | None, float]:
        with self._lock:
            return self._frame, self._timestamp

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                log.warning("camera %s thread did not stop within %.1fs", self.name, timeout)

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def actual_fps(self) -> float:
        with self._lock:
            stamps = list(self._stamps)
        if len(stamps) < 2 or time.time() - stamps[-1] > 1.0:
            return 0.0
        span = stamps[-1] - stamps[0]
        return (len(stamps) - 1) / span if span > 0 else 0.0

    def _run(self) -> None:
        cap = cv2.VideoCapture(self.index, BACKEND)
        try:
            if not cap.isOpened():
                log.error(
                    "camera %s (index %d) failed to open. %s",
                    self.name,
                    self.index,
                    PERMISSION_HINT,
                )
                return
            configure_capture(cap, self.width, self.height, self.fps, self.fourcc)
            self._grab_loop(cap)
        finally:
            self._connected = False
            cap.release()

    def _grab_loop(self, cap) -> None:
        last_ok = time.monotonic()
        got_frame = False
        while not self._stop.is_set():
            ok, bgr = cap.read()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                now = time.time()
                with self._lock:
                    self._frame = rgb
                    self._timestamp = now
                    self._stamps.append(now)
                if not got_frame:
                    log.info(
                        "camera %s (index %d) streaming %dx%d",
                        self.name,
                        self.index,
                        rgb.shape[1],
                        rgb.shape[0],
                    )
                got_frame = True
                self._connected = True
                last_ok = time.monotonic()
                continue
            if time.monotonic() - last_ok > self.disconnect_after_s:
                if got_frame:
                    log.warning(
                        "camera %s (index %d) stopped delivering frames, keeping last frame",
                        self.name,
                        self.index,
                    )
                else:
                    log.warning(
                        "camera %s (index %d) opened but delivered no frames. %s",
                        self.name,
                        self.index,
                        PERMISSION_HINT,
                    )
                return
            self._stop.wait(0.01)
