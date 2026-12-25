#!/usr/bin/env python3
"""Show Dahua ANPR captures and photo uploads with PaddleOCR and optional Qwen AI."""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib
import json
import math
import os
import queue
import re
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse, urlunparse

import requests
from requests.auth import HTTPDigestAuth

from ethiopian_plates import (
    build_qwen_prompt,
    get_reference_catalog,
    normalize_region_code,
    parse_ethiopian_plate,
    score_ocr_candidate,
    strip_non_plate_chars,
)
from vehicle_detection import (
    VehicleDetector,
    detection_is_in_zone,
    estimate_motion,
)

ROOT = Path(__file__).resolve().parent
CAPTURES_DIR = ROOT / "captures"
IMAGES_DIR = CAPTURES_DIR / "images"
CSV_PATH = CAPTURES_DIR / "captures.csv"
CAMERAS_CONFIG_PATH = CAPTURES_DIR / "cameras.json"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
CSV_FIELDS = [
    "captured_at",
    "plate_number",
    "plate_origin",
    "camera",
    "source",
    "lane",
    "direction",
    "image_file",
    "ocr_text",
    "ocr_letters",
    "ocr_digits",
    "ocr_confidence",
    "ocr_match",
    "ocr_error",
    "ocr_consensus",
    "ocr_frame_readings",
    "burst_error",
    "qwen_text",
    "qwen_letters",
    "qwen_digits",
    "qwen_match",
    "eth_format",
    "eth_category",
    "eth_category_name",
    "eth_region",
    "eth_region_name",
    "eth_color",
    "eth_summary",
    "eth_prefix",
    "eth_letters",
    "eth_digits",
    "eth_category_amharic",
    "eth_region_amharic",
    "eth_bilingual_reading",
    "ocr_words",
    "plate_crop_file",
    "annotated_file",
    "vehicle_detection_status",
    "vehicle_detection_error",
    "vehicle_confidence",
    "vehicle_motion",
    "capture_id",
    "visit_id",
    "matched_capture_id",
    "vehicle_match_status",
    "vehicle_match_method",
    "vehicle_match_peer_id",
    "vehicle_match_peer_plate",
    "vehicle_match_peer_camera",
    "vehicle_match_peer_at",
    "vehicle_match_peer_image",
    "vehicle_match_score",
    "vehicle_match_note",
]
GMT = timezone.utc
GMT3 = timezone(timedelta(hours=3))

STATUS_LOCK = threading.Lock()
CAPTURE_LOCK = threading.Lock()
STATUS = {
    "state": "starting",
    "message": "Starting ANPR listener...",
    "connected": False,
}
OCR_STATUS_LOCK = threading.Lock()
OCR_STATUS = {"state": "disabled", "message": "Photo OCR is disabled."}
OCR_QUEUE: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=20)
OCR_WORKER: PlateOCRWorker | None = None
CAMERA_MANAGER: CameraManager | None = None


def load_env(path: Path) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line == "" or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def env_int(name: str, default: int) -> int:
    try:
        return int(env(name, str(default)))
    except ValueError:
        return default


def env_bool(name: str, default: bool) -> bool:
    value = env(name, "true" if default else "false").lower()
    return value in {"1", "true", "yes", "on"}


def qwen_enabled() -> bool:
    return env_bool("PLATE_VISION_ENABLED", False)


def env_list(name: str, default: str) -> list[str]:
    return [item.strip() for item in env(name, default).split(",") if item.strip()]


def parse_lanes(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if value is not None and str(value).strip() != "":
        return [str(value).strip()]
    return []


def set_status(state: str, message: str, connected: bool) -> None:
    with STATUS_LOCK:
        STATUS["state"] = state
        STATUS["message"] = message
        STATUS["connected"] = connected
    print(f"[{now_gmt3().strftime('%H:%M:%S')}] {message}")


def now_gmt3() -> datetime:
    return datetime.now(GMT3)


def now_iso() -> str:
    return now_gmt3().strftime("%Y-%m-%d %H:%M:%S") + " GMT+3"


def to_gmt3_captured_at(value: str) -> str:
    raw = (value or "").strip()
    if raw.endswith(" GMT+3"):
        return raw

    text = raw.replace(" GMT+3", "").replace(" GMT", "").strip()
    try:
        parsed = datetime.strptime(text, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return raw

    if raw.endswith(" GMT"):
        parsed = parsed.replace(tzinfo=GMT).astimezone(GMT3)
    else:
        parsed = parsed.replace(tzinfo=GMT3)

    return parsed.strftime("%Y-%m-%d %H:%M:%S") + " GMT+3"


def normalize_plate(plate: str) -> str:
    return re.sub(r"\s+", "", plate).upper()


def safe_plate(plate: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "-", plate).strip("-")
    return cleaned or "UNKNOWN"


def slugify_camera_id(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return cleaned or f"cam-{int(time.time())}"


def clean_alnum_plate(value: str) -> str:
    return "".join(character for character in value.upper() if character.isalnum())


def split_plate_parts(plate_text: str) -> tuple[str, str]:
    letters = "".join(character for character in plate_text if character.isalpha())
    digits = "".join(character for character in plate_text if character.isdigit())
    return letters, digits


def is_valid_plate_text(plate_text: str) -> bool:
    parsed = parse_ethiopian_plate(plate_text)
    return parsed["is_valid_ethiopian"] and parsed["format_version"] in {
        "regional_standard",
        "new_unified",
        "new_motorcycle",
    }


def set_ocr_status(state: str, message: str) -> None:
    with OCR_STATUS_LOCK:
        OCR_STATUS.update({"state": state, "message": message})
    print(f"[{now_gmt3().strftime('%H:%M:%S')}] Photo OCR: {message}")


def map_direction(lane: str | None, entry_lanes: list[str], exit_lanes: list[str]) -> str:
    if lane is None or lane == "":
        return ""

    if lane in entry_lanes:
        return "entry"

    if lane in exit_lanes:
        return "exit"

    return "unknown"


def default_gate_role(index: int) -> str:
    if index == 1:
        return "entry"
    if index == 2:
        return "exit"
    return "both"


def normalize_gate_role(value: Any, default: str = "both") -> str:
    role = str(value or default).strip().lower()
    return role if role in {"entry", "exit", "both"} else default


def find_string_by_key(data: Any, key: str) -> str | None:
    if isinstance(data, dict):
        value = data.get(key)
        if isinstance(value, str) and value != "":
            return value

        for nested in data.values():
            found = find_string_by_key(nested, key)
            if found is not None:
                return found

    if isinstance(data, list):
        for item in data:
            found = find_string_by_key(item, key)
            if found is not None:
                return found

    return None


def parse_dahua_event(event: dict[str, Any]) -> dict[str, Any]:
    traffic_car = event.get("TrafficCar") if isinstance(event.get("TrafficCar"), dict) else {}
    plate_node = event.get("Plate") if isinstance(event.get("Plate"), dict) else {}
    obj = event.get("Object") if isinstance(event.get("Object"), dict) else {}

    plate = None
    for candidate in (
        traffic_car.get("PlateNumber"),
        plate_node.get("PlateNumber"),
        obj.get("Text"),
        event.get("PlateNumber"),
        find_string_by_key(event, "PlateNumber"),
        find_string_by_key(event, "Text"),
    ):
        if isinstance(candidate, str) and candidate.strip() != "" and candidate.strip().upper() != "UNKNOWN":
            plate = candidate
            break

    lane = None
    for lane_key in ("Lane", "lane", "Channel", "RoadwayNo"):
        if event.get(lane_key) not in (None, ""):
            lane = str(event[lane_key])
            break

    return {
        "plate_number": normalize_plate(plate) if plate else None,
        "lane": lane,
        "captured_at": now_iso(),
    }


def extract_events_from_body(body: str, content_type: str) -> list[dict[str, Any]]:
    body = body.strip()
    if body == "":
        return []

    looks_json = "json" in content_type or body.startswith("{") or body.startswith("[")
    if looks_json:
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            payload = None

        if isinstance(payload, dict):
            events = payload.get("Events")
            if isinstance(events, list):
                return [item for item in events if isinstance(item, dict)]
            return [payload]

        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]

    match = re.search(r"data=(\{.*\})\s*$", body, flags=re.DOTALL)
    if match is None:
        return []

    try:
        data = json.loads(match.group(1))
    except json.JSONDecodeError:
        return []

    if not isinstance(data, dict):
        return []

    events = data.get("Events")
    if isinstance(events, list):
        return [item for item in events if isinstance(item, dict)]

    meta: dict[str, Any] = {}
    code_match = re.search(r"Code=([^;]+)", body)
    if code_match is not None:
        meta["Code"] = code_match.group(1)

    return [{**meta, **data}]


def parse_headers(raw_headers: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    for line in raw_headers.split("\r\n"):
        if ":" not in line:
            continue
        name, value = line.split(":", 1)
        headers[name.strip().lower()] = value.strip()
    return headers


def extract_boundary(content_type: str) -> str | None:
    match = re.search(r'boundary="?([^";\s]+)"?', content_type, flags=re.IGNORECASE)
    if match is None:
        return None
    return match.group(1)


def split_part(part: bytes) -> tuple[bytes, bytes] | None:
    for separator in (b"\r\n\r\n", b"\n\n"):
        split = part.split(separator, 1)
        if len(split) == 2:
            return split[0], split[1]
    return None


def extract_jpeg_bytes(body: bytes) -> bytes | None:
    start = body.find(b"\xff\xd8")
    if start < 0:
        return None

    image = body[start:]
    end = image.rfind(b"\xff\xd9")
    if end >= 0:
        return image[: end + 2]

    return image.rstrip(b"\r\n")


def normalize_to_jpeg(image_bytes: bytes) -> bytes:
    """Validate an uploaded image and convert it to JPEG bytes."""
    import cv2
    import numpy as np

    decoded = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("The uploaded file is not a supported or readable image.")
    ok, encoded = cv2.imencode(".jpg", decoded, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise ValueError("Could not encode the uploaded image as JPEG.")
    return encoded.tobytes()


def check_ollama_status() -> dict[str, Any]:
    chat_url = env("PLATE_VISION_URL", "http://127.0.0.1:11434/api/chat")
    model = env("PLATE_VISION_MODEL", "qwen3.8:27b")
    enabled = qwen_enabled()
    think = env_bool("PLATE_VISION_THINK", False)
    if not enabled:
        return {
            "enabled": False,
            "available": False,
            "model": model,
            "url": chat_url,
            "think": think,
            "message": "Qwen AI is disabled by PLATE_VISION_ENABLED.",
        }

    parsed = urlparse(chat_url)
    tags_url = f"{parsed.scheme}://{parsed.netloc}/api/tags"
    try:
        response = requests.get(tags_url, timeout=3)
        response.raise_for_status()
        payload = response.json()
        models = [
            item.get("name", "")
            for item in (payload.get("models") if isinstance(payload, dict) else []) or []
            if isinstance(item, dict)
        ]
        installed = any(
            name == model or name.split(":", 1)[0] == model.split(":", 1)[0]
            for name in models
            if isinstance(name, str)
        )
        if installed:
            return {
                "enabled": True,
                "available": True,
                "model": model,
                "url": chat_url,
                "think": think,
                "installed_models": models,
                "message": f"Connected to Ollama ({model}).",
            }
        return {
            "enabled": True,
            "available": False,
            "model": model,
            "url": chat_url,
            "think": think,
            "installed_models": models,
            "message": f"Ollama is running, but model '{model}' was not found.",
        }
    except (requests.RequestException, ValueError) as error:
        return {
            "enabled": True,
            "available": False,
            "model": model,
            "url": chat_url,
            "think": think,
            "message": f"Ollama unreachable: {error}",
        }


def camera_host(url: str) -> str:
    parsed = urlparse(url)
    return parsed.netloc or url


def normalize_vehicle_zone(value: Any) -> dict[str, float] | None:
    if value is None or value == {}:
        return None
    if not isinstance(value, dict):
        raise ValueError("Vehicle zone must be a rectangle object.")

    try:
        zone = {
            key: float(value[key])
            for key in ("x", "y", "width", "height")
        }
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Vehicle zone requires x, y, width, and height values.") from error

    if not all(math.isfinite(component) for component in zone.values()):
        raise ValueError("Vehicle zone values must be finite numbers.")
    if (
        zone["x"] < 0
        or zone["y"] < 0
        or zone["width"] <= 0
        or zone["height"] <= 0
        or zone["x"] + zone["width"] > 1
        or zone["y"] + zone["height"] > 1
    ):
        raise ValueError("Vehicle zone must fit within the camera image.")
    return zone


def normalize_camera_url(value: str) -> str:
    url = value.strip()
    if not url:
        return ""
    if not re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", url):
        url = f"http://{url}"

    parsed = urlparse(url)
    if parsed.scheme.lower() in {"http", "https"} and parsed.netloc:
        path = parsed.path.rstrip("/")
        if not path:
            return urlunparse(
                parsed._replace(
                    path="/cgi-bin/eventManager.cgi",
                    params="",
                    query="action=attach&codes=[All]",
                    fragment="",
                )
            )
        if path.lower() == "/cgi-bin/eventmanager.cgi" and not parsed.query:
            return urlunparse(
                parsed._replace(
                    path="/cgi-bin/eventManager.cgi",
                    params="",
                    query="action=attach&codes=[All]",
                    fragment="",
                )
            )
    return url


def camera_channel(url: str) -> str:
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    ch = qs.get("channel", ["1"])[0].strip()
    return ch if ch.isdigit() else "1"


def camera_mjpg_url(url: str, subtype: str = "1") -> str:
    parsed = urlparse(url)
    ch = camera_channel(url)
    st = "0" if str(subtype) == "0" else "1"
    return f"{parsed.scheme}://{parsed.netloc}/cgi-bin/mjpg/video.cgi?channel={ch}&subtype={st}"


def camera_snapshot_url(url: str) -> str:
    parsed = urlparse(url)
    ch = camera_channel(url)
    return f"{parsed.scheme}://{parsed.netloc}/cgi-bin/snapshot.cgi?channel={ch}"


def fetch_camera_snapshot(config: dict[str, Any], timeout: float = 8.0) -> bytes:
    """Grab one live JPEG frame from a Dahua HTTP camera or RTSP stream."""
    url = str(config.get("url") or "").strip()
    if not url:
        raise ValueError("Camera URL is empty.")

    if url.lower().startswith("rtsp://"):
        import cv2

        cap = cv2.VideoCapture(url)
        try:
            if not cap.isOpened():
                raise RuntimeError("Could not open RTSP stream.")
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("Could not read a frame from RTSP stream.")
            encoded_ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not encoded_ok:
                raise RuntimeError("Could not encode RTSP frame as JPEG.")
            return buf.tobytes()
        finally:
            cap.release()

    snap_url = camera_snapshot_url(url)
    response = requests.get(
        snap_url,
        auth=HTTPDigestAuth(str(config.get("user") or "admin"), str(config.get("password") or "")),
        timeout=(5, timeout),
    )
    if response.status_code != 200:
        raise requests.HTTPError(f"Snapshot HTTP {response.status_code}")
    image = extract_jpeg_bytes(response.content)
    if image is None:
        raise ValueError("Camera snapshot did not return valid JPEG bytes.")
    return image


def load_camera_configs_from_env() -> list[dict[str, Any]]:
    cameras: list[dict[str, Any]] = []

    raw_json = env("ANPR_CAMERAS")
    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, list):
                for idx, item in enumerate(parsed, start=1):
                    if not isinstance(item, dict) or not str(item.get("url", "")).strip():
                        continue
                    cam_id = slugify_camera_id(str(item.get("id") or f"cam-{idx}"))
                    cameras.append(
                        {
                            "id": cam_id,
                            "name": str(item.get("name") or f"Camera {idx}").strip(),
                            "url": str(item.get("url")).strip(),
                            "user": str(item.get("user") or "admin").strip(),
                            "password": str(item.get("password") or ""),
                            "entry_lanes": parse_lanes(item.get("entry_lanes", ["1"])),
                            "exit_lanes": parse_lanes(item.get("exit_lanes", ["2"])),
                            "gate_role": normalize_gate_role(
                                item.get("gate_role"),
                                default_gate_role(idx),
                            ),
                            "enabled": bool(item.get("enabled", True)),
                        }
                    )
        except json.JSONDecodeError as error:
            print(f"[{now_gmt3().strftime('%H:%M:%S')}] Invalid ANPR_CAMERAS JSON: {error}")

    if not cameras:
        numbered_found = False
        for idx in range(1, 21):
            url = env(f"ANPR_CAMERA_{idx}_URL")
            if not url:
                continue
            numbered_found = True
            cameras.append(
                {
                    "id": f"cam-{idx}",
                    "name": env(f"ANPR_CAMERA_{idx}_NAME", f"Camera {idx}"),
                    "url": url,
                    "user": env(f"ANPR_CAMERA_{idx}_USER", "admin"),
                    "password": env(f"ANPR_CAMERA_{idx}_PASSWORD"),
                    "entry_lanes": env_list(f"ANPR_CAMERA_{idx}_ENTRY_LANES", "1"),
                    "exit_lanes": env_list(f"ANPR_CAMERA_{idx}_EXIT_LANES", "2"),
                    "gate_role": normalize_gate_role(
                        env(f"ANPR_CAMERA_{idx}_ROLE"),
                        default_gate_role(idx),
                    ),
                    "enabled": env_bool(f"ANPR_CAMERA_{idx}_ENABLED", True),
                }
            )

        if not numbered_found:
            cameras.append(
                {
                    "id": "cam-1",
                    "name": env("ANPR_CAMERA_NAME", "Camera 1"),
                    "url": env(
                        "ANPR_CAMERA_URL",
                        "http://192.168.18.20/cgi-bin/eventManager.cgi?action=attach&codes=[All]",
                    ),
                    "user": env("ANPR_CAMERA_USER", "admin"),
                    "password": env("ANPR_CAMERA_PASSWORD"),
                    "entry_lanes": env_list("ANPR_ENTRY_LANES", "1"),
                    "exit_lanes": env_list("ANPR_EXIT_LANES", "2"),
                    "gate_role": normalize_gate_role(env("ANPR_CAMERA_ROLE"), "both"),
                    "enabled": True,
                }
            )

    return cameras


class CaptureStore:
    def __init__(self) -> None:
        CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        self.captures: list[dict[str, str]] = []
        self.dedupe: dict[tuple[str, str], float] = {}
        self.last_capture_indices: dict[str, int] = {}
        self.pending_snapshots: dict[str, bytes] = {}
        self.image_files_by_hash: dict[str, str] = {}
        self._load_csv()

    def _load_csv(self) -> None:
        if not CSV_PATH.exists():
            self._write_csv()
            return

        with CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                capture = {field: row.get(field, "") for field in CSV_FIELDS}
                capture["captured_at"] = to_gmt3_captured_at(capture["captured_at"])
                if not capture["capture_id"]:
                    capture["capture_id"] = uuid.uuid4().hex
                if not capture["source"]:
                    capture["source"] = "camera"
                if not capture["eth_summary"]:
                    best_text = (
                        capture.get("qwen_text")
                        or capture.get("ocr_text")
                        or capture.get("plate_number")
                        or ""
                    )
                    eth = parse_ethiopian_plate(best_text)
                    if eth["is_valid_ethiopian"] or eth["summary"]:
                        capture["eth_format"] = capture["eth_format"] or eth["format_version"]
                        capture["eth_category"] = capture["eth_category"] or eth["category_code"]
                        capture["eth_category_name"] = capture["eth_category_name"] or eth["category_name"]
                        capture["eth_region"] = capture["eth_region"] or eth["region_code"]
                        capture["eth_region_name"] = capture["eth_region_name"] or eth["region_name"]
                        capture["eth_color"] = capture["eth_color"] or eth["color"]
                        capture["eth_summary"] = capture["eth_summary"] or eth["summary"]
                        capture["eth_prefix"] = capture["eth_prefix"] or eth["prefix_letter"]
                        capture["eth_letters"] = capture["eth_letters"] or eth["letters"]
                        capture["eth_digits"] = capture["eth_digits"] or eth["digits"]
                        capture["eth_category_amharic"] = capture["eth_category_amharic"] or eth["category_name_amharic"]
                        capture["eth_region_amharic"] = capture["eth_region_amharic"] or eth["region_name_amharic"]
                        capture["eth_bilingual_reading"] = capture["eth_bilingual_reading"] or eth["bilingual_plate_reading"]
                self.captures.append(capture)
        self._write_csv()

    def _write_csv(self) -> None:
        with CSV_PATH.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(self.captures)

    def snapshot(self, camera_filter: str = "") -> list[dict[str, str]]:
        target = camera_filter.strip().lower()
        with CAPTURE_LOCK:
            items = list(reversed(self.captures))
        if not target:
            return items
        if target == "upload":
            return [item for item in items if (item.get("source") or "").lower() == "upload"]
        return [
            item
            for item in items
            if (item.get("camera") or "").strip().lower() == target
        ]

    def image_file_for(self, binary: bytes) -> str | None:
        image_hash = hashlib.sha256(binary).hexdigest()
        with CAPTURE_LOCK:
            return self.image_files_by_hash.get(image_hash)

    def _empty_capture(
        self,
        plate: str,
        lane: str,
        captured_at: str,
        direction: str,
        camera_name: str,
        source: str,
    ) -> dict[str, str]:
        row = {field: "" for field in CSV_FIELDS}
        row.update(
            {
                "captured_at": captured_at,
                "plate_number": plate,
                "plate_origin": "camera" if source == "camera" else "",
                "camera": camera_name,
                "source": source,
                "lane": lane,
                "direction": direction,
                "capture_id": uuid.uuid4().hex,
                "vehicle_match_status": "awaiting_exit" if direction == "entry" else "",
            }
        )
        return row

    def add_upload_capture(
        self,
        image_bytes: bytes,
        camera_label: str,
        result: dict[str, Any],
    ) -> dict[str, str]:
        plate = (
            result.get("plate_text")
            or result.get("qwen_text")
            or "UNKNOWN"
        )
        with CAPTURE_LOCK:
            image_file = self._save_image(plate, image_bytes)
            capture = self._empty_capture(
                plate=plate,
                lane="",
                captured_at=now_iso(),
                direction="",
                camera_name=camera_label or "Upload",
                source="upload",
            )
            capture["plate_origin"] = (
                "ocr" if result.get("plate_text") else "qwen" if result.get("qwen_text") else "unknown"
            )
            capture["image_file"] = image_file
            self._apply_ocr_result(capture, result, compare_camera=False)
            self.captures.append(capture)
            self._write_csv()
            return dict(capture)

    def add_camera_capture(
        self,
        image_bytes: bytes,
        camera_id: str,
        camera_name: str,
        direction: str,
        result: dict[str, Any],
    ) -> dict[str, str]:
        plate = result.get("plate_text") or result.get("qwen_text") or "UNKNOWN"
        with CAPTURE_LOCK:
            image_file = self._save_image(plate, image_bytes)
            capture = self._empty_capture(
                plate=plate,
                lane="",
                captured_at=now_iso(),
                direction=direction,
                camera_name=camera_name or camera_id,
                source="camera",
            )
            capture["plate_origin"] = (
                "ocr" if result.get("plate_text") else "qwen" if result.get("qwen_text") else "unknown"
            )
            capture["image_file"] = image_file
            self._apply_ocr_result(capture, result)
            self.captures.append(capture)
            self._reconcile_vehicle_matches_locked()
            self._write_csv()
            return dict(capture)

    def _apply_ocr_result(
        self,
        capture: dict[str, str],
        result: dict[str, Any],
        compare_camera: bool = True,
    ) -> None:
        image_file = capture.get("image_file", "")
        stem = Path(image_file).stem if image_file else safe_plate(capture.get("plate_number", "UNKNOWN"))
        crop_bytes = result.get("plate_crop")
        annotated_bytes = result.get("annotated_image")
        crop_file = capture.get("plate_crop_file", "")
        if isinstance(crop_bytes, bytes) and crop_bytes:
            crop_file = f"{stem}_plate.jpg"
            (IMAGES_DIR / crop_file).write_bytes(crop_bytes)
        annotated_file = capture.get("annotated_file", "")
        if isinstance(annotated_bytes, bytes) and annotated_bytes:
            annotated_file = f"{stem}_marked.jpg"
            (IMAGES_DIR / annotated_file).write_bytes(annotated_bytes)

        ocr_text = result.get("plate_text", "")
        qwen_text = result.get("qwen_text", "")
        stored_plate = capture.get("plate_number", "")
        camera_raw = (
            clean_alnum_plate(stored_plate)
            if (
                compare_camera
                and capture.get("plate_origin", "camera") == "camera"
                and stored_plate.strip().upper() != "UNKNOWN"
            )
            else ""
        )
        if capture.get("plate_number", "").strip().upper() == "UNKNOWN":
            capture["plate_number"] = ocr_text or qwen_text or "UNKNOWN"
            capture["plate_origin"] = "ocr" if ocr_text else "qwen" if qwen_text else "unknown"
        camera_canonical = parse_ethiopian_plate(camera_raw)["canonical_plate"] if camera_raw else ""
        ocr_canonical = parse_ethiopian_plate(ocr_text)["canonical_plate"] if ocr_text else ""

        # Merge Ethiopian plate metadata: prefer Qwen visual metadata (category circle, color, region)
        # combined with canonical plate parsing.
        eth_meta = result.get("eth_meta") or {}
        if not eth_meta:
            source_text = qwen_text or ocr_text or camera_raw
            eth_meta = parse_ethiopian_plate(source_text) if source_text else {}

        capture.update(
            {
                "ocr_text": ocr_text,
                "ocr_letters": result.get("letters", ""),
                "ocr_digits": result.get("digits", ""),
                "ocr_confidence": (
                    f"{result['confidence']:.3f}" if result.get("confidence") is not None else ""
                ),
                "ocr_match": (
                    ("match" if (camera_raw == ocr_text or (camera_canonical and camera_canonical == ocr_canonical)) else "different")
                    if camera_raw and ocr_text
                    else ""
                ),
                "ocr_error": result.get("ocr_error", ""),
                "ocr_consensus": result.get("ocr_consensus", ""),
                "ocr_frame_readings": result.get("ocr_frame_readings", "[]"),
                "burst_error": result.get("burst_error", ""),
                "vehicle_detection_status": result.get("vehicle_detection_status", ""),
                "vehicle_detection_error": result.get("vehicle_detection_error", ""),
                "vehicle_confidence": (
                    f"{result['vehicle_confidence']:.3f}"
                    if result.get("vehicle_confidence") is not None
                    else ""
                ),
                "vehicle_motion": result.get("vehicle_motion", ""),
                "qwen_text": qwen_text,
                "qwen_letters": result.get("qwen_letters", ""),
                "qwen_digits": result.get("qwen_digits", ""),
                "qwen_match": result.get("qwen_match", ""),
                "eth_format": eth_meta.get("format_version", "") or capture.get("eth_format", ""),
                "eth_category": eth_meta.get("category_code", "") or capture.get("eth_category", ""),
                "eth_category_name": eth_meta.get("category_name", "") or capture.get("eth_category_name", ""),
                "eth_region": eth_meta.get("region_code", "") or capture.get("eth_region", ""),
                "eth_region_name": eth_meta.get("region_name", "") or capture.get("eth_region_name", ""),
                "eth_color": eth_meta.get("color", "") or capture.get("eth_color", ""),
                "eth_summary": eth_meta.get("summary", "") or capture.get("eth_summary", ""),
                "eth_prefix": eth_meta.get("prefix_letter", "") or capture.get("eth_prefix", ""),
                "eth_letters": eth_meta.get("letters", "") or capture.get("eth_letters", ""),
                "eth_digits": eth_meta.get("digits", "") or capture.get("eth_digits", ""),
                "eth_category_amharic": eth_meta.get("category_name_amharic", "") or capture.get("eth_category_amharic", ""),
                "eth_region_amharic": eth_meta.get("region_name_amharic", "") or capture.get("eth_region_amharic", ""),
                "eth_bilingual_reading": eth_meta.get("bilingual_plate_reading", "") or capture.get("eth_bilingual_reading", ""),
                "ocr_words": json.dumps(result.get("words", []), ensure_ascii=False),
                "plate_crop_file": crop_file,
                "annotated_file": annotated_file,
            }
        )

    def update_ocr_result(self, image_file: str, result: dict[str, Any]) -> bool:
        with CAPTURE_LOCK:
            capture = next(
                (item for item in self.captures if item.get("image_file") == image_file),
                None,
            )
            if capture is None:
                return False

            compare_camera = (capture.get("source") or "camera") != "upload"
            self._apply_ocr_result(capture, result, compare_camera=compare_camera)
            self._reconcile_vehicle_matches_locked()
            self._write_csv()
            return True

    def discard_capture_photos(self, image_file: str) -> tuple[bool, int]:
        filename = Path(image_file).name
        if not filename or filename != image_file:
            return False, 0

        image_fields = ("image_file", "annotated_file", "plate_crop_file")
        with CAPTURE_LOCK:
            capture = next(
                (item for item in self.captures if item.get("image_file") == filename),
                None,
            )
            if capture is None:
                return False, 0

            associated_files = {
                capture[field]
                for field in image_fields
                if capture.get(field)
            }
            image_root = IMAGES_DIR.resolve()
            paths: dict[str, Path] = {}
            for name in associated_files:
                if Path(name).name != name:
                    raise ValueError("Capture image path is not a file name.")
                path = (IMAGES_DIR / name).resolve()
                if path.parent != image_root:
                    raise ValueError("Capture image path escapes the images directory.")
                paths[name] = path

            shared_files = {
                name
                for name in associated_files
                if any(
                    other is not capture
                    and any(other.get(field) == name for field in image_fields)
                    for other in self.captures
                )
            }
            deleted_files: set[str] = set()
            for name, path in paths.items():
                if name in shared_files:
                    continue
                if path.is_file():
                    path.unlink()
                    deleted_files.add(name)

            for field in image_fields:
                capture[field] = ""
            self._clear_vehicle_link(capture)
            capture["vehicle_match_status"] = "unmatched"

            if deleted_files:
                self.image_files_by_hash = {
                    image_hash: name
                    for image_hash, name in self.image_files_by_hash.items()
                    if name not in deleted_files
                }
                for other in self.captures:
                    if other.get("vehicle_match_peer_image") in deleted_files:
                        self._clear_vehicle_link(other)
                        other["vehicle_match_status"] = "unmatched"
                        other["vehicle_match_note"] = (
                            "Vehicle photo was removed after detector filtering."
                        )

            self._reconcile_vehicle_matches_locked()
            self._write_csv()
            return True, len(deleted_files)

    def replace_capture_image(self, image_file: str, image: bytes) -> bool:
        filename = Path(image_file).name
        if not filename or filename != image_file or not image:
            return False
        path = IMAGES_DIR / filename
        with CAPTURE_LOCK:
            if not path.is_file():
                return False
            path.write_bytes(image)
            self.image_files_by_hash[hashlib.sha256(image).hexdigest()] = filename
            return True

    def discard_pending_snapshot(self, camera_id: str, image: bytes) -> None:
        with CAPTURE_LOCK:
            if self.pending_snapshots.get(camera_id) == image:
                self.pending_snapshots.pop(camera_id, None)

    def add_plate(
        self,
        plate: str,
        lane: str | None,
        captured_at: str,
        direction: str,
        dedupe_seconds: int,
        expected_snapshot: bytes | None = None,
        camera_id: str = "cam-1",
        camera_name: str = "",
        source: str = "camera",
        plate_origin: str = "camera",
    ) -> tuple[dict[str, str] | None, bool]:
        lane_value = lane or ""
        now = time.time()
        dedupe_key = (camera_id, plate.lower())
        is_unknown_plate = plate.strip().upper() == "UNKNOWN"

        with CAPTURE_LOCK:
            if expected_snapshot is not None and self.pending_snapshots.get(camera_id) != expected_snapshot:
                return None, True

            last_seen = self.dedupe.get(dedupe_key)
            if not is_unknown_plate and last_seen is not None and now - last_seen < dedupe_seconds:
                merged = self._merge_recent_plate(plate, lane_value, direction, camera_id, camera_name)
                return merged, True

            if not is_unknown_plate:
                self.dedupe[dedupe_key] = now
            capture = self._empty_capture(
                plate=plate,
                lane=lane_value,
                captured_at=captured_at,
                direction=direction,
                camera_name=camera_name or camera_id,
                source=source,
            )
            capture["plate_origin"] = plate_origin

            pending = self.pending_snapshots.pop(camera_id, None)
            if pending:
                capture["image_file"] = self._save_image(plate, pending)
            else:
                self.last_capture_indices[camera_id] = len(self.captures)

            self.captures.append(capture)
            self._reconcile_vehicle_matches_locked()
            self._write_csv()
            return dict(capture), False

    def _merge_recent_plate(
        self,
        plate: str,
        lane: str,
        direction: str,
        camera_id: str,
        camera_name: str,
    ) -> dict[str, str] | None:
        target_name = camera_name or camera_id
        for index in range(len(self.captures) - 1, -1, -1):
            capture = self.captures[index]
            if capture["plate_number"] != plate:
                continue
            if capture.get("camera") and capture.get("camera") != target_name:
                continue

            changed = False
            if lane and capture.get("lane", "") == "":
                capture["lane"] = lane
                capture["direction"] = direction
                changed = True

            if not capture.get("image_file"):
                self.last_capture_indices[camera_id] = index
                pending = self.pending_snapshots.pop(camera_id, None)
                if pending:
                    capture["image_file"] = self._save_image(plate, pending)
                    self.last_capture_indices.pop(camera_id, None)
                    changed = True
            elif camera_id in self.pending_snapshots:
                self.pending_snapshots.pop(camera_id, None)

            if changed:
                self._write_csv()

            return dict(capture)

        return None

    def attach_snapshot(
        self,
        binary: bytes,
        camera_id: str = "cam-1",
    ) -> tuple[str | None, bool]:
        if not binary:
            return None, False

        with CAPTURE_LOCK:
            target_index = self.last_capture_indices.get(camera_id)

            if target_index is not None and 0 <= target_index < len(self.captures):
                capture = self.captures[target_index]
                if capture.get("image_file"):
                    self.pending_snapshots[camera_id] = binary
                    return None, True

                image_file = self._save_image(capture["plate_number"], binary)
                capture["image_file"] = image_file
                self.last_capture_indices.pop(camera_id, None)
                self._write_csv()
                return image_file, False

            self.pending_snapshots[camera_id] = binary
            return None, True

    def _save_image(self, plate: str, binary: bytes) -> str:
        stamp = now_gmt3().strftime("%Y%m%d-%H%M%S-%f")
        filename = f"{stamp}_{safe_plate(plate)}.jpg"
        (IMAGES_DIR / filename).write_bytes(binary)
        self.image_files_by_hash[hashlib.sha256(binary).hexdigest()] = filename
        return filename

    @staticmethod
    def _plate_identity(capture: dict[str, str]) -> tuple[str, bool, bool]:
        if capture.get("vehicle_detection_status") in {"no_vehicle", "outside_zone"}:
            return "", False, False
        readings: dict[str, str] = {}
        origin = capture.get("plate_origin", "camera") or "camera"
        origin_field = {"ocr": "ocr_text", "qwen": "qwen_text"}.get(origin)
        if origin_field:
            fields = (origin_field, "qwen_text" if origin == "ocr" else "ocr_text")
        else:
            fields = ("plate_number", "ocr_text", "qwen_text")
        for field in fields:
            raw = capture.get(field, "")
            if not raw or raw.strip().upper() == "UNKNOWN":
                continue
            parsed = parse_ethiopian_plate(raw)
            plate = parsed["canonical_plate"]
            if is_valid_plate_text(plate):
                source = "plate_number" if field == "plate_number" else field
                readings[source] = plate
        unique_readings = set(readings.values())
        if len(unique_readings) == 1:
            corroborated = (
                "plate_number" in readings
                or {"ocr_text", "qwen_text"}.issubset(readings)
            )
            return next(iter(unique_readings)), False, corroborated
        return "", len(unique_readings) > 1, False

    @staticmethod
    def _capture_time(capture: dict[str, str]) -> datetime | None:
        try:
            return datetime.strptime(capture.get("captured_at", "")[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None

    @staticmethod
    def _clear_vehicle_link(capture: dict[str, str]) -> None:
        for field in (
            "visit_id",
            "matched_capture_id",
            "vehicle_match_peer_id",
            "vehicle_match_peer_plate",
            "vehicle_match_peer_camera",
            "vehicle_match_peer_at",
            "vehicle_match_peer_image",
            "vehicle_match_score",
            "vehicle_match_note",
        ):
            capture[field] = ""
        capture["vehicle_match_method"] = ""

    def _reconcile_vehicle_matches_locked(self) -> None:
        for capture in self.captures:
            if capture.get("vehicle_match_method") == "exact_plate":
                self._clear_vehicle_link(capture)

        by_id = {capture["capture_id"]: capture for capture in self.captures}
        for capture in self.captures:
            if capture.get("direction") == "entry" and not capture.get("matched_capture_id"):
                capture["vehicle_match_status"] = "awaiting_exit"
            elif capture.get("direction") == "exit" and not capture.get("matched_capture_id"):
                peer_id = capture.get("vehicle_match_peer_id", "")
                peer = by_id.get(peer_id)
                if (
                    capture.get("vehicle_match_method") != "qwen_visual"
                    or peer is None
                    or peer.get("matched_capture_id")
                ):
                    self._clear_vehicle_link(capture)
                    capture["vehicle_match_status"] = "unmatched"
                    capture["vehicle_match_note"] = "No exact plate link yet."

        positions = {id(capture): index for index, capture in enumerate(self.captures)}
        entries = sorted(
            (
            capture
            for capture in self.captures
            if capture.get("source") == "camera" and capture.get("direction") == "entry"
            ),
            key=lambda capture: (
                self._capture_time(capture) or datetime.min,
                positions[id(capture)],
            ),
        )
        exits = sorted(
            (
                capture
                for capture in self.captures
                if capture.get("source") == "camera" and capture.get("direction") == "exit"
            ),
            key=lambda capture: (
                self._capture_time(capture) or datetime.min,
                positions[id(capture)],
            ),
        )
        max_age_hours = env_int("VEHICLE_MATCH_WINDOW_HOURS", 72)

        for exit_capture in exits:
            if exit_capture.get("matched_capture_id"):
                continue
            exit_plate, exit_conflict, exit_corroborated = self._plate_identity(exit_capture)
            if not exit_plate or exit_conflict or not exit_corroborated:
                if exit_conflict:
                    exit_capture["vehicle_match_status"] = "review"
                    exit_capture["vehicle_match_method"] = "plate_conflict"
                    exit_capture["vehicle_match_note"] = (
                        "Camera, OCR, or Qwen plate readings disagree; no automatic link was made."
                    )
                elif exit_plate and not exit_corroborated:
                    exit_capture["vehicle_match_status"] = "review"
                    exit_capture["vehicle_match_method"] = "plate_unverified"
                    exit_capture["vehicle_match_note"] = (
                        "Only one OCR/AI reading is available; no automatic link was made."
                    )
                continue

            exit_time = self._capture_time(exit_capture)
            if exit_time is None:
                continue
            for entry_capture in reversed(entries):
                if entry_capture.get("matched_capture_id"):
                    continue
                entry_time = self._capture_time(entry_capture)
                if entry_time is None or entry_time > exit_time:
                    continue
                if (
                    entry_time == exit_time
                    and positions[id(entry_capture)] >= positions[id(exit_capture)]
                ):
                    continue
                age_hours = (exit_time - entry_time).total_seconds() / 3600
                if max_age_hours > 0 and age_hours > max_age_hours:
                    continue

                entry_plate, entry_conflict, entry_corroborated = self._plate_identity(entry_capture)
                if entry_conflict or not entry_corroborated or entry_plate != exit_plate:
                    continue

                visit_id = entry_capture.get("visit_id") or uuid.uuid4().hex
                self._set_vehicle_peer(entry_capture, exit_capture, visit_id, "exact_plate")
                self._set_vehicle_peer(exit_capture, entry_capture, visit_id, "exact_plate")
                note = f"Exact normalized plate match: {exit_plate}."
                entry_capture["vehicle_match_note"] = note
                exit_capture["vehicle_match_note"] = note
                break

    @staticmethod
    def _set_vehicle_peer(
        capture: dict[str, str],
        peer: dict[str, str],
        visit_id: str,
        method: str,
    ) -> None:
        capture.update(
            {
                "visit_id": visit_id,
                "matched_capture_id": peer["capture_id"],
                "vehicle_match_peer_id": peer["capture_id"],
                "vehicle_match_peer_plate": peer.get("plate_number", ""),
                "vehicle_match_peer_camera": peer.get("camera", ""),
                "vehicle_match_peer_at": peer.get("captured_at", ""),
                "vehicle_match_peer_image": peer.get("image_file", ""),
                "vehicle_match_status": "matched",
                "vehicle_match_method": method,
            }
        )

    def capture_by_image_file(self, image_file: str) -> dict[str, str] | None:
        with CAPTURE_LOCK:
            capture = next(
                (item for item in self.captures if item.get("image_file") == image_file),
                None,
            )
            return dict(capture) if capture is not None else None

    def vehicle_match_candidates(self, exit_capture_id: str, limit: int = 3) -> list[dict[str, Any]]:
        with CAPTURE_LOCK:
            exit_capture = next(
                (item for item in self.captures if item.get("capture_id") == exit_capture_id),
                None,
            )
            if (
                exit_capture is None
                or exit_capture.get("direction") != "exit"
                or exit_capture.get("matched_capture_id")
            ):
                return []

            exit_time = self._capture_time(exit_capture)
            if exit_time is None:
                return []
            max_age_hours = env_int("VEHICLE_MATCH_WINDOW_HOURS", 72)
            entries: list[tuple[datetime, dict[str, str]]] = []
            positions = {id(capture): index for index, capture in enumerate(self.captures)}
            for capture in self.captures:
                if (
                    capture.get("source") != "camera"
                    or capture.get("direction") != "entry"
                    or capture.get("matched_capture_id")
                    or not capture.get("image_file")
                ):
                    continue
                entry_time = self._capture_time(capture)
                if entry_time is None or entry_time > exit_time:
                    continue
                if (
                    entry_time == exit_time
                    and positions[id(capture)] >= positions[id(exit_capture)]
                ):
                    continue
                age_hours = (exit_time - entry_time).total_seconds() / 3600
                if max_age_hours > 0 and age_hours > max_age_hours:
                    continue
                image_path = IMAGES_DIR / Path(capture["image_file"]).name
                if image_path.is_file():
                    entries.append((entry_time, capture))

            results: list[dict[str, Any]] = []
            for _, capture in sorted(entries, key=lambda item: item[0], reverse=True)[:limit]:
                image_path = IMAGES_DIR / Path(capture["image_file"]).name
                results.append(
                    {
                        "capture_id": capture["capture_id"],
                        "plate_number": capture.get("plate_number", ""),
                        "camera": capture.get("camera", ""),
                        "captured_at": capture.get("captured_at", ""),
                        "image_file": capture["image_file"],
                        "image_bytes": image_path.read_bytes(),
                    }
                )
            return results

    def set_vehicle_match_suggestion(
        self,
        exit_capture_id: str,
        entry_capture_id: str,
        confidence: float,
        reason: str,
    ) -> bool:
        if not 0 <= confidence <= 1:
            raise ValueError("Vehicle-match confidence must be between 0 and 1.")
        with CAPTURE_LOCK:
            exit_capture = next(
                (item for item in self.captures if item.get("capture_id") == exit_capture_id),
                None,
            )
            entry_capture = next(
                (item for item in self.captures if item.get("capture_id") == entry_capture_id),
                None,
            )
            if (
                exit_capture is None
                or entry_capture is None
                or exit_capture.get("direction") != "exit"
                or entry_capture.get("direction") != "entry"
                or exit_capture.get("matched_capture_id")
                or entry_capture.get("matched_capture_id")
            ):
                return False

            exit_capture.update(
                {
                    "vehicle_match_status": "review",
                    "vehicle_match_method": "qwen_visual",
                    "vehicle_match_peer_id": entry_capture["capture_id"],
                    "vehicle_match_peer_plate": entry_capture.get("plate_number", ""),
                    "vehicle_match_peer_camera": entry_capture.get("camera", ""),
                    "vehicle_match_peer_at": entry_capture.get("captured_at", ""),
                    "vehicle_match_peer_image": entry_capture.get("image_file", ""),
                    "vehicle_match_score": f"{confidence:.2f}",
                    "vehicle_match_note": reason,
                }
            )
            self._write_csv()
            return True

    def confirm_vehicle_match(self, exit_capture_id: str, entry_capture_id: str) -> bool:
        with CAPTURE_LOCK:
            exit_capture = next(
                (item for item in self.captures if item.get("capture_id") == exit_capture_id),
                None,
            )
            entry_capture = next(
                (item for item in self.captures if item.get("capture_id") == entry_capture_id),
                None,
            )
            if (
                exit_capture is None
                or entry_capture is None
                or exit_capture.get("direction") != "exit"
                or entry_capture.get("direction") != "entry"
                or exit_capture.get("vehicle_match_method") != "qwen_visual"
                or exit_capture.get("vehicle_match_peer_id") != entry_capture_id
                or exit_capture.get("matched_capture_id")
                or entry_capture.get("matched_capture_id")
            ):
                return False

            visit_id = uuid.uuid4().hex
            self._set_vehicle_peer(
                entry_capture,
                exit_capture,
                visit_id,
                "human_confirmed_visual",
            )
            self._set_vehicle_peer(
                exit_capture,
                entry_capture,
                visit_id,
                "human_confirmed_visual",
            )
            note = "An operator reviewed both photos and confirmed this vehicle match."
            entry_capture["vehicle_match_note"] = note
            exit_capture["vehicle_match_note"] = note
            for capture in self.captures:
                if (
                    capture is not exit_capture
                    and capture.get("vehicle_match_method") == "qwen_visual"
                    and capture.get("vehicle_match_peer_id") == entry_capture_id
                ):
                    self._clear_vehicle_link(capture)
                    capture["vehicle_match_status"] = "unmatched"
                    capture["vehicle_match_note"] = (
                        "The suggested entry photo was confirmed for another exit."
                    )
            self._write_csv()
            return True


class PlateOCRWorker(threading.Thread):
    def __init__(self, dedupe_seconds: int, ocr_enabled: bool = True) -> None:
        super().__init__(daemon=True)
        self.dedupe_seconds = dedupe_seconds
        self.ocr_enabled = ocr_enabled
        self._stop_event = threading.Event()
        self._queue_lock = threading.Lock()
        self._queued_hashes: set[str] = set()
        self.engine: Any = None
        self.vehicle_detector: VehicleDetector | None = None
        self._cv2: Any = None
        self._numpy: Any = None

    def stop(self) -> None:
        self._stop_event.set()

    def submit(
        self,
        image: bytes,
        image_file: str | None = None,
        camera_id: str = "cam-1",
        camera_name: str = "",
        direction: str = "",
    ) -> None:
        if not self.ocr_enabled and not qwen_enabled():
            return

        image_hash = hashlib.sha256(image).hexdigest()
        with self._queue_lock:
            if image_hash in self._queued_hashes:
                return
            self._queued_hashes.add(image_hash)

        job = {
            "kind": "camera",
            "image": image,
            "image_file": image_file,
            "camera_id": camera_id,
            "camera_name": camera_name,
            "direction": direction,
            "image_hash": image_hash,
        }
        try:
            OCR_QUEUE.put_nowait(job)
        except queue.Full:
            try:
                old_job = OCR_QUEUE.get_nowait()
                old_hash = old_job.get("image_hash")
                if old_hash:
                    with self._queue_lock:
                        self._queued_hashes.discard(old_hash)
                OCR_QUEUE.task_done()
            except queue.Empty:
                pass

            try:
                OCR_QUEUE.put_nowait(job)
                set_ocr_status("busy", "Replaced an older queued snapshot because OCR is busy.")
            except queue.Full:
                with self._queue_lock:
                    self._queued_hashes.discard(image_hash)
                set_ocr_status("busy", "OCR queue is full; this snapshot was skipped.")

    def analyze_upload_sync(
        self,
        image: bytes,
        timeout: float = 900.0,
        extra_images: list[bytes] | None = None,
        vehicle_zone: dict[str, float] | None = None,
        detect_vehicles: bool = False,
    ) -> dict[str, Any]:
        done = threading.Event()
        holder: dict[str, Any] = {}
        job = {
            "kind": "upload",
            "image": image,
            "extra_images": extra_images or [],
            "vehicle_zone": vehicle_zone,
            "detect_vehicles": detect_vehicles,
            "done": done,
            "holder": holder,
        }
        OCR_QUEUE.put(job, timeout=10)
        if not done.wait(timeout=timeout):
            raise TimeoutError("Timed out waiting for photo analysis.")
        if "error" in holder:
            raise holder["error"]
        return holder["result"]

    def _run_analysis(
        self,
        image: bytes,
        extra_images: list[bytes] | None = None,
        vehicle_zone: dict[str, float] | None = None,
        detect_vehicles: bool = False,
    ) -> tuple[dict[str, Any], str]:
        result: dict[str, Any] = {
            "plate_text": "",
            "letters": "",
            "digits": "",
            "confidence": None,
            "words": [],
            "plate_crop": None,
            "annotated_image": None,
            "ocr_consensus": "unreadable",
            "ocr_frame_readings": "[]",
            "vehicle_detection_status": "not_checked",
            "vehicle_confidence": None,
            "vehicle_motion": "unknown",
        }

        frames = [image, *(extra_images or [])]
        frame_analyses: list[dict[str, Any]] = []
        detection_enabled = detect_vehicles and env_bool("VEHICLE_DETECTION_ENABLED", True)
        detector_errors: list[str] = []

        for frame_index, frame in enumerate(frames, start=1):
            vehicle_detections: list[dict[str, Any]] = []
            try:
                if detection_enabled:
                    if self.vehicle_detector is None:
                        set_ocr_status(
                            "loading",
                            "Loading local vehicle detector model; first run may download weights...",
                        )
                        self.vehicle_detector = VehicleDetector(
                            model_name=env("VEHICLE_DETECTION_MODEL", "yolo11n.pt"),
                            device=env("VEHICLE_DETECTION_DEVICE", "cpu"),
                        )
                    vehicle_detections = self.vehicle_detector.detect(frame)
            except Exception as error:  # noqa: BLE001 - OCR remains available if local detector is unavailable
                detector_errors.append(str(error))

            height, width = 0, 0
            if detection_enabled and not detector_errors:
                try:
                    import cv2
                    import numpy as np

                    decoded = cv2.imdecode(
                        np.frombuffer(frame, dtype=np.uint8),
                        cv2.IMREAD_COLOR,
                    )
                    if decoded is not None:
                        height, width = decoded.shape[:2]
                except ImportError as error:
                    detector_errors.append(str(error))

            in_zone = [
                detection for detection in vehicle_detections
                if width and height and detection_is_in_zone(
                    detection,
                    vehicle_zone,
                    width,
                    height,
                )
            ]
            frame_allowed = (
                not vehicle_zone
                or not detection_enabled
                or bool(in_zone)
                or bool(detector_errors)
            )
            ocr_result: dict[str, Any] = {}
            if self.ocr_enabled and frame_allowed:
                try:
                    if vehicle_detections:
                        ocr_result = self._read_vehicle_plate(
                            frame,
                            in_zone if vehicle_zone else vehicle_detections,
                        )
                    else:
                        ocr_result = self._read_plate(frame)
                    if ocr_result.get("ocr_refinement_error"):
                        result["ocr_error"] = (
                            "Rectified OCR retry failed: "
                            f"{ocr_result['ocr_refinement_error']}"
                        )
                except Exception as error:  # noqa: BLE001 - keep other frames available
                    result["ocr_error"] = str(error)

            frame_analyses.append(
                {
                    "frame": frame_index,
                    "image": frame,
                    "ocr": ocr_result,
                    "vehicles": in_zone if vehicle_zone else vehicle_detections,
                    "all_vehicles": vehicle_detections,
                    "allowed": frame_allowed,
                }
            )

        detected_frames = [
            frame_result for frame_result in frame_analyses
            if frame_result["vehicles"]
        ]
        if detection_enabled:
            if detector_errors:
                result["vehicle_detection_status"] = "error"
                result["vehicle_detection_error"] = "; ".join(detector_errors)[:500]
            elif detected_frames:
                result["vehicle_detection_status"] = (
                    "in_zone" if vehicle_zone else "vehicle_found"
                )
            elif vehicle_zone and any(
                frame_result["all_vehicles"] for frame_result in frame_analyses
            ):
                result["vehicle_detection_status"] = "outside_zone"
            else:
                result["vehicle_detection_status"] = "no_vehicle"
        elif detect_vehicles:
            result["vehicle_detection_status"] = "disabled"

        motion_frames = [
            frame_result["vehicles"] for frame_result in frame_analyses
            if frame_result["vehicles"]
        ]
        if detection_enabled and not detector_errors:
            result["vehicle_motion"] = estimate_motion(motion_frames)
            result["vehicle_confidence"] = max(
                (
                    detection["confidence"]
                    for frame_result in detected_frames
                    for detection in frame_result["vehicles"]
                ),
                default=None,
            )

        eligible = [
            frame_result for frame_result in frame_analyses
            if frame_result["allowed"]
        ]
        if vehicle_zone and detection_enabled and not detector_errors:
            eligible = detected_frames

        plate_votes: dict[str, list[dict[str, Any]]] = {}
        readings: list[dict[str, Any]] = []
        for frame_result in frame_analyses:
            ocr_result = frame_result["ocr"]
            text = ocr_result.get("plate_text", "")
            confidence = ocr_result.get("confidence")
            readings.append(
                {
                    "frame": frame_result["frame"],
                    "plate": text,
                    "confidence": confidence,
                    "vehicle_count": len(frame_result["vehicles"]),
                }
            )
            if not text:
                continue
            eth = parse_ethiopian_plate(text)
            identity = eth["canonical_plate"] if eth["is_valid_ethiopian"] else clean_alnum_plate(text)
            if identity:
                plate_votes.setdefault(identity, []).append(frame_result)

        result["ocr_frame_readings"] = json.dumps(readings, ensure_ascii=False)
        chosen_frame: dict[str, Any] | None = None
        if plate_votes:
            ranked_votes = sorted(
                plate_votes.items(),
                key=lambda item: (
                    len(item[1]),
                    sum(
                        float(frame_result["ocr"].get("confidence") or 0)
                        for frame_result in item[1]
                    ),
                ),
                reverse=True,
            )
            winner_identity, winner_frames = ranked_votes[0]
            if len(ranked_votes) > 1 and len(winner_frames) == 1:
                result["ocr_consensus"] = "conflict"
                chosen_frame = max(
                    (frame_result for values in plate_votes.values() for frame_result in values),
                    key=lambda frame_result: float(frame_result["ocr"].get("confidence") or 0),
                )
            else:
                result["ocr_consensus"] = (
                    "confirmed" if len(winner_frames) > 1 else "single_read"
                )
                chosen_frame = max(
                    winner_frames,
                    key=lambda frame_result: float(frame_result["ocr"].get("confidence") or 0),
                )
                result.update(chosen_frame["ocr"])
                if result["ocr_consensus"] == "confirmed":
                    result["confidence"] = sum(
                        float(frame_result["ocr"].get("confidence") or 0)
                        for frame_result in winner_frames
                    ) / len(winner_frames)
                result["plate_text"] = winner_identity
        elif eligible:
            chosen_frame = max(
                eligible,
                key=lambda frame_result: max(
                    (
                        detection["confidence"]
                        * max(1, (detection["box"][2] - detection["box"][0]))
                        * max(1, (detection["box"][3] - detection["box"][1]))
                        for detection in frame_result["vehicles"]
                    ),
                    default=0,
                ),
            )
            result.update(chosen_frame["ocr"])
        elif self.ocr_enabled and not vehicle_zone:
            result["ocr_consensus"] = "unreadable"
        else:
            result["ocr_consensus"] = "not_in_zone"

        if chosen_frame is None and eligible:
            chosen_frame = eligible[0]
        if chosen_frame is not None:
            result.update(chosen_frame["ocr"])
            result["selected_image"] = chosen_frame["image"]
            result["vehicle_detections"] = chosen_frame["vehicles"]
            if chosen_frame["vehicles"]:
                result["annotated_image"] = self._annotate_vehicle_detections(
                    chosen_frame["image"],
                    result.get("annotated_image"),
                    chosen_frame["vehicles"],
                )
        if result["ocr_consensus"] == "conflict":
            result["plate_text"] = ""
            result["letters"] = ""
            result["digits"] = ""
            result["confidence"] = None

        qwen_error = ""
        zone_rejected = (
            bool(vehicle_zone)
            and detection_enabled
            and not detector_errors
            and not eligible
        )
        if qwen_enabled() and not zone_rejected:
            set_ocr_status("checking", "Checking the full vehicle photo and PaddleOCR crop with local Qwen AI...")
            try:
                qwen_result = self._read_with_qwen(
                    (chosen_frame["image"] if chosen_frame else image),
                    is_crop=False,
                    crop_bytes=result.get("plate_crop"),
                )
                qwen_meta = qwen_result.pop("eth_meta", None) or {}
                result.update(qwen_result)
                qwen_text = result["qwen_text"]
                paddle_text = result["plate_text"]
                qwen_canon = parse_ethiopian_plate(qwen_text)["canonical_plate"] if qwen_text else ""
                paddle_canon = parse_ethiopian_plate(paddle_text)["canonical_plate"] if paddle_text else ""
                if qwen_text and paddle_text:
                    result["qwen_match"] = (
                        "match" if (qwen_text == paddle_text or (qwen_canon and qwen_canon == paddle_canon)) else "different"
                    )
                elif qwen_text and not paddle_text:
                    result["qwen_match"] = "qwen_only"
                else:
                    result["qwen_match"] = "unreadable"

                # Merge Ethiopian metadata: Qwen sees the actual circle digit, Amharic emblem & color
                base_eth = result.get("eth_meta") or {}
                merged_eth = dict(base_eth)
                for key, value in qwen_meta.items():
                    if value and (key in {"category_code", "category_name", "region_code", "region_name", "color", "format_version", "summary", "notes", "is_valid_ethiopian"} or not merged_eth.get(key)):
                        merged_eth[key] = value
                if merged_eth:
                    result["eth_meta"] = merged_eth
            except (requests.RequestException, ValueError, TypeError) as error:
                qwen_error = str(error)
                result.update(
                    {
                        "qwen_text": "",
                        "qwen_letters": "",
                        "qwen_digits": "",
                        "qwen_match": "unavailable",
                    }
                )
        else:
            result.update(
                {
                    "qwen_text": "",
                    "qwen_letters": "",
                    "qwen_digits": "",
                    "qwen_match": "vehicle_outside_zone" if zone_rejected else "disabled",
                }
            )

        displayed_plate = result["plate_text"] or result.get("qwen_text", "")
        if displayed_plate:
            eth_meta = result.get("eth_meta") or {}
            result["annotated_image"] = self._annotate_plate_reading(
                chosen_frame["image"] if chosen_frame else image,
                result.get("annotated_image"),
                displayed_plate,
                str(eth_meta.get("category_code") or ""),
                str(eth_meta.get("category_name") or ""),
                result.get("words", []),
            )

        return result, qwen_error

    def _annotate_plate_reading(
        self,
        image: bytes,
        annotated_image: bytes | None,
        plate_text: str,
        category_code: str,
        category_name: str,
        words: list[dict[str, Any]],
    ) -> bytes:
        import cv2
        import numpy as np

        source = cv2.imdecode(
            np.frombuffer(image, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if source is None:
            raise ValueError("Could not decode the selected plate frame.")
        annotated = source
        if annotated_image:
            existing = cv2.imdecode(
                np.frombuffer(annotated_image, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if existing is not None:
                annotated = existing

        label = f"PLATE {plate_text}"
        if category_code:
            label += f"  |  CODE {category_code}"
            if category_name:
                label += f" {category_name}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness,
        )
        padding = 8
        banner_bottom = min(
            annotated.shape[0] - 1,
            text_height + baseline + padding * 2,
        )
        banner_right = min(
            annotated.shape[1] - 1,
            text_width + padding * 2,
        )
        cv2.rectangle(
            annotated,
            (0, 0),
            (banner_right, banner_bottom),
            (0, 105, 0),
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (padding, padding + text_height),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

        plate_boxes = [
            word["box"]
            for word in words
            if word.get("is_plate")
            and isinstance(word.get("box"), list)
            and len(word["box"]) == 4
        ]
        if plate_boxes:
            x1 = max(0, min(int(box[0]) for box in plate_boxes))
            y1 = max(0, min(int(box[1]) for box in plate_boxes))
            x2 = min(annotated.shape[1] - 1, max(int(box[2]) for box in plate_boxes))
            y2 = min(annotated.shape[0] - 1, max(int(box[3]) for box in plate_boxes))
            if x2 > x1 and y2 > y1:
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 3)

        encoded_ok, encoded = cv2.imencode(
            ".jpg",
            annotated,
            [cv2.IMWRITE_JPEG_QUALITY, 92],
        )
        if not encoded_ok:
            raise ValueError("Could not encode the plate result overlay.")
        return encoded.tobytes()

    def _annotate_vehicle_detections(
        self,
        image: bytes,
        annotated_image: bytes | None,
        detections: list[dict[str, Any]],
    ) -> bytes:
        import cv2
        import numpy as np

        source = cv2.imdecode(
            np.frombuffer(image, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if source is None:
            raise ValueError("Could not decode the selected vehicle frame.")
        annotated = source
        if annotated_image:
            existing = cv2.imdecode(
                np.frombuffer(annotated_image, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if existing is not None:
                annotated = existing
        for detection in detections:
            x1, y1, x2, y2 = (
                int(round(value)) for value in detection["box"]
            )
            label = (
                f"{detection['label']} {detection['confidence']:.2f}"
            )
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 70, 0), 2)
            cv2.putText(
                annotated,
                label,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 70, 0),
                2,
                cv2.LINE_AA,
            )
        ok, encoded = cv2.imencode(
            ".jpg",
            annotated,
            [cv2.IMWRITE_JPEG_QUALITY, 92],
        )
        if not ok:
            raise ValueError("Could not encode vehicle-marked frame.")
        return encoded.tobytes()

    def run(self) -> None:
        if self.ocr_enabled:
            set_ocr_status("waiting", "Waiting for a camera snapshot or uploaded photo.")
        elif qwen_enabled():
            set_ocr_status("waiting", "PaddleOCR disabled; Qwen AI ready for uploaded photos.")
        else:
            set_ocr_status("disabled", "Photo OCR and Qwen AI are disabled.")

        while not self._stop_event.is_set():
            try:
                job = OCR_QUEUE.get(timeout=0.5)
            except queue.Empty:
                continue

            kind = job.get("kind", "camera")
            try:
                if kind == "upload":
                    self._process_upload_job(job)
                else:
                    self._process_camera_job(job)
            except Exception as error:  # noqa: BLE001 - keep worker alive
                set_ocr_status("error", f"Photo analysis failed: {error}")
                if kind == "upload":
                    job["holder"]["error"] = error
                    job["done"].set()
            finally:
                OCR_QUEUE.task_done()
                image_hash = job.get("image_hash")
                if image_hash:
                    with self._queue_lock:
                        self._queued_hashes.discard(image_hash)

    def _process_upload_job(self, job: dict[str, Any]) -> None:
        result, qwen_error = self._run_analysis(
            job["image"],
            extra_images=job.get("extra_images"),
            vehicle_zone=job.get("vehicle_zone"),
            detect_vehicles=bool(job.get("detect_vehicles")),
        )
        plate_shown = result["plate_text"] or result.get("qwen_text", "")
        if qwen_error:
            set_ocr_status("warning", f"Upload analyzed; Qwen unavailable ({qwen_error}).")
        elif result.get("qwen_match") == "different":
            set_ocr_status(
                "warning",
                f"Upload: Paddle read {result['plate_text']}, Qwen read {result['qwen_text']}.",
            )
        elif result.get("ocr_error"):
            set_ocr_status("warning", f"Upload: PaddleOCR error ({result['ocr_error']}).")
        elif plate_shown:
            set_ocr_status("ready", f"Upload analyzed: {plate_shown}.")
        else:
            set_ocr_status("waiting", "Upload analyzed; no plate text confidently found.")

        job["holder"]["result"] = result
        job["done"].set()

    def _capture_camera_burst(
        self,
        image: bytes,
        camera_id: str,
    ) -> tuple[list[bytes], str]:
        frame_count = max(1, min(5, env_int("ANPR_BURST_FRAMES", 3)))
        interval = max(0, min(2000, env_int("ANPR_BURST_INTERVAL_MS", 200))) / 1000
        frames = [image]
        if frame_count == 1 or CAMERA_MANAGER is None:
            return frames, ""

        config = CAMERA_MANAGER.get_config(camera_id)
        if config is None:
            return frames, f"Camera '{camera_id}' is no longer configured."

        for _ in range(frame_count - 1):
            if interval:
                time.sleep(interval)
            try:
                frames.append(fetch_camera_snapshot(config, timeout=5.0))
            except (requests.RequestException, RuntimeError, ValueError) as error:
                return frames, str(error)
        return frames, ""

    def _process_camera_job(self, job: dict[str, Any]) -> None:
        image = job["image"]
        image_file = job.get("image_file")
        camera_id = job.get("camera_id", "cam-1")
        camera_name = job.get("camera_name", "")
        direction = job.get("direction", "")

        camera_config = (
            CAMERA_MANAGER.get_config(camera_id)
            if CAMERA_MANAGER is not None
            else None
        )
        burst, burst_error = self._capture_camera_burst(image, camera_id)
        vehicle_zone = camera_config.get("vehicle_zone") if camera_config else None
        result, qwen_error = self._run_analysis(
            image,
            extra_images=burst[1:],
            vehicle_zone=vehicle_zone,
            detect_vehicles=True,
        )
        if burst_error:
            result["burst_error"] = burst_error

        if result.get("ocr_consensus") == "not_in_zone" and not image_file:
            STORE.discard_pending_snapshot(camera_id, image)
            set_ocr_status(
                "warning",
                f"Ignored {camera_name or camera_id} snapshot: no vehicle inside its configured zone.",
            )
            return

        fallback_plate = result["plate_text"] or result.get("qwen_text", "")
        selected_image = result.get("selected_image") or image
        image_file = image_file or STORE.image_file_for(image)
        if image_file is None:
            image_file, _ = STORE.attach_snapshot(
                selected_image,
                camera_id=camera_id,
            )
        if image_file is None:
            capture, _ = STORE.add_plate(
                plate=fallback_plate or "UNKNOWN",
                lane=None,
                captured_at=now_iso(),
                direction=direction,
                dedupe_seconds=self.dedupe_seconds,
                expected_snapshot=selected_image,
                camera_id=camera_id,
                camera_name=camera_name,
                source="camera",
                plate_origin=(
                    "ocr" if result["plate_text"] else "qwen" if result.get("qwen_text") else "unknown"
                ),
            )
            image_file = capture.get("image_file") if capture else None
        if image_file is None:
            set_ocr_status("waiting", "Snapshot could not be attached to a camera capture.")
            return
        if selected_image != image and not STORE.replace_capture_image(
            image_file,
            selected_image,
        ):
            result["vehicle_detection_error"] = (
                "Could not replace the saved capture with the clearest burst frame."
            )

        if not STORE.update_ocr_result(image_file, result):
            set_ocr_status("waiting", "The snapshot capture is no longer available.")
            return

        filter_status = result.get("vehicle_detection_status")
        if filter_status in {"no_vehicle", "outside_zone"}:
            discarded, image_count = STORE.discard_capture_photos(image_file)
            if not discarded:
                set_ocr_status(
                    "warning",
                    "Vehicle filter rejected the frame, but its capture photos could not be located.",
                )
            else:
                set_ocr_status(
                    "warning",
                    f"Vehicle filter rejected the frame ({filter_status}); removed "
                    f"{image_count} associated photo file(s).",
                )
            return

        capture = STORE.capture_by_image_file(image_file)
        match_error = ""
        if capture and result.get("ocr_consensus") != "not_in_zone":
            match_error = self._suggest_vehicle_match(selected_image, capture)

        capture = STORE.capture_by_image_file(image_file) or capture or {}
        if fallback_plate:
            if qwen_error:
                state = "warning"
                qwen_note = f"Qwen check unavailable; kept the existing value ({qwen_error})."
            elif result.get("qwen_match") == "different":
                state = "warning"
                qwen_note = (
                    f"Qwen read {result['qwen_text']}; kept the existing camera/Paddle "
                    "value for review."
                )
            elif result.get("qwen_match") == "match":
                state = "ready"
                qwen_note = "Qwen agrees with Paddle."
            elif result.get("qwen_match") == "qwen_only":
                state = "ready"
                qwen_note = "Read directly by Qwen AI."
            elif result.get("qwen_match") == "unreadable":
                state = "warning"
                qwen_note = "Qwen could not verify the crop; the existing value was kept."
            else:
                state = "ready"
                qwen_note = "Qwen check disabled."
            if result.get("ocr_error"):
                state = "warning"
                qwen_note = f"PaddleOCR unavailable ({result['ocr_error']}); {qwen_note}"
            if result.get("ocr_consensus") == "conflict":
                state = "warning"
                qwen_note += " The three-frame OCR readings disagree; review the marked image."
            if result.get("vehicle_detection_status") == "error":
                state = "warning"
                qwen_note += (
                    " Vehicle detector unavailable: "
                    f"{result.get('vehicle_detection_error', 'see server status')}."
                )
            if result.get("burst_error"):
                state = "warning"
                qwen_note += f" Burst capture incomplete: {result['burst_error']}."
            if match_error:
                state = "warning"
                qwen_note += f" Vehicle photo comparison unavailable ({match_error})."
            match_status = capture.get("vehicle_match_status")
            if match_status == "matched":
                qwen_note += " Entry/exit linked by exact plate."
            elif capture.get("vehicle_match_method") == "qwen_visual":
                qwen_note += " Qwen suggested an entry-photo match; review both photos."
            elif match_status == "review":
                qwen_note += " Plate evidence needs manual review; no automatic link was made."
            letters, digits = split_plate_parts(fallback_plate)
            set_ocr_status(
                state,
                f"Read {fallback_plate}; letters {letters or '-'}, "
                f"numbers {digits or '-'}; marked {len(result['words'])} "
                f"text region(s). {qwen_note}",
            )
        else:
            match_status = capture.get("vehicle_match_status")
            match_note = (
                " Qwen suggested an entry-photo match; review both photos."
                if capture.get("vehicle_match_method") == "qwen_visual"
                else " Plate evidence needs manual review."
                if match_status == "review"
                else " Waiting for exit."
                if match_status == "awaiting_exit"
                else ""
            )
            set_ocr_status(
                "warning"
                if (
                    result.get("ocr_error")
                    or qwen_error
                    or match_error
                    or result.get("ocr_consensus") == "conflict"
                    or result.get("vehicle_detection_status") == "error"
                    or result.get("burst_error")
                )
                else "waiting",
                f"Saved vehicle photo without a confident plate; marked {len(result['words'])} "
                f"text region(s); burst OCR {result.get('ocr_consensus', 'unreadable')}, "
                f"vehicle {result.get('vehicle_detection_status', 'not checked')}"
                f"{match_note}",
            )

    def _suggest_vehicle_match(self, exit_image: bytes, capture: dict[str, str]) -> str:
        if (
            capture.get("direction") != "exit"
            or capture.get("vehicle_match_status") == "matched"
            or not qwen_enabled()
        ):
            return ""

        candidates = STORE.vehicle_match_candidates(capture.get("capture_id", ""))
        if not candidates:
            return ""
        set_ocr_status("checking", "Comparing the exit photo with recent unmatched entry photos...")
        try:
            suggestion = self._compare_vehicle_candidates(exit_image, candidates)
        except (requests.RequestException, ValueError, TypeError) as error:
            return str(error)

        candidate_index = suggestion["candidate_index"]
        if candidate_index == 0 or suggestion["confidence"] < 0.6:
            return ""
        candidate = candidates[candidate_index - 1]
        if not suggestion["reason"]:
            suggestion["reason"] = "Qwen selected this entry photo; verify both images manually."
        if capture.get("vehicle_match_method") in {"plate_conflict", "plate_unverified"}:
            suggestion["reason"] = (
                f"Plate evidence needs review. {suggestion['reason']}"
            )
        if not STORE.set_vehicle_match_suggestion(
            capture["capture_id"],
            candidate["capture_id"],
            suggestion["confidence"],
            suggestion["reason"],
        ):
            return "The suggested entry capture is no longer available for review."
        return ""

    def _read_with_qwen(
        self,
        image_bytes: bytes,
        is_crop: bool = True,
        crop_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        images = [base64.b64encode(image_bytes).decode("ascii")]
        prompt = build_qwen_prompt(is_crop=is_crop)
        if crop_bytes:
            images.append(base64.b64encode(crop_bytes).decode("ascii"))
            prompt = (
                "Image 1 is the full vehicle photo. Image 2 is a close-up crop from "
                "a perspective-corrected PaddleOCR text region. Read the plate "
                "independently from the full photo, then use "
                "the crop only to verify visible characters.\n"
                + build_qwen_prompt(is_crop=False)
            )

        payload: dict[str, Any] = {
            "model": env("PLATE_VISION_MODEL", "qwen3.8:27b"),
            "stream": False,
            "think": env_bool("PLATE_VISION_THINK", False),
            "keep_alive": env("PLATE_VISION_KEEP_ALIVE", "0"),
            "format": "json",
            "options": {
                "temperature": 0,
                "num_ctx": env_int("PLATE_VISION_NUM_CTX", 1024),
                "num_predict": env_int("PLATE_VISION_NUM_PREDICT", 64),
            },
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": images,
                }
            ],
        }

        response = requests.post(
            env("PLATE_VISION_URL", "http://127.0.0.1:11434/api/chat"),
            json=payload,
            timeout=(10, 600),
        )
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict):
            raise ValueError("Ollama returned an invalid response.")
        message = body.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ValueError("Ollama returned no text for the plate image.")

        parsed = json.loads(content)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("plate_text"), str):
            raise ValueError("Ollama returned an invalid plate-text response.")

        eth = parse_ethiopian_plate(
            parsed["plate_text"],
            category_hint=str(parsed.get("category_code") or ""),
            region_hint=str(parsed.get("region_code") or ""),
            color_hint=str(parsed.get("color") or ""),
            format_hint=str(parsed.get("format_version") or ""),
        )
        plate_text = eth["canonical_plate"]
        if not is_valid_plate_text(plate_text):
            plate_text = ""

        letters, digits = split_plate_parts(plate_text)
        return {
            "qwen_text": plate_text,
            "qwen_letters": letters,
            "qwen_digits": digits,
            "eth_meta": eth if plate_text else {},
        }

    def _compare_vehicle_candidates(
        self,
        exit_image: bytes,
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        images = [base64.b64encode(exit_image).decode("ascii")]
        for candidate in candidates:
            image_bytes = candidate.get("image_bytes")
            if not isinstance(image_bytes, bytes) or not image_bytes:
                raise ValueError("An entry candidate has no readable photo.")
            images.append(base64.b64encode(image_bytes).decode("ascii"))

        prompt = (
            "Compare the first image (vehicle at the exit) with each later image "
            "(unmatched vehicles previously seen at entry). Identify only the same "
            "physical vehicle, not merely the same make, model, or color. Ignore "
            "background and camera angle when possible. If identity is uncertain, "
            "return candidate_index 0. This is only a review suggestion and must not "
            "be treated as an automatic identity decision. Return JSON with integer "
            '"candidate_index" (1-based among entry photos, or 0 for no clear match), '
            'numeric "confidence" from 0 to 1, and a short "reason".'
        )
        response = requests.post(
            env("PLATE_VISION_URL", "http://127.0.0.1:11434/api/chat"),
            json={
                "model": env("PLATE_VISION_MODEL", "qwen3.8:27b"),
                "stream": False,
                "think": env_bool("PLATE_VISION_THINK", False),
                "keep_alive": env("PLATE_VISION_KEEP_ALIVE", "0"),
                "format": "json",
                "options": {
                    "temperature": 0,
                    "num_ctx": env_int("PLATE_VISION_NUM_CTX", 1024),
                    "num_predict": env_int("PLATE_VISION_NUM_PREDICT", 64),
                },
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                        "images": images,
                    }
                ],
            },
            timeout=(10, 600),
        )
        response.raise_for_status()
        body = response.json()
        message = body.get("message") if isinstance(body, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ValueError("Ollama returned no vehicle comparison.")

        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            raise ValueError("Ollama returned an invalid vehicle comparison.")
        candidate_index = parsed.get("candidate_index")
        if (
            isinstance(candidate_index, bool)
            or not isinstance(candidate_index, int)
            or not 0 <= candidate_index <= len(candidates)
        ):
            raise ValueError("Ollama returned an invalid vehicle candidate.")
        try:
            confidence = float(parsed.get("confidence", 0))
        except (TypeError, ValueError) as error:
            raise ValueError("Ollama returned an invalid vehicle-match confidence.") from error
        if not 0 <= confidence <= 1:
            raise ValueError("Ollama returned an invalid vehicle-match confidence.")
        reason = parsed.get("reason", "")
        if not isinstance(reason, str):
            raise ValueError("Ollama returned an invalid vehicle-match reason.")
        return {
            "candidate_index": candidate_index,
            "confidence": confidence,
            "reason": reason.strip()[:300],
        }

    def _read_vehicle_plate(
        self,
        image_bytes: bytes,
        detections: list[dict[str, Any]],
    ) -> dict[str, Any]:
        import cv2
        import numpy as np

        image = cv2.imdecode(
            np.frombuffer(image_bytes, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if image is None:
            raise ValueError("Vehicle detection received an unreadable image.")

        image_height, image_width = image.shape[:2]
        ranked_detections = sorted(
            detections,
            key=lambda detection: (
                detection["confidence"]
                * max(1, detection["box"][2] - detection["box"][0])
                * max(1, detection["box"][3] - detection["box"][1])
            ),
            reverse=True,
        )[:3]
        readings: list[dict[str, Any]] = []
        for detection in ranked_detections:
            x1, y1, x2, y2 = detection["box"]
            pad_x = max(4, round((x2 - x1) * 0.08))
            pad_y = max(4, round((y2 - y1) * 0.08))
            left = max(0, int(x1) - pad_x)
            top = max(0, int(y1) - pad_y)
            right = min(image_width, int(x2) + pad_x)
            bottom = min(image_height, int(y2) + pad_y)
            if right <= left or bottom <= top:
                continue
            encoded_ok, crop = cv2.imencode(
                ".jpg",
                image[top:bottom, left:right],
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            )
            if not encoded_ok:
                continue
            readings.append(
                self._read_plate(
                    crop.tobytes(),
                    reference_image=image,
                    crop_offset=(left, top),
                )
            )

        if not readings:
            raise ValueError("Vehicle detector returned no usable vehicle crop.")
        valid_plates = [
            reading for reading in readings if reading.get("plate_text")
        ]
        if valid_plates:
            return max(
                valid_plates,
                key=lambda reading: (
                    score_ocr_candidate(
                        reading["plate_text"],
                        float(reading.get("confidence") or 0),
                    ),
                    float(reading.get("confidence") or 0),
                ),
            )
        return max(
            readings,
            key=lambda reading: (
                len(reading.get("words", [])),
                float(reading.get("confidence") or 0),
            ),
        )

    def _read_plate(
        self,
        image_bytes: bytes,
        reference_image: Any = None,
        crop_offset: tuple[int, int] = (0, 0),
    ) -> dict[str, Any]:
        if self.engine is None:
            set_ocr_status("loading", "Loading local PaddleOCR model files...")
            import cv2
            import numpy as np

            # PaddleOCR's Albumentations dependency can import Torch after Paddle, which fails on Windows.
            importlib.import_module("torch")
            from paddleocr import PaddleOCR

            self.engine = PaddleOCR(use_angle_cls=True, lang="en", use_gpu=False, show_log=False)
            self._cv2 = cv2
            self._numpy = np

        image = self._cv2.imdecode(
            self._numpy.frombuffer(image_bytes, dtype=self._numpy.uint8),
            self._cv2.IMREAD_COLOR,
        )
        if image is None:
            raise ValueError("The camera snapshot is not a readable image.")

        results = self.engine.ocr(image, cls=True)
        detections: list[dict[str, Any]] = []
        candidates: list[dict[str, Any]] = []
        for page in results or []:
            for item in page or []:
                if not isinstance(item, (list, tuple)) or len(item) < 2:
                    continue
                points = item[0]
                text_score = item[1]
                if not isinstance(text_score, (list, tuple)) or len(text_score) < 2:
                    continue
                text, score = text_score[0], text_score[1]
                if not isinstance(text, str):
                    continue
                try:
                    confidence = float(score)
                except (TypeError, ValueError):
                    continue

                try:
                    polygon = [
                        [int(round(float(point[0]))), int(round(float(point[1])))]
                        for point in points
                    ]
                except (TypeError, ValueError, IndexError):
                    continue
                if len(polygon) < 4:
                    continue

                xs = [point[0] for point in polygon]
                ys = [point[1] for point in polygon]
                bounds = [min(xs), min(ys), max(xs), max(ys)]
                eth_info = parse_ethiopian_plate(text)
                candidate = confidence >= 0.6 and eth_info["is_valid_ethiopian"]
                rank_score = score_ocr_candidate(text, confidence) if candidate else 0.0
                detection = {
                    "text": text.strip(),
                    "confidence": round(confidence, 3),
                    "box": bounds,
                    "is_plate": candidate,
                    "eth_format": eth_info["format_version"] if eth_info["is_valid_ethiopian"] else "",
                    "rank_score": round(rank_score, 3),
                    "polygon": polygon,
                }
                detections.append(detection)
                if candidate:
                    candidates.append(detection)

        stacked_detections: list[dict[str, Any]] = []
        stacked_component_ids: set[int] = set()
        for top in detections:
            top_text = strip_non_plate_chars(top["text"])
            if len(top_text) != 1 or not top_text.isalpha():
                continue
            tx1, ty1, tx2, ty2 = top["box"]
            for bottom in detections:
                if bottom is top:
                    continue
                bottom_text = strip_non_plate_chars(bottom["text"])
                if len(bottom_text) != 1 or not bottom_text.isalpha():
                    continue
                bx1, by1, bx2, by2 = bottom["box"]
                top_center_y = (ty1 + ty2) / 2.0
                bottom_center_y = (by1 + by2) / 2.0
                if top_center_y >= bottom_center_y:
                    continue

                overlap = max(0, min(tx2, bx2) - max(tx1, bx1))
                min_width = max(1, min(tx2 - tx1, bx2 - bx1))
                vertical_gap = by1 - ty2
                max_height = max(1, ty2 - ty1, by2 - by1)
                if overlap / min_width < 0.6 or not -max_height * 0.15 <= vertical_gap <= max_height * 1.5:
                    continue

                stacked_text = top_text + bottom_text
                if not normalize_region_code(stacked_text):
                    continue
                stacked_detections.append(
                    {
                        "text": stacked_text,
                        "confidence": min(top["confidence"], bottom["confidence"]),
                        "box": [min(tx1, bx1), min(ty1, by1), max(tx2, bx2), max(ty2, by2)],
                        "is_plate": False,
                        "eth_format": "",
                        "rank_score": 0.0,
                        "components": [top, bottom],
                    }
                )
                stacked_component_ids.update((id(top), id(bottom)))

        grouping_detections = [
            detection for detection in detections if id(detection) not in stacked_component_ids
        ] + stacked_detections
        ordered_detections = sorted(grouping_detections, key=lambda detection: detection["box"][0])
        for start_index, start_detection in enumerate(ordered_detections):
            group = [start_detection]
            previous = start_detection
            for next_detection in ordered_detections[start_index + 1 :]:
                if len(group) == 3:
                    break

                previous_y1 = previous["box"][1]
                previous_x2 = previous["box"][2]
                previous_y2 = previous["box"][3]
                next_x1 = next_detection["box"][0]
                next_y1 = next_detection["box"][1]
                next_y2 = next_detection["box"][3]
                max_height = max(
                    1,
                    previous_y2 - previous_y1,
                    next_y2 - next_y1,
                )
                previous_center_y = (previous_y1 + previous_y2) / 2.0
                next_center_y = (next_y1 + next_y2) / 2.0
                if abs(previous_center_y - next_center_y) > max_height * 0.7:
                    continue

                horizontal_gap = next_x1 - previous_x2
                if horizontal_gap < -max_height * 0.25:
                    continue
                if horizontal_gap > max(24, max_height * 1.5):
                    break

                group.append(next_detection)
                previous = next_detection
                if len(group) < 2:
                    continue

                grouped_text = "".join(item["text"] for item in group)
                grouped_eth = parse_ethiopian_plate(grouped_text)
                confidence = min(item["confidence"] for item in group)
                if confidence < 0.6 or not grouped_eth["is_valid_ethiopian"]:
                    continue

                for item in group:
                    item["is_plate"] = True
                    for component in item.get("components", []):
                        component["is_plate"] = True
                candidates.append(
                    {
                        "text": grouped_text,
                        "confidence": confidence,
                        "box": [
                            min(item["box"][0] for item in group),
                            min(item["box"][1] for item in group),
                            max(item["box"][2] for item in group),
                            max(item["box"][3] for item in group),
                        ],
                        "is_plate": True,
                        "eth_format": grouped_eth["format_version"],
                        "rank_score": round(
                            score_ocr_candidate(grouped_text, confidence),
                            3,
                        ),
                    }
                )

        best = max(candidates, key=lambda candidate: (candidate["rank_score"], candidate["confidence"]), default=None)
        near_miss = max(
            (
                detection for detection in detections
                if self._is_near_miss_plate_detection(detection)
            ),
            key=lambda detection: (
                detection["confidence"],
                len(strip_non_plate_chars(detection["text"])),
            ),
            default=None,
        ) if best is None else None
        near_miss_crop = (
            self._rectify_text_detection(image, near_miss["polygon"])
            if near_miss is not None
            else None
        )
        refinement_error = ""
        if near_miss is not None and near_miss_crop is not None:
            try:
                refined = self._read_rectified_plate(near_miss_crop)
                if refined is not None:
                    text, confidence = refined
                    near_miss.update(
                        text=text,
                        confidence=round(confidence, 3),
                        is_plate=True,
                        eth_format=parse_ethiopian_plate(text)["format_version"],
                        rank_score=round(score_ocr_candidate(text, confidence), 3),
                    )
                    best = {
                        **near_miss,
                        "confidence": confidence,
                        "rectified_crop": near_miss_crop,
                    }
                    candidates.append(best)
            except Exception as error:  # Keep the original OCR result and surface retry failures.
                refinement_error = str(error)
        annotated = (
            reference_image.copy()
            if reference_image is not None
            else image.copy()
        )
        words: list[dict[str, Any]] = []
        for index, detection in enumerate(detections, start=1):
            polygon = self._numpy.asarray(detection["polygon"], dtype=self._numpy.int32).reshape((-1, 1, 2))
            polygon[:, 0, 0] += crop_offset[0]
            polygon[:, 0, 1] += crop_offset[1]
            color = (0, 220, 0) if detection["is_plate"] else (0, 165, 255)
            self._cv2.polylines(annotated, [polygon], True, color, 2)

            x1, y1, x2, y2 = detection["box"]
            x1 += crop_offset[0]
            y1 += crop_offset[1]
            label = f"{index}: {detection['text'][:16]} {detection['confidence']:.2f}"
            label_y = max(18, y1 - 7)
            self._cv2.putText(
                annotated,
                label,
                (x1, label_y),
                self._cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                self._cv2.LINE_AA,
            )
            word = {key: value for key, value in detection.items() if key != "polygon"}
            bx1, by1, bx2, by2 = word["box"]
            word["box"] = [
                bx1 + crop_offset[0],
                by1 + crop_offset[1],
                bx2 + crop_offset[0],
                by2 + crop_offset[1],
            ]
            words.append(word)

        encoded_overlay = None
        if detections:
            ok, overlay = self._cv2.imencode(
                ".jpg",
                annotated,
                [self._cv2.IMWRITE_JPEG_QUALITY, 92],
            )
            if not ok:
                raise ValueError("Could not encode the marked snapshot.")
            encoded_overlay = overlay.tobytes()

        plate_crop = None
        best_eth: dict[str, Any] = {}
        plate_text = ""
        if best:
            best_eth = parse_ethiopian_plate(best["text"])
            if best_eth["is_valid_ethiopian"] and not best_eth["category_code"]:
                for candidate in candidates:
                    category_reading = parse_ethiopian_plate(candidate["text"])
                    if (
                        category_reading["is_valid_ethiopian"]
                        and category_reading["canonical_plate"]
                        == best_eth["canonical_plate"]
                        and category_reading["category_code"]
                    ):
                        best_eth = category_reading
                        break
            plate_text = best_eth["canonical_plate"] if best_eth["is_valid_ethiopian"] else strip_non_plate_chars(best["text"])
            image_height, image_width = image.shape[:2]
            x1, y1, x2, y2 = best["box"]
            box_h = max(1, y2 - y1)

            # Merge nearby small boxes on the same horizontal plate band
            # (e.g. circled category digit on the left or stacked AA/OR region on the right)
            for other in detections:
                if other is best:
                    continue
                ox1, oy1, ox2, oy2 = other["box"]
                other_h = max(1, oy2 - oy1)
                other_cy = (oy1 + oy2) / 2.0
                best_cy = (y1 + y2) / 2.0
                if abs(other_cy - best_cy) <= box_h * 0.85 and other_h <= box_h * 1.4:
                    if ox2 >= x1 - box_h * 1.8 and ox1 <= x2 + box_h * 1.4:
                        x1 = min(x1, ox1)
                        y1 = min(y1, oy1)
                        x2 = max(x2, ox2)
                        y2 = max(y2, oy2)

            # Generous left/right padding keeps Ethiopian category circle (1-5),
            # Amharic emblem (አአ/ኢት), and stacked Latin region letters inside the crop.
            pad_left = max(10, int((x2 - x1) * 0.24))
            pad_right = max(8, int((x2 - x1) * 0.14))
            pad_y = max(6, int((y2 - y1) * 0.24))
            left = max(0, x1 - pad_left)
            top = max(0, y1 - pad_y)
            right = min(image_width, x2 + pad_right)
            bottom = min(image_height, y2 + pad_y)
            if right <= left or bottom <= top:
                raise ValueError("The detected plate crop has invalid dimensions.")
            if best.get("rectified_crop") is not None:
                crop = best["rectified_crop"]
            else:
                crop = image[top:bottom, left:right]
            ok, encoded_crop = self._cv2.imencode(
                ".jpg",
                crop,
                [self._cv2.IMWRITE_JPEG_QUALITY, 95],
            )
            if not ok:
                raise ValueError("Could not encode the plate crop.")
            plate_crop = encoded_crop.tobytes()
        elif near_miss_crop is not None:
            ok, encoded_crop = self._cv2.imencode(
                ".jpg",
                near_miss_crop,
                [self._cv2.IMWRITE_JPEG_QUALITY, 95],
            )
            if not ok:
                raise ValueError("Could not encode the possible-plate crop.")
            plate_crop = encoded_crop.tobytes()

        compact_plate = clean_alnum_plate(plate_text)
        letters, digits = split_plate_parts(compact_plate)
        return {
            "plate_text": compact_plate,
            "letters": letters,
            "digits": digits,
            "confidence": best["confidence"] if best else None,
            "words": words,
            "plate_crop": plate_crop,
            "annotated_image": encoded_overlay,
            "eth_meta": best_eth if compact_plate else {},
            "ocr_refinement_error": refinement_error,
        }

    @staticmethod
    def _is_near_miss_plate_detection(detection: dict[str, Any]) -> bool:
        text = strip_non_plate_chars(detection["text"]).upper()
        if detection["confidence"] < 0.5 or not 6 <= len(text) <= 10:
            return False

        polygon = detection["polygon"]
        if len(polygon) != 4:
            return False
        edges = [
            math.hypot(
                polygon[(index + 1) % 4][0] - polygon[index][0],
                polygon[(index + 1) % 4][1] - polygon[index][1],
            )
            for index in range(4)
        ]
        horizontal = (edges[0] + edges[2]) / 2
        vertical = (edges[1] + edges[3]) / 2
        aspect_ratio = max(horizontal, vertical) / max(1.0, min(horizontal, vertical))
        if aspect_ratio < 1.8:
            return False

        partial_regional = re.fullmatch(r"[1-5]?[A-Z]{1,2}\d{4,6}[A-Z]{0,2}", text)
        digit_heavy = len(text) >= 7 and sum(character.isdigit() for character in text) >= 7
        return bool(partial_regional or digit_heavy)

    def _read_rectified_plate(self, crop: Any) -> tuple[str, float] | None:
        for page in self.engine.ocr(crop, cls=True) or []:
            for item in page or []:
                if not isinstance(item, (list, tuple)) or len(item) < 2:
                    continue
                reading = item[1]
                if not isinstance(reading, (list, tuple)) or len(reading) < 2:
                    continue
                text, score = reading[:2]
                if not isinstance(text, str):
                    continue
                try:
                    confidence = float(score)
                except (TypeError, ValueError):
                    continue
                if confidence >= 0.6 and parse_ethiopian_plate(text)["is_valid_ethiopian"]:
                    return text.strip(), confidence
        return self._read_stacked_regional_plate(crop)

    def _read_stacked_regional_plate(self, crop: Any) -> tuple[str, float] | None:
        cv2 = self._cv2
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        interior = gray[height // 5 : height * 4 // 5, width // 5 : int(width * 0.85)]
        threshold, _ = cv2.threshold(interior, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        _, foreground = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
        _, _, components, _ = cv2.connectedComponentsWithStats(foreground)

        # Region letters occupy the right edge and stand at about half the
        # height of the horizontal serial characters.
        glyphs = [
            (x, y, w, h)
            for x, y, w, h, area in components[1:]
            if 0.72 * width <= x < 0.91 * width
            and 0.16 * height <= y <= 0.75 * height
            and 0.15 * height <= h <= 0.38 * height
            and 0.4 * h <= w <= 1.1 * h
            and area >= 0.25 * w * h
        ]
        pairs = [
            (upper, lower)
            for upper in glyphs
            for lower in glyphs
            if upper[1] + upper[3] / 2 < height / 2 < lower[1] + lower[3] / 2
            and 0 <= lower[1] - upper[1] - upper[3] <= 0.12 * height
            and abs(upper[0] + upper[2] / 2 - lower[0] - lower[2] / 2)
            <= min(upper[2], lower[2]) / 2
        ]
        if len(pairs) != 1:
            return None
        upper, lower = pairs[0]

        def recognition_crop(patch: Any, horizontal: int, vertical: int) -> Any:
            padded = cv2.copyMakeBorder(
                patch, vertical, vertical, horizontal, horizontal, cv2.BORDER_CONSTANT, value=255,
            )
            return cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)

        letters = []
        for x, y, w, h in (upper, lower):
            letter = cv2.resize(
                gray[y : y + h, x : x + w], (round(w * 45 / h), 45), interpolation=cv2.INTER_CUBIC,
            )
            letters.append(recognition_crop(letter, 14, 9))

        serial_right = min(upper[0], lower[0]) - max(4, round(width * 0.007))
        serial_gray = gray[int(height * 0.26) : int(height * 0.76), int(width * 0.30) : serial_right]
        _, serial_binary = cv2.threshold(serial_gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        patches = [*letters, recognition_crop(serial_gray, 18, 12), recognition_crop(serial_binary, 18, 12)]
        pages = self.engine.ocr(patches, det=False, cls=False)
        if not pages or len(pages[0]) != len(patches):
            return None
        (top, top_score), (bottom, bottom_score), *serials = pages[0]
        if min(top_score, bottom_score) < 0.7 or len(top) != 1 or len(bottom) != 1:
            return None
        region = (top + bottom).upper()
        if not re.fullmatch(r"[A-Z]{2}", region) or not normalize_region_code(region):
            return None

        valid_serials = {
            text.upper()
            for text, confidence in serials
            if confidence >= 0.78 and re.fullmatch(r"[A-Z]\d{5,6}", text.upper())
        }
        if len(valid_serials) != 1:
            return None
        serial = valid_serials.pop()
        full_plate = serial + region
        if parse_ethiopian_plate(full_plate)["format_version"] != "regional_standard":
            return None
        serial_score = max(confidence for text, confidence in serials if text.upper() == serial)
        return full_plate, min(top_score, bottom_score, serial_score)

    def _rectify_text_detection(self, image: Any, polygon: list[list[int]]) -> Any:
        points = self._numpy.asarray(polygon, dtype=self._numpy.float32)
        width = max(
            1,
            int(
                max(
                    self._numpy.linalg.norm(points[1] - points[0]),
                    self._numpy.linalg.norm(points[2] - points[3]),
                )
            ),
        )
        height = max(
            1,
            int(
                max(
                    self._numpy.linalg.norm(points[3] - points[0]),
                    self._numpy.linalg.norm(points[2] - points[1]),
                )
            ),
        )
        target = self._numpy.asarray(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype=self._numpy.float32,
        )
        crop = self._cv2.warpPerspective(
            image,
            self._cv2.getPerspectiveTransform(points, target),
            (width, height),
            flags=self._cv2.INTER_CUBIC,
            borderMode=self._cv2.BORDER_REPLICATE,
        )
        crop = self._cv2.copyMakeBorder(
            crop,
            max(4, int(height * 0.2)),
            max(4, int(height * 0.2)),
            max(8, int(width * 0.12)),
            max(8, int(width * 0.12)),
            self._cv2.BORDER_REPLICATE,
        )
        return self._cv2.resize(
            crop,
            None,
            fx=3,
            fy=3,
            interpolation=self._cv2.INTER_CUBIC,
        )


STORE = CaptureStore()


class AnprListener(threading.Thread):
    def __init__(
        self,
        camera: dict[str, Any] | None = None,
        on_status: Any = None,
    ) -> None:
        super().__init__(daemon=True)
        config = camera or {
            "id": "cam-1",
            "name": env("ANPR_CAMERA_NAME", "Camera 1"),
            "url": env(
                "ANPR_CAMERA_URL",
                "http://192.168.18.20/cgi-bin/eventManager.cgi?action=attach&codes=[All]",
            ),
            "user": env("ANPR_CAMERA_USER", "admin"),
            "password": env("ANPR_CAMERA_PASSWORD"),
            "entry_lanes": env_list("ANPR_ENTRY_LANES", "1"),
            "exit_lanes": env_list("ANPR_EXIT_LANES", "2"),
            "gate_role": normalize_gate_role(env("ANPR_CAMERA_ROLE"), "both"),
            "enabled": True,
        }
        self.camera_id = str(config["id"])
        self.camera_name = str(config.get("name") or self.camera_id)
        self.camera_url = str(config.get("url") or "").strip()
        self.camera_user = str(config.get("user") or "admin").strip()
        self.camera_password = str(config.get("password") or "")
        self.dedupe_seconds = env_int("ANPR_DEDUPE_SECONDS", 15)
        self.entry_lanes = parse_lanes(config.get("entry_lanes", ["1"]))
        self.exit_lanes = parse_lanes(config.get("exit_lanes", ["2"]))
        self.gate_role = normalize_gate_role(config.get("gate_role"), "both")
        self._on_status = on_status
        self._stop = threading.Event()
        self._status_lock = threading.Lock()
        self._status = {
            "state": "starting",
            "message": f"Starting {self.camera_name}...",
            "connected": False,
            "last_event_at": "",
            "captures_count": 0,
        }
        self._active_response: requests.Response | None = None
        self._response_lock = threading.Lock()

    def get_status(self) -> dict[str, Any]:
        with self._status_lock:
            return dict(self._status)

    def _set_status(self, state: str, message: str, connected: bool) -> None:
        with self._status_lock:
            self._status["state"] = state
            self._status["message"] = message
            self._status["connected"] = connected
        print(f"[{now_gmt3().strftime('%H:%M:%S')}] [{self.camera_name}] {message}")
        if self._on_status is not None:
            self._on_status()

    def stop(self) -> None:
        self._stop.set()
        with self._response_lock:
            response = self._active_response
        if response is not None:
            try:
                response.close()
            except Exception:  # noqa: BLE001 - best-effort stream abort
                pass

    def run(self) -> None:
        if self.camera_url == "" or self.camera_user == "":
            self._set_status("error", "Camera URL and username are required.", False)
            return

        if self.camera_password == "":
            self._set_status("error", "Camera password is empty. Edit camera or set ANPR_CAMERA_PASSWORD in .env.", False)
            return

        while not self._stop.is_set():
            try:
                self._listen_once()
            except requests.RequestException as error:
                if not self._stop.is_set():
                    self._set_status("error", f"Connection failed: {error}", False)
            except Exception as error:  # noqa: BLE001 - keep listener alive
                if not self._stop.is_set():
                    self._set_status("error", f"Listener error: {error}", False)

            if self._stop.is_set():
                break

            self._set_status("retrying", "Reconnecting in 5 seconds...", False)
            self._stop.wait(5)

        self._set_status("stopped", "Stopped.", False)

    def _listen_once(self) -> None:
        self._set_status("connecting", f"Connecting to {camera_host(self.camera_url)}", False)

        with requests.get(
            self.camera_url,
            auth=HTTPDigestAuth(self.camera_user, self.camera_password),
            headers={"Accept": "multipart/x-mixed-replace"},
            stream=True,
            timeout=(15, None),
        ) as response:
            with self._response_lock:
                self._active_response = response
            try:
                if response.status_code < 200 or response.status_code >= 300:
                    raise requests.HTTPError(f"Camera returned HTTP {response.status_code}")

                content_type = response.headers.get("Content-Type", "")
                boundary = extract_boundary(content_type)
                if boundary is None:
                    raise RuntimeError(f"Missing multipart boundary in Content-Type: {content_type}")

                self._set_status("listening", "Connected. Waiting for vehicles.", True)

                delimiter = f"--{boundary}".encode("utf-8")
                buffer = b""
                raw = response.raw
                raw.decode_content = False

                while not self._stop.is_set():
                    chunk = raw.read1(8192)
                    if not chunk:
                        break

                    buffer += chunk

                    while True:
                        position = buffer.find(delimiter)
                        if position < 0:
                            break

                        part = buffer[:position]
                        buffer = buffer[position + len(delimiter) :]

                        if buffer.startswith(b"--"):
                            self._set_status("stopped", "Camera ended the event stream.", False)
                            return

                        if buffer.startswith(b"\r\n"):
                            buffer = buffer[2:]
                        elif buffer.startswith(b"\n"):
                            buffer = buffer[1:]

                        self._handle_part(part)

                if not self._stop.is_set():
                    self._set_status("stopped", "Camera stream closed.", False)
            finally:
                with self._response_lock:
                    if self._active_response is response:
                        self._active_response = None

    def _handle_part(self, part: bytes) -> None:
        part = part.lstrip(b"\r\n")
        if part in (b"", b"--"):
            return

        split = split_part(part)
        if split is None:
            image = extract_jpeg_bytes(part)
            if image:
                self._store_snapshot(image)
            return

        raw_headers, body = split
        headers = parse_headers(raw_headers.decode("latin-1", errors="replace"))
        content_type = headers.get("content-type", "text/plain").lower()
        image = extract_jpeg_bytes(body)

        if image is None and ("image/jpeg" in content_type or "image/jpg" in content_type):
            length = int(headers["content-length"]) if headers.get("content-length", "").isdigit() else len(body)
            image = body[: max(0, length)].rstrip(b"\r\n")

        if image:
            self._store_snapshot(image)
            return

        text_body = body.decode("utf-8", errors="replace")
        events = extract_events_from_body(text_body, content_type)
        if not events:
            return

        for event in events:
            self._handle_plate_event(event)
            if not parse_dahua_event(event)["plate_number"]:
                code = str(event.get("Code") or event.get("code") or "event")
                if code in {"NewFile", "TrafficManualSnap", "TrafficJunction"} or event.get("File"):
                    print(f"[{now_gmt3().strftime('%H:%M:%S')}] [{self.camera_name}] camera event without plate ({code})")

    def _store_snapshot(self, image: bytes) -> str | None:
        image_file, _ = STORE.attach_snapshot(image, camera_id=self.camera_id)
        if image_file:
            print(f"[{now_gmt3().strftime('%H:%M:%S')}] [{self.camera_name}] snapshot saved {image_file}")
        else:
            print(f"[{now_gmt3().strftime('%H:%M:%S')}] [{self.camera_name}] snapshot buffered (waiting for plate)")
        if OCR_WORKER is not None:
            OCR_WORKER.submit(
                image,
                image_file=image_file,
                camera_id=self.camera_id,
                camera_name=self.camera_name,
                direction=self.gate_role if self.gate_role in {"entry", "exit"} else "",
            )
        return image_file

    def _queue_capture_ocr(self, capture: dict[str, str]) -> None:
        image_file = capture.get("image_file", "")
        if OCR_WORKER is None or not image_file or capture.get("annotated_file"):
            return

        image_path = IMAGES_DIR / Path(image_file).name
        if image_path.exists():
            OCR_WORKER.submit(
                image_path.read_bytes(),
                image_file=image_file,
                camera_id=self.camera_id,
                camera_name=self.camera_name,
                direction=self.gate_role if self.gate_role in {"entry", "exit"} else "",
            )

    def _handle_plate_event(self, event: dict[str, Any]) -> None:
        parsed = parse_dahua_event(event)
        raw_plate = parsed["plate_number"]
        if not raw_plate:
            return
        normalized_plate = parse_ethiopian_plate(raw_plate)
        plate = (
            normalized_plate["canonical_plate"]
            if normalized_plate["is_valid_ethiopian"]
            else "UNKNOWN"
        )

        direction = map_direction(parsed["lane"], self.entry_lanes, self.exit_lanes)
        if direction not in {"entry", "exit"} and self.gate_role in {"entry", "exit"}:
            direction = self.gate_role
        capture, merged = STORE.add_plate(
            plate=plate,
            lane=parsed["lane"],
            captured_at=now_iso(),
            direction=direction,
            dedupe_seconds=self.dedupe_seconds,
            camera_id=self.camera_id,
            camera_name=self.camera_name,
            source="camera",
        )

        with self._status_lock:
            self._status["last_event_at"] = now_iso()
            if not merged and capture is not None:
                self._status["captures_count"] += 1

        if merged:
            lane = capture["lane"] if capture else (parsed["lane"] or "-")
            print(f"[{now_gmt3().strftime('%H:%M:%S')}] [{self.camera_name}] merged {plate} lane={lane or '-'}")
            if capture and not capture.get("image_file"):
                self._grab_camera_snapshot()
            elif capture:
                self._queue_capture_ocr(capture)
            return

        if capture is None:
            return

        if not capture["image_file"]:
            grabbed = self._grab_camera_snapshot()
            if grabbed:
                capture["image_file"] = grabbed
        else:
            self._queue_capture_ocr(capture)

        snap_note = " +snap" if capture["image_file"] else ""
        print(
            f"[{now_gmt3().strftime('%H:%M:%S')}] [{self.camera_name}] LIVE {plate} "
            f"lane={capture['lane'] or '-'} dir={capture['direction'] or '-'}{snap_note}"
        )

    def _grab_camera_snapshot(self) -> str | None:
        parsed = urlparse(self.camera_url)
        snapshot_url = f"{parsed.scheme}://{parsed.netloc}/cgi-bin/snapshot.cgi"

        try:
            response = requests.get(
                snapshot_url,
                auth=HTTPDigestAuth(self.camera_user, self.camera_password),
                timeout=8,
            )
        except requests.RequestException as error:
            print(f"[{now_gmt3().strftime('%H:%M:%S')}] [{self.camera_name}] snapshot download failed: {error}")
            return None

        image = extract_jpeg_bytes(response.content)
        if response.status_code != 200 or image is None:
            print(f"[{now_gmt3().strftime('%H:%M:%S')}] [{self.camera_name}] snapshot download HTTP {response.status_code}")
            return None

        return self._store_snapshot(image)


class CameraManager:
    def __init__(self, config_path: Path | None = None) -> None:
        self.config_path = config_path or CAMERAS_CONFIG_PATH
        self._lock = threading.RLock()
        self.configs: dict[str, dict[str, Any]] = {}
        self.listeners: dict[str, AnprListener] = {}
        self._load_configs()

    def _load_configs(self) -> None:
        loaded: list[dict[str, Any]] = []
        if self.config_path.exists():
            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    loaded = [item for item in raw if isinstance(item, dict) and item.get("url")]
            except (OSError, json.JSONDecodeError) as error:
                print(f"[{now_gmt3().strftime('%H:%M:%S')}] Could not read {self.config_path.name}: {error}")

        if not loaded:
            loaded = load_camera_configs_from_env()
            self._configs_from_list(loaded)
            self._save_configs()
            return

        self._configs_from_list(loaded)

    def _configs_from_list(self, items: list[dict[str, Any]]) -> None:
        self.configs = {}
        for idx, item in enumerate(items, start=1):
            cam_id = slugify_camera_id(str(item.get("id") or item.get("name") or f"cam-{idx}"))
            if cam_id in self.configs:
                cam_id = f"{cam_id}-{idx}"
            self.configs[cam_id] = {
                "id": cam_id,
                "name": str(item.get("name") or f"Camera {idx}").strip(),
                "url": normalize_camera_url(str(item.get("url") or "")),
                "vehicle_zone": normalize_vehicle_zone(item.get("vehicle_zone")),
                "user": str(item.get("user") or "admin").strip(),
                "password": str(item.get("password") or ""),
                "entry_lanes": parse_lanes(item.get("entry_lanes", ["1"])),
                "exit_lanes": parse_lanes(item.get("exit_lanes", ["2"])),
                "gate_role": normalize_gate_role(
                    item.get("gate_role"),
                    default_gate_role(idx),
                ),
                "enabled": bool(item.get("enabled", True)),
            }

    def _save_configs(self) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(
            json.dumps(list(self.configs.values()), indent=2),
            encoding="utf-8",
        )

    def _sync_global_status(self) -> None:
        cameras = self.list_cameras()
        enabled = [cam for cam in cameras if cam["enabled"]]
        connected = [cam for cam in enabled if cam["connected"]]
        if not enabled:
            set_status("disabled", "No cameras enabled. Add or enable a camera.", False)
        elif len(connected) == len(enabled):
            set_status(
                "listening",
                f"Connected to {len(connected)}/{len(enabled)} camera(s). Waiting for vehicles.",
                True,
            )
        elif connected:
            set_status(
                "partial",
                f"Connected to {len(connected)}/{len(enabled)} camera(s).",
                True,
            )
        else:
            first_msg = enabled[0].get("message", "Connecting to cameras...")
            state = enabled[0].get("state", "connecting")
            set_status(
                state,
                f"0/{len(enabled)} camera(s) connected. {first_msg}",
                False,
            )

    def _start_listener_locked(self, cam_id: str) -> None:
        config = self.configs.get(cam_id)
        if config is None or not config.get("enabled", True):
            return
        listener = AnprListener(camera=config, on_status=self._sync_global_status)
        self.listeners[cam_id] = listener
        listener.start()

    def _stop_listener_locked(self, cam_id: str) -> None:
        listener = self.listeners.pop(cam_id, None)
        if listener is not None:
            listener.stop()

    def start_all(self) -> None:
        with self._lock:
            for cam_id in list(self.configs.keys()):
                if cam_id not in self.listeners and self.configs[cam_id].get("enabled", True):
                    self._start_listener_locked(cam_id)
        self._sync_global_status()

    def stop_all(self) -> None:
        with self._lock:
            for cam_id in list(self.listeners.keys()):
                self._stop_listener_locked(cam_id)

    def restart_all(self) -> list[dict[str, Any]]:
        with self._lock:
            for cam_id in list(self.listeners.keys()):
                self._stop_listener_locked(cam_id)
            for cam_id in list(self.configs.keys()):
                if self.configs[cam_id].get("enabled", True):
                    self._start_listener_locked(cam_id)
        self._sync_global_status()
        return self.list_cameras()

    def restart_camera(self, cam_id: str) -> dict[str, Any]:
        with self._lock:
            if cam_id not in self.configs:
                raise KeyError(f"Camera '{cam_id}' not found.")
            self._stop_listener_locked(cam_id)
            if self.configs[cam_id].get("enabled", True):
                self._start_listener_locked(cam_id)
        self._sync_global_status()
        return self._serialize(self.configs[cam_id])

    def upsert_camera(self, payload: dict[str, Any], target_id: str | None = None) -> dict[str, Any]:
        url = normalize_camera_url(str(payload.get("url") or ""))
        if not url:
            raise ValueError("Camera URL is required.")
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https", "rtsp"} or not parsed.netloc:
            raise ValueError("Camera URL must start with http://, https://, or rtsp://.")

        with self._lock:
            existing_id = target_id or (slugify_camera_id(str(payload["id"])) if payload.get("id") else None)
            existing = self.configs.get(existing_id) if existing_id else None

            if target_id and existing is None:
                raise KeyError(f"Camera '{target_id}' not found.")

            if existing is not None:
                cam_id = existing["id"]
                password_raw = payload.get("password")
                password = (
                    str(password_raw)
                    if isinstance(password_raw, str) and password_raw != ""
                    else existing.get("password", "")
                )
            else:
                base_id = slugify_camera_id(str(payload.get("id") or payload.get("name") or f"cam-{len(self.configs)+1}"))
                cam_id = base_id
                suffix = 2
                while cam_id in self.configs:
                    cam_id = f"{base_id}-{suffix}"
                    suffix += 1
                password = str(payload.get("password") or "")

            name = str(payload.get("name") or (existing["name"] if existing else f"Camera {len(self.configs)+1}")).strip()
            user = str(payload.get("user") or (existing["user"] if existing else "admin")).strip()
            entry_lanes = parse_lanes(
                payload["entry_lanes"]
                if "entry_lanes" in payload
                else (existing["entry_lanes"] if existing else ["1"])
            )
            exit_lanes = parse_lanes(
                payload["exit_lanes"]
                if "exit_lanes" in payload
                else (existing["exit_lanes"] if existing else ["2"])
            )
            gate_role = normalize_gate_role(
                payload.get("gate_role"),
                existing["gate_role"] if existing else default_gate_role(len(self.configs) + 1),
            )
            vehicle_zone = normalize_vehicle_zone(
                payload.get(
                    "vehicle_zone",
                    existing.get("vehicle_zone") if existing else None,
                )
            )
            enabled = (
                bool(payload["enabled"])
                if "enabled" in payload
                else (existing["enabled"] if existing else True)
            )

            self.configs[cam_id] = {
                "id": cam_id,
                "name": name,
                "url": url,
                "vehicle_zone": vehicle_zone,
                "user": user,
                "password": password,
                "entry_lanes": entry_lanes,
                "exit_lanes": exit_lanes,
                "gate_role": gate_role,
                "enabled": enabled,
            }
            self._save_configs()
            self._stop_listener_locked(cam_id)
            if enabled:
                self._start_listener_locked(cam_id)

        self._sync_global_status()
        return self._serialize(self.configs[cam_id])

    def delete_camera(self, cam_id: str) -> None:
        with self._lock:
            if cam_id not in self.configs:
                raise KeyError(f"Camera '{cam_id}' not found.")
            self._stop_listener_locked(cam_id)
            self.configs.pop(cam_id, None)
            self._save_configs()
        self._sync_global_status()

    def _serialize(self, config: dict[str, Any]) -> dict[str, Any]:
        cam_id = config["id"]
        listener = self.listeners.get(cam_id)
        if not config.get("enabled", True):
            status = {
                "state": "disabled",
                "message": "Disabled.",
                "connected": False,
                "last_event_at": "",
                "captures_count": 0,
            }
        elif listener is not None:
            status = listener.get_status()
        else:
            status = {
                "state": "stopped",
                "message": "Stopped.",
                "connected": False,
                "last_event_at": "",
                "captures_count": 0,
            }

        return {
            "id": cam_id,
            "name": config["name"],
            "url": config["url"],
            "host": camera_host(config["url"]),
            "user": config["user"],
            "has_password": bool(config.get("password")),
            "entry_lanes": config["entry_lanes"],
            "exit_lanes": config["exit_lanes"],
            "gate_role": config["gate_role"],
            "vehicle_zone": config.get("vehicle_zone"),
            "enabled": bool(config.get("enabled", True)),
            **status,
        }

    def get_config(self, cam_id: str) -> dict[str, Any] | None:
        with self._lock:
            config = self.configs.get(cam_id)
            return dict(config) if config is not None else None

    def list_cameras(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._serialize(config) for config in self.configs.values()]


PAGE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ANPR captures</title>
  <style>
    :root { color-scheme: light; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: Segoe UI, sans-serif; background: #f4f6f8; color: #1f2933; }
    header { background: #12344d; color: white; padding: 16px 24px; display: flex; flex-wrap: wrap; justify-content: space-between; gap: 16px; align-items: center; }
    header h1 { margin: 0; font-size: 20px; }
    header p { margin: 4px 0 0; opacity: 0.85; font-size: 13px; }
    .header-actions { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
    main { padding: 20px 24px 40px; max-width: 1400px; margin: 0 auto; }
    .panel { background: white; border-radius: 10px; padding: 16px 18px; margin-bottom: 16px; box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05); }
    .panel-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 12px; }
    .panel-head h2 { margin: 0; font-size: 15px; color: #12344d; }
    .toolbar { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 12px; align-items: center; margin-bottom: 16px; }
    .status-group { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; flex: 1; }
    .status { padding: 9px 12px; border-radius: 8px; background: #e8eef3; font-size: 13px; }
    .status.ok { background: #e5f6ea; color: #14532d; }
    .status.warn { background: #fef3c7; color: #92400e; }
    .status.bad { background: #fdecea; color: #991b1b; }
    a.button, button { background: #0f6cbd; color: white; border: 0; border-radius: 8px; padding: 9px 14px; text-decoration: none; font-size: 13px; font-weight: 600; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; }
    button:hover, a.button:hover { background: #0c5aa0; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    button.secondary { background: #e8eef3; color: #1f2933; }
    button.secondary:hover { background: #d6e0e8; }
    button.danger { background: #dc2626; color: white; }
    button.danger:hover { background: #b91c1c; }
    button.sm { padding: 6px 10px; font-size: 12px; border-radius: 6px; }
    .grid-top { display: grid; grid-template-columns: 1.2fr 1fr; gap: 16px; margin-bottom: 16px; }
    @media (max-width: 980px) { .grid-top { grid-template-columns: 1fr; } }
    .grid-top .panel { margin-bottom: 0; }
    .camera-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 12px; }
    .live-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px; }
    @media (max-width: 520px) { .live-grid { grid-template-columns: 1fr; } }
    .live-card { background: #0f172a; border-radius: 10px; overflow: hidden; color: white; display: flex; flex-direction: column; border: 1px solid #1e293b; }
    .live-head { padding: 8px 12px; background: #1e293b; display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 13px; }
    .live-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 6px; background: #ef4444; }
    .live-dot.ok { background: #22c55e; box-shadow: 0 0 8px #22c55e; }
    .live-dot.warn { background: #f59e0b; }
    .live-viewport { position: relative; width: 100%; aspect-ratio: 16 / 9; background: #020617; display: flex; align-items: center; justify-content: center; overflow: hidden; }
    .live-viewport img { width: 100%; height: 100%; object-fit: contain; display: block; }
    .live-overlay { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 6px; background: rgba(2, 6, 23, 0.84); color: #cbd5e1; font-size: 13px; text-align: center; padding: 14px; }
    .live-overlay[hidden], #btn-test-qwen[hidden] { display: none; }
    .live-foot { padding: 8px 10px; background: #1e293b; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 6px; }
    .live-foot .live-msg { font-size: 11px; color: #94a3b8; flex: 1; min-width: 120px; }
    .live-foot button { background: #334155; color: white; }
    .live-foot button:hover { background: #475569; }
    .live-foot button.capture-btn { background: #0f6cbd; }
    .live-foot button.capture-btn:hover { background: #0c5aa0; }
    .cam-card { border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; background: #fbfdff; display: flex; flex-direction: column; gap: 8px; }
    .cam-card-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
    .cam-name { font-weight: 700; font-size: 14px; }
    .badge { font-size: 11px; font-weight: 700; padding: 3px 8px; border-radius: 999px; text-transform: uppercase; letter-spacing: 0.02em; }
    .badge.ok { background: #dcfce7; color: #166534; }
    .badge.warn { background: #fef3c7; color: #92400e; }
    .badge.bad { background: #fee2e2; color: #991b1b; }
    .badge.off { background: #e2e8f0; color: #475569; }
    .cam-meta { font-size: 12px; color: #52606d; line-height: 1.4; }
    .cam-actions { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 2px; }
    .upload-drop { border: 2px dashed #9fb3c8; border-radius: 8px; padding: 14px; text-align: center; background: #f8fafc; cursor: pointer; margin-bottom: 10px; transition: background 0.15s, border-color 0.15s; }
    .upload-drop.drag { background: #e0f2fe; border-color: #0f6cbd; }
    .upload-controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    input[type="text"], input[type="password"], input[type="url"], select { padding: 8px 10px; border: 1px solid #cbd5e1; border-radius: 7px; font-size: 13px; background: white; color: #1f2933; }
    .upload-controls input[type="text"] { flex: 1; min-width: 120px; }
    .upload-status { margin-top: 10px; font-size: 13px; color: #334e68; }
    .upload-result { margin-top: 10px; padding: 10px 12px; border-radius: 8px; background: #f0f9ff; border: 1px solid #bae6fd; font-size: 13px; }
    .upload-result.warn { background: #fffbeb; border-color: #fde68a; }
    .upload-result.err { background: #fef2f2; border-color: #fecaca; }
    table { width: 100%; border-collapse: collapse; background: white; border-radius: 10px; overflow: hidden; }
    th, td { padding: 10px 12px; border-bottom: 1px solid #e6ebf0; text-align: left; vertical-align: middle; font-size: 13px; }
    th { background: #f8fafc; font-size: 12px; text-transform: uppercase; letter-spacing: 0.03em; color: #52606d; }
    button.thumb-btn { padding: 0; background: transparent; border: 0; cursor: pointer; }
    img.thumb { width: 150px; height: 84px; object-fit: cover; background: #eef2f5; border-radius: 6px; display: block; }
    button.thumb-btn:hover img.thumb { outline: 2px solid #0f6cbd; }
    .ocr-details { display: block; margin-top: 3px; color: #52606d; font-size: 12px; }
    .ocr-ok { display: block; margin-top: 3px; color: #166534; font-size: 12px; font-weight: 600; }
    .ocr-warning { display: block; margin-top: 3px; color: #b45309; font-size: 12px; font-weight: 600; }
    .source-pill { display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; background: #e8eef3; color: #1f2933; }
    .source-pill.upload { background: #e0f2fe; color: #075985; }
    .empty { background: white; padding: 28px; border-radius: 10px; text-align: center; color: #52606d; }
    .muted { color: #62707c; font-size: 12px; }
    .modal-bg { position: fixed; inset: 0; background: rgba(10, 18, 28, 0.7); display: none; align-items: center; justify-content: center; padding: 24px; z-index: 30; }
    .modal-bg.open { display: flex; }
    .modal-card { background: white; border-radius: 12px; padding: 20px; width: min(460px, 96vw); max-height: 92vh; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; }
    .modal-card h3 { margin: 0; font-size: 17px; color: #12344d; }
    .field { display: flex; flex-direction: column; gap: 4px; }
    .field label { font-size: 12px; font-weight: 600; color: #334e68; }
    .field-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .modal-actions { display: flex; justify-content: flex-end; gap: 8px; margin-top: 4px; }
    .zone-canvas { display: block; width: 100%; max-height: 65vh; object-fit: contain; background: #111; border-radius: 6px; touch-action: none; cursor: crosshair; }
    .lightbox { position: fixed; inset: 0; background: rgba(10, 18, 28, 0.86); display: none; align-items: center; justify-content: center; padding: 24px; z-index: 40; }
    .lightbox.open { display: flex; }
    .lightbox-card { max-width: min(1100px, 96vw); max-height: 92vh; display: flex; flex-direction: column; gap: 10px; }
    .lightbox img { max-width: 96vw; max-height: 82vh; object-fit: contain; background: #111; border-radius: 8px; }
    .lightbox-bar { display: flex; justify-content: space-between; align-items: center; color: white; gap: 12px; }
    .lightbox-bar button { background: #334155; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>ANPR captures</h1>
      <p>Multi-camera Dahua listener and photo recognition</p>
    </div>
    <div class="header-actions">
      <button type="button" id="btn-plate-guide" class="secondary">Plate Guide (ET)</button>
      <button type="button" id="btn-refresh-cameras" class="secondary">↻ Refresh Cameras</button>
      <a class="button" href="/captures.csv" download="captures.csv">Download CSV</a>
    </div>
  </header>

  <main>
    <div class="toolbar">
      <div class="status-group">
        <div id="status" class="status">Loading...</div>
        <div id="qwen-status" class="status">Qwen AI: checking...</div>
      </div>
      <div class="muted" id="count"></div>
    </div>

    <section class="panel" id="live-panel">
      <div class="panel-head">
        <h2>Live Video Feeds</h2>
        <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center;">
          <select id="live-quality" aria-label="Video stream quality">
            <option value="sub">Smooth (Substream)</option>
            <option value="main">HD (Mainstream)</option>
            <option value="snapshot" selected>Snapshot Loop (Most Reliable)</option>
          </select>
          <button type="button" id="btn-live-toggle" class="sm secondary">Pause Video</button>
          <button type="button" id="btn-live-reload" class="sm">↻ Reload Streams</button>
        </div>
      </div>
      <div id="live-grid" class="live-grid"></div>
    </section>

    <div class="grid-top">
      <section class="panel">
        <div class="panel-head">
          <h2>Cameras</h2>
          <div style="display:flex; gap:8px; flex-wrap:wrap;">
            <button type="button" id="btn-add-camera" class="sm">+ Add Camera</button>
            <button type="button" id="btn-restart-all" class="sm secondary">↻ Restart All</button>
          </div>
        </div>
        <div id="camera-list" class="camera-grid"></div>
      </section>

      <section class="panel">
        <div class="panel-head">
          <h2>Upload Photo</h2>
          <button type="button" id="btn-test-qwen" class="sm secondary" hidden>Check Qwen AI</button>
        </div>
        <div id="upload-drop" class="upload-drop">
          <div style="font-weight:600; font-size:13px; margin-bottom:4px;">Drop vehicle / plate photo(s) here or click to choose</div>
          <div id="upload-files-label" class="muted">Supports JPG, PNG, WebP (multiple files allowed)</div>
          <input id="upload-input" type="file" accept="image/*" multiple hidden>
        </div>
        <div class="upload-controls">
          <input id="upload-label" type="text" placeholder="Label (default: Upload)" value="Upload">
          <button type="button" id="btn-upload">Analyze Photo(s)</button>
        </div>
        <div id="upload-status" class="upload-status"></div>
        <div id="upload-result" hidden></div>
      </section>
    </div>

    <div class="panel">
      <div class="panel-head">
        <h2>Captures</h2>
        <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
          <label for="filter-source" class="muted">Filter:</label>
          <select id="filter-source">
            <option value="">All cameras &amp; uploads</option>
            <option value="upload">Uploaded photos</option>
          </select>
        </div>
      </div>
      <div id="empty" class="empty" hidden>No captures yet. Pass a vehicle in front of a camera or upload a photo above.</div>
      <div style="overflow-x:auto;">
        <table id="table" hidden>
          <thead>
            <tr>
              <th>Marked image</th>
              <th>Plate crop</th>
              <th>Plate</th>
              <th>Source / Camera</th>
              <th>Captured at (GMT+3)</th>
              <th>Lane</th>
              <th>Direction</th>
              <th>Vehicle visit</th>
            </tr>
          </thead>
          <tbody id="rows"></tbody>
        </table>
      </div>
    </div>
  </main>

  <div id="cam-modal" class="modal-bg" hidden>
    <div class="modal-card">
      <h3 id="cam-modal-title">Add Camera</h3>
      <input type="hidden" id="cam-id">
      <div class="field">
        <label for="cam-name">Camera Name</label>
        <input id="cam-name" type="text" placeholder="e.g. Entry Gate">
      </div>
      <div class="field">
        <label for="cam-url">Camera IP or Event Stream URL</label>
        <input id="cam-url" type="text" placeholder="192.168.18.20">
        <span class="muted">For Dahua cameras, enter the IP address or full event-stream URL.</span>
      </div>
      <div class="field-row">
        <div class="field">
          <label for="cam-user">Username</label>
          <input id="cam-user" type="text" value="admin">
        </div>
        <div class="field">
          <label for="cam-password">Password</label>
          <input id="cam-password" type="password" placeholder="Leave blank to keep existing">
        </div>
      </div>
      <div class="field-row">
        <div class="field">
          <label for="cam-role">Gate Role</label>
          <select id="cam-role">
            <option value="entry">Entry</option>
            <option value="exit">Exit</option>
            <option value="both">Both (use lane codes)</option>
          </select>
        </div>
      </div>
      <div class="field-row">
        <div class="field">
          <label for="cam-entry">Entry Lanes (comma sep.)</label>
          <input id="cam-entry" type="text" value="1">
        </div>
        <div class="field">
          <label for="cam-exit">Exit Lanes (comma sep.)</label>
          <input id="cam-exit" type="text" value="2">
        </div>
      </div>
      <label style="display:flex; align-items:center; gap:8px; font-size:13px;">
        <input id="cam-enabled" type="checkbox" checked> Enabled
      </label>
      <div id="cam-form-error" class="ocr-warning" hidden></div>
      <div class="modal-actions">
        <button type="button" id="cam-cancel" class="secondary">Cancel</button>
        <button type="button" id="cam-save">Save &amp; Connect</button>
      </div>
    </div>
  </div>

  <div id="zone-modal" class="modal-bg" hidden>
    <div class="modal-card" style="width:min(900px, 96vw);">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;">
        <h3 id="zone-modal-title">Camera capture zone</h3>
        <button type="button" id="zone-close" class="secondary sm">Close</button>
      </div>
      <div class="muted">Drag a rectangle around this camera's lane. Only vehicle detections centered inside this zone are OCR-checked. Each camera saves its own zone.</div>
      <div id="zone-editor-status" class="ocr-details">Loading camera snapshot...</div>
      <canvas id="zone-canvas" class="zone-canvas" aria-label="Draw the vehicle capture zone"></canvas>
      <div class="modal-actions">
        <button type="button" id="zone-clear" class="secondary">Use full frame</button>
        <button type="button" id="zone-save">Save capture zone</button>
      </div>
    </div>
  </div>

  <div id="guide-modal" class="modal-bg" hidden>
    <div class="modal-card" style="width:min(760px, 96vw);">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <h3>Ethiopian License Plate Guide (Old &amp; New Directive 1050/2025)</h3>
        <button type="button" id="guide-close" class="secondary sm">Close</button>
      </div>
      <div id="guide-body" class="cam-meta" style="font-size:13px;line-height:1.5;">Loading catalog...</div>
    </div>
  </div>

  <div id="lightbox" class="lightbox" hidden>
    <div class="lightbox-card">
      <div class="lightbox-bar">
        <strong id="lightbox-caption"></strong>
        <button type="button" id="lightbox-close">Close</button>
      </div>
      <img id="lightbox-image" alt="Expanded capture">
    </div>
  </div>

  <script>
    let cachedCameras = [];
    let livePaused = false;
    const liveFeedNodes = new Map();
    const liveRetryTimers = new Map();
    let zoneCamera = null;
    let zoneImage = null;
    let zoneRect = null;
    let zoneDragStart = null;

    function buildStreamUrl(camId) {
      const q = document.getElementById("live-quality").value;
      const params = new URLSearchParams({ t: String(Date.now()) });
      if (q === "main") {
        params.set("subtype", "0");
      } else if (q === "snapshot") {
        params.set("mode", "snapshot");
      } else {
        params.set("subtype", "1");
      }
      return `/api/cameras/${encodeURIComponent(camId)}/stream?${params.toString()}`;
    }

    function clearLiveRetry(camId) {
      const timer = liveRetryTimers.get(camId);
      if (timer) {
        clearTimeout(timer);
        liveRetryTimers.delete(camId);
      }
    }

    function startLiveStream(camId) {
      const node = liveFeedNodes.get(camId);
      if (!node || livePaused) return;
      clearLiveRetry(camId);
      node.overlay.hidden = false;
      node.overlayText.textContent = "Connecting to live video feed...";
      node.img.src = buildStreamUrl(camId);
    }

    function pauseAllLiveStreams() {
      for (const [camId, node] of liveFeedNodes.entries()) {
        clearLiveRetry(camId);
        node.img.removeAttribute("src");
        node.overlay.hidden = false;
        node.overlayText.textContent = "Video paused.";
      }
    }

    function reloadAllLiveStreams() {
      if (livePaused) {
        livePaused = false;
        document.getElementById("btn-live-toggle").textContent = "Pause Video";
      }
      for (const camId of liveFeedNodes.keys()) {
        startLiveStream(camId);
      }
    }

    function syncLiveFeeds(cameras) {
      const grid = document.getElementById("live-grid");
      const activeCams = (cameras || []).filter((c) => c.enabled);
      const activeIds = new Set(activeCams.map((c) => c.id));

      for (const [camId, node] of Array.from(liveFeedNodes.entries())) {
        if (!activeIds.has(camId)) {
          clearLiveRetry(camId);
          node.img.removeAttribute("src");
          node.card.remove();
          liveFeedNodes.delete(camId);
        }
      }

      if (!activeCams.length) {
        grid.innerHTML = `<div class="muted live-empty">No enabled cameras. Add or enable a camera below to start live video.</div>`;
        return;
      }

      const emptyState = grid.querySelector(".live-empty");
      if (emptyState) emptyState.remove();

      for (const cam of activeCams) {
        let node = liveFeedNodes.get(cam.id);
        if (!node) {
          const card = document.createElement("div");
          card.className = "live-card";
          card.innerHTML = `
            <div class="live-head">
              <div><span class="live-dot"></span><strong class="live-title"></strong></div>
              <span class="muted live-host" style="color:#94a3b8;"></span>
            </div>
            <div class="live-viewport">
              <img class="live-img" alt="Live feed">
              <div class="live-overlay">
                <strong class="live-overlay-text">Connecting to live video feed...</strong>
                <span class="live-overlay-sub" style="font-size:11px;color:#94a3b8;">Auto-retrying when camera is reachable</span>
              </div>
            </div>
            <div class="live-foot">
              <span class="live-msg"></span>
              <div style="display:flex;gap:5px;flex-wrap:wrap;">
                <button type="button" class="sm capture-btn" data-live="capture">📸 Capture &amp; Read</button>
                <button type="button" class="sm" data-live="fullscreen">⛶</button>
                <button type="button" class="sm" data-live="reload">↻</button>
              </div>
            </div>
          `;
          const img = card.querySelector(".live-img");
          const overlay = card.querySelector(".live-overlay");
          const overlayText = card.querySelector(".live-overlay-text");
          const dot = card.querySelector(".live-dot");
          const msg = card.querySelector(".live-msg");

          img.addEventListener("load", () => {
            overlay.hidden = true;
            dot.className = "live-dot ok";
          });
          img.addEventListener("error", () => {
            if (livePaused) return;
            dot.className = "live-dot warn";
            overlay.hidden = false;
            overlayText.textContent = "Camera stream unavailable — retrying in 4s...";
            clearLiveRetry(cam.id);
            liveRetryTimers.set(cam.id, setTimeout(() => startLiveStream(cam.id), 4000));
          });

          card.querySelector('[data-live="reload"]').addEventListener("click", () => startLiveStream(cam.id));
          card.querySelector('[data-live="fullscreen"]').addEventListener("click", () => {
            openLightbox(buildStreamUrl(cam.id), `${cam.name} (LIVE)`, cam.host || cam.url);
          });
          card.querySelector('[data-live="capture"]').addEventListener("click", async (ev) => {
            const btn = ev.currentTarget;
            btn.disabled = true;
            btn.textContent = "Reading...";
            msg.textContent = "Capturing and analyzing frame...";
            try {
              const res = await fetch(`/api/cameras/${encodeURIComponent(cam.id)}/capture`, { method: "POST" });
              const data = await res.json();
              if (!res.ok) {
                msg.textContent = data.error || "Capture failed.";
              } else {
                const c = data.capture || {};
                msg.textContent = `Captured: ${c.plate_number || "UNKNOWN"}${c.qwen_text ? ` (Qwen: ${c.qwen_text})` : ""}`;
                await refresh();
              }
            } catch (err) {
              msg.textContent = `Error: ${err}`;
            } finally {
              btn.disabled = false;
              btn.textContent = "📸 Capture & Read";
            }
          });

          grid.appendChild(card);
          node = { card, img, overlay, overlayText, dot, msg, title: card.querySelector(".live-title"), host: card.querySelector(".live-host") };
          liveFeedNodes.set(cam.id, node);
          if (!livePaused) {
            if (cam.connected) {
              startLiveStream(cam.id);
            } else {
              overlay.hidden = false;
              overlayText.textContent = cam.message || "Camera is disconnected.";
              dot.className = "live-dot warn";
            }
          }
        }

        node.title.textContent = cam.name;
        node.host.textContent = cam.host || "";
        if (!livePaused && node.overlay.hidden) {
          node.dot.className = "live-dot ok";
        } else if (cam.connected) {
          node.dot.className = "live-dot ok";
        } else if (cam.state === "connecting" || cam.state === "retrying") {
          node.dot.className = "live-dot warn";
        } else {
          node.dot.className = "live-dot";
        }
        if (!node.msg.textContent.startsWith("Capturing") && !node.msg.textContent.startsWith("Captured:")) {
          node.msg.textContent = cam.message || "";
        }
      }
    }

    function escapeHtml(value) {
      return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;");
    }

    function cameraBadgeClass(cam) {
      if (!cam.enabled) return "off";
      if (cam.connected) return "ok";
      if (cam.state === "connecting" || cam.state === "retrying" || cam.state === "starting") return "warn";
      return "bad";
    }

    function defaultGateRole(index) {
      return index === 1 ? "entry" : index === 2 ? "exit" : "both";
    }

    function cameraBadgeText(cam) {
      if (!cam.enabled) return "Disabled";
      if (cam.connected) return "Connected";
      return cam.state || "Offline";
    }

    function renderCameras(cameras) {
      cachedCameras = cameras || [];
      syncLiveFeeds(cachedCameras);
      const container = document.getElementById("camera-list");
      const filterEl = document.getElementById("filter-source");
      const prevFilter = filterEl.value;

      const options = [
        `<option value="">All cameras &amp; uploads</option>`,
        `<option value="upload">Uploaded photos</option>`,
        ...cachedCameras.map((c) => `<option value="${escapeHtml(c.name)}">${escapeHtml(c.name)}</option>`),
      ];
      filterEl.innerHTML = options.join("");
      if ([...filterEl.options].some((opt) => opt.value === prevFilter)) {
        filterEl.value = prevFilter;
      }

      if (!cachedCameras.length) {
        container.innerHTML = `<div class="muted">No cameras configured. Click "+ Add Camera" to add one.</div>`;
        return;
      }

      container.innerHTML = cachedCameras.map((cam) => `
        <div class="cam-card">
          <div class="cam-card-top">
            <span class="cam-name">${escapeHtml(cam.name)}</span>
            <span class="badge ${cameraBadgeClass(cam)}">${escapeHtml(cameraBadgeText(cam))}</span>
          </div>
          <div class="cam-meta">
            <div>Host: ${escapeHtml(cam.host || cam.url)}</div>
            <div>Gate role: ${escapeHtml(cam.gate_role || "both")}</div>
            <div>Lanes: entry ${escapeHtml((cam.entry_lanes || []).join(",") || "-")} · exit ${escapeHtml((cam.exit_lanes || []).join(",") || "-")}</div>
            <div>Capture zone: ${cam.vehicle_zone ? "configured" : "full frame"}</div>
            <div>${escapeHtml(cam.message || "")}</div>
            ${cam.last_event_at ? `<div>Last event: ${escapeHtml(cam.last_event_at)}</div>` : ""}
          </div>
          <div class="cam-actions">
            <button type="button" class="sm secondary" data-action="restart" data-id="${escapeHtml(cam.id)}">↻ Restart</button>
            <button type="button" class="sm secondary" data-action="zone" data-id="${escapeHtml(cam.id)}">Draw zone</button>
            <button type="button" class="sm secondary" data-action="edit" data-id="${escapeHtml(cam.id)}">Edit</button>
            <button type="button" class="sm secondary" data-action="toggle" data-id="${escapeHtml(cam.id)}">${cam.enabled ? "Disable" : "Enable"}</button>
            <button type="button" class="sm danger" data-action="delete" data-id="${escapeHtml(cam.id)}">Remove</button>
          </div>
        </div>
      `).join("");
    }

    function renderQwenStatus(qwen) {
      const el = document.getElementById("qwen-status");
      if (!qwen) return;
      document.getElementById("btn-test-qwen").hidden = !qwen.enabled;
      if (!qwen.enabled) {
        el.className = "status";
        el.textContent = "Qwen AI: off";
      } else if (qwen.available) {
        el.className = "status ok";
        el.textContent = `Qwen AI: ready (${qwen.model})`;
      } else {
        el.className = "status warn";
        el.textContent = `Qwen AI: ${qwen.message || "unavailable"}`;
      }
    }

    async function checkQwen() {
      const btn = document.getElementById("btn-test-qwen");
      btn.disabled = true;
      btn.textContent = "Checking...";
      try {
        const res = await fetch("/api/qwen/test", { method: "POST" });
        const data = await res.json();
        renderQwenStatus(data);
      } catch (err) {
        renderQwenStatus({ enabled: true, available: false, message: String(err) });
      } finally {
        btn.disabled = false;
        btn.textContent = "Check Qwen AI";
      }
    }

    async function refresh() {
      const filter = document.getElementById("filter-source").value;
      const capturesUrl = filter ? `/api/captures?camera=${encodeURIComponent(filter)}` : "/api/captures";
      const [statusRes, captureRes] = await Promise.all([
        fetch("/api/status"),
        fetch(capturesUrl),
      ]);
      const status = await statusRes.json();
      const captures = await captureRes.json();

      const statusEl = document.getElementById("status");
      statusEl.textContent = `${status.message} · OCR: ${status.ocr_message}`;
      statusEl.className = "status " + (status.connected ? "ok" : status.state === "connecting" || status.state === "retrying" ? "warn" : "bad");
      renderCameras(status.cameras || []);
      document.getElementById("count").textContent = `${captures.length} capture(s)`;

      const empty = document.getElementById("empty");
      const table = document.getElementById("table");
      const rows = document.getElementById("rows");
      rows.innerHTML = "";

      if (!captures.length) {
        empty.hidden = false;
        table.hidden = true;
        return;
      }

      empty.hidden = true;
      table.hidden = false;
      for (const item of captures) {
        const tr = document.createElement("tr");
        const filteredCapture = ["outside_zone", "no_vehicle"].includes(item.vehicle_detection_status);
        const markedFile = item.annotated_file || item.image_file;
        const imageCell = markedFile
          ? `<button type="button" class="thumb-btn" data-plate="${escapeHtml(item.plate_number)}" data-time="${escapeHtml(item.captured_at)}" aria-label="Expand marked image for ${escapeHtml(item.plate_number)}"><img class="thumb" src="/images/${encodeURIComponent(markedFile)}" alt="OCR text regions for ${escapeHtml(item.plate_number)}"></button>`
          : `<span class="muted">${filteredCapture ? "photo removed by vehicle filter" : "waiting"}</span>`;
        const cropCell = item.plate_crop_file
          ? `<button type="button" class="thumb-btn" data-plate="${escapeHtml(item.plate_number)} crop" data-time="${escapeHtml(item.captured_at)}" aria-label="Expand plate crop for ${escapeHtml(item.plate_number)}"><img class="thumb" src="/images/${encodeURIComponent(item.plate_crop_file)}" alt="Plate crop for ${escapeHtml(item.plate_number)}"></button>`
          : `<span class="muted">${filteredCapture ? "filtered" : item.source === "upload" ? "full photo" : "not found"}</span>`;
        const ocrDetails = item.ocr_text
          ? `<span class="ocr-details">OCR: ${escapeHtml(item.ocr_text)} · conf ${escapeHtml(item.ocr_confidence || "-")}</span><span class="ocr-details">Letters: ${escapeHtml(item.ocr_letters || "-")} · Numbers: ${escapeHtml(item.ocr_digits || "-")}</span>${item.ocr_match === "different" ? `<span class="ocr-warning">OCR differs from camera text</span>` : ""}`
          : item.annotated_file
            ? `<span class="ocr-details">Text regions marked; no plate candidate found</span>`
            : item.source === "upload"
              ? `<span class="ocr-details">No PaddleOCR plate text</span>`
              : `<span class="ocr-details">OCR pending</span>`;
        const ocrError = item.ocr_error
          ? `<span class="ocr-warning">PaddleOCR error: ${escapeHtml(item.ocr_error)}</span>`
          : "";
        let frameReadings = [];
        try {
          frameReadings = JSON.parse(item.ocr_frame_readings || "[]");
        } catch {
          frameReadings = [];
        }
        const burstDetails = item.ocr_consensus
          ? `<span class="${item.ocr_consensus === "conflict" ? "ocr-warning" : "ocr-details"}">Burst OCR (${escapeHtml(item.ocr_consensus)}): ${frameReadings.map((frame) => `#${escapeHtml(frame.frame)} ${escapeHtml(frame.plate || "unreadable")}`).join(" · ") || "no frame readings"}</span>`
          : "";
        const vehicleDetails = item.vehicle_detection_status
          ? `<span class="${["outside_zone", "no_vehicle", "error"].includes(item.vehicle_detection_status) ? "ocr-warning" : "ocr-details"}">Vehicle: ${escapeHtml(item.vehicle_detection_status)}${item.vehicle_confidence ? ` · conf ${escapeHtml(item.vehicle_confidence)}` : ""}${item.vehicle_motion ? ` · motion ${escapeHtml(item.vehicle_motion)}` : ""}${item.vehicle_detection_error ? ` · ${escapeHtml(item.vehicle_detection_error)}` : ""}${item.burst_error ? ` · burst: ${escapeHtml(item.burst_error)}` : ""}</span>`
          : "";
        const qwenDetails = item.qwen_text
          ? (item.qwen_match === "qwen_only"
              ? `<span class="ocr-ok">Qwen AI: ${escapeHtml(item.qwen_text)} (L: ${escapeHtml(item.qwen_letters || "-")} · N: ${escapeHtml(item.qwen_digits || "-")})</span>`
              : `<span class="${item.qwen_match === "match" ? "ocr-ok" : "ocr-warning"}">Qwen AI: ${escapeHtml(item.qwen_text)} · ${item.qwen_match === "match" ? "agrees with Paddle" : "differs from Paddle"}</span>${item.qwen_match === "different" ? `<span class="ocr-warning">Verify the image; existing value was kept</span>` : ""}`)
          : item.qwen_match === "unavailable"
            ? `<span class="ocr-warning">Qwen AI unavailable</span>`
            : item.qwen_match === "unreadable"
              ? `<span class="ocr-warning">Qwen AI could not verify the plate</span>`
              : item.qwen_match === "vehicle_outside_zone"
                ? `<span class="ocr-warning">Qwen AI skipped: no vehicle in configured zone</span>`
              : "";
        const vehicleMatchDetails = item.vehicle_match_status === "matched"
          ? `<span class="ocr-ok">${item.vehicle_match_method === "exact_plate" ? "Linked by exact plate" : "Manually confirmed photo match"}</span><span class="ocr-details">${escapeHtml(item.vehicle_match_peer_camera || "Gate")} · ${escapeHtml(item.vehicle_match_peer_at || "")}</span>${item.vehicle_match_peer_image ? `<button type="button" class="thumb-btn" data-plate="Matched vehicle photo" data-time="${escapeHtml(item.vehicle_match_peer_at || "")}" aria-label="View matched vehicle photo"><img class="thumb" src="/images/${encodeURIComponent(item.vehicle_match_peer_image)}" alt="Matched vehicle at ${escapeHtml(item.vehicle_match_peer_camera || "other gate")}"></button>` : ""}`
          : item.vehicle_match_method === "qwen_visual"
              ? `<span class="ocr-warning">Possible same vehicle · Qwen ${escapeHtml(item.vehicle_match_score || "-")} — review only</span><span class="ocr-details">${escapeHtml(item.vehicle_match_peer_camera || "Entry")} · ${escapeHtml(item.vehicle_match_peer_at || "")}</span><span class="ocr-details">${escapeHtml(item.vehicle_match_note || "")}</span>${item.vehicle_match_peer_image ? `<button type="button" class="thumb-btn" data-plate="Possible vehicle match" data-time="${escapeHtml(item.vehicle_match_peer_at || "")}" aria-label="View possible entry vehicle photo"><img class="thumb" src="/images/${encodeURIComponent(item.vehicle_match_peer_image)}" alt="Possible entry vehicle at ${escapeHtml(item.vehicle_match_peer_camera || "entry gate")}"></button>` : ""}<button type="button" class="sm" data-match-confirm data-exit-id="${escapeHtml(item.capture_id)}" data-entry-id="${escapeHtml(item.vehicle_match_peer_id)}">Confirm same vehicle</button>`
              : item.vehicle_match_status === "review"
                ? `<span class="ocr-warning">${item.vehicle_match_method === "plate_unverified" ? "Plate read is not corroborated — manual review required" : "Plate readings disagree — manual review required"}</span>`
                : item.vehicle_match_status === "awaiting_exit"
                  ? `<span class="ocr-details">Entry photo saved · waiting for exit</span>`
                  : item.direction === "exit"
                    ? `<span class="ocr-details">No entry match yet</span>`
                    : "";
        const sourceLabel = item.camera || (item.source === "upload" ? "Upload" : "Camera");
        const sourceClass = item.source === "upload" ? "source-pill upload" : "source-pill";
        const ethBadges = [
          item.eth_category ? `<span class="source-pill" style="background:#fef3c7;color:#92400e;">Code ${escapeHtml(item.eth_category)}${item.eth_category_name ? ` · ${escapeHtml(item.eth_category_name)}${item.eth_category_amharic ? ` / ${escapeHtml(item.eth_category_amharic)}` : ""}` : ""}</span>` : "",
          item.eth_region ? `<span class="source-pill" style="background:#ede9fe;color:#5b21b6;">Region ${escapeHtml(item.eth_region)} · ${escapeHtml(item.eth_region_name || "")}${item.eth_region_amharic ? ` / ${escapeHtml(item.eth_region_amharic)}` : ""}</span>` : "",
          item.eth_format && item.eth_format !== "unknown" ? `<span class="source-pill" style="background:#dcfce7;color:#166534;">${escapeHtml(item.eth_format.replaceAll("_", " "))}</span>` : "",
          item.eth_prefix || item.eth_letters || item.eth_digits ? `<span class="ocr-details"><strong>Segments:</strong> Prefix ${escapeHtml(item.eth_prefix || item.eth_letters || "-")} · Numbers ${escapeHtml(item.eth_digits || "-")}${item.eth_region ? ` · Region ${escapeHtml(item.eth_region)}` : ""}</span>` : "",
          item.eth_bilingual_reading ? `<span class="ocr-details"><strong>Latin / አማርኛ:</strong> ${escapeHtml(item.eth_bilingual_reading)}</span>` : "",
          item.eth_color ? `<span class="ocr-details">Plate/category color: ${escapeHtml(item.eth_color)}</span>` : "",
        ].filter(Boolean).join(" ");

        tr.innerHTML = `
          <td>${imageCell}</td>
          <td>${cropCell}</td>
          <td><strong>${escapeHtml(item.plate_number)}</strong>${ethBadges ? `<div style="margin-top:4px;display:flex;flex-wrap:wrap;gap:4px;">${ethBadges}</div>` : ""}${ocrDetails}${burstDetails}${vehicleDetails}${ocrError}${qwenDetails}</td>
          <td><span class="${sourceClass}">${escapeHtml(sourceLabel)}</span></td>
          <td>${escapeHtml(item.captured_at)}</td>
          <td>${escapeHtml(item.lane || "-")}</td>
          <td>${escapeHtml(item.direction || "-")}</td>
          <td>${vehicleMatchDetails}</td>
        `;
        rows.appendChild(tr);
      }
    }

    async function restartAllCameras() {
      const btn1 = document.getElementById("btn-refresh-cameras");
      const btn2 = document.getElementById("btn-restart-all");
      btn1.disabled = true;
      btn2.disabled = true;
      btn1.textContent = "↻ Restarting...";
      btn2.textContent = "↻ Restarting...";
      try {
        await fetch("/api/cameras/restart", { method: "POST" });
        await refresh();
      } finally {
        btn1.disabled = false;
        btn2.disabled = false;
        btn1.textContent = "↻ Refresh Cameras";
        btn2.textContent = "↻ Restart All";
      }
    }

    function drawVehicleZone() {
      const canvas = document.getElementById("zone-canvas");
      if (!zoneImage || !canvas.width || !canvas.height) return;
      const context = canvas.getContext("2d");
      context.clearRect(0, 0, canvas.width, canvas.height);
      context.drawImage(zoneImage, 0, 0, canvas.width, canvas.height);
      if (!zoneRect) return;
      const x = zoneRect.x * canvas.width;
      const y = zoneRect.y * canvas.height;
      const width = zoneRect.width * canvas.width;
      const height = zoneRect.height * canvas.height;
      context.fillStyle = "rgba(22, 163, 74, 0.24)";
      context.fillRect(x, y, width, height);
      context.strokeStyle = "#22c55e";
      context.lineWidth = Math.max(2, canvas.width / 500);
      context.strokeRect(x, y, width, height);
    }

    function zoneCanvasPoint(event) {
      const canvas = document.getElementById("zone-canvas");
      const bounds = canvas.getBoundingClientRect();
      return {
        x: Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width)) * canvas.width,
        y: Math.max(0, Math.min(1, (event.clientY - bounds.top) / bounds.height)) * canvas.height,
      };
    }

    function openVehicleZone(cam) {
      zoneCamera = cam;
      zoneRect = cam.vehicle_zone ? { ...cam.vehicle_zone } : null;
      zoneImage = new Image();
      const modal = document.getElementById("zone-modal");
      const canvas = document.getElementById("zone-canvas");
      const status = document.getElementById("zone-editor-status");
      document.getElementById("zone-modal-title").textContent = `${cam.name} capture zone`;
      status.textContent = "Loading camera snapshot...";
      canvas.width = 0;
      canvas.height = 0;
      modal.hidden = false;
      modal.classList.add("open");
      zoneImage.onload = () => {
        canvas.width = zoneImage.naturalWidth;
        canvas.height = zoneImage.naturalHeight;
        status.textContent = "Drag across the image to select this camera's lane.";
        drawVehicleZone();
      };
      zoneImage.onerror = () => {
        status.textContent = "Could not load camera snapshot. Check the camera connection and try again.";
      };
      zoneImage.src = `/api/cameras/${encodeURIComponent(cam.id)}/snapshot?t=${Date.now()}`;
    }

    function closeVehicleZone() {
      const modal = document.getElementById("zone-modal");
      modal.classList.remove("open");
      modal.hidden = true;
      zoneCamera = null;
      zoneImage = null;
      zoneDragStart = null;
    }

    async function saveVehicleZone() {
      if (!zoneCamera) return;
      const status = document.getElementById("zone-editor-status");
      status.textContent = "Saving zone...";
      const payload = {
        name: zoneCamera.name,
        url: zoneCamera.url,
        user: zoneCamera.user,
        password: "",
        gate_role: zoneCamera.gate_role,
        entry_lanes: (zoneCamera.entry_lanes || []).join(","),
        exit_lanes: (zoneCamera.exit_lanes || []).join(","),
        enabled: zoneCamera.enabled,
        vehicle_zone: zoneRect,
      };
      try {
        const response = await fetch(`/api/cameras/${encodeURIComponent(zoneCamera.id)}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await response.json();
        if (!response.ok) {
          status.textContent = data.error || "Could not save the zone.";
          return;
        }
        closeVehicleZone();
        await refresh();
      } catch (error) {
        status.textContent = `Could not save the zone: ${error}`;
      }
    }

    const zoneCanvas = document.getElementById("zone-canvas");
    zoneCanvas.addEventListener("pointerdown", (event) => {
      if (!zoneImage || !zoneCanvas.width) return;
      zoneDragStart = zoneCanvasPoint(event);
      zoneCanvas.setPointerCapture(event.pointerId);
      zoneRect = { x: zoneDragStart.x / zoneCanvas.width, y: zoneDragStart.y / zoneCanvas.height, width: 0, height: 0 };
    });
    zoneCanvas.addEventListener("pointermove", (event) => {
      if (!zoneDragStart) return;
      const point = zoneCanvasPoint(event);
      const x = Math.min(zoneDragStart.x, point.x);
      const y = Math.min(zoneDragStart.y, point.y);
      zoneRect = {
        x: x / zoneCanvas.width,
        y: y / zoneCanvas.height,
        width: Math.abs(point.x - zoneDragStart.x) / zoneCanvas.width,
        height: Math.abs(point.y - zoneDragStart.y) / zoneCanvas.height,
      };
      drawVehicleZone();
    });
    zoneCanvas.addEventListener("pointerup", () => {
      zoneDragStart = null;
      if (zoneRect && (zoneRect.width < 0.02 || zoneRect.height < 0.02)) {
        zoneRect = null;
      }
      drawVehicleZone();
    });

    function openCamModal(cam = null) {
      document.getElementById("cam-modal-title").textContent = cam ? `Edit ${cam.name}` : "Add Camera";
      document.getElementById("cam-id").value = cam ? cam.id : "";
      document.getElementById("cam-name").value = cam ? cam.name : `Camera ${cachedCameras.length + 1}`;
      document.getElementById("cam-url").value = cam ? cam.url : "";
      document.getElementById("cam-user").value = cam ? cam.user : "admin";
      document.getElementById("cam-password").value = "";
      document.getElementById("cam-password").placeholder = cam && cam.has_password ? "Leave blank to keep existing" : "Camera password";
      document.getElementById("cam-role").value = cam ? (cam.gate_role || "both") : defaultGateRole(cachedCameras.length + 1);
      document.getElementById("cam-entry").value = cam ? (cam.entry_lanes || []).join(",") : "1";
      document.getElementById("cam-exit").value = cam ? (cam.exit_lanes || []).join(",") : "2";
      document.getElementById("cam-enabled").checked = cam ? !!cam.enabled : true;
      const errEl = document.getElementById("cam-form-error");
      errEl.hidden = true;
      errEl.textContent = "";
      const modal = document.getElementById("cam-modal");
      modal.hidden = false;
      modal.classList.add("open");
    }

    function closeCamModal() {
      const modal = document.getElementById("cam-modal");
      modal.classList.remove("open");
      modal.hidden = true;
    }

    async function saveCamera() {
      const id = document.getElementById("cam-id").value.trim();
      const payload = {
        name: document.getElementById("cam-name").value.trim(),
        url: document.getElementById("cam-url").value.trim(),
        user: document.getElementById("cam-user").value.trim() || "admin",
        password: document.getElementById("cam-password").value,
        gate_role: document.getElementById("cam-role").value,
        entry_lanes: document.getElementById("cam-entry").value.trim(),
        exit_lanes: document.getElementById("cam-exit").value.trim(),
        enabled: document.getElementById("cam-enabled").checked,
      };
      const errEl = document.getElementById("cam-form-error");
      errEl.hidden = true;

      const endpoint = id ? `/api/cameras/${encodeURIComponent(id)}` : "/api/cameras";
      const method = id ? "PUT" : "POST";
      const res = await fetch(endpoint, {
        method,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        errEl.textContent = data.error || "Could not save camera.";
        errEl.hidden = false;
        return;
      }
      closeCamModal();
      await refresh();
    }

    document.getElementById("camera-list").addEventListener("click", async (event) => {
      const btn = event.target.closest("button[data-action]");
      if (!btn) return;
      const action = btn.dataset.action;
      const id = btn.dataset.id;
      const cam = cachedCameras.find((item) => item.id === id);
      if (!cam) return;

      if (action === "zone") {
        openVehicleZone(cam);
      } else if (action === "restart") {
        btn.disabled = true;
        btn.textContent = "Restarting...";
        try {
          await fetch(`/api/cameras/${encodeURIComponent(id)}/restart`, { method: "POST" });
          await refresh();
        } finally {
          btn.disabled = false;
        }
      } else if (action === "edit") {
        openCamModal(cam);
      } else if (action === "toggle") {
        await fetch(`/api/cameras/${encodeURIComponent(id)}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ...cam, enabled: !cam.enabled }),
        });
        await refresh();
      } else if (action === "delete") {
        if (!confirm(`Remove camera "${cam.name}"?`)) return;
        await fetch(`/api/cameras/${encodeURIComponent(id)}`, { method: "DELETE" });
        await refresh();
      }
    });

    // Photo upload handling
    const uploadDrop = document.getElementById("upload-drop");
    const uploadInput = document.getElementById("upload-input");
    const uploadFilesLabel = document.getElementById("upload-files-label");
    let selectedFiles = [];

    function updateSelectedLabel(files) {
      selectedFiles = Array.from(files || []);
      if (!selectedFiles.length) {
        uploadFilesLabel.textContent = "Supports JPG, PNG, WebP (multiple files allowed)";
      } else if (selectedFiles.length === 1) {
        uploadFilesLabel.textContent = `Selected: ${selectedFiles[0].name}`;
      } else {
        uploadFilesLabel.textContent = `Selected ${selectedFiles.length} photos`;
      }
    }

    uploadDrop.addEventListener("click", () => uploadInput.click());
    uploadInput.addEventListener("change", () => updateSelectedLabel(uploadInput.files));
    uploadDrop.addEventListener("dragover", (e) => {
      e.preventDefault();
      uploadDrop.classList.add("drag");
    });
    uploadDrop.addEventListener("dragleave", () => uploadDrop.classList.remove("drag"));
    uploadDrop.addEventListener("drop", (e) => {
      e.preventDefault();
      uploadDrop.classList.remove("drag");
      updateSelectedLabel(e.dataTransfer.files);
    });

    function readFileAsBase64(file) {
      return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => {
          const text = String(reader.result || "");
          const comma = text.indexOf(",");
          resolve(comma >= 0 ? text.slice(comma + 1) : text);
        };
        reader.onerror = () => reject(reader.error || new Error("Could not read file."));
        reader.readAsDataURL(file);
      });
    }

    async function analyzeUploads() {
      const statusEl = document.getElementById("upload-status");
      const resultEl = document.getElementById("upload-result");
      const btn = document.getElementById("btn-upload");

      if (!selectedFiles.length) {
        statusEl.textContent = "Please choose at least one photo first.";
        return;
      }

      const label = document.getElementById("upload-label").value.trim() || "Upload";
      btn.disabled = true;
      resultEl.hidden = true;
      const summaries = [];
      let hasWarn = false;
      let hasErr = false;

      try {
        for (let i = 0; i < selectedFiles.length; i++) {
          const file = selectedFiles[i];
          statusEl.textContent = `Analyzing ${i + 1} of ${selectedFiles.length}: ${file.name}...`;
          const b64 = await readFileAsBase64(file);
          const res = await fetch("/api/upload", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              filename: file.name,
              image_base64: b64,
              camera: label,
            }),
          });
          const data = await res.json();
          if (!res.ok) {
            hasErr = true;
            summaries.push(`<div><strong>${escapeHtml(file.name)}</strong>: Error — ${escapeHtml(data.error || "failed")}</div>`);
          } else {
            const c = data.capture || {};
            if (c.ocr_error || c.qwen_match === "different" || c.qwen_match === "unavailable") hasWarn = true;
            summaries.push(
              `<div><strong>${escapeHtml(file.name)}</strong> → Plate: <strong>${escapeHtml(c.plate_number || "UNKNOWN")}</strong>` +
              `${c.ocr_text ? ` · OCR: ${escapeHtml(c.ocr_text)} (${escapeHtml(c.ocr_confidence || "-")})` : ""}` +
              `${c.ocr_error ? ` · PaddleOCR error: ${escapeHtml(c.ocr_error)}` : ""}` +
              `${c.qwen_text ? ` · Qwen AI: ${escapeHtml(c.qwen_text)}` : (c.qwen_match && c.qwen_match !== "disabled" ? ` · Qwen: ${escapeHtml(c.qwen_match)}` : "")}` +
              `</div>`
            );
          }
        }
        statusEl.textContent = `Done analyzing ${selectedFiles.length} photo(s).`;
        resultEl.className = "upload-result" + (hasErr ? " err" : hasWarn ? " warn" : "");
        resultEl.innerHTML = summaries.join("");
        resultEl.hidden = false;
        uploadInput.value = "";
        updateSelectedLabel([]);
        await refresh();
      } catch (err) {
        statusEl.textContent = `Upload failed: ${err}`;
      } finally {
        btn.disabled = false;
      }
    }

    // Lightbox
    const lightbox = document.getElementById("lightbox");
    const lightboxImage = document.getElementById("lightbox-image");
    const lightboxCaption = document.getElementById("lightbox-caption");

    function openLightbox(src, plate, capturedAt) {
      lightboxImage.src = src;
      lightboxCaption.textContent = `${plate}  ·  ${capturedAt}`;
      lightbox.hidden = false;
      lightbox.classList.add("open");
    }

    function closeLightbox() {
      lightbox.classList.remove("open");
      lightbox.hidden = true;
      lightboxImage.removeAttribute("src");
    }

    document.getElementById("rows").addEventListener("click", async (event) => {
      const confirmButton = event.target.closest("button[data-match-confirm]");
      if (confirmButton) {
        confirmButton.disabled = true;
        try {
          const response = await fetch(
            `/api/captures/${encodeURIComponent(confirmButton.dataset.exitId)}/vehicle-match/confirm`,
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ entry_capture_id: confirmButton.dataset.entryId }),
            },
          );
          const data = await response.json();
          if (!response.ok) {
            alert(data.error || "Could not confirm this vehicle match.");
            return;
          }
          await refresh();
        } catch (error) {
          alert(`Could not confirm this vehicle match: ${error}`);
        } finally {
          confirmButton.disabled = false;
        }
        return;
      }
      const button = event.target.closest("button.thumb-btn");
      if (!button) return;
      const thumb = button.querySelector("img.thumb");
      if (!thumb) return;
      openLightbox(thumb.src, button.dataset.plate || "", button.dataset.time || "");
    });

    document.getElementById("lightbox-close").addEventListener("click", closeLightbox);
    lightbox.addEventListener("click", (event) => {
      if (event.target === lightbox) closeLightbox();
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        closeLightbox();
        closeCamModal();
        closeVehicleZone();
        closePlateGuide();
      }
    });

    async function openPlateGuide() {
      const modal = document.getElementById("guide-modal");
      const body = document.getElementById("guide-body");
      modal.hidden = false;
      modal.classList.add("open");
      try {
        const res = await fetch("/api/ethiopian-plates");
        const data = await res.json();
        const cats = Object.entries(data.categories || {}).map(([k, v]) => `<li><strong>Code ${escapeHtml(k)} — ${escapeHtml(v.name)}</strong> (${escapeHtml(v.amharic)}): ${escapeHtml(v.color)} · ${escapeHtml(v.description)}</li>`).join("");
        const specs = Object.entries(data.special_categories || {}).map(([k, v]) => `<li><strong>${escapeHtml(k)}</strong> — ${escapeHtml(v.name)} (${escapeHtml(v.color)}): ${escapeHtml(v.description)}</li>`).join("");
        const regs = Object.entries(data.regions || {}).map(([k, v]) => `<span class="source-pill" style="margin:2px;">${escapeHtml(k)} / ${escapeHtml((v.amharic || []).join("/"))} — ${escapeHtml(v.name)}</span>`).join(" ");
        const hist = (data.historical_formats || []).map((h) => `<li><strong>${escapeHtml(h.era)}</strong>: <code>${escapeHtml(h.pattern)}</code> — ${escapeHtml(h.description)}</li>`).join("");
        const ns = data.new_system || {};
        body.innerHTML = `
          <div><strong>New National System (${escapeHtml(ns.directive || "")}):</strong> ${escapeHtml(ns.standard_pattern || "")} · Identifier: ${escapeHtml(ns.national_identifier || "")} · Regional codes removed.</div>
          <h4 style="margin:10px 0 4px;">Vehicle Categories (Codes 1–5)</h4><ul style="margin:0;padding-left:18px;">${cats}</ul>
          <h4 style="margin:10px 0 4px;">Special &amp; Diplomatic Categories</h4><ul style="margin:0;padding-left:18px;">${specs}</ul>
          <h4 style="margin:10px 0 4px;">Regions &amp; City Codes (Legacy, Classic &amp; Post-2020)</h4><div style="display:flex;flex-wrap:wrap;gap:4px;">${regs}</div>
          <h4 style="margin:10px 0 4px;">Historical &amp; Current Format Timeline</h4><ul style="margin:0;padding-left:18px;">${hist}</ul>
        `;
      } catch (err) {
        body.textContent = "Failed to load catalog: " + err;
      }
    }

    function closePlateGuide() {
      const modal = document.getElementById("guide-modal");
      modal.classList.remove("open");
      modal.hidden = true;
    }

    document.getElementById("btn-plate-guide").addEventListener("click", openPlateGuide);
    document.getElementById("guide-close").addEventListener("click", closePlateGuide);
    document.getElementById("guide-modal").addEventListener("click", (event) => {
      if (event.target.id === "guide-modal") closePlateGuide();
    });
    document.getElementById("btn-live-reload").addEventListener("click", reloadAllLiveStreams);
    document.getElementById("live-quality").addEventListener("change", reloadAllLiveStreams);
    document.getElementById("btn-live-toggle").addEventListener("click", () => {
      livePaused = !livePaused;
      const btn = document.getElementById("btn-live-toggle");
      if (livePaused) {
        btn.textContent = "Resume Video";
        pauseAllLiveStreams();
      } else {
        btn.textContent = "Pause Video";
        reloadAllLiveStreams();
      }
    });
    document.getElementById("btn-refresh-cameras").addEventListener("click", async () => {
      await restartAllCameras();
      reloadAllLiveStreams();
    });
    document.getElementById("btn-restart-all").addEventListener("click", restartAllCameras);
    document.getElementById("btn-add-camera").addEventListener("click", () => openCamModal(null));
    document.getElementById("cam-cancel").addEventListener("click", closeCamModal);
    document.getElementById("cam-save").addEventListener("click", saveCamera);
    document.getElementById("zone-close").addEventListener("click", closeVehicleZone);
    document.getElementById("zone-clear").addEventListener("click", () => {
      zoneRect = null;
      drawVehicleZone();
    });
    document.getElementById("zone-save").addEventListener("click", saveVehicleZone);
    document.getElementById("zone-modal").addEventListener("click", (event) => {
      if (event.target.id === "zone-modal") closeVehicleZone();
    });
    document.getElementById("btn-upload").addEventListener("click", analyzeUploads);
    document.getElementById("btn-test-qwen").addEventListener("click", checkQwen);
    document.getElementById("filter-source").addEventListener("change", refresh);

    refresh();
    checkQwen();
    setInterval(refresh, 2000);
  </script>
</body>
</html>
"""


class ViewerHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _read_body(self, limit: int = MAX_UPLOAD_BYTES * 2) -> bytes:
        length_header = self.headers.get("Content-Length", "0")
        length = int(length_header) if length_header.isdigit() else 0
        if length > limit:
            raise ValueError("Request body is too large.")
        return self.rfile.read(length) if length > 0 else b""

    def _read_json(self) -> dict[str, Any]:
        raw = self._read_body(limit=MAX_UPLOAD_BYTES * 2)
        if not raw:
            return {}
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("Expected a JSON object.")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)

        if path == "/":
            self._send(200, PAGE_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return

        if path == "/api/status":
            with STATUS_LOCK:
                payload = dict(STATUS)
            with OCR_STATUS_LOCK:
                payload["ocr_state"] = OCR_STATUS["state"]
                payload["ocr_message"] = OCR_STATUS["message"]
            cameras = CAMERA_MANAGER.list_cameras() if CAMERA_MANAGER is not None else []
            payload["cameras"] = cameras
            payload["connected_count"] = sum(1 for c in cameras if c.get("enabled") and c.get("connected"))
            payload["enabled_count"] = sum(1 for c in cameras if c.get("enabled"))
            payload["total_count"] = len(cameras)
            payload["qwen_enabled"] = qwen_enabled()
            payload["qwen_model"] = env("PLATE_VISION_MODEL", "qwen3.8:27b")
            self._send_json(payload)
            return

        if path == "/api/cameras":
            cameras = CAMERA_MANAGER.list_cameras() if CAMERA_MANAGER is not None else []
            self._send_json(cameras)
            return

        if path == "/api/ethiopian-plates":
            self._send_json(get_reference_catalog())
            return

        snap_match = re.fullmatch(r"/api/cameras/([^/]+)/snapshot", path)
        if snap_match:
            self._handle_camera_snapshot(snap_match.group(1))
            return

        stream_match = re.fullmatch(r"/api/cameras/([^/]+)/stream", path)
        if stream_match:
            subtype = query.get("subtype", ["1"])[0]
            mode = query.get("mode", ["auto"])[0]
            self._handle_camera_stream(stream_match.group(1), subtype=subtype, mode=mode)
            return

        if path == "/api/captures":
            camera_filter = query.get("camera", [""])[0]
            self._send_json(STORE.snapshot(camera_filter=camera_filter))
            return

        if path == "/captures.csv":
            data = CSV_PATH.read_bytes() if CSV_PATH.exists() else b""
            self._send(
                200,
                data,
                "text/csv; charset=utf-8",
                extra={"Content-Disposition": 'attachment; filename="captures.csv"'},
            )
            return

        if path.startswith("/images/"):
            filename = Path(path).name
            image_path = IMAGES_DIR / filename
            if filename == "" or not image_path.exists() or image_path.parent != IMAGES_DIR:
                self._send(404, b"Not found", "text/plain; charset=utf-8")
                return
            self._send(200, image_path.read_bytes(), "image/jpeg")
            return

        self._send(404, b"Not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        if path == "/api/qwen/test":
            self._send_json(check_ollama_status())
            return

        if path == "/api/upload":
            self._handle_upload()
            return

        vehicle_match = re.fullmatch(
            r"/api/captures/([^/]+)/vehicle-match/confirm",
            path,
        )
        if vehicle_match:
            try:
                payload = self._read_json()
                entry_capture_id = str(payload.get("entry_capture_id") or "")
                if not entry_capture_id:
                    raise ValueError("entry_capture_id is required.")
                confirmed = STORE.confirm_vehicle_match(
                    vehicle_match.group(1),
                    entry_capture_id,
                )
                if not confirmed:
                    self._send_json(
                        {"error": "This photo suggestion is no longer available to confirm."},
                        status=409,
                    )
                    return
                self._send_json({"ok": True})
            except ValueError as error:
                self._send_json({"error": str(error)}, status=400)
            return

        capture_match = re.fullmatch(r"/api/cameras/([^/]+)/capture", path)
        if capture_match:
            self._handle_camera_capture(capture_match.group(1))
            return

        if path == "/api/cameras/restart":
            if CAMERA_MANAGER is None:
                self._send_json({"error": "Camera manager is not initialized."}, status=503)
                return
            cameras = CAMERA_MANAGER.restart_all()
            self._send_json({"ok": True, "cameras": cameras})
            return

        match = re.fullmatch(r"/api/cameras/([^/]+)/restart", path)
        if match:
            if CAMERA_MANAGER is None:
                self._send_json({"error": "Camera manager is not initialized."}, status=503)
                return
            try:
                camera = CAMERA_MANAGER.restart_camera(match.group(1))
                self._send_json({"ok": True, "camera": camera})
            except KeyError as error:
                self._send_json({"error": str(error)}, status=404)
            return

        if path == "/api/cameras":
            if CAMERA_MANAGER is None:
                self._send_json({"error": "Camera manager is not initialized."}, status=503)
                return
            try:
                payload = self._read_json()
                camera = CAMERA_MANAGER.upsert_camera(payload)
                self._send_json({"ok": True, "camera": camera}, status=201)
            except ValueError as error:
                self._send_json({"error": str(error)}, status=400)
            return

        self._send_json({"error": "Not found"}, status=404)

    def do_PUT(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        match = re.fullmatch(r"/api/cameras/([^/]+)", path)
        if not match:
            self._send_json({"error": "Not found"}, status=404)
            return
        if CAMERA_MANAGER is None:
            self._send_json({"error": "Camera manager is not initialized."}, status=503)
            return
        try:
            payload = self._read_json()
            camera = CAMERA_MANAGER.upsert_camera(payload, target_id=match.group(1))
            self._send_json({"ok": True, "camera": camera})
        except KeyError as error:
            self._send_json({"error": str(error)}, status=404)
        except ValueError as error:
            self._send_json({"error": str(error)}, status=400)

    def do_DELETE(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        match = re.fullmatch(r"/api/cameras/([^/]+)", path)
        if not match:
            self._send_json({"error": "Not found"}, status=404)
            return
        if CAMERA_MANAGER is None:
            self._send_json({"error": "Camera manager is not initialized."}, status=503)
            return
        try:
            CAMERA_MANAGER.delete_camera(match.group(1))
            self._send_json({"ok": True})
        except KeyError as error:
            self._send_json({"error": str(error)}, status=404)

    def _parse_upload_request(self) -> tuple[bytes, str]:
        content_type = self.headers.get("Content-Type", "")
        raw_body = self._read_body(limit=MAX_UPLOAD_BYTES * 2)

        if "multipart/form-data" in content_type.lower():
            mime_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + raw_body
            message = BytesParser(policy=policy.default).parsebytes(mime_bytes)
            image_bytes = b""
            camera_label = "Upload"
            for part in message.iter_parts():
                name = part.get_param("name", header="content-disposition") or ""
                if name in {"file", "photo", "image"}:
                    payload = part.get_payload(decode=True)
                    if payload:
                        image_bytes = payload
                elif name == "camera":
                    camera_label = part.get_content().strip() or "Upload"
                elif name == "mode":
                    mode = part.get_content().strip() or "both"
                    if mode != "both":
                        raise ValueError("Unsupported upload mode. The server uses its configured recognition engines.")
            if not image_bytes:
                raise ValueError("No image file found in the multipart upload.")
            return image_bytes, camera_label

        payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object.")
        mode = str(payload.get("mode") or "both").strip()
        if mode != "both":
            raise ValueError("Unsupported upload mode. The server uses its configured recognition engines.")
        encoded = payload.get("image_base64")
        if not isinstance(encoded, str) or not encoded.strip():
            raise ValueError("image_base64 is required.")
        if "," in encoded and encoded.strip().startswith("data:"):
            encoded = encoded.split(",", 1)[1]
        image_bytes = base64.b64decode(encoded, validate=True)
        camera_label = str(payload.get("camera") or "Upload").strip() or "Upload"
        return image_bytes, camera_label

    def _handle_upload(self) -> None:
        if OCR_WORKER is None:
            self._send_json({"error": "Analysis worker is not running."}, status=503)
            return
        try:
            image_bytes, camera_label = self._parse_upload_request()
            if len(image_bytes) > MAX_UPLOAD_BYTES:
                raise ValueError("Image exceeds the 20 MB upload limit.")
            jpeg_bytes = normalize_to_jpeg(image_bytes)
            result = OCR_WORKER.analyze_upload_sync(jpeg_bytes)
            capture = STORE.add_upload_capture(jpeg_bytes, camera_label=camera_label, result=result)
            self._send_json({"ok": True, "capture": capture})
        except TimeoutError as error:
            self._send_json({"error": str(error)}, status=504)
        except Exception as error:  # noqa: BLE001 - return clean error JSON
            self._send_json({"error": str(error)}, status=400)

    def _handle_camera_snapshot(self, cam_id: str) -> None:
        if CAMERA_MANAGER is None:
            self._send_json({"error": "Camera manager is not initialized."}, status=503)
            return
        config = CAMERA_MANAGER.get_config(cam_id)
        if config is None:
            self._send_json({"error": f"Camera '{cam_id}' not found."}, status=404)
            return
        try:
            image = fetch_camera_snapshot(config, timeout=6.0)
            self._send(200, image, "image/jpeg")
        except Exception as error:  # noqa: BLE001
            self._send_json({"error": str(error)}, status=502)

    def _handle_camera_capture(self, cam_id: str) -> None:
        if CAMERA_MANAGER is None or OCR_WORKER is None:
            self._send_json({"error": "Camera manager or analysis worker is not ready."}, status=503)
            return
        config = CAMERA_MANAGER.get_config(cam_id)
        if config is None:
            self._send_json({"error": f"Camera '{cam_id}' not found."}, status=404)
            return
        try:
            jpeg_bytes = fetch_camera_snapshot(config, timeout=8.0)
            burst, burst_error = OCR_WORKER._capture_camera_burst(
                jpeg_bytes,
                cam_id,
            )
            result = OCR_WORKER.analyze_upload_sync(
                jpeg_bytes,
                extra_images=burst[1:],
                vehicle_zone=config.get("vehicle_zone"),
                detect_vehicles=True,
            )
            if burst_error:
                result["burst_error"] = burst_error
            if result.get("ocr_consensus") == "not_in_zone":
                self._send_json(
                    {
                        "error": "No detected vehicle is inside this camera's capture zone.",
                        "analysis": result,
                    },
                    status=422,
                )
                return
            jpeg_bytes = result.get("selected_image") or jpeg_bytes
            direction = map_direction(
                None,
                parse_lanes(config.get("entry_lanes", ["1"])),
                parse_lanes(config.get("exit_lanes", ["2"])),
            )
            if direction not in {"entry", "exit"}:
                role = normalize_gate_role(config.get("gate_role"), "both")
                direction = role if role in {"entry", "exit"} else ""
            capture = STORE.add_camera_capture(
                jpeg_bytes,
                camera_id=cam_id,
                camera_name=config.get("name") or cam_id,
                direction=direction,
                result=result,
            )
            match_error = OCR_WORKER._suggest_vehicle_match(jpeg_bytes, capture)
            if match_error:
                set_ocr_status("warning", f"Vehicle photo comparison unavailable ({match_error}).")
            capture = STORE.capture_by_image_file(capture["image_file"]) or capture
            if not match_error:
                if capture.get("vehicle_match_status") == "matched":
                    set_ocr_status("ready", "Camera photo saved and linked to its entry by plate.")
                elif capture.get("vehicle_match_method") == "qwen_visual":
                    set_ocr_status("warning", "Possible entry-photo match found; compare and confirm manually.")
                elif result.get("ocr_error"):
                    set_ocr_status("warning", f"Camera photo saved. PaddleOCR error ({result['ocr_error']}).")
                elif result.get("qwen_match") != "unavailable":
                    set_ocr_status("ready", "Camera photo analyzed and saved.")
            self._send_json({"ok": True, "capture": capture})
        except TimeoutError as error:
            self._send_json({"error": str(error)}, status=504)
        except Exception as error:  # noqa: BLE001
            self._send_json({"error": str(error)}, status=502)

    def _stream_mjpeg_chunk(self, jpeg_bytes: bytes) -> None:
        header = (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            + f"Content-Length: {len(jpeg_bytes)}\r\n\r\n".encode("ascii")
        )
        self.wfile.write(header)
        self.wfile.write(jpeg_bytes)
        self.wfile.write(b"\r\n")
        self.wfile.flush()

    def _stream_rtsp(self, config: dict[str, Any]) -> None:
        import cv2

        cap = cv2.VideoCapture(str(config["url"]))
        try:
            if not cap.isOpened():
                self._send_json({"error": "Could not open RTSP stream."}, status=502)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                enc_ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if enc_ok:
                    self._stream_mjpeg_chunk(buf.tobytes())
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return
        finally:
            cap.release()

    def _stream_snapshot_loop(self, config: dict[str, Any]) -> None:
        first_frame = fetch_camera_snapshot(config, timeout=5.0)
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self._stream_mjpeg_chunk(first_frame)
        while True:
            time.sleep(0.35)
            frame = fetch_camera_snapshot(config, timeout=5.0)
            self._stream_mjpeg_chunk(frame)

    def _handle_camera_stream(self, cam_id: str, subtype: str = "1", mode: str = "auto") -> None:
        if CAMERA_MANAGER is None:
            self._send_json({"error": "Camera manager is not initialized."}, status=503)
            return
        config = CAMERA_MANAGER.get_config(cam_id)
        if config is None:
            self._send_json({"error": f"Camera '{cam_id}' not found."}, status=404)
            return

        url = str(config.get("url") or "").strip()
        if url.lower().startswith("rtsp://"):
            self._stream_rtsp(config)
            return

        if mode == "snapshot":
            try:
                self._stream_snapshot_loop(config)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            except Exception as error:  # noqa: BLE001
                try:
                    self._send_json({"error": str(error)}, status=502)
                except OSError:
                    return
            return

        # Primary: native Dahua HTTP MJPEG stream (low latency)
        mjpg_url = camera_mjpg_url(url, subtype=subtype)
        auth = HTTPDigestAuth(str(config.get("user") or "admin"), str(config.get("password") or ""))
        upstream: requests.Response | None = None
        try:
            upstream = requests.get(mjpg_url, auth=auth, stream=True, timeout=(5, 10))
            if upstream.status_code == 200 and "multipart" in upstream.headers.get("Content-Type", "").lower():
                self.send_response(200)
                self.send_header("Content-Type", upstream.headers["Content-Type"])
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                for chunk in upstream.iter_content(chunk_size=16384):
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
                return
            upstream.close()
            upstream = None
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except requests.RequestException:
            if upstream is not None:
                upstream.close()
                upstream = None
        finally:
            if upstream is not None:
                upstream.close()

        # Fallback: snapshot polling relay for cameras with MJPEG CGI disabled
        try:
            self._stream_snapshot_loop(config)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except Exception as error:  # noqa: BLE001
            try:
                self._send_json({"error": str(error)}, status=502)
            except OSError:
                return

    def _send_json(self, payload: Any, status: int = 200) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

    def _send(self, status: int, body: bytes, content_type: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra:
            for key, value in extra.items():
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    load_env(ROOT / ".env")
    host = env("VIEWER_HOST", "127.0.0.1")
    port = env_int("VIEWER_PORT", 8080)

    global OCR_WORKER, CAMERA_MANAGER
    ocr_enabled = env_bool("PLATE_OCR_ENABLED", True)
    vision_enabled = qwen_enabled()
    OCR_WORKER = PlateOCRWorker(
        dedupe_seconds=env_int("ANPR_DEDUPE_SECONDS", 15),
        ocr_enabled=ocr_enabled,
    )
    if ocr_enabled or vision_enabled:
        OCR_WORKER.start()
    else:
        set_ocr_status("disabled", "Photo OCR and Qwen AI are disabled.")

    CAMERA_MANAGER = CameraManager()
    CAMERA_MANAGER.start_all()

    server = ThreadingHTTPServer((host, port), ViewerHandler)
    print(f"Viewer: http://{host}:{port}")
    print(f"CSV:    {CSV_PATH}")
    print("Press Ctrl+C to stop.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        CAMERA_MANAGER.stop_all()
        if OCR_WORKER is not None:
            OCR_WORKER.stop()
        server.server_close()


if __name__ == "__main__":
    main()
