import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np

import app
from vehicle_detection import detection_is_in_zone, estimate_motion


class FakeOCR:
    def __init__(self, detections: list[Any]) -> None:
        self.detections = detections

    def ocr(self, image: Any, cls: bool = True) -> list[Any]:
        return [self.detections]


class SequenceOCR:
    def __init__(self, responses: list[list[Any] | Exception]) -> None:
        self.responses = responses
        self.calls = 0

    def ocr(self, image: Any, cls: bool = True) -> list[Any]:
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        if isinstance(response, Exception):
            raise response
        return [response]


class FakeVehicleDetector:
    def __init__(self, detections: list[dict[str, Any]]) -> None:
        self.detections = detections

    def detect(self, image_bytes: bytes) -> list[dict[str, Any]]:
        return self.detections


class FakeOllamaResponse:
    def __init__(self, payload: Any = None) -> None:
        self.payload = (
            {"message": {"content": '{"plate_text":"ABC 1234"}'}}
            if payload is None
            else payload
        )

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Any:
        return self.payload


def image_bytes(height: int = 100, width: int = 220) -> bytes:
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    encoded, buffer = cv2.imencode(".jpg", image)
    if not encoded:
        raise AssertionError("Could not encode test image.")
    return buffer.tobytes()


def text_box(x1: int, y1: int, x2: int, y2: int, text: str, score: float) -> list[Any]:
    polygon = np.asarray(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        dtype=np.int32,
    )
    return [polygon, (text, score)]


def angled_text_box(text: str, score: float) -> list[Any]:
    polygon = np.asarray(
        [[60, 70], [250, 170], [230, 230], [40, 130]],
        dtype=np.int32,
    )
    return [polygon, (text, score)]


class PlateOCRTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.previous_paths = app.CAPTURES_DIR, app.IMAGES_DIR, app.CSV_PATH
        root = Path(self.temp_dir.name)
        app.CAPTURES_DIR = root
        app.IMAGES_DIR = root / "images"
        app.CSV_PATH = root / "captures.csv"
        self.store = app.CaptureStore()

    def tearDown(self) -> None:
        app.CAPTURES_DIR, app.IMAGES_DIR, app.CSV_PATH = self.previous_paths
        self.temp_dir.cleanup()

    def worker(self, detections: list[Any]) -> app.PlateOCRWorker:
        worker = app.PlateOCRWorker(dedupe_seconds=15)
        worker.engine = FakeOCR(detections)
        worker._cv2 = cv2
        worker._numpy = np
        return worker

    def test_reads_plate_crop_and_marks_each_detected_text_region(self) -> None:
        worker = self.worker(
            [
                text_box(20, 30, 120, 65, "ABC1234", 0.97),
                text_box(130, 32, 195, 62, "GATE", 0.94),
            ]
        )

        result = worker._read_plate(image_bytes())

        self.assertEqual(result["plate_text"], "ABC1234")
        self.assertEqual(result["letters"], "ABC")
        self.assertEqual(result["digits"], "1234")
        self.assertEqual(len(result["words"]), 2)
        self.assertTrue(result["words"][0]["is_plate"])
        self.assertIsNotNone(result["plate_crop"])
        self.assertIsNotNone(result["annotated_image"])

    def test_combines_adjacent_ocr_boxes_when_plate_text_is_split(self) -> None:
        result = self.worker(
            [
                text_box(20, 30, 105, 65, "ABC", 0.97),
                text_box(113, 30, 205, 65, "1234", 0.96),
            ]
        )._read_plate(image_bytes())

        self.assertEqual(result["plate_text"], "ABC1234")
        self.assertEqual(result["letters"], "ABC")
        self.assertEqual(result["digits"], "1234")
        self.assertTrue(all(word["is_plate"] for word in result["words"]))
        self.assertIsNotNone(result["plate_crop"])

    def test_reads_stacked_region_letters_from_top_to_bottom(self) -> None:
        result = self.worker(
            [
                text_box(20, 30, 105, 65, "B20367", 0.97),
                text_box(112, 31, 124, 43, "O", 0.94),
                text_box(112, 52, 124, 64, "R", 0.95),
            ]
        )._read_plate(image_bytes())

        self.assertEqual(result["plate_text"], "B20367OR")
        self.assertTrue(all(word["is_plate"] for word in result["words"]))

    def test_category_circle_o_or_zero_is_not_added_to_serial(self) -> None:
        result = self.worker(
            [
                text_box(8, 34, 20, 47, "O", 0.83),
                text_box(28, 30, 105, 65, "B20367", 0.95),
                text_box(112, 31, 124, 43, "O", 0.94),
                text_box(112, 52, 124, 64, "R", 0.95),
            ]
        )._read_plate(image_bytes())

        self.assertEqual(result["plate_text"], "B20367OR")
        self.assertEqual(result["eth_meta"]["category_code"], "2")
        self.assertTrue(all(word["is_plate"] for word in result["words"]))

    def test_ignores_text_without_letters_and_digits(self) -> None:
        result = self.worker([text_box(20, 30, 120, 65, "PARKING", 0.99)])._read_plate(
            image_bytes()
        )

        self.assertEqual(result["plate_text"], "")
        self.assertIsNone(result["plate_crop"])
        self.assertFalse(result["words"][0]["is_plate"])

    def test_rejects_unrelated_text_that_contains_letters_and_digits(self) -> None:
        result = self.worker(
            [text_box(20, 30, 120, 65, "PARKING123", 0.99)]
        )._read_plate(image_bytes())

        self.assertEqual(result["plate_text"], "")
        self.assertIsNone(result["plate_crop"])
        self.assertFalse(result["words"][0]["is_plate"])

    def test_rectifies_near_miss_before_retrying_paddleocr(self) -> None:
        worker = self.worker([])
        worker.engine = SequenceOCR(
            [
                [angled_text_box("083292924", 0.57)],
                [text_box(10, 10, 260, 70, "B29292AA", 0.91)],
            ]
        )

        result = worker._read_plate(image_bytes(300, 300))

        self.assertEqual(worker.engine.calls, 2)
        self.assertEqual(result["plate_text"], "B29292AA")
        self.assertEqual(result["confidence"], 0.91)
        self.assertTrue(result["words"][0]["is_plate"])
        self.assertIsNotNone(result["plate_crop"])

    def test_rectified_retry_reads_stacked_region_separately_from_serial(self) -> None:
        crop = np.full((150, 480, 3), 245, dtype=np.uint8)
        cv2.rectangle(crop, (380, 39), (408, 74), (25, 25, 25), cv2.FILLED)
        cv2.rectangle(crop, (383, 78), (409, 112), (25, 25, 25), cv2.FILLED)

        for bottom, alternate_serial, expected_plate in (
            (("R", 0.94), ("B33774", 0.89), "B33774OR"),
            (("R", 0.35), ("B33774", 0.89), ""),
            (("R", 0.94), ("B33714", 0.89), ""),
        ):
            with self.subTest(bottom=bottom, alternate_serial=alternate_serial):
                worker = self.worker([])
                with (
                    patch.object(worker, "_rectify_text_detection", return_value=crop),
                    patch.object(
                        worker.engine,
                        "ocr",
                        side_effect=[
                            [[angled_text_box("BG3374R", 0.88)]],
                            [[text_box(30, 40, 410, 110, "B337744", 0.92)]],
                            [[("O", 0.96), bottom, ("B33774", 0.99), alternate_serial]],
                        ],
                    ) as ocr,
                ):
                    result = worker._read_plate(image_bytes(300, 300))

                self.assertEqual(ocr.call_args.kwargs, {"det": False, "cls": False})
                self.assertEqual(result["plate_text"], expected_plate)
                self.assertEqual(result["words"][0]["is_plate"], bool(expected_plate))
                self.assertIsNotNone(result["plate_crop"])

    @patch.dict(app.os.environ, {"PLATE_VISION_ENABLED": "true"})
    def test_unreadable_plate_shaped_text_crop_reaches_qwen_without_guessing(self) -> None:
        worker = self.worker([angled_text_box("083292924", 0.57)])
        with patch("app.requests.post", return_value=FakeOllamaResponse()) as post:
            result, error = worker._run_analysis(image_bytes(300, 300))

        self.assertEqual(error, "")
        self.assertEqual(result["plate_text"], "")
        self.assertEqual(result["qwen_text"], "ABC1234")
        self.assertEqual(result["qwen_match"], "qwen_only")
        images = post.call_args.kwargs["json"]["messages"][0]["images"]
        self.assertEqual(len(images), 2)
        self.assertIn("perspective-corrected", post.call_args.kwargs["json"]["messages"][0]["content"])

    @patch.dict(app.os.environ, {"PLATE_VISION_ENABLED": "true"})
    def test_rectified_ocr_failure_is_reported_while_qwen_continues(self) -> None:
        worker = self.worker([])
        worker.engine = SequenceOCR(
            [
                [angled_text_box("083292924", 0.57)],
                RuntimeError("retry failed"),
            ]
        )
        with patch("app.requests.post", return_value=FakeOllamaResponse()):
            result, error = worker._run_analysis(image_bytes(300, 300))

        self.assertEqual(error, "")
        self.assertEqual(result["ocr_error"], "Rectified OCR retry failed: retry failed")
        self.assertEqual(result["qwen_text"], "ABC1234")

    def test_camera_event_does_not_store_unsupported_text_as_a_plate(self) -> None:
        listener = app.AnprListener(
            {
                "id": "test-camera",
                "name": "Test camera",
                "url": "http://127.0.0.1/events",
                "user": "admin",
                "password": "",
                "entry_lanes": ["1"],
                "exit_lanes": ["2"],
                "gate_role": "both",
                "enabled": True,
            }
        )
        capture = {"image_file": "", "lane": "1", "direction": "entry"}
        with patch.object(app.STORE, "add_plate", return_value=(capture, False)) as add_plate:
            with patch.object(listener, "_grab_camera_snapshot", return_value=None):
                listener._handle_plate_event({"PlateNumber": "PARKING123", "Lane": "1"})

        self.assertEqual(add_plate.call_args.kwargs["plate"], "UNKNOWN")

    def test_camera_filter_removes_images_for_frames_without_a_vehicle(self) -> None:
        worker = self.worker([])
        for filter_status, consensus in (
            ("no_vehicle", "unreadable"),
            ("outside_zone", "not_in_zone"),
        ):
            with self.subTest(filter_status=filter_status):
                binary = image_bytes()
                self.store.attach_snapshot(binary)
                capture, _ = self.store.add_plate(
                    "UNKNOWN",
                    "1",
                    app.now_iso(),
                    "entry",
                    15,
                )
                assert capture is not None
                source_file = capture["image_file"]
                filtered_result = {
                    "plate_text": "",
                    "qwen_text": "",
                    "words": [],
                    "plate_crop": binary,
                    "annotated_image": binary,
                    "vehicle_detection_status": filter_status,
                    "ocr_consensus": consensus,
                    "selected_image": binary,
                }
                with patch.object(app, "STORE", self.store):
                    with patch.object(worker, "_capture_camera_burst", return_value=([binary], "")):
                        with patch.object(worker, "_run_analysis", return_value=(filtered_result, "")):
                            worker._process_camera_job(
                                {
                                    "image": binary,
                                    "image_file": source_file,
                                    "camera_id": "test-camera",
                                    "camera_name": "Test camera",
                                    "direction": "entry",
                                }
                            )

                saved = self.store.captures[-1]
                self.assertEqual(saved["vehicle_detection_status"], filter_status)
                self.assertEqual(saved["image_file"], "")
                self.assertEqual(saved["annotated_file"], "")
                self.assertEqual(saved["plate_crop_file"], "")
                self.assertFalse(any((app.IMAGES_DIR / name).exists() for name in (
                    source_file,
                    f"{Path(source_file).stem}_marked.jpg",
                    f"{Path(source_file).stem}_plate.jpg",
                )))

    def test_analysis_overlay_displays_the_recognized_plate(self) -> None:
        worker = self.worker([text_box(20, 30, 120, 65, "ABC1234", 0.97)])
        with patch.dict(app.os.environ, {"PLATE_VISION_ENABLED": "false"}):
            result, _ = worker._run_analysis(image_bytes())

        marked = cv2.imdecode(
            np.frombuffer(result["annotated_image"], dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        banner_pixel = marked[5, 5]
        self.assertEqual(result["plate_text"], "ABC1234")
        self.assertGreater(int(banner_pixel[1]), int(banner_pixel[0]) + 40)
        self.assertGreater(int(banner_pixel[1]), int(banner_pixel[2]) + 40)

    def test_paddle_only_analysis_and_status_do_not_contact_ollama(self) -> None:
        for setting in (None, "false"):
            with self.subTest(setting=setting), patch.dict(app.os.environ):
                if setting is None:
                    app.os.environ.pop("PLATE_VISION_ENABLED", None)
                else:
                    app.os.environ["PLATE_VISION_ENABLED"] = setting
                worker = self.worker([text_box(20, 30, 120, 65, "ABC1234", 0.97)])
                photo = image_bytes()
                with patch("app.requests.get") as get, patch("app.requests.post") as post:
                    result, error = worker._run_analysis(photo)
                    status = app.check_ollama_status()
                    with patch.object(app.STORE, "vehicle_match_candidates") as candidates:
                        self.assertEqual(worker._suggest_vehicle_match(photo, {"direction": "exit"}), "")
                    candidates.assert_not_called()
                get.assert_not_called()
                post.assert_not_called()
                self.assertEqual(error, "")
                self.assertEqual(result["plate_text"], "ABC1234")
                self.assertEqual(result["qwen_match"], "disabled")
                self.assertFalse(status["enabled"])

    def test_reads_qwen_json_from_local_ollama_and_splits_characters(self) -> None:
        worker = self.worker([])
        with patch("app.requests.post", return_value=FakeOllamaResponse()) as post:
            result = worker._read_with_qwen(b"plate crop")

        self.assertEqual(result["qwen_text"], "ABC1234")
        self.assertEqual(result["qwen_letters"], "ABC")
        self.assertEqual(result["qwen_digits"], "1234")
        self.assertEqual(
            post.call_args.args[0],
            "http://127.0.0.1:11434/api/chat",
        )
        self.assertEqual(post.call_args.kwargs["json"]["model"], "qwen3.8:27b")
        self.assertFalse(post.call_args.kwargs["json"]["think"])

    def test_qwen_vehicle_comparison_returns_review_candidate(self) -> None:
        worker = self.worker([])
        payload = {
            "message": {
                "content": json.dumps(
                    {
                        "candidate_index": 1,
                        "confidence": 0.82,
                        "reason": "Matching roof rack and side stripe.",
                    }
                )
            }
        }
        candidates = [{"image_bytes": b"entry photo"}]
        with patch("app.requests.post", return_value=FakeOllamaResponse(payload)) as post:
            result = worker._compare_vehicle_candidates(b"exit photo", candidates)

        self.assertEqual(result["candidate_index"], 1)
        self.assertEqual(result["confidence"], 0.82)
        self.assertEqual(len(post.call_args.kwargs["json"]["messages"][0]["images"]), 2)

    @patch.dict(app.os.environ, {"PLATE_VISION_ENABLED": "true"})
    def test_upload_falls_back_to_full_image_qwen_when_paddle_misses(self) -> None:
        worker = self.worker([])
        with patch("app.requests.post", return_value=FakeOllamaResponse()) as post:
            result, error = worker._run_analysis(image_bytes())

        self.assertEqual(error, "")
        self.assertEqual(result["plate_text"], "")
        self.assertEqual(result["qwen_text"], "ABC1234")
        self.assertEqual(result["qwen_match"], "qwen_only")
        prompt = post.call_args.kwargs["json"]["messages"][0]["content"]
        self.assertIn("vehicle license plate", prompt.lower())
        self.assertEqual(len(post.call_args.kwargs["json"]["messages"][0]["images"]), 1)

        saved = self.store.add_upload_capture(image_bytes(), "Gate Test", result)
        self.assertEqual(saved["plate_number"], "ABC1234")
        self.assertEqual(saved["source"], "upload")
        self.assertEqual(saved["camera"], "Gate Test")
        self.assertTrue((app.IMAGES_DIR / saved["image_file"]).is_file())

    @patch.dict(app.os.environ, {"PLATE_VISION_ENABLED": "true"})
    def test_qwen_uses_full_photo_and_paddle_crop_together(self) -> None:
        worker = self.worker([text_box(20, 30, 120, 65, "ABC1234", 0.97)])
        with patch("app.requests.post", return_value=FakeOllamaResponse()) as post:
            result, error = worker._run_analysis(image_bytes())

        self.assertEqual(error, "")
        self.assertEqual(result["qwen_match"], "match")
        request = post.call_args.kwargs["json"]
        self.assertEqual(len(request["messages"][0]["images"]), 2)
        self.assertIn("full vehicle photo", request["messages"][0]["content"])

    @patch.dict(app.os.environ, {"PLATE_VISION_ENABLED": "true"})
    def test_qwen_still_runs_when_paddleocr_raises(self) -> None:
        worker = self.worker([])
        with patch.object(worker, "_read_plate", side_effect=RuntimeError("OCR engine failed")):
            with patch("app.requests.post", return_value=FakeOllamaResponse()):
                result, error = worker._run_analysis(image_bytes())

        self.assertEqual(error, "")
        self.assertEqual(result["qwen_text"], "ABC1234")
        self.assertEqual(result["ocr_error"], "OCR engine failed")

    def test_links_entry_and_exit_only_when_plate_evidence_is_corroborated(self) -> None:
        binary = image_bytes()
        evidence = {
            "plate_text": "ABC1234",
            "letters": "ABC",
            "digits": "1234",
            "confidence": 0.98,
            "words": [],
            "plate_crop": None,
            "annotated_image": None,
            "qwen_text": "ABC1234",
            "qwen_letters": "ABC",
            "qwen_digits": "1234",
            "qwen_match": "match",
        }
        entry, _ = self.store.add_plate(
            "ABC1234",
            None,
            app.now_iso(),
            "entry",
            15,
            camera_id="entry",
            camera_name="Entry Gate",
        )
        assert entry is not None
        entry_image, pending = self.store.attach_snapshot(binary, camera_id="entry")
        self.assertFalse(pending)
        assert entry_image is not None
        self.store.update_ocr_result(entry_image, evidence)

        exit_capture, _ = self.store.add_plate(
            "ABC 1234",
            None,
            app.now_iso(),
            "exit",
            15,
            camera_id="exit",
            camera_name="Exit Gate",
        )
        assert exit_capture is not None
        exit_image, pending = self.store.attach_snapshot(binary + b"exit", camera_id="exit")
        self.assertFalse(pending)
        assert exit_image is not None
        self.store.update_ocr_result(exit_image, evidence)

        saved_entry = self.store.capture_by_image_file(entry_image)
        saved_exit = self.store.capture_by_image_file(exit_image)
        assert saved_entry is not None and saved_exit is not None
        self.assertEqual(saved_entry["vehicle_match_status"], "matched")
        self.assertEqual(saved_exit["vehicle_match_status"], "matched")
        self.assertEqual(saved_entry["matched_capture_id"], saved_exit["capture_id"])
        self.assertEqual(saved_exit["matched_capture_id"], saved_entry["capture_id"])
        self.assertEqual(saved_entry["visit_id"], saved_exit["visit_id"])

    def test_vehicle_photo_match_is_review_only(self) -> None:
        binary = image_bytes()
        entry, _ = self.store.add_plate(
            "UNKNOWN",
            None,
            app.now_iso(),
            "entry",
            15,
            camera_id="entry",
            camera_name="Entry Gate",
            plate_origin="unknown",
        )
        assert entry is not None
        entry_image, pending = self.store.attach_snapshot(binary, camera_id="entry")
        self.assertFalse(pending)
        assert entry_image is not None
        self.store.update_ocr_result(entry_image, {})

        exit_capture, _ = self.store.add_plate(
            "UNKNOWN",
            None,
            app.now_iso(),
            "exit",
            15,
            camera_id="exit",
            camera_name="Exit Gate",
            plate_origin="unknown",
        )
        assert exit_capture is not None
        exit_image, pending = self.store.attach_snapshot(binary + b"exit", camera_id="exit")
        self.assertFalse(pending)
        assert exit_image is not None
        self.store.update_ocr_result(exit_image, {})

        candidates = self.store.vehicle_match_candidates(exit_capture["capture_id"])
        self.assertEqual(len(candidates), 1)
        self.assertTrue(
            self.store.set_vehicle_match_suggestion(
                exit_capture["capture_id"],
                entry["capture_id"],
                confidence=0.84,
                reason="Matching roof rack and side stripe.",
            )
        )

        saved_exit = self.store.capture_by_image_file(exit_image)
        saved_entry = self.store.capture_by_image_file(entry_image)
        assert saved_exit is not None and saved_entry is not None
        self.assertEqual(saved_exit["vehicle_match_status"], "review")
        self.assertEqual(saved_exit["vehicle_match_method"], "qwen_visual")
        self.assertEqual(saved_exit["matched_capture_id"], "")
        self.assertEqual(saved_entry["vehicle_match_status"], "awaiting_exit")
        second_exit, _ = self.store.add_plate(
            "UNKNOWN",
            None,
            app.now_iso(),
            "exit",
            15,
            camera_id="exit-2",
            camera_name="Second Exit Gate",
            plate_origin="unknown",
        )
        assert second_exit is not None
        second_exit_image, pending = self.store.attach_snapshot(
            binary + b"second exit",
            camera_id="exit-2",
        )
        self.assertFalse(pending)
        assert second_exit_image is not None
        self.store.update_ocr_result(second_exit_image, {})
        self.assertTrue(
            self.store.set_vehicle_match_suggestion(
                second_exit["capture_id"],
                saved_entry["capture_id"],
                confidence=0.75,
                reason="Second exit candidate.",
            )
        )
        with self.assertRaises(ValueError):
            self.store.set_vehicle_match_suggestion(
                second_exit["capture_id"],
                saved_entry["capture_id"],
                confidence=1.1,
                reason="Invalid confidence.",
            )
        self.assertTrue(
            self.store.confirm_vehicle_match(
                saved_exit["capture_id"],
                saved_entry["capture_id"],
            )
        )
        confirmed_exit = self.store.capture_by_image_file(exit_image)
        confirmed_entry = self.store.capture_by_image_file(entry_image)
        assert confirmed_exit is not None and confirmed_entry is not None
        self.assertEqual(confirmed_exit["vehicle_match_status"], "matched")
        self.assertEqual(confirmed_exit["vehicle_match_method"], "human_confirmed_visual")
        self.assertEqual(confirmed_exit["visit_id"], confirmed_entry["visit_id"])
        cleared_exit = self.store.capture_by_image_file(second_exit_image)
        assert cleared_exit is not None
        self.assertEqual(cleared_exit["vehicle_match_status"], "unmatched")
        self.assertEqual(cleared_exit["vehicle_match_peer_id"], "")

    def test_multi_camera_snapshot_and_dedupe_isolation(self) -> None:
        img1 = image_bytes()
        img2 = image_bytes() + b"\x00"
        self.store.attach_snapshot(img1, camera_id="cam-1")
        self.store.attach_snapshot(img2, camera_id="cam-2")

        cap1, merged1 = self.store.add_plate(
            "ABC1234",
            "1",
            app.now_iso(),
            "entry",
            15,
            camera_id="cam-1",
            camera_name="Entry Gate",
        )
        cap2, merged2 = self.store.add_plate(
            "ABC1234",
            "2",
            app.now_iso(),
            "exit",
            15,
            camera_id="cam-2",
            camera_name="Exit Gate",
        )

        self.assertFalse(merged1)
        self.assertFalse(merged2)
        assert cap1 is not None and cap2 is not None
        self.assertEqual(cap1["camera"], "Entry Gate")
        self.assertEqual(cap2["camera"], "Exit Gate")
        self.assertNotEqual(cap1["image_file"], cap2["image_file"])

    def test_camera_manager_crud_hides_password(self) -> None:
        config_path = Path(self.temp_dir.name) / "cameras.json"
        manager = app.CameraManager(config_path=config_path)
        manager.configs.clear()
        created = manager.upsert_camera(
            {
                "name": "North Gate",
                "url": "192.168.18.21",
                "user": "admin",
                "password": "secret-value",
                "entry_lanes": "1",
                "exit_lanes": "2",
                "enabled": False,
            }
        )
        self.assertNotIn("password", created)
        self.assertTrue(created["has_password"])
        self.assertEqual(created["name"], "North Gate")
        self.assertEqual(
            created["url"],
            "http://192.168.18.21/cgi-bin/eventManager.cgi?action=attach&codes=[All]",
        )

        updated = manager.upsert_camera(
            {
                "name": "North Gate Renamed",
                "url": created["url"],
                "password": "",
                "enabled": False,
            },
            target_id=created["id"],
        )
        self.assertEqual(updated["name"], "North Gate Renamed")
        self.assertTrue(updated["has_password"])
        self.assertEqual(manager.configs[created["id"]]["password"], "secret-value")

        bare_http_host = manager.upsert_camera(
            {"name": "South Gate", "url": "http://192.168.18.22", "enabled": False}
        )
        self.assertEqual(
            bare_http_host["url"],
            "http://192.168.18.22/cgi-bin/eventManager.cgi?action=attach&codes=[All]",
        )
        self.assertEqual(
            app.normalize_camera_url(
                "192.168.18.23/cgi-bin/eventManager.cgi?action=attach&codes=[All]"
            ),
            "http://192.168.18.23/cgi-bin/eventManager.cgi?action=attach&codes=[All]",
        )

        manager.delete_camera(created["id"])
        manager.delete_camera(bare_http_host["id"])
        self.assertEqual(manager.list_cameras(), [])

    def test_two_camera_configs_default_to_entry_then_exit(self) -> None:
        config_path = Path(self.temp_dir.name) / "gate-cameras.json"
        manager = app.CameraManager(config_path=config_path)
        manager._configs_from_list(
            [
                {"id": "entry", "name": "Camera 1", "url": "http://127.0.0.1/1", "enabled": False},
                {"id": "exit", "name": "Camera 2", "url": "http://127.0.0.1/2", "enabled": False},
            ]
        )

        cameras = manager.list_cameras()
        self.assertEqual(cameras[0]["gate_role"], "entry")
        self.assertEqual(cameras[1]["gate_role"], "exit")

    def test_vehicle_zones_are_persisted_per_camera_and_validated(self) -> None:
        config_path = Path(self.temp_dir.name) / "camera-zones.json"
        manager = app.CameraManager(config_path=config_path)
        manager.configs.clear()
        zone = {"x": 0.15, "y": 0.2, "width": 0.6, "height": 0.65}
        entry = manager.upsert_camera(
            {
                "name": "Entry",
                "url": "192.168.18.31",
                "enabled": False,
                "vehicle_zone": zone,
            }
        )
        exit_camera = manager.upsert_camera(
            {
                "name": "Exit",
                "url": "192.168.18.32",
                "enabled": False,
            }
        )

        self.assertEqual(entry["vehicle_zone"], zone)
        self.assertIsNone(exit_camera["vehicle_zone"])
        with self.assertRaisesRegex(ValueError, "fit within"):
            manager.upsert_camera(
                {
                    "name": "Bad zone",
                    "url": "192.168.18.33",
                    "enabled": False,
                    "vehicle_zone": {"x": 0.9, "y": 0.2, "width": 0.3, "height": 0.5},
                }
            )

        reloaded = app.CameraManager(config_path=config_path)
        self.assertEqual(reloaded.get_config(entry["id"])["vehicle_zone"], zone)
        self.assertIsNone(reloaded.get_config(exit_camera["id"])["vehicle_zone"])

    def test_three_frame_ocr_uses_majority_and_reports_disagreement(self) -> None:
        worker = self.worker([])
        vehicle = {
            "box": [20.0, 20.0, 200.0, 85.0],
            "confidence": 0.92,
            "class_id": 2,
            "label": "car",
        }
        worker.vehicle_detector = FakeVehicleDetector([vehicle])
        readings = [
            {"plate_text": "ABC1234", "letters": "ABC", "digits": "1234", "confidence": 0.8, "words": [], "plate_crop": None, "annotated_image": None},
            {"plate_text": "ABC1234", "letters": "ABC", "digits": "1234", "confidence": 0.9, "words": [], "plate_crop": None, "annotated_image": None},
            {"plate_text": "XYZ9876", "letters": "XYZ", "digits": "9876", "confidence": 0.99, "words": [], "plate_crop": None, "annotated_image": None},
        ]
        with patch.dict(
            app.os.environ,
            {
                "PLATE_VISION_ENABLED": "false",
                "VEHICLE_DETECTION_ENABLED": "true",
            },
        ):
            with patch.object(worker, "_read_plate", side_effect=readings):
                result, _ = worker._run_analysis(
                    image_bytes(),
                    extra_images=[image_bytes(), image_bytes()],
                    vehicle_zone={"x": 0.1, "y": 0.1, "width": 0.8, "height": 0.8},
                    detect_vehicles=True,
                )

        self.assertEqual(result["plate_text"], "ABC1234")
        self.assertEqual(result["ocr_consensus"], "confirmed")
        self.assertEqual(result["vehicle_detection_status"], "in_zone")
        self.assertEqual(result["vehicle_motion"], "stationary")
        self.assertIn('"plate": "XYZ9876"', result["ocr_frame_readings"])

        conflict_worker = self.worker([])
        conflict_worker.vehicle_detector = FakeVehicleDetector([vehicle])
        conflict_readings = [
            {"plate_text": "ABC1234", "letters": "ABC", "digits": "1234", "confidence": 0.9, "words": [], "plate_crop": None, "annotated_image": None},
            {"plate_text": "XYZ9876", "letters": "XYZ", "digits": "9876", "confidence": 0.9, "words": [], "plate_crop": None, "annotated_image": None},
            {"plate_text": "", "letters": "", "digits": "", "confidence": None, "words": [], "plate_crop": None, "annotated_image": None},
        ]
        with patch.dict(
            app.os.environ,
            {
                "PLATE_VISION_ENABLED": "false",
                "VEHICLE_DETECTION_ENABLED": "true",
            },
        ):
            with patch.object(conflict_worker, "_read_plate", side_effect=conflict_readings):
                conflict, _ = conflict_worker._run_analysis(
                    image_bytes(),
                    extra_images=[image_bytes(), image_bytes()],
                    vehicle_zone={"x": 0.1, "y": 0.1, "width": 0.8, "height": 0.8},
                    detect_vehicles=True,
                )
        self.assertEqual(conflict["plate_text"], "")
        self.assertEqual(conflict["ocr_consensus"], "conflict")

    def test_zone_rejects_adjacent_lane_and_motion_estimate_tracks_vehicle(self) -> None:
        vehicle = {
            "box": [20.0, 20.0, 80.0, 80.0],
            "confidence": 0.9,
            "class_id": 2,
            "label": "car",
        }
        self.assertFalse(
            detection_is_in_zone(
                vehicle,
                {"x": 0.6, "y": 0.1, "width": 0.3, "height": 0.8},
                220,
                100,
            )
        )
        self.assertEqual(
            estimate_motion(
                [
                    [vehicle],
                    [{**vehicle, "box": [50.0, 20.0, 110.0, 80.0]}],
                ]
            ),
            "right",
        )

        worker = self.worker([])
        worker.vehicle_detector = FakeVehicleDetector([vehicle])
        with patch.dict(
            app.os.environ,
            {
                "PLATE_VISION_ENABLED": "false",
                "VEHICLE_DETECTION_ENABLED": "true",
            },
        ):
            with patch.object(worker, "_read_plate") as read_plate:
                result, _ = worker._run_analysis(
                    image_bytes(),
                    vehicle_zone={"x": 0.6, "y": 0.1, "width": 0.3, "height": 0.8},
                    detect_vehicles=True,
                )

        read_plate.assert_not_called()
        self.assertEqual(result["ocr_consensus"], "not_in_zone")
        self.assertEqual(result["vehicle_detection_status"], "outside_zone")

    def test_vehicle_crop_ocr_coordinates_map_back_to_full_frame(self) -> None:
        worker = self.worker(
            [text_box(15, 15, 80, 45, "ABC1234", 0.98)]
        )
        worker.vehicle_detector = FakeVehicleDetector(
            [
                {
                    "box": [50.0, 10.0, 170.0, 85.0],
                    "confidence": 0.9,
                    "class_id": 2,
                    "label": "car",
                }
            ]
        )
        with patch.dict(
            app.os.environ,
            {
                "PLATE_VISION_ENABLED": "false",
                "VEHICLE_DETECTION_ENABLED": "true",
            },
        ):
            result, _ = worker._run_analysis(
                image_bytes(),
                detect_vehicles=True,
            )

        self.assertEqual(result["plate_text"], "ABC1234")
        self.assertEqual(result["words"][0]["box"][0], 55)
        self.assertIsNotNone(result["plate_crop"])
        self.assertIsNotNone(result["annotated_image"])

    def test_ethiopian_plate_parser_covers_supported_regional_and_new_formats(self) -> None:
        from ethiopian_plates import normalize_amharic_region, parse_ethiopian_plate

        cases = [
            ("ORA70124A", "A70124AA", "regional_standard", "AA"),
            ("6AB23250A0", "B23250AA", "regional_standard", "AA"),
            ("京A86880A", "A86880AA", "regional_standard", "AA"),
            ("HB20367AA", "B20367AA", "regional_standard", "AA"),
            ("AB659491", "B65949AA", "regional_standard", "AA"),
            ("AAL8743", "AAL8743", "new_unified", "ET"),
            ("ETHAAL8743", "AAL8743", "new_unified", "ET"),
            ("ABC123", "ABC123", "new_motorcycle", "ET"),
            ("A12345OR", "A12345OR", "regional_standard", "OR"),
            ("A12345RO", "A12345OR", "regional_standard", "OR"),
            ("A12345ኦሮ", "A12345OR", "regional_standard", "OR"),
            ("A123456AM", "A123456AM", "regional_standard", "AM"),
            ("A12345SD", "A12345SD", "regional_standard", "SD"),
            ("A12345SW", "A12345SW", "regional_standard", "SW"),
            ("A12345CN", "A12345CN", "regional_standard", "CN"),
            ("A12345SE", "A12345SE", "regional_standard", "SE"),
        ]
        for raw, expected_plate, expected_fmt, expected_reg in cases:
            with self.subTest(raw=raw):
                parsed = parse_ethiopian_plate(raw)
                self.assertEqual(parsed["canonical_plate"], expected_plate)
                self.assertEqual(parsed["format_version"], expected_fmt)
                self.assertEqual(parsed["region_code"], expected_reg)
                self.assertTrue(parsed["is_valid_ethiopian"])

        self.assertEqual(normalize_amharic_region("ኦሮ"), "OR")
        for raw in ("OB20367OR", "0B20367OR"):
            with self.subTest(uncertain_category=raw):
                parsed = parse_ethiopian_plate(raw)
                self.assertEqual(parsed["canonical_plate"], "B20367OR")
                self.assertEqual(parsed["category_code"], "2")
                self.assertEqual(parsed["category_name"], "Private")
        for unsupported in ("AB12345", "CD04001", "AA12345", "PARKING123", "9AAAAC78499"):
            with self.subTest(unsupported=unsupported):
                parsed = parse_ethiopian_plate(unsupported)
                self.assertFalse(parsed["is_valid_ethiopian"])

    def test_qwen_structured_ethiopian_metadata_and_cjk_strip(self) -> None:
        worker = self.worker([])
        payload = {
            "message": {
                "content": json.dumps(
                    {
                        "plate_text": "京B23250AA",
                        "category_code": "3",
                        "region_code": "AA",
                        "prefix_letter": "B",
                        "digits": "23250",
                        "format_version": "regional_standard",
                        "color": "white/green",
                    }
                )
            }
        }
        with patch("app.requests.post", return_value=FakeOllamaResponse(payload)):
            result = worker._read_with_qwen(b"plate crop", is_crop=True)

        self.assertEqual(result["qwen_text"], "B23250AA")
        self.assertEqual(result["qwen_letters"], "BAA")
        self.assertEqual(result["qwen_digits"], "23250")
        self.assertEqual(result["eth_meta"]["category_code"], "3")
        self.assertEqual(result["eth_meta"]["category_name"], "Commercial / Business")
        self.assertEqual(result["eth_meta"]["region_name"], "Addis Ababa")
        self.assertEqual(result["eth_meta"]["color"], "white/green")

    def test_camera_live_video_url_builders_and_get_config(self) -> None:
        url = "http://192.168.18.15/cgi-bin/eventManager.cgi?action=attach&codes=[All]&channel=2"
        self.assertEqual(app.camera_channel(url), "2")
        self.assertEqual(
            app.camera_mjpg_url(url, subtype="1"),
            "http://192.168.18.15/cgi-bin/mjpg/video.cgi?channel=2&subtype=1",
        )
        self.assertEqual(
            app.camera_mjpg_url(url, subtype="0"),
            "http://192.168.18.15/cgi-bin/mjpg/video.cgi?channel=2&subtype=0",
        )
        self.assertEqual(
            app.camera_snapshot_url(url),
            "http://192.168.18.15/cgi-bin/snapshot.cgi?channel=2",
        )

        config_path = Path(self.temp_dir.name) / "cameras_live.json"
        manager = app.CameraManager(config_path=config_path)
        manager.configs.clear()
        created = manager.upsert_camera(
            {"name": "RTSP Cam", "url": "rtsp://192.168.18.50:554/stream1", "enabled": False}
        )
        cfg = manager.get_config(created["id"])
        self.assertIsNotNone(cfg)
        assert cfg is not None
        self.assertEqual(cfg["url"], "rtsp://192.168.18.50:554/stream1")

    def test_rejects_invalid_top_level_ollama_response(self) -> None:
        worker = self.worker([])
        with patch("app.requests.post", return_value=FakeOllamaResponse([])):
            with self.assertRaisesRegex(ValueError, "invalid response"):
                worker._read_with_qwen(b"plate crop")

    def test_persists_ocr_breakdown_crop_and_marked_image(self) -> None:
        binary = image_bytes()
        result = self.worker([text_box(20, 30, 120, 65, "ABC1234", 0.97)])._read_plate(binary)
        _, pending = self.store.attach_snapshot(binary)
        self.assertTrue(pending)

        capture, merged = self.store.add_plate(
            "ABC1234",
            "1",
            app.now_iso(),
            "entry",
            15,
        )

        self.assertIsNotNone(capture)
        self.assertFalse(merged)
        assert capture is not None
        self.assertTrue(self.store.update_ocr_result(capture["image_file"], result))

        saved = self.store.captures[0]
        self.assertEqual(saved["ocr_match"], "match")
        self.assertEqual(saved["ocr_letters"], "ABC")
        self.assertEqual(saved["ocr_digits"], "1234")
        self.assertEqual(len(json.loads(saved["ocr_words"])), 1)
        self.assertTrue((app.IMAGES_DIR / saved["plate_crop_file"]).is_file())
        self.assertTrue((app.IMAGES_DIR / saved["annotated_file"]).is_file())


if __name__ == "__main__":
    unittest.main()
