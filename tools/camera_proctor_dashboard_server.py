from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO

from mediapipe_head_pose_proctor import (
    SUSPICIOUS_STATES,
    classify_state,
    estimate_head_pose,
    pose_person_visible,
)


ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_DIR = ROOT / "dashboard"
EVIDENCE_DIR = DASHBOARD_DIR / "evidence"
DEFAULT_MODEL = ROOT / "runs" / "detect" / "proctor_ready_yolo11s_640" / "weights" / "best.pt"
LATEST_TRAINED_MODEL = ROOT / "runs" / "detect" / "proctor_plus_data2_960" / "weights" / "best.pt"

FORBIDDEN_CLASSES = {"book", "earphone", "headphones", "laptop", "phone", "smartwatch", "extra_person"}
EAR_CLASSES = {"earphone", "headphones"}
DEFAULT_HEAD_WARNING_SECONDS = {
    "looking_left": 5.0,
    "looking_right": 5.0,
    "looking_down": 4.0,
    "turned_away_or_back": 3.0,
    "no_person_or_camera_blocked": 2.5,
}


def resolve_default_model() -> Path:
    if LATEST_TRAINED_MODEL.exists():
        return LATEST_TRAINED_MODEL
    if DEFAULT_MODEL.exists():
        return DEFAULT_MODEL

    candidates = sorted(
        (ROOT / "runs" / "detect").glob("*/weights/best.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]
    return LATEST_TRAINED_MODEL


class CameraProctor:
    def __init__(
        self,
        model_path: Path,
        camera_index: int = 0,
        yolo_conf: float = 0.15,
        imgsz: int = 640,
        device: str = "0",
        half: bool = True,
        ear_crop_enabled: bool = True,
        ear_crop_conf: float = 0.10,
        ear_crop_imgsz: int = 416,
        yolo_interval: float = 1.2,
        ear_crop_interval: float = 2.5,
        head_warning_seconds_by_state: dict[str, float] | None = None,
        head_state_confirm_seconds: float = 1.0,
        head_reset_grace_seconds: float = 0.8,
        head_realert_seconds: float = 10.0,
        yaw_threshold: float = 30.0,
        down_pitch_threshold: float = 22.0,
    ) -> None:
        self.model_path = model_path
        self.camera_index = camera_index
        self.yolo_conf = yolo_conf
        self.imgsz = imgsz
        self.device = device
        self.half = half and device.lower() != "cpu"
        self.ear_crop_enabled = ear_crop_enabled
        self.ear_crop_conf = ear_crop_conf
        self.ear_crop_imgsz = ear_crop_imgsz
        self.yolo_interval = yolo_interval
        self.ear_crop_interval = ear_crop_interval
        self.head_warning_seconds_by_state = dict(DEFAULT_HEAD_WARNING_SECONDS)
        if head_warning_seconds_by_state:
            self.head_warning_seconds_by_state.update(head_warning_seconds_by_state)
        self.head_state_confirm_seconds = head_state_confirm_seconds
        self.head_reset_grace_seconds = head_reset_grace_seconds
        self.head_realert_seconds = head_realert_seconds
        self.yaw_threshold = yaw_threshold
        self.down_pitch_threshold = down_pitch_threshold
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.running = False
        self.paused = False
        self.capture: cv2.VideoCapture | None = None
        self.model: YOLO | None = None
        self.latest_jpeg: bytes | None = None
        self.events: list[dict] = []
        self.last_alert_by_type: dict[str, float] = {}
        self.started_at: float | None = None
        self.status_note = "Chua bat dau thi."
        self.head_state = "idle"
        self.warning_limit = 3
        self.last_detections: list[dict] = []
        self.last_yolo_at: float | None = None
        self.face_count = 0
        self.head_hold_seconds = 0.0
        self.head_required_seconds = 0.0

    def start(self) -> None:
        with self.lock:
            if self.running:
                return
            self.running = True
            self.paused = False
            self.latest_jpeg = None
            self.events = []
            self.last_alert_by_type = {}
            self.started_at = time.time()
            self.status_note = "Dang mo camera va nap model."
            self.head_state = "starting"
            self.last_detections = []
            self.last_yolo_at = None
            self.head_hold_seconds = 0.0
            self.head_required_seconds = 0.0

        if self.model is None:
            self.model = YOLO(str(self.model_path))
            if self.device.lower() != "cpu":
                self.model.to(self._torch_device())

        self.thread = threading.Thread(target=self._run, name="camera-proctor", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        with self.lock:
            self.running = False
            self.paused = False
            self.status_note = "Da ket thuc phien thi."
            self.head_state = "ended"

        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2)
        self.thread = None

        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def manual_pause(self) -> None:
        self._add_event("manual_pause", "Giam thi vien tam dung thu cong.", "danger", None)
        with self.lock:
            self.paused = True
            self.status_note = "Giam thi vien da tam dung phien thi."

    def snapshot_status(self) -> dict:
        with self.lock:
            elapsed = 0 if self.started_at is None else int(time.time() - self.started_at)
            if not self.running:
                exam_state = "ended" if self.head_state == "ended" else "idle"
            elif self.paused:
                exam_state = "paused"
            else:
                exam_state = "running"
            return {
                "exam_state": exam_state,
                "status_note": self.status_note,
                "warning_count": len(self.events),
                "warning_limit": self.warning_limit,
                "elapsed_seconds": elapsed,
                "head_state": self.head_state,
                "events": list(self.events),
                "last_detections": list(self.last_detections),
                "last_yolo_at": self.last_yolo_at,
                "model_path": str(self.model_path),
                "device": self.device,
                "half": self.half,
                "face_count": self.face_count,
                "ear_crop_enabled": self.ear_crop_enabled,
                "head_hold_seconds": round(self.head_hold_seconds, 1),
                "head_required_seconds": round(self.head_required_seconds, 1),
                "head_warning_seconds_by_state": dict(self.head_warning_seconds_by_state),
                "yaw_threshold": self.yaw_threshold,
                "down_pitch_threshold": self.down_pitch_threshold,
            }

    def _open_capture(self) -> cv2.VideoCapture:
        capture = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not capture.isOpened():
            capture = cv2.VideoCapture(self.camera_index)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return capture

    def _run(self) -> None:
        EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
        self.capture = self._open_capture()
        if not self.capture.isOpened():
            self._add_event("camera_error", "Khong mo duoc camera.", "danger", None)
            with self.lock:
                self.running = False
                self.status_note = "Khong mo duoc camera."
            return

        mp_face_mesh = mp.solutions.face_mesh
        mp_pose = mp.solutions.pose

        raw_state = "initial"
        raw_state_started = time.monotonic()
        display_state = "initial"
        suspicious_candidate: str | None = None
        suspicious_started = 0.0
        last_suspicious_seen = 0.0
        last_head_alert_at = 0.0
        last_yolo_at = 0.0
        last_ear_crop_at = 0.0
        calibration_started = time.monotonic()
        calibration_samples: list[tuple[float, float]] = []
        calibration_done = False
        yaw_offset = 0.0
        pitch_offset = 0.0

        with mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=3,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as face_mesh, mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose:
            while True:
                with self.lock:
                    should_run = self.running
                    is_paused = self.paused
                if not should_run:
                    break

                ok, frame = self.capture.read()
                if not ok:
                    self._add_event("camera_error", "Mat tin hieu camera.", "danger", None)
                    time.sleep(0.3)
                    continue

                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                face_results = face_mesh.process(rgb)
                pose_results = pose.process(rgb)
                rgb.flags.writeable = True

                face_landmarks = face_results.multi_face_landmarks or []
                face_count = len(face_landmarks)
                face_detected = face_count > 0
                pose_detected = pose_person_visible(pose_results)
                yaw = pitch = roll = None
                ear_regions: list[dict] = []
                if face_detected:
                    estimated = estimate_head_pose(face_landmarks[0], width, height)
                    if estimated:
                        yaw, pitch, roll = estimated
                    ear_regions = self._ear_crop_regions(face_landmarks[0], width, height)

                now = time.monotonic()
                if not calibration_done:
                    if face_detected and yaw is not None and pitch is not None:
                        calibration_samples.append((-yaw, -pitch))
                    if now - calibration_started >= 2.0:
                        if calibration_samples:
                            samples = np.array(calibration_samples, dtype=np.float64)
                            yaw_offset = float(np.median(samples[:, 0]))
                            pitch_offset = float(np.median(samples[:, 1]))
                        calibration_done = True
                    measured_state = "calibrating"
                else:
                    measured_state = classify_state(
                        face_detected=face_detected,
                        pose_detected=pose_detected,
                        yaw=yaw,
                        pitch=pitch,
                        yaw_threshold=self.yaw_threshold,
                        down_pitch_threshold=self.down_pitch_threshold,
                        swap_yaw=True,
                        invert_pitch=True,
                        down_pitch_sign=-1,
                        yaw_offset=yaw_offset,
                        pitch_offset=pitch_offset,
                    )

                if measured_state != raw_state:
                    raw_state = measured_state
                    raw_state_started = now

                if measured_state != display_state and now - raw_state_started >= self.head_state_confirm_seconds:
                    display_state = measured_state

                if measured_state in SUSPICIOUS_STATES:
                    if suspicious_candidate != measured_state:
                        suspicious_candidate = measured_state
                        suspicious_started = now
                        last_head_alert_at = 0.0
                    last_suspicious_seen = now
                elif suspicious_candidate and now - last_suspicious_seen > self.head_reset_grace_seconds:
                    suspicious_candidate = None
                    suspicious_started = 0.0
                    last_head_alert_at = 0.0

                hold_seconds = 0.0 if suspicious_candidate is None else now - suspicious_started
                required_seconds = self._head_required_seconds(suspicious_candidate)

                with self.lock:
                    self.head_state = display_state
                    self.face_count = face_count
                    self.head_hold_seconds = hold_seconds
                    self.head_required_seconds = required_seconds
                    if not self.paused:
                        self.status_note = "Dang theo doi MediaPipe va YOLO theo thoi gian thuc."

                if (
                    not is_paused
                    and suspicious_candidate is not None
                    and hold_seconds >= required_seconds
                    and (last_head_alert_at == 0.0 or now - last_head_alert_at >= self.head_realert_seconds)
                ):
                    reason = self._head_reason(suspicious_candidate)
                    self._add_event(suspicious_candidate, reason, "warning", frame)
                    last_head_alert_at = now

                if not is_paused and self.model is not None and now - last_yolo_at >= self.yolo_interval:
                    last_yolo_at = now
                    should_scan_ear_crop = self.ear_crop_enabled and now - last_ear_crop_at >= self.ear_crop_interval
                    if should_scan_ear_crop:
                        last_ear_crop_at = now
                    frame = self._detect_forbidden_objects(
                        frame,
                        face_count,
                        ear_regions if should_scan_ear_crop else [],
                    )

                self._draw_overlay(frame, display_state, yaw, pitch, roll, hold_seconds, required_seconds)
                ok_encode, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok_encode:
                    with self.lock:
                        self.latest_jpeg = buffer.tobytes()

        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def _detect_forbidden_objects(self, frame: np.ndarray, face_count: int, ear_regions: list[dict]) -> np.ndarray:
        assert self.model is not None
        results = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.yolo_conf,
            device=self.device,
            half=self.half,
            verbose=False,
        )
        result = results[0]
        names = result.names
        boxes = result.boxes
        if boxes is None:
            with self.lock:
                self.last_detections = []
                self.last_yolo_at = time.time()
            return frame

        raw_detections: list[dict] = []
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = str(names.get(cls_id, cls_id))

            x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
            raw_detections.append(
                {
                    "class": class_name,
                    "conf": conf,
                    "bbox": [x1, y1, x2, y2],
                    "source": "full_frame",
                }
            )

        if self.ear_crop_enabled and ear_regions:
            raw_detections.extend(self._detect_ear_crops(frame, ear_regions))

        raw_detections = self._deduplicate_detections(raw_detections)
        detections: list[dict] = []
        student_boxes = [item["bbox"] for item in raw_detections if item["class"] == "student"]
        for raw in raw_detections:
            class_name = str(raw["class"])
            conf = float(raw["conf"])
            x1, y1, x2, y2 = raw["bbox"]
            source = str(raw.get("source", "full_frame"))

            if class_name == "extra_person" and self._should_ignore_extra_person(raw, frame.shape, face_count, student_boxes):
                continue

            alert_threshold = self._alert_threshold(class_name, source)
            forbidden = class_name in FORBIDDEN_CLASSES
            should_alert = forbidden and conf >= alert_threshold
            if source == "ear_crop" and not should_alert:
                continue
            detections.append(
                {
                    "class": class_name,
                    "conf": round(conf, 3),
                    "forbidden": should_alert,
                    "bbox": [x1, y1, x2, y2],
                    "source": source,
                }
            )

            color = (0, 0, 255) if should_alert else (255, 180, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"{class_name} {conf:.2f}" if source == "full_frame" else f"{class_name} ear {conf:.2f}",
                (x1, max(24, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
            )
            if should_alert:
                reason = f"Phat hien {class_name} trong khung hinh, do tin cay {conf:.2f}."
                level = "danger" if class_name in {"phone", "smartwatch", "extra_person"} else "warning"
                self._add_event(class_name, reason, level, frame)

        detections.sort(key=lambda item: item["conf"], reverse=True)
        with self.lock:
            self.last_detections = detections[:8]
            self.last_yolo_at = time.time()
        return frame

    @staticmethod
    def _alert_threshold(class_name: str, source: str = "full_frame") -> float:
        if class_name == "extra_person":
            return 0.55
        if class_name in {"phone", "smartwatch"}:
            return 0.18
        if class_name in EAR_CLASSES:
            if source == "ear_crop":
                return 0.18
            return 0.20
        return 0.24

    def _detect_ear_crops(self, frame: np.ndarray, ear_regions: list[dict]) -> list[dict]:
        assert self.model is not None
        detections: list[dict] = []
        for region in ear_regions:
            x1, y1, x2, y2 = region["bbox"]
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            results = self.model.predict(
                crop,
                imgsz=self.ear_crop_imgsz,
                conf=self.ear_crop_conf,
                device=self.device,
                half=self.half,
                verbose=False,
            )
            result = results[0]
            names = result.names
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0])
                class_name = str(names.get(cls_id, cls_id))
                if class_name not in EAR_CLASSES:
                    continue
                conf = float(box.conf[0])
                bx1, by1, bx2, by2 = [int(value) for value in box.xyxy[0].tolist()]
                detections.append(
                    {
                        "class": class_name,
                        "conf": conf,
                        "bbox": [x1 + bx1, y1 + by1, x1 + bx2, y1 + by2],
                        "source": "ear_crop",
                        "region": region["name"],
                    }
                )
        return detections

    @staticmethod
    def _ear_crop_regions(face_landmarks, frame_width: int, frame_height: int) -> list[dict]:
        points = face_landmarks.landmark
        xs = np.array([point.x for point in points], dtype=np.float64) * frame_width
        ys = np.array([point.y for point in points], dtype=np.float64) * frame_height
        x_min = float(np.clip(xs.min(), 0, frame_width - 1))
        x_max = float(np.clip(xs.max(), 0, frame_width - 1))
        y_min = float(np.clip(ys.min(), 0, frame_height - 1))
        y_max = float(np.clip(ys.max(), 0, frame_height - 1))
        face_width = max(40.0, x_max - x_min)
        face_height = max(40.0, y_max - y_min)

        top = int(max(0, y_min - 0.12 * face_height))
        bottom = int(min(frame_height, y_min + 0.90 * face_height))
        regions = [
            {
                "name": "left_ear",
                "bbox": [
                    int(max(0, x_min - 0.65 * face_width)),
                    top,
                    int(min(frame_width, x_min + 0.25 * face_width)),
                    bottom,
                ],
            },
            {
                "name": "right_ear",
                "bbox": [
                    int(max(0, x_max - 0.25 * face_width)),
                    top,
                    int(min(frame_width, x_max + 0.65 * face_width)),
                    bottom,
                ],
            },
        ]
        return [region for region in regions if region["bbox"][2] - region["bbox"][0] >= 40 and region["bbox"][3] - region["bbox"][1] >= 40]

    @staticmethod
    def _box_iou(box_a: list[int], box_b: list[int]) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        intersection = inter_w * inter_h
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - intersection
        return 0.0 if union <= 0 else intersection / union

    def _torch_device(self) -> str:
        return f"cuda:{self.device}" if self.device.isdigit() else self.device

    def _head_required_seconds(self, state_name: str | None) -> float:
        if not state_name:
            return 0.0
        return self.head_warning_seconds_by_state.get(state_name, 5.0)

    def _deduplicate_detections(self, detections: list[dict]) -> list[dict]:
        selected: list[dict] = []
        for detection in sorted(detections, key=lambda item: float(item["conf"]), reverse=True):
            duplicate = False
            for kept in selected:
                same_class = detection["class"] == kept["class"]
                same_ear_family = detection["class"] in EAR_CLASSES and kept["class"] in EAR_CLASSES
                if (same_class or same_ear_family) and self._box_iou(detection["bbox"], kept["bbox"]) >= 0.50:
                    duplicate = True
                    break
            if not duplicate:
                selected.append(detection)
        return selected

    def _should_ignore_extra_person(
        self,
        detection: dict,
        frame_shape: tuple[int, ...],
        face_count: int,
        student_boxes: list[list[int]],
    ) -> bool:
        x1, y1, x2, y2 = detection["bbox"]
        conf = float(detection["conf"])
        height, width = frame_shape[:2]
        box_width = max(0, x2 - x1)
        box_height = max(0, y2 - y1)
        area_ratio = (box_width * box_height) / max(1, width * height)
        center_x = ((x1 + x2) / 2) / max(1, width)
        center_y = ((y1 + y2) / 2) / max(1, height)
        bottom_ratio = y2 / max(1, height)

        overlaps_student = any(self._box_iou(detection["bbox"], student_box) >= 0.45 for student_box in student_boxes)
        if overlaps_student:
            return True

        centered_on_exam_taker = 0.25 <= center_x <= 0.75 and 0.25 <= center_y <= 0.85
        large_primary_person_box = area_ratio >= 0.22 and bottom_ratio >= 0.70
        low_conf_primary_person_box = conf < 0.45 and area_ratio >= 0.15
        return face_count <= 1 and centered_on_exam_taker and (large_primary_person_box or low_conf_primary_person_box)

    def _add_event(self, event_type: str, reason: str, level: str, frame: np.ndarray | None) -> None:
        now = time.time()
        cooldown_key = event_type
        last_alert = self.last_alert_by_type.get(cooldown_key, 0)
        if now - last_alert < 6.0:
            return
        self.last_alert_by_type[cooldown_key] = now

        image_url = ""
        if frame is not None:
            filename = f"event_{time.strftime('%Y%m%d_%H%M%S')}_{event_type}.jpg"
            path = EVIDENCE_DIR / filename
            cv2.imwrite(str(path), frame)
            image_url = f"/evidence/{filename}"

        event = {
            "id": int(now * 1000),
            "time": time.strftime("%H:%M:%S"),
            "type": event_type,
            "reason": reason,
            "level": level,
            "image_url": image_url,
        }

        with self.lock:
            self.events.append(event)
            if len(self.events) > self.warning_limit:
                self.paused = True
                self.status_note = "Vuot qua 3 lan canh bao. Bai thi da tam dung."

    @staticmethod
    def _head_reason(state_name: str) -> str:
        return {
            "looking_left": "Nguoi thi quay mat sang trai qua nguong cho phep.",
            "looking_right": "Nguoi thi quay mat sang phai qua nguong cho phep.",
            "looking_down": "Nguoi thi cui mat xuong qua nguong cho phep.",
            "turned_away_or_back": "Nguoi thi quay mat ra khoi camera hoac quay lung.",
            "no_person_or_camera_blocked": "Khong thay nguoi thi, camera co the bi che.",
        }.get(state_name, f"Trang thai bat thuong: {state_name}.")

    def _draw_overlay(
        self,
        frame: np.ndarray,
        state_name: str,
        yaw: float | None,
        pitch: float | None,
        roll: float | None,
        head_hold_seconds: float,
        head_required_seconds: float,
    ) -> None:
        with self.lock:
            warning_count = len(self.events)
            paused = self.paused
        color = (0, 0, 255) if paused or state_name in SUSPICIOUS_STATES else (0, 180, 0)
        cv2.rectangle(frame, (10, 10), (820, 112), (18, 24, 38), -1)
        cv2.putText(frame, f"State: {state_name}", (26, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(
            frame,
            f"Warnings: {warning_count}/3{' - PAUSED' if paused else ''}",
            (26, 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )
        yaw_text = "NA" if yaw is None else f"{yaw:.1f}"
        pitch_text = "NA" if pitch is None else f"{pitch:.1f}"
        roll_text = "NA" if roll is None else f"{roll:.1f}"
        cv2.putText(
            frame,
            f"yaw={yaw_text} pitch={pitch_text} roll={roll_text}",
            (330, 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            f"hold={head_hold_seconds:.1f}/{head_required_seconds:.1f}s",
            (330, 104),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
        )


def json_response(handler: BaseHTTPRequestHandler, payload: dict, status: int = 200) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


class DashboardHandler(BaseHTTPRequestHandler):
    engine: CameraProctor

    def log_message(self, format: str, *args) -> None:
        return

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/status":
            json_response(self, self.engine.snapshot_status())
            return
        if path == "/video_feed":
            self._stream_video()
            return
        self._serve_static(path)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/start":
            self.engine.start()
            json_response(self, {"ok": True, **self.engine.snapshot_status()})
            return
        if path == "/api/stop":
            self.engine.stop()
            json_response(self, {"ok": True, **self.engine.snapshot_status()})
            return
        if path == "/api/manual_pause":
            self.engine.manual_pause()
            json_response(self, {"ok": True, **self.engine.snapshot_status()})
            return
        json_response(self, {"ok": False, "error": "Unknown endpoint"}, HTTPStatus.NOT_FOUND)

    def _serve_static(self, path: str) -> None:
        if path == "/":
            file_path = DASHBOARD_DIR / "index.html"
        else:
            safe_path = path.lstrip("/").replace("\\", "/")
            file_path = DASHBOARD_DIR / safe_path

        try:
            file_path = file_path.resolve()
            file_path.relative_to(DASHBOARD_DIR.resolve())
        except ValueError:
            self.send_error(HTTPStatus.FORBIDDEN)
            return

        if not file_path.exists() or not file_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        content_type = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
        body = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _stream_video(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()

        while True:
            with self.engine.lock:
                frame = self.engine.latest_jpeg
                running = self.engine.running
            if frame is None:
                if not running:
                    time.sleep(0.2)
                    continue
                time.sleep(0.05)
                continue
            try:
                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii"))
                self.wfile.write(frame)
                self.wfile.write(b"\r\n")
                time.sleep(0.08)
            except (BrokenPipeError, ConnectionResetError):
                break


def main() -> None:
    parser = argparse.ArgumentParser(description="Realtime camera proctor dashboard server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5501)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", type=Path, default=resolve_default_model())
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--no-half", action="store_true")
    parser.add_argument("--disable-ear-crop", action="store_true")
    parser.add_argument("--ear-conf", type=float, default=0.10)
    parser.add_argument("--ear-imgsz", type=int, default=416)
    parser.add_argument("--yolo-interval", type=float, default=1.2)
    parser.add_argument("--ear-interval", type=float, default=2.5)
    parser.add_argument("--left-right-seconds", type=float, default=5.0)
    parser.add_argument("--down-seconds", type=float, default=4.0)
    parser.add_argument("--away-seconds", type=float, default=3.0)
    parser.add_argument("--missing-seconds", type=float, default=2.5)
    parser.add_argument("--head-confirm-seconds", type=float, default=1.0)
    parser.add_argument("--head-reset-grace-seconds", type=float, default=0.8)
    parser.add_argument("--head-realert-seconds", type=float, default=10.0)
    parser.add_argument("--yaw-threshold", type=float, default=30.0)
    parser.add_argument("--down-pitch-threshold", type=float, default=22.0)
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(f"Model not found: {args.model}")

    DashboardHandler.engine = CameraProctor(
        model_path=args.model,
        camera_index=args.camera,
        yolo_conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        half=not args.no_half,
        ear_crop_enabled=not args.disable_ear_crop,
        ear_crop_conf=args.ear_conf,
        ear_crop_imgsz=args.ear_imgsz,
        yolo_interval=args.yolo_interval,
        ear_crop_interval=args.ear_interval,
        head_warning_seconds_by_state={
            "looking_left": args.left_right_seconds,
            "looking_right": args.left_right_seconds,
            "looking_down": args.down_seconds,
            "turned_away_or_back": args.away_seconds,
            "no_person_or_camera_blocked": args.missing_seconds,
        },
        head_state_confirm_seconds=args.head_confirm_seconds,
        head_reset_grace_seconds=args.head_reset_grace_seconds,
        head_realert_seconds=args.head_realert_seconds,
        yaw_threshold=args.yaw_threshold,
        down_pitch_threshold=args.down_pitch_threshold,
    )
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"Dashboard: http://{args.host}:{args.port}/")
    print(f"Model: {args.model}")
    print(f"YOLO conf: {args.conf}, imgsz: {args.imgsz}, device: {args.device}, half: {not args.no_half}")
    print(f"Ear crop: {not args.disable_ear_crop}, conf: {args.ear_conf}, imgsz: {args.ear_imgsz}")
    print(f"Intervals: YOLO {args.yolo_interval}s, ear crop {args.ear_interval}s")
    print(
        "Head warning: "
        f"left/right {args.left_right_seconds}s, down {args.down_seconds}s, "
        f"away {args.away_seconds}s, missing {args.missing_seconds}s"
    )
    print(
        f"Head stability: confirm {args.head_confirm_seconds}s, "
        f"reset grace {args.head_reset_grace_seconds}s, realert {args.head_realert_seconds}s"
    )
    print(f"Head thresholds: yaw {args.yaw_threshold}, down pitch {args.down_pitch_threshold}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        DashboardHandler.engine.stop()
        server.server_close()


if __name__ == "__main__":
    main()
