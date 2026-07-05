from __future__ import annotations

import argparse
import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


FACE_POINTS = {
    "nose": 1,
    "chin": 152,
    "left_eye": 33,
    "right_eye": 263,
    "left_mouth": 61,
    "right_mouth": 291,
}

MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),        # nose
        (0.0, -63.0, -12.0),    # chin
        (-43.0, 32.0, -26.0),   # left eye
        (43.0, 32.0, -26.0),    # right eye
        (-28.0, -28.0, -24.0),  # left mouth
        (28.0, -28.0, -24.0),   # right mouth
    ],
    dtype=np.float64,
)


SUSPICIOUS_STATES = {
    "looking_left",
    "looking_right",
    "looking_down",
    "turned_away_or_back",
    "no_person_or_camera_blocked",
}


@dataclass
class PoseState:
    state: str
    yaw: float | None
    pitch: float | None
    roll: float | None
    alert: bool
    duration: float
    face_detected: bool
    pose_detected: bool


def rotation_matrix_to_euler_angles(rotation_matrix: np.ndarray) -> tuple[float, float, float]:
    sy = math.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
        yaw = math.atan2(-rotation_matrix[2, 0], sy)
        roll = math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
    else:
        pitch = math.atan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
        yaw = math.atan2(-rotation_matrix[2, 0], sy)
        roll = 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def estimate_head_pose(face_landmarks, frame_width: int, frame_height: int) -> tuple[float, float, float] | None:
    image_points = []
    for key in ("nose", "chin", "left_eye", "right_eye", "left_mouth", "right_mouth"):
        landmark = face_landmarks.landmark[FACE_POINTS[key]]
        image_points.append((landmark.x * frame_width, landmark.y * frame_height))
    image_points = np.array(image_points, dtype=np.float64)

    focal_length = frame_width
    center = (frame_width / 2, frame_height / 2)
    camera_matrix = np.array(
        [
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rotation_vector, _ = cv2.solvePnP(
        MODEL_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    return rotation_matrix_to_euler_angles(rotation_matrix)


def pose_person_visible(pose_results, min_visibility: float = 0.45) -> bool:
    if not pose_results.pose_landmarks:
        return False
    landmarks = pose_results.pose_landmarks.landmark
    mp_pose = mp.solutions.pose
    important = [
        mp_pose.PoseLandmark.LEFT_SHOULDER,
        mp_pose.PoseLandmark.RIGHT_SHOULDER,
        mp_pose.PoseLandmark.LEFT_HIP,
        mp_pose.PoseLandmark.RIGHT_HIP,
    ]
    visible = [landmarks[item.value].visibility >= min_visibility for item in important]
    return sum(visible) >= 2


def classify_state(
    face_detected: bool,
    pose_detected: bool,
    yaw: float | None,
    pitch: float | None,
    yaw_threshold: float,
    down_pitch_threshold: float,
    swap_yaw: bool,
    invert_pitch: bool,
    down_pitch_sign: int,
    yaw_offset: float,
    pitch_offset: float,
) -> str:
    if not face_detected:
        return "turned_away_or_back" if pose_detected else "no_person_or_camera_blocked"

    if yaw is None or pitch is None:
        return "face_uncertain"

    yaw_value = (-yaw if swap_yaw else yaw) - yaw_offset
    pitch_value = (-pitch if invert_pitch else pitch) - pitch_offset

    if yaw_value <= -yaw_threshold:
        return "looking_left"
    if yaw_value >= yaw_threshold:
        return "looking_right"
    if pitch_value * down_pitch_sign >= down_pitch_threshold:
        return "looking_down"
    return "normal"


def draw_status(frame: np.ndarray, state: PoseState) -> None:
    color = (0, 0, 255) if state.alert else (0, 180, 0)
    cv2.rectangle(frame, (10, 10), (610, 120), (0, 0, 0), -1)
    cv2.putText(frame, f"State: {state.state}", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    yaw = "NA" if state.yaw is None else f"{state.yaw:.1f}"
    pitch = "NA" if state.pitch is None else f"{state.pitch:.1f}"
    roll = "NA" if state.roll is None else f"{state.roll:.1f}"
    cv2.putText(frame, f"yaw={yaw} pitch={pitch} roll={roll}", (24, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(frame, f"duration={state.duration:.1f}s alert={state.alert}", (24, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)


def open_capture(camera: int | None, video: str | None) -> cv2.VideoCapture:
    if video:
        return cv2.VideoCapture(video)
    return cv2.VideoCapture(camera if camera is not None else 0)


def main() -> None:
    parser = argparse.ArgumentParser(description="MediaPipe head-pose proctoring demo.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--video", default="", help="Optional video path instead of webcam")
    parser.add_argument("--yaw-threshold", type=float, default=25.0)
    parser.add_argument("--down-pitch-threshold", type=float, default=18.0)
    parser.add_argument("--sustain-seconds", type=float, default=1.5)
    parser.add_argument("--calibrate-seconds", type=float, default=2.0, help="Look straight during this startup period to set neutral head pose")
    parser.add_argument("--yaw-offset", type=float, default=None, help="Manual neutral yaw offset. Overrides startup yaw calibration")
    parser.add_argument("--pitch-offset", type=float, default=None, help="Manual neutral pitch offset. Overrides startup pitch calibration")
    parser.add_argument(
        "--swap-yaw",
        dest="swap_yaw",
        action="store_true",
        help="Swap left/right yaw. This is enabled by default for the current camera setup.",
    )
    parser.add_argument(
        "--no-swap-yaw",
        dest="swap_yaw",
        action="store_false",
        help="Disable yaw swap if left/right is already correct.",
    )
    parser.add_argument(
        "--invert-pitch",
        dest="invert_pitch",
        action="store_true",
        help="Invert pitch sign. This is enabled by default for the current camera setup.",
    )
    parser.add_argument(
        "--no-invert-pitch",
        dest="invert_pitch",
        action="store_false",
        help="Disable pitch inversion if looking down/up is already classified correctly.",
    )
    parser.add_argument(
        "--down-pitch-sign",
        choices=("positive", "negative"),
        default="negative",
        help="Direction of pitch delta that means looking down after calibration.",
    )
    parser.set_defaults(swap_yaw=True)
    parser.set_defaults(invert_pitch=True)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--log-csv", default="runs/mediapipe_head_pose_events.csv")
    args = parser.parse_args()

    mp_face_mesh = mp.solutions.face_mesh
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils

    capture = open_capture(args.camera, args.video or None)
    if not capture.isOpened():
        raise SystemExit("Could not open camera/video source")

    log_path = Path(args.log_csv)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", newline="", encoding="utf-8")
    writer = csv.writer(log_file)
    writer.writerow(["timestamp", "state", "alert", "duration", "yaw", "pitch", "roll", "face_detected", "pose_detected"])

    last_state = "initial"
    state_started = time.monotonic()
    started_at = time.monotonic()
    yaw_offset = args.yaw_offset if args.yaw_offset is not None else 0.0
    pitch_offset = args.pitch_offset if args.pitch_offset is not None else 0.0
    calibration_samples: list[tuple[float, float]] = []
    calibration_done = args.calibrate_seconds <= 0 or (args.yaw_offset is not None and args.pitch_offset is not None)

    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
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
            ok, frame = capture.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1) if not args.video else frame
            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False

            face_results = face_mesh.process(rgb)
            pose_results = pose.process(rgb)
            rgb.flags.writeable = True

            face_detected = bool(face_results.multi_face_landmarks)
            pose_detected = pose_person_visible(pose_results)
            yaw = pitch = roll = None

            if face_detected:
                face_landmarks = face_results.multi_face_landmarks[0]
                estimated = estimate_head_pose(face_landmarks, width, height)
                if estimated:
                    yaw, pitch, roll = estimated
                if not args.no_display:
                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=1, circle_radius=1),
                    )

            if not calibration_done:
                elapsed = time.monotonic() - started_at
                if face_detected and yaw is not None and pitch is not None:
                    calibrated_yaw = -yaw if args.swap_yaw else yaw
                    calibrated_pitch = -pitch if args.invert_pitch else pitch
                    calibration_samples.append((calibrated_yaw, calibrated_pitch))
                state_name = "calibrating_look_straight"
                if elapsed >= args.calibrate_seconds:
                    if calibration_samples:
                        samples = np.array(calibration_samples, dtype=np.float64)
                        if args.yaw_offset is None:
                            yaw_offset = float(np.median(samples[:, 0]))
                        if args.pitch_offset is None:
                            pitch_offset = float(np.median(samples[:, 1]))
                        print(f"Calibration done: yaw_offset={yaw_offset:.2f}, pitch_offset={pitch_offset:.2f}")
                    else:
                        print("Calibration skipped: no face samples collected")
                    calibration_done = True
            else:
                state_name = classify_state(
                    face_detected,
                    pose_detected,
                    yaw,
                    pitch,
                    args.yaw_threshold,
                    args.down_pitch_threshold,
                    args.swap_yaw,
                    args.invert_pitch,
                    -1 if args.down_pitch_sign == "negative" else 1,
                    yaw_offset,
                    pitch_offset,
                )

            now = time.monotonic()
            if state_name != last_state:
                last_state = state_name
                state_started = now
            duration = now - state_started
            alert = state_name in SUSPICIOUS_STATES and duration >= args.sustain_seconds

            state = PoseState(
                state=state_name,
                yaw=yaw,
                pitch=pitch,
                roll=roll,
                alert=alert,
                duration=duration,
                face_detected=face_detected,
                pose_detected=pose_detected,
            )
            writer.writerow([
                time.time(),
                state.state,
                state.alert,
                f"{state.duration:.3f}",
                "" if state.yaw is None else f"{state.yaw:.3f}",
                "" if state.pitch is None else f"{state.pitch:.3f}",
                "" if state.roll is None else f"{state.roll:.3f}",
                state.face_detected,
                state.pose_detected,
            ])

            if not args.no_display:
                draw_status(frame, state)
                cv2.imshow("MediaPipe Head Pose Proctoring", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break

    log_file.close()
    capture.release()
    if not args.no_display:
        cv2.destroyAllWindows()
    print(f"Saved event log: {log_path}")


if __name__ == "__main__":
    main()
