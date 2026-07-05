from __future__ import annotations

import base64
import json
import mimetypes
import re
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_DIR = ROOT / "data_capture_dashboard"
OUTPUT_DIR = ROOT / "collected_camera_dataset"
IMAGE_DIR = OUTPUT_DIR / "images"
METADATA_PATH = OUTPUT_DIR / "metadata.jsonl"

SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_.-]+")


def safe_name(value: str, fallback: str = "unknown") -> str:
    cleaned = SAFE_NAME_RE.sub("_", value.strip())
    cleaned = cleaned.strip("._")
    return cleaned or fallback


def json_response(handler: BaseHTTPRequestHandler, payload: dict, status: int = 200) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def read_request_json(handler: BaseHTTPRequestHandler) -> dict:
    content_length = int(handler.headers.get("Content-Length", "0"))
    body = handler.rfile.read(content_length)
    if not body:
        return {}
    return json.loads(body.decode("utf-8"))


def decode_data_url(data_url: str) -> bytes:
    if "," not in data_url:
        raise ValueError("Invalid data URL")
    header, encoded = data_url.split(",", 1)
    if not header.startswith("data:image/jpeg;base64"):
        raise ValueError("Only JPEG data URLs are supported")
    return base64.b64decode(encoded)


def collect_stats() -> dict:
    counts: dict[str, int] = {}
    total = 0
    if IMAGE_DIR.exists():
        for path in IMAGE_DIR.rglob("*.jpg"):
            try:
                rel = path.relative_to(IMAGE_DIR)
            except ValueError:
                continue
            parts = rel.parts
            if len(parts) >= 3:
                key = f"{parts[0]}/{parts[1]}"
            elif len(parts) >= 2:
                key = parts[0]
            else:
                key = "unknown"
            counts[key] = counts.get(key, 0) + 1
            total += 1
    return {"total": total, "counts": counts}


class DataCollectionHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/stats":
            json_response(self, collect_stats())
            return
        self._serve_static(path)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/capture":
            self._handle_capture()
            return
        json_response(self, {"ok": False, "error": "Unknown endpoint"}, HTTPStatus.NOT_FOUND)

    def _handle_capture(self) -> None:
        try:
            payload = read_request_json(self)
            class_name = safe_name(str(payload.get("class_name", "")), "unknown_class")
            angle = safe_name(str(payload.get("angle", "")), "unknown_angle")
            note = str(payload.get("note", "")).strip()
            width = int(payload.get("width", 0) or 0)
            height = int(payload.get("height", 0) or 0)
            image_bytes = decode_data_url(str(payload.get("image", "")))
        except Exception as exc:
            json_response(self, {"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        unique = uuid.uuid4().hex[:8]
        filename = f"{timestamp}_{class_name}_{angle}_{unique}.jpg"
        target_dir = IMAGE_DIR / class_name / angle
        target_dir.mkdir(parents=True, exist_ok=True)
        image_path = target_dir / filename
        image_path.write_bytes(image_bytes)

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        rel_path = image_path.relative_to(OUTPUT_DIR).as_posix()
        metadata = {
            "timestamp": timestamp,
            "class_name": class_name,
            "angle": angle,
            "note": note,
            "width": width,
            "height": height,
            "path": rel_path,
        }
        with METADATA_PATH.open("a", encoding="utf-8") as file:
            file.write(json.dumps(metadata, ensure_ascii=False) + "\n")

        json_response(
            self,
            {
                "ok": True,
                "filename": filename,
                "class_name": class_name,
                "angle": angle,
                "path": rel_path,
                "url": f"/collected/{class_name}/{angle}/{filename}",
            },
        )

    def _serve_static(self, path: str) -> None:
        if path == "/":
            file_path = DASHBOARD_DIR / "index.html"
        elif path.startswith("/collected/"):
            file_path = IMAGE_DIR / path.removeprefix("/collected/")
        else:
            file_path = DASHBOARD_DIR / path.lstrip("/")

        try:
            resolved = file_path.resolve()
            allowed_roots = [DASHBOARD_DIR.resolve(), IMAGE_DIR.resolve()]
            if not any(resolved == root or root in resolved.parents for root in allowed_roots):
                self.send_error(HTTPStatus.FORBIDDEN)
                return
        except OSError:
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


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Webcam dataset capture dashboard.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5502)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    server = ThreadingHTTPServer((args.host, args.port), DataCollectionHandler)
    print(f"Dataset capture dashboard: http://{args.host}:{args.port}/")
    print(f"Saving images to: {IMAGE_DIR}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
