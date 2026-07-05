const stateLabels = {
  idle: "Chua bat dau",
  running: "Dang thi",
  paused: "Tam dung thi",
  ended: "Da ket thuc",
};

const headLabels = {
  idle: "Idle",
  starting: "Dang khoi dong",
  calibrating: "Can chinh",
  normal: "Nhin thang",
  looking_left: "Quay trai",
  looking_right: "Quay phai",
  looking_down: "Cui xuong",
  turned_away_or_back: "Quay sau",
  no_person_or_camera_blocked: "Mat camera",
  face_uncertain: "Mat khong ro",
  ended: "Da ket thuc",
};

let pollId = null;
let latestStatus = null;

const els = {
  clock: document.querySelector("#clock"),
  startExamBtn: document.querySelector("#startExamBtn"),
  endExamBtn: document.querySelector("#endExamBtn"),
  manualPauseBtn: document.querySelector("#manualPauseBtn"),
  exportReportBtn: document.querySelector("#exportReportBtn"),
  examState: document.querySelector("#examState"),
  examStateNote: document.querySelector("#examStateNote"),
  warningCount: document.querySelector("#warningCount"),
  evidenceCount: document.querySelector("#evidenceCount"),
  examTimer: document.querySelector("#examTimer"),
  cameraState: document.querySelector("#cameraState"),
  cameraHint: document.querySelector("#cameraHint"),
  cameraStream: document.querySelector("#cameraStream"),
  videoPlaceholder: document.querySelector("#videoPlaceholder"),
  pauseOverlay: document.querySelector("#pauseOverlay"),
  headPoseValue: document.querySelector("#headPoseValue"),
  backendValue: document.querySelector("#backendValue"),
  lastScanValue: document.querySelector("#lastScanValue"),
  reportList: document.querySelector("#reportList"),
};

function pad(value) {
  return String(value).padStart(2, "0");
}

function formatElapsed(seconds) {
  const minutes = Math.floor(seconds / 60);
  return `${pad(minutes)}:${pad(seconds % 60)}`;
}

function updateClock() {
  const now = new Date();
  els.clock.textContent = now.toLocaleString("vi-VN", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
  });
}

function setCameraState(kind, text) {
  els.cameraState.className = `state-pill ${kind}`;
  els.cameraState.textContent = text;
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    throw new Error(`Request failed: ${response.status}`);
  }
  return response.json();
}

function renderStatus(payload) {
  latestStatus = payload;
  const examState = payload.exam_state || "idle";
  const warningCount = payload.warning_count || 0;
  const warningLimit = payload.warning_limit || 3;
  const events = payload.events || [];

  els.examState.textContent = stateLabels[examState] || examState;
  els.examStateNote.textContent = payload.status_note || "";
  els.warningCount.textContent = warningCount;
  els.evidenceCount.textContent = events.length;
  els.examTimer.textContent = formatElapsed(payload.elapsed_seconds || 0);
  els.headPoseValue.textContent = headLabels[payload.head_state] || payload.head_state || "--";
  els.backendValue.textContent = formatDetections(payload.last_detections || [], examState);
  els.lastScanValue.textContent = new Date().toLocaleTimeString("vi-VN");
  els.exportReportBtn.disabled = events.length === 0;

  if (examState === "running") {
    setCameraState(warningCount > 0 ? "warning" : "live", warningCount > 0 ? "Warning" : "Live");
    els.videoPlaceholder.hidden = true;
    els.pauseOverlay.hidden = true;
    els.startExamBtn.disabled = true;
    els.endExamBtn.disabled = false;
    els.manualPauseBtn.disabled = false;
  } else if (examState === "paused") {
    setCameraState("paused", "Paused");
    els.videoPlaceholder.hidden = true;
    els.pauseOverlay.hidden = false;
    els.startExamBtn.disabled = true;
    els.endExamBtn.disabled = false;
    els.manualPauseBtn.disabled = true;
  } else if (examState === "ended") {
    setCameraState("idle", "Ended");
    els.videoPlaceholder.hidden = false;
    els.pauseOverlay.hidden = true;
    els.startExamBtn.disabled = false;
    els.endExamBtn.disabled = true;
    els.manualPauseBtn.disabled = true;
  } else {
    setCameraState("idle", "Idle");
    els.videoPlaceholder.hidden = false;
    els.pauseOverlay.hidden = true;
    els.startExamBtn.disabled = false;
    els.endExamBtn.disabled = true;
    els.manualPauseBtn.disabled = true;
  }

  if (warningCount > warningLimit) {
    els.examState.textContent = "Tam dung thi";
  }

  renderEvents(events);
}

function formatDetections(detections, examState) {
  if (detections.length) {
    return detections
      .slice(0, 3)
      .map((item) => `${item.class}${item.source === "ear_crop" ? " ear" : ""} ${Number(item.conf).toFixed(2)}`)
      .join(", ");
  }
  if (examState === "running") return "Dang quet";
  if (examState === "paused") return "Paused";
  return "--";
}

function renderEvents(events) {
  if (!events.length) {
    els.reportList.innerHTML = `<div class="empty-state">Chua co canh bao nao.</div>`;
    return;
  }

  els.reportList.innerHTML = events
    .slice()
    .reverse()
    .map(
      (event) => `
        <article class="report-item">
          ${
            event.image_url
              ? `<img src="${event.image_url}" alt="Bang chung ${event.time}">`
              : `<div class="report-image-empty">Khong co anh</div>`
          }
          <div class="report-body">
            <div class="report-top">
              <strong>${event.time}</strong>
              <span class="tag ${event.level === "danger" ? "danger" : ""}">${event.type}</span>
            </div>
            <p>${event.reason}</p>
          </div>
        </article>
      `
    )
    .join("");
}

async function refreshStatus() {
  try {
    const payload = await api("/api/status");
    renderStatus(payload);
  } catch (error) {
    els.examState.textContent = "Backend offline";
    els.examStateNote.textContent = "Hay chay server Python camera_proctor_dashboard_server.py.";
    setCameraState("paused", "Offline");
  }
}

async function startExam() {
  els.startExamBtn.disabled = true;
  els.examState.textContent = "Dang khoi dong";
  els.examStateNote.textContent = "Dang nap YOLO va mo camera.";
  els.cameraStream.src = `/video_feed?ts=${Date.now()}`;

  try {
    const payload = await api("/api/start", { method: "POST", body: "{}" });
    renderStatus(payload);
    if (!pollId) {
      pollId = setInterval(refreshStatus, 1000);
    }
  } catch (error) {
    els.startExamBtn.disabled = false;
    els.examState.textContent = "Loi backend";
    els.examStateNote.textContent = "Khong goi duoc /api/start.";
    setCameraState("paused", "Error");
  }
}

async function endExam() {
  try {
    const payload = await api("/api/stop", { method: "POST", body: "{}" });
    renderStatus(payload);
  } finally {
    els.cameraStream.removeAttribute("src");
  }
}

async function manualPause() {
  const payload = await api("/api/manual_pause", { method: "POST", body: "{}" });
  renderStatus(payload);
}

function exportCsv() {
  const events = latestStatus?.events || [];
  if (!events.length) {
    return;
  }

  const rows = [
    ["time", "level", "type", "reason", "image_url"],
    ...events.map((event) => [event.time, event.level, event.type, event.reason, event.image_url || ""]),
  ];
  const csv = rows
    .map((row) => row.map((cell) => `"${String(cell).replaceAll('"', '""')}"`).join(","))
    .join("\n");

  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "camera_ai_proctor_report.csv";
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

els.startExamBtn.addEventListener("click", startExam);
els.endExamBtn.addEventListener("click", endExam);
els.manualPauseBtn.addEventListener("click", manualPause);
els.exportReportBtn.addEventListener("click", exportCsv);

updateClock();
setInterval(updateClock, 1000);
refreshStatus();
pollId = setInterval(refreshStatus, 1000);
