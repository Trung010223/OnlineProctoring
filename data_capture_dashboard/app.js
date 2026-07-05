let stream = null;
let autoTimer = null;
let savedTotal = 0;
const recentCaptures = [];

const els = {
  startCameraBtn: document.querySelector("#startCameraBtn"),
  stopCameraBtn: document.querySelector("#stopCameraBtn"),
  captureBtn: document.querySelector("#captureBtn"),
  autoCaptureBtn: document.querySelector("#autoCaptureBtn"),
  stopAutoBtn: document.querySelector("#stopAutoBtn"),
  refreshStatsBtn: document.querySelector("#refreshStatsBtn"),
  classSelect: document.querySelector("#classSelect"),
  angleSelect: document.querySelector("#angleSelect"),
  intervalInput: document.querySelector("#intervalInput"),
  qualityInput: document.querySelector("#qualityInput"),
  noteInput: document.querySelector("#noteInput"),
  video: document.querySelector("#cameraVideo"),
  canvas: document.querySelector("#captureCanvas"),
  placeholder: document.querySelector("#placeholder"),
  cameraState: document.querySelector("#cameraState"),
  cameraNote: document.querySelector("#cameraNote"),
  statsTable: document.querySelector("#statsTable"),
  previewGrid: document.querySelector("#previewGrid"),
  savedCount: document.querySelector("#savedCount"),
};

const ctx = els.canvas.getContext("2d");

function setCameraState(kind, text, note) {
  els.cameraState.className = `state-pill ${kind}`;
  els.cameraState.textContent = text;
  els.cameraNote.textContent = note;
}

function updateButtons() {
  const live = Boolean(stream);
  const auto = Boolean(autoTimer);
  els.startCameraBtn.disabled = live;
  els.stopCameraBtn.disabled = !live;
  els.captureBtn.disabled = !live || auto;
  els.autoCaptureBtn.disabled = !live || auto;
  els.stopAutoBtn.disabled = !auto;
}

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: "user",
      },
      audio: false,
    });
    els.video.srcObject = stream;
    els.placeholder.hidden = true;
    setCameraState("live", "Live", "Webcam dang bat. Chon class/goc roi chup anh.");
  } catch (error) {
    setCameraState("idle", "Blocked", "Khong mo duoc webcam. Hay cap quyen camera trong trinh duyet.");
  }
  updateButtons();
}

function stopCamera() {
  stopAutoCapture();
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
  }
  stream = null;
  els.video.srcObject = null;
  els.placeholder.hidden = false;
  setCameraState("idle", "Idle", "Webcam da tat.");
  updateButtons();
}

function getCapturePayload() {
  if (!els.video.videoWidth || !els.video.videoHeight) {
    throw new Error("Camera frame is not ready");
  }

  const width = els.video.videoWidth;
  const height = els.video.videoHeight;
  els.canvas.width = width;
  els.canvas.height = height;
  ctx.drawImage(els.video, 0, 0, width, height);

  const quality = Math.min(0.95, Math.max(0.5, Number(els.qualityInput.value || 88) / 100));
  return {
    class_name: els.classSelect.value,
    angle: els.angleSelect.value,
    note: els.noteInput.value.trim(),
    width,
    height,
    image: els.canvas.toDataURL("image/jpeg", quality),
  };
}

async function postJson(path, payload) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `Request failed ${response.status}`);
  }
  return response.json();
}

async function captureOnce() {
  if (!stream) return;
  setCameraState("capture", "Saving", "Dang chup va luu anh vao dataset.");

  try {
    const result = await postJson("/api/capture", getCapturePayload());
    savedTotal += 1;
    addPreview(result);
    await refreshStats();
    setCameraState("live", "Live", `Da luu ${result.filename}`);
  } catch (error) {
    setCameraState("idle", "Error", "Luu anh that bai. Kiem tra server backend.");
  }
}

function startAutoCapture() {
  if (!stream || autoTimer) return;
  const interval = Math.max(300, Number(els.intervalInput.value || 1000));
  autoTimer = setInterval(captureOnce, interval);
  captureOnce();
  setCameraState("capture", "Auto", `Dang chup lien tuc moi ${interval} ms.`);
  updateButtons();
}

function stopAutoCapture() {
  if (autoTimer) {
    clearInterval(autoTimer);
    autoTimer = null;
  }
  if (stream) {
    setCameraState("live", "Live", "Da dung chup lien tuc. Webcam van dang bat.");
  }
  updateButtons();
}

function addPreview(item) {
  recentCaptures.unshift(item);
  recentCaptures.splice(12);
  renderPreview();
}

function renderPreview() {
  els.savedCount.textContent = `${savedTotal} anh`;
  if (!recentCaptures.length) {
    els.previewGrid.innerHTML = `<div class="empty-state">Chua chup anh nao.</div>`;
    return;
  }

  els.previewGrid.innerHTML = recentCaptures
    .map(
      (item) => `
        <article class="preview-card">
          <img src="${item.url}" alt="${item.class_name} ${item.angle}">
          <div class="preview-meta">
            <strong>${item.class_name}</strong>
            <span>${item.angle}</span>
            <span>${item.filename}</span>
          </div>
        </article>
      `
    )
    .join("");
}

async function refreshStats() {
  try {
    const response = await fetch("/api/stats");
    const stats = await response.json();
    renderStats(stats);
  } catch (error) {
    els.statsTable.innerHTML = `<div class="empty-state">Khong doc duoc thong ke server.</div>`;
  }
}

function renderStats(stats) {
  const entries = Object.entries(stats.counts || {}).sort((a, b) => a[0].localeCompare(b[0]));
  savedTotal = stats.total || savedTotal;
  els.savedCount.textContent = `${savedTotal} anh`;

  if (!entries.length) {
    els.statsTable.innerHTML = `<div class="empty-state">Chua co anh nao trong bo thu thap.</div>`;
    return;
  }

  els.statsTable.innerHTML = entries
    .map(
      ([key, count]) => `
        <div class="stats-row">
          <span>${key}</span>
          <strong>${count}</strong>
        </div>
      `
    )
    .join("");
}

els.startCameraBtn.addEventListener("click", startCamera);
els.stopCameraBtn.addEventListener("click", stopCamera);
els.captureBtn.addEventListener("click", captureOnce);
els.autoCaptureBtn.addEventListener("click", startAutoCapture);
els.stopAutoBtn.addEventListener("click", stopAutoCapture);
els.refreshStatsBtn.addEventListener("click", refreshStats);

window.addEventListener("beforeunload", stopCamera);

renderPreview();
refreshStats();
updateButtons();
