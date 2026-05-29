/**
 * app.js — CropScan AI frontend logic
 * Handles: tab switching · file upload · drag & drop · camera capture · API calls · results rendering
 */

const API_URL = '/predict';

// ── DOM refs ──────────────────────────────────────────────────────────────────
const tabs        = document.querySelectorAll('.tab');
const panes       = document.querySelectorAll('.tab-content');

const uploadZone  = document.getElementById('upload-zone');
const fileInput   = document.getElementById('file-input');
const dropZone    = document.getElementById('drop-zone');

const cameraFeed   = document.getElementById('camera-feed');
const cameraCanvas = document.getElementById('camera-canvas');
const btnStart     = document.getElementById('btn-start-camera');
const btnCapture   = document.getElementById('btn-capture');
const btnStop      = document.getElementById('btn-stop-camera');

const previewWrap  = document.getElementById('preview-wrap');
const previewImg   = document.getElementById('preview-img');
const btnClear     = document.getElementById('btn-clear');
const btnAnalyze   = document.getElementById('btn-analyze');
const btnScanAgain = document.getElementById('btn-scan-again');

const resultsIdle    = document.getElementById('results-idle');
const resultsLoading = document.getElementById('results-loading');
const resultsContent = document.getElementById('results-content');

const topBadge     = document.getElementById('top-badge');
const topCrop      = document.getElementById('top-crop');
const topDisease   = document.getElementById('top-disease');
const topConfVal   = document.getElementById('top-confidence-val');
const topBarFill   = document.getElementById('top-bar-fill');
const otherList    = document.getElementById('other-list');
const infoCard     = document.getElementById('info-card');
const infoIcon     = document.getElementById('info-icon');
const infoText     = document.getElementById('info-text');
const toast        = document.getElementById('toast');

// ── State ─────────────────────────────────────────────────────────────────────
let selectedBlob = null;   // Blob to send to the API
let cameraStream = null;   // MediaStream (active camera)
let activeTab    = 'upload';

// ── Tab switching ─────────────────────────────────────────────────────────────
tabs.forEach(tab => {
  tab.addEventListener('click', () => {
    const target = tab.dataset.tab;
    switchTab(target);
  });
});

function switchTab(target) {
  activeTab = target;
  tabs.forEach(t => {
    const selected = t.dataset.tab === target;
    t.classList.toggle('active', selected);
    t.setAttribute('aria-selected', selected);
  });
  panes.forEach(p => {
    p.classList.toggle('active', p.id === `pane-${target}`);
  });
  // Stop camera when leaving camera tab
  if (target !== 'camera') stopCamera();
}

// ── File upload ───────────────────────────────────────────────────────────────
uploadZone.addEventListener('click', () => fileInput.click());
uploadZone.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') fileInput.click(); });

fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) setImageFile(fileInput.files[0]);
});

// Drag events on upload zone (supports DnD even on upload tab)
['dragenter','dragover'].forEach(evt => {
  uploadZone.addEventListener(evt, e => { e.preventDefault(); uploadZone.classList.add('dragover'); });
});
['dragleave','drop'].forEach(evt => {
  uploadZone.addEventListener(evt, e => {
    e.preventDefault();
    uploadZone.classList.remove('dragover');
    if (evt === 'drop' && e.dataTransfer.files[0]) setImageFile(e.dataTransfer.files[0]);
  });
});

// ── Drag & Drop tab ───────────────────────────────────────────────────────────
['dragenter','dragover'].forEach(evt => {
  dropZone.addEventListener(evt, e => { e.preventDefault(); dropZone.classList.add('dragover'); });
  document.body.addEventListener(evt, e => {
    if (activeTab === 'drag') { e.preventDefault(); dropZone.classList.add('dragover'); }
  });
});
['dragleave','drop'].forEach(evt => {
  dropZone.addEventListener(evt, e => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (evt === 'drop' && e.dataTransfer.files[0]) {
      setImageFile(e.dataTransfer.files[0]);
    }
  });
  document.body.addEventListener(evt, () => dropZone.classList.remove('dragover'));
});

// Also allow click on drop zone
dropZone.addEventListener('click', () => {
  const inp = document.createElement('input');
  inp.type = 'file';
  inp.accept = 'image/jpeg,image/png,image/webp';
  inp.onchange = () => { if (inp.files[0]) setImageFile(inp.files[0]); };
  inp.click();
});

// ── Camera ────────────────────────────────────────────────────────────────────
btnStart.addEventListener('click', startCamera);
btnStop.addEventListener('click',  stopCamera);
btnCapture.addEventListener('click', captureFrame);

async function startCamera() {
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 960 } },
      audio: false,
    });
    cameraFeed.srcObject = cameraStream;
    cameraFeed.style.display = 'block';
    btnStart.disabled   = true;
    btnCapture.disabled = false;
    btnStop.disabled    = false;
  } catch (err) {
    showToast('⚠️ Camera access denied or unavailable');
    console.error(err);
  }
}

function stopCamera() {
  if (cameraStream) {
    cameraStream.getTracks().forEach(t => t.stop());
    cameraStream = null;
  }
  cameraFeed.srcObject = null;
  btnStart.disabled   = false;
  btnCapture.disabled = true;
  btnStop.disabled    = true;
}

function captureFrame() {
  const w = cameraFeed.videoWidth;
  const h = cameraFeed.videoHeight;
  if (!w || !h) { showToast('⚠️ Camera not ready yet'); return; }

  cameraCanvas.width  = w;
  cameraCanvas.height = h;
  const ctx = cameraCanvas.getContext('2d');
  ctx.drawImage(cameraFeed, 0, 0, w, h);

  cameraCanvas.toBlob(blob => {
    if (blob) {
      stopCamera();
      setImageBlob(blob, 'capture.jpg');
    }
  }, 'image/jpeg', 0.9);
}

// ── Image helpers ─────────────────────────────────────────────────────────────
function setImageFile(file) {
  if (!file.type.startsWith('image/')) { showToast('⚠️ Please select an image file'); return; }
  if (file.size > 10 * 1024 * 1024)   { showToast('⚠️ File too large (max 10 MB)'); return; }
  setImageBlob(file, file.name);
}

function setImageBlob(blob, name) {
  selectedBlob = blob;
  const url = URL.createObjectURL(blob);
  previewImg.src = url;
  previewImg.alt = name;
  previewWrap.hidden = false;
  showResultsState('idle');
}

// ── Clear ─────────────────────────────────────────────────────────────────────
btnClear.addEventListener('click', () => {
  selectedBlob = null;
  previewImg.src = '';
  fileInput.value = '';
  previewWrap.hidden = true;
  showResultsState('idle');
});

btnScanAgain.addEventListener('click', () => {
  selectedBlob = null;
  previewImg.src = '';
  fileInput.value = '';
  previewWrap.hidden = true;
  showResultsState('idle');
});

// ── Analyse ───────────────────────────────────────────────────────────────────
btnAnalyze.addEventListener('click', analyse);

async function analyse() {
  if (!selectedBlob) { showToast('⚠️ No image selected'); return; }

  showResultsState('loading');

  const form = new FormData();
  form.append('file', selectedBlob, 'leaf.jpg');

  try {
    const res = await fetch(API_URL, { method: 'POST', body: form });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    renderResults(data);
  } catch (err) {
    showResultsState('idle');
    showToast(`❌ Error: ${err.message}`);
    console.error(err);
  }
}

// ── Render results ────────────────────────────────────────────────────────────
function renderResults(data) {
  const top    = data.top;
  const others = data.predictions.filter(p => p.rank > 1);

  // Badge
  topBadge.textContent = top.healthy ? '🌿' : '🦠';
  topBadge.className   = `top-badge ${top.healthy ? 'healthy' : 'diseased'}`;

  topCrop.textContent    = top.crop;
  topDisease.textContent = top.disease;
  topConfVal.textContent = `${top.confidence.toFixed(1)}%`;
  topConfVal.style.color = top.healthy ? 'var(--accent)' : 'var(--danger)';

  // Animate confidence bar
  topBarFill.className = `conf-bar-fill${top.healthy ? '' : ' danger'}`;
  requestAnimationFrame(() => {
    topBarFill.style.width = `${top.confidence}%`;
  });

  // Other predictions
  otherList.innerHTML = '';
  others.forEach((p, i) => {
    const el = document.createElement('div');
    el.className = 'other-item';
    el.style.animationDelay = `${i * 0.06}s`;
    el.innerHTML = `
      <div class="other-rank">${p.rank}</div>
      <div class="other-info">
        <div class="other-disease">${p.disease}</div>
        <div class="other-crop">${p.crop}</div>
        <div class="other-bar">
          <div class="other-bar-fill" style="width:0%" data-width="${p.confidence}%"></div>
        </div>
      </div>
      <div class="other-conf">${p.confidence.toFixed(1)}%</div>
    `;
    otherList.appendChild(el);
  });
  // Animate other bars
  requestAnimationFrame(() => {
    document.querySelectorAll('.other-bar-fill').forEach(bar => {
      bar.style.width = bar.dataset.width;
    });
  });

  // Info card
  if (top.healthy) {
    infoCard.className = 'info-card healthy';
    infoIcon.textContent = '✅';
    infoText.textContent = `This ${top.crop} leaf appears healthy. No signs of disease were detected.`;
  } else {
    infoCard.className = 'info-card diseased';
    infoIcon.textContent = '⚠️';
    infoText.textContent = `${top.disease} detected on ${top.crop}. Consider consulting an agronomist for treatment recommendations.`;
  }

  showResultsState('results');
}

// ── Results state machine ─────────────────────────────────────────────────────
function showResultsState(state) {
  resultsIdle.hidden    = state !== 'idle';
  resultsLoading.hidden = state !== 'loading';
  resultsContent.hidden = state !== 'results';
}

// ── Toast ─────────────────────────────────────────────────────────────────────
let toastTimer;
function showToast(message) {
  toast.textContent = message;
  toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('show'), 3200);
}

// ── Global drag-over prevention (prevent browser opening files) ───────────────
document.addEventListener('dragover', e => e.preventDefault());
document.addEventListener('drop',     e => e.preventDefault());

// ── Init ──────────────────────────────────────────────────────────────────────
showResultsState('idle');
