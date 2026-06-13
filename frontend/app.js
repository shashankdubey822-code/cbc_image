/* ═══════════════════════════════════════════════════════
   RAIL-SENSE — Frontend Application Logic (app.js)
   CBC Coupler AI Inspection System
═══════════════════════════════════════════════════════ */

'use strict';

// ── State ────────────────────────────────────────────────────
const state = {
  activeTab:       'dashboard',
  selectedFile:    null,
  lastResult:      null,
  lastInspectionId:null,
  datasetCache:    [],
  summaryChart:    null,
  trendChart:      null,
  trainingPollId:  null,
};

// ── On Load ──────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  startClock();
  loadStats();
  loadRecentInspections();
  loadDataset();
  loadHistory();
  loadModelInfo();
  loadSettings();
  setupDragDrop();
  switchTab('dashboard');
});

// ══════════════════════════════════════════════════════════════
// CLOCK
// ══════════════════════════════════════════════════════════════
function startClock() {
  function tick() {
    const now = new Date();
    document.getElementById('time-display').textContent =
      now.toLocaleTimeString('en-IN', { hour12: false }) + ' IST';
  }
  tick();
  setInterval(tick, 1000);
}

// ══════════════════════════════════════════════════════════════
// TAB NAVIGATION
// ══════════════════════════════════════════════════════════════
const TAB_TITLES = {
  dashboard: 'Command Dashboard',
  inspector:  'Live Inspection Terminal',
  dataset:    'Dataset Explorer',
  logs:       'Inspection History',
  training:   'Model Training',
  settings:   'System Settings',
};

function switchTab(tab) {
  // Deactivate all
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));

  // Activate selected
  const panel = document.getElementById(`tab-${tab}`);
  const nav   = document.getElementById(`nav-${tab}`);
  if (panel) panel.classList.add('active');
  if (nav)   nav.classList.add('active');

  document.getElementById('page-title').textContent = TAB_TITLES[tab] || tab;
  state.activeTab = tab;

  // Lazy loads
  if (tab === 'logs')     loadHistory();
  if (tab === 'training') checkTrainingStatus();
}

function toggleSidebar() {
  document.getElementById('sidebar').classList.toggle('open');
}

// ══════════════════════════════════════════════════════════════
// API HELPERS
// ══════════════════════════════════════════════════════════════
async function apiFetch(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`API ${path} → ${res.status}: ${txt}`);
  }
  return res.json();
}

// ══════════════════════════════════════════════════════════════
// DASHBOARD — Stats & Charts
// ══════════════════════════════════════════════════════════════
async function loadStats() {
  try {
    const s = await apiFetch('/api/stats');
    document.getElementById('stat-total').textContent   = s.total   ?? 0;
    document.getElementById('stat-fit').textContent     = s.fit     ?? 0;
    document.getElementById('stat-unfit').textContent   = s.unfit   ?? 0;
    document.getElementById('stat-monitor').textContent = s.monitor ?? 0;

    renderSummaryChart(s.fit ?? 0, s.unfit ?? 0, s.monitor ?? 0);

    // Model status chip
    const modelRes = await apiFetch('/api/models');
    const hasModel = modelRes.local_model_exists;
    document.getElementById('model-status-text').textContent =
      hasModel ? 'Local model ready' : 'No trained model — using ImageNet';
  } catch (e) {
    console.warn('Stats load failed:', e);
  }
}

function renderSummaryChart(fit, unfit, monitor) {
  const ctx = document.getElementById('summaryChart');
  if (!ctx) return;
  if (state.summaryChart) state.summaryChart.destroy();
  state.summaryChart = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: ['FIT', 'UNFIT', 'MONITOR'],
      datasets: [{
        data: [fit, unfit, monitor],
        backgroundColor: ['hsl(142,68%,45%)', 'hsl(346,80%,55%)', 'hsl(40,95%,52%)'],
        borderWidth: 0,
        hoverOffset: 6,
      }],
    },
    options: {
      cutout: '72%',
      plugins: { legend: { labels: { color: '#b0b8cc', font: { family: 'Outfit' } } } },
      responsive: true,
      maintainAspectRatio: false,
    },
  });
}

async function loadRecentInspections() {
  try {
    const rows = await apiFetch('/api/history?limit=6');
    const el = document.getElementById('recent-list');

    if (!rows.length) {
      el.innerHTML = `<div class="empty-state"><i class="fa-solid fa-inbox"></i><p>No inspections yet</p></div>`;
      renderTrendChart([]);
      return;
    }

    el.innerHTML = rows.map(r => `
      <div class="recent-row">
        <span class="recent-status ${r.status}">${r.status}</span>
        <span class="recent-meta">Coach ${r.coach_number || '—'} &nbsp;|&nbsp; ${r.zone || 'Unknown Zone'}</span>
        <span class="recent-time">${formatDate(r.created_at)}</span>
      </div>
    `).join('');

    renderTrendChart(rows.reverse());
  } catch (e) {
    console.warn('Recent load failed:', e);
  }
}

function renderTrendChart(rows) {
  const ctx = document.getElementById('trendChart');
  if (!ctx) return;
  if (state.trendChart) state.trendChart.destroy();

  const labels = rows.map(r => formatDate(r.created_at, true));
  const defect = rows.map(r => r.defect_score ?? 0);
  const conf   = rows.map(r => r.confidence ?? 0);

  state.trendChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        {
          label: 'Defect Score',
          data: defect,
          borderColor: 'hsl(346,80%,55%)',
          backgroundColor: 'hsla(346,80%,55%,0.12)',
          fill: true,
          tension: 0.4,
          pointRadius: 4,
        },
        {
          label: 'Confidence',
          data: conf,
          borderColor: 'hsl(215,90%,55%)',
          backgroundColor: 'hsla(215,90%,55%,0.12)',
          fill: true,
          tension: 0.4,
          pointRadius: 4,
        },
      ],
    },
    options: {
      scales: {
        x: { ticks: { color: '#7a8499', font: { size: 10 } }, grid: { color: '#1e2538' } },
        y: { ticks: { color: '#7a8499' }, grid: { color: '#1e2538' }, min: 0, max: 100 },
      },
      plugins: { legend: { labels: { color: '#b0b8cc', font: { family: 'Outfit', size: 12 } } } },
      responsive: true,
      maintainAspectRatio: false,
    },
  });
}

// ══════════════════════════════════════════════════════════════
// DRAG & DROP
// ══════════════════════════════════════════════════════════════
function setupDragDrop() {
  const zone = document.getElementById('drop-zone');
  if (!zone) return;

  zone.addEventListener('dragover', e => {
    e.preventDefault();
    zone.classList.add('drag-over');
  });

  zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));

  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
      setFile(file);
    }
  });
}

function handleFileSelect(event) {
  const file = event.target.files[0];
  if (file) setFile(file);
}

function setFile(file) {
  state.selectedFile = file;
  const reader = new FileReader();
  reader.onload = e => {
    document.getElementById('preview-img').src = e.target.result;
    document.getElementById('preview-wrap').style.display = 'flex';
    document.getElementById('drop-zone').style.display    = 'none';
  };
  reader.readAsDataURL(file);
  document.getElementById('badge-inspector').textContent = '1';
}

function clearPreview() {
  state.selectedFile = null;
  document.getElementById('file-input').value = '';
  document.getElementById('preview-wrap').style.display = 'none';
  document.getElementById('drop-zone').style.display    = '';
  document.getElementById('badge-inspector').textContent = '';
}

// ══════════════════════════════════════════════════════════════
// RUN INSPECTION
// ══════════════════════════════════════════════════════════════
async function runInspection() {
  if (!state.selectedFile) {
    alert('Please upload a CBC coupler image first.');
    return;
  }

  const btn = document.getElementById('run-btn');
  btn.disabled = true;
  btn.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i> Analysing…';

  // Show scanning animation
  document.getElementById('result-content').style.display = 'none';
  document.getElementById('scanning-state').style.display = 'flex';
  document.getElementById('scanning-state').querySelector('.scanner-text').textContent
    = 'Running AI Inspection…';
  document.getElementById('result-card').classList.add('scanning-active');

  try {
    const formData = new FormData();
    formData.append('file',           state.selectedFile);
    formData.append('coach_number',   document.getElementById('inp-coach-number').value);
    formData.append('coach_type',     document.getElementById('inp-coach-type').value);
    formData.append('depot',          document.getElementById('inp-depot').value);
    formData.append('zone',           document.getElementById('inp-zone').value);
    formData.append('inspector_name', document.getElementById('inp-inspector').value);
    formData.append('notes',          document.getElementById('inp-notes').value);
    formData.append('ai_model',       document.getElementById('inp-ai-model').value);
    formData.append('use_ai',         'true');

    const result = await apiFetch('/api/analyze', { method: 'POST', body: formData });
    state.lastResult = result;
    state.lastInspectionId = result.id;

    renderResult(result);

    // Refresh dashboard stats in background
    loadStats();
    loadRecentInspections();

  } catch (e) {
    alert(`Inspection failed: ${e.message}`);
    console.error(e);
  } finally {
    btn.disabled = false;
    btn.innerHTML = '<i class="fa-solid fa-play"></i> Run AI Inspection';
    document.getElementById('result-card').classList.remove('scanning-active');
  }
}

// ══════════════════════════════════════════════════════════════
// RENDER RESULT
// ══════════════════════════════════════════════════════════════
function renderResult(r) {
  // Hide scanning, show result
  document.getElementById('scanning-state').style.display = 'none';
  document.getElementById('result-content').style.display = 'flex';

  const status = r.status || 'UNKNOWN';

  // ── Status Banner ──────────────────────────────────────────
  const banner = document.getElementById('status-banner');
  banner.className = `status-banner ${status}`;

  const statusIcon = {
    FIT:     'fa-circle-check',
    UNFIT:   'fa-triangle-exclamation',
    MONITOR: 'fa-eye',
  }[status] || 'fa-circle-question';

  document.getElementById('status-icon').innerHTML  = `<i class="fa-solid ${statusIcon}"></i>`;
  document.getElementById('status-label').textContent = {
    FIT:     '✅ FIT FOR RUN',
    UNFIT:   '🚨 UNFIT — SEND TO WORKSHOP',
    MONITOR: '⚠️ MONITOR CLOSELY',
  }[status] || status;

  document.getElementById('status-sub').textContent = r.final_decision || `${r.confidence}% confidence`;

  // Confidence ring
  drawConfidenceRing(r.confidence || 0, status);
  document.getElementById('confidence-value').textContent = `${r.confidence ?? 0}%`;

  // ── Bounding Box Image ─────────────────────────────────────
  const bboxWrap = document.getElementById('bbox-wrap');
  if (r.bbox && r.image_url) {
    bboxWrap.style.display = 'block';
    const img = document.getElementById('result-img');
    img.onload = () => drawBoundingBox(r.bbox, r.defect_score, r.status);
    img.src = r.image_url;
  } else if (r.image_url) {
    bboxWrap.style.display = 'block';
    const img = document.getElementById('result-img');
    img.src = r.image_url;
    // Still show image, clear canvas
    img.onload = () => {
      const canvas = document.getElementById('bbox-canvas');
      const ctx = canvas.getContext('2d');
      canvas.width  = img.offsetWidth;
      canvas.height = img.offsetHeight;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    };
    document.getElementById('bbox-legend').textContent = '✅ No defect region detected';
    document.getElementById('bbox-legend').style.color = 'var(--green)';
  } else {
    bboxWrap.style.display = 'none';
  }

  // ── Metrics ────────────────────────────────────────────────
  document.getElementById('m-defect').textContent = `${r.defect_score ?? 0}%`;
  document.getElementById('m-rust').textContent   = `${r.rust_level   ?? 0}%`;
  document.getElementById('m-edge').textContent   = `${r.edge_density ?? 0}%`;
  const alignEl = document.getElementById('m-align');
  alignEl.textContent  = r.alignment_ok ? 'NORMAL' : 'DEVIATION';
  alignEl.className    = `metric-value ${r.alignment_ok ? 'green' : 'red'}`;

  // ── AI Checklist ───────────────────────────────────────────
  const checkSection = document.getElementById('checklist-section');
  const checklist = r.ai_checklist;
  if (checklist && Object.keys(checklist).length) {
    checkSection.style.display = 'block';
    const checkNames = {
      knuckle_lock:         'Knuckle Lock',
      coupler_alignment:    'Coupler Alignment',
      structural_integrity: 'Structural Integrity',
      pin_assembly:         'Pin Assembly',
      corrosion_wear:       'Corrosion & Wear',
    };

    const iconMap = { OK: 'fa-circle-check', WARNING: 'fa-circle-exclamation', CRITICAL: 'fa-circle-xmark', UNKNOWN: 'fa-circle-question' };

    document.getElementById('checklist-items').innerHTML = Object.entries(checklist).map(([key, val]) => {
      const s = val.status || 'UNKNOWN';
      return `
        <div class="checklist-item">
          <i class="fa-solid ${iconMap[s] || 'fa-circle-question'} check-icon ${s}"></i>
          <span class="check-name">${checkNames[key] || key}</span>
          <span class="check-detail">${val.detail || '—'}</span>
          <span class="check-badge ${s}">${s}</span>
        </div>
      `;
    }).join('');

    document.getElementById('ai-diagnosis').textContent = r.ai_diagnosis || '';

    const riskBadge = document.getElementById('risk-badge');
    const risk = r.risk_assessment || 'UNKNOWN';
    riskBadge.textContent = `RISK: ${risk}`;
    riskBadge.className   = `risk-badge ${risk}`;

    document.getElementById('action-text').textContent = r.ai_action || '';
  } else {
    checkSection.style.display = 'none';
  }

  // ── Decision Bar ───────────────────────────────────────────
  const decisionBar = document.getElementById('decision-bar');
  decisionBar.style.background = {
    FIT:     'var(--green-glow)',
    UNFIT:   'var(--red-glow)',
    MONITOR: 'var(--amber-glow)',
  }[status] || 'var(--bg-700)';
  decisionBar.style.borderColor = {
    FIT:     'var(--green-dim)',
    UNFIT:   'var(--red-dim)',
    MONITOR: 'var(--amber-dim)',
  }[status] || 'var(--border)';
  decisionBar.style.color = {
    FIT:     'var(--green)',
    UNFIT:   'var(--red)',
    MONITOR: 'var(--amber)',
  }[status] || 'var(--text-100)';

  document.getElementById('decision-text').textContent =
    r.final_decision || `${status} — Workshop Code: ${r.workshop_code || 'N/A'}`;

  document.getElementById('export-btn').style.display = 'flex';
}

// ══════════════════════════════════════════════════════════════
// BOUNDING BOX DRAWING
// ══════════════════════════════════════════════════════════════
function drawBoundingBox(bbox, defectScore, status) {
  const img    = document.getElementById('result-img');
  const canvas = document.getElementById('bbox-canvas');
  const legend = document.getElementById('bbox-legend');

  // Sync canvas size to rendered image dimensions
  canvas.width  = img.offsetWidth  || img.naturalWidth;
  canvas.height = img.offsetHeight || img.naturalHeight;

  // Scale from natural coords to displayed coords
  const scaleX = canvas.width  / img.naturalWidth;
  const scaleY = canvas.height / img.naturalHeight;

  const x1 = bbox.xmin * scaleX;
  const y1 = bbox.ymin * scaleY;
  const x2 = bbox.xmax * scaleX;
  const y2 = bbox.ymax * scaleY;
  const w  = x2 - x1;
  const h  = y2 - y1;

  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const color = status === 'UNFIT' ? '#e8364f' : '#f0a500';
  const glow  = status === 'UNFIT' ? 'rgba(232,54,79,0.35)' : 'rgba(240,165,0,0.35)';

  // Outer glow
  ctx.shadowColor  = color;
  ctx.shadowBlur   = 18;

  // Semi-transparent fill
  ctx.fillStyle = glow;
  ctx.fillRect(x1, y1, w, h);

  // Solid border
  ctx.strokeStyle   = color;
  ctx.lineWidth     = 3;
  ctx.shadowBlur    = 0;
  ctx.strokeRect(x1, y1, w, h);

  // Corner accents (YOLO-style)
  const cornerLen = Math.min(w, h) * 0.2;
  ctx.lineWidth = 4;
  ctx.strokeStyle = '#fff';

  // TL
  ctx.beginPath(); ctx.moveTo(x1, y1 + cornerLen); ctx.lineTo(x1, y1); ctx.lineTo(x1 + cornerLen, y1); ctx.stroke();
  // TR
  ctx.beginPath(); ctx.moveTo(x2 - cornerLen, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + cornerLen); ctx.stroke();
  // BL
  ctx.beginPath(); ctx.moveTo(x1, y2 - cornerLen); ctx.lineTo(x1, y2); ctx.lineTo(x1 + cornerLen, y2); ctx.stroke();
  // BR
  ctx.beginPath(); ctx.moveTo(x2 - cornerLen, y2); ctx.lineTo(x2, y2); ctx.lineTo(x2, y2 - cornerLen); ctx.stroke();

  // Label badge above box
  const label = `DEFECT  ${defectScore}% `;
  ctx.font      = 'bold 13px JetBrains Mono, monospace';
  const tw      = ctx.measureText(label).width;
  const lx      = Math.max(x1, 2);
  const ly      = Math.max(y1 - 28, 2);

  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.roundRect(lx, ly, tw + 12, 22, 4);
  ctx.fill();

  ctx.fillStyle = '#fff';
  ctx.fillText(label, lx + 6, ly + 15);

  // Update legend
  legend.innerHTML = `<i class="fa-solid fa-vector-square"></i> Defect region localised via Grad-CAM — Score: <strong>${defectScore}%</strong>`;
  legend.style.color = color;
}

// ══════════════════════════════════════════════════════════════
// CONFIDENCE RING (mini donut)
// ══════════════════════════════════════════════════════════════
function drawConfidenceRing(value, status) {
  const canvas = document.getElementById('confidence-ring');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const cx = 40, cy = 40, r = 32;
  const color = { FIT: '#3db56e', UNFIT: '#e8364f', MONITOR: '#f0a500' }[status] || '#4d91f5';

  ctx.clearRect(0, 0, 80, 80);

  // Background ring
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.strokeStyle = '#1e2538';
  ctx.lineWidth   = 7;
  ctx.stroke();

  // Value arc
  const angle = (value / 100) * Math.PI * 2 - Math.PI / 2;
  ctx.beginPath();
  ctx.arc(cx, cy, r, -Math.PI / 2, angle);
  ctx.strokeStyle = color;
  ctx.lineWidth   = 7;
  ctx.lineCap     = 'round';
  ctx.shadowColor = color;
  ctx.shadowBlur  = 10;
  ctx.stroke();
}

// ══════════════════════════════════════════════════════════════
// DATASET EXPLORER
// ══════════════════════════════════════════════════════════════
async function loadDataset() {
  try {
    const images = await apiFetch('/api/dataset');
    state.datasetCache = images;
    renderDataset(images);
  } catch (e) {
    document.getElementById('dataset-grid').innerHTML =
      `<div class="empty-state"><i class="fa-solid fa-triangle-exclamation"></i><p>${e.message}</p></div>`;
  }
}

function renderDataset(images) {
  const grid = document.getElementById('dataset-grid');
  if (!images.length) {
    grid.innerHTML = `<div class="empty-state"><i class="fa-solid fa-images"></i><p>No images found</p></div>`;
    return;
  }
  grid.innerHTML = images.map(img => `
    <div class="dataset-item ${img.label}"
         onclick="openLightbox('${img.url}', '${img.filename} — ${img.label.toUpperCase()}')">
      <img src="${img.url}" alt="${img.filename}" loading="lazy" />
      <div class="dataset-item-label">
        <span style="color:#aaa;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:90px">${img.filename}</span>
        <span class="label-badge ${img.label}">${img.label.toUpperCase()}</span>
      </div>
    </div>
  `).join('');
}

function filterDataset(label, btn) {
  // Update chip styles
  document.querySelectorAll('.filter-chips .chip').forEach(c => c.classList.remove('active'));
  btn.classList.add('active');

  const filtered = label === 'all'
    ? state.datasetCache
    : state.datasetCache.filter(i => i.label === label);
  renderDataset(filtered);
}

// Lightbox
function openLightbox(url, label) {
  document.getElementById('lightbox-img').src   = url;
  document.getElementById('lightbox-label').textContent = label;
  document.getElementById('lightbox').classList.add('open');
}

function closeLightbox() {
  document.getElementById('lightbox').classList.remove('open');
}

document.addEventListener('keydown', e => {
  if (e.key === 'Escape') closeLightbox();
});

// ══════════════════════════════════════════════════════════════
// INSPECTION HISTORY
// ══════════════════════════════════════════════════════════════
async function loadHistory() {
  try {
    const rows = await apiFetch('/api/history?limit=100');
    const tbody = document.getElementById('history-tbody');

    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="empty-row"><i class="fa-solid fa-inbox"></i> No inspection records found</td></tr>`;
      return;
    }

    tbody.innerHTML = rows.map(r => `
      <tr>
        <td><span style="font-family:'JetBrains Mono',monospace;color:var(--blue)">#${r.id}</span></td>
        <td style="font-size:12px;font-family:'JetBrains Mono',monospace">${formatDate(r.created_at)}</td>
        <td>${r.coach_number || '—'}</td>
        <td style="font-size:12px">${r.zone || '—'}</td>
        <td><span class="recent-status ${r.status}">${r.status}</span></td>
        <td><span style="font-family:'JetBrains Mono',monospace">${r.confidence ?? '—'}%</span></td>
        <td style="font-size:11px;color:var(--text-500)">${r.ai_model ? r.ai_model.split('/')[1]?.split(':')[0] || r.ai_model : 'Local only'}</td>
        <td>
          <button class="btn btn-ghost btn-sm" onclick="viewInspection(${r.id})">
            <i class="fa-solid fa-eye"></i> View
          </button>
        </td>
      </tr>
    `).join('');
  } catch (e) {
    console.warn('History load failed:', e);
  }
}

async function viewInspection(id) {
  try {
    const r = await apiFetch(`/api/inspection/${id}`);
    state.lastResult      = r;
    state.lastInspectionId = id;
    switchTab('inspector');
    setTimeout(() => renderResult(r), 100);
  } catch (e) {
    alert(`Failed to load inspection #${id}: ${e.message}`);
  }
}

// ══════════════════════════════════════════════════════════════
// MODEL TRAINING
// ══════════════════════════════════════════════════════════════
async function startTraining() {
  const btn = document.getElementById('train-btn');
  btn.disabled = true;
  btn.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i> Starting…';

  try {
    await apiFetch('/api/train', { method: 'POST' });
    document.getElementById('train-log-wrap').style.display = 'block';
    document.getElementById('train-log').textContent = '';
    document.getElementById('train-status-text').textContent = 'Training in progress…';
    pollTrainingStatus();
  } catch (e) {
    alert(`Training failed to start: ${e.message}`);
    btn.disabled = false;
    btn.innerHTML = '<i class="fa-solid fa-play"></i> Start Training';
  }
}

async function checkTrainingStatus() {
  try {
    const s = await apiFetch('/api/train/status');
    if (s.done) {
      document.getElementById('train-status-text').textContent = '✅ Model trained successfully!';
      document.getElementById('train-log').textContent = s.log.join('\n');
      document.getElementById('train-progress-bar').style.width = '100%';
      loadStats();
    } else if (s.running) {
      document.getElementById('train-status-text').textContent = 'Training in progress…';
      document.getElementById('train-log-wrap').style.display = 'block';
      document.getElementById('train-log').textContent = s.log.join('\n');
    } else if (s.error) {
      document.getElementById('train-status-text').textContent = `❌ Error: ${s.error}`;
    }
  } catch (e) {
    console.warn('Training status check failed:', e);
  }
}

function pollTrainingStatus() {
  if (state.trainingPollId) clearInterval(state.trainingPollId);
  state.trainingPollId = setInterval(async () => {
    try {
      const s = await apiFetch('/api/train/status');
      const logEl = document.getElementById('train-log');
      const log   = s.log || [];
      logEl.textContent = log.join('\n');
      logEl.scrollTop   = logEl.scrollHeight;

      // Estimate progress from epoch logs (look for "Epoch X/30")
      const lastLog = log[log.length - 1] || '';
      const match   = lastLog.match(/Epoch (\d+)\/(\d+)/);
      if (match) {
        const pct = (parseInt(match[1]) / parseInt(match[2])) * 100;
        document.getElementById('train-progress-bar').style.width = `${pct}%`;
      }

      const btn = document.getElementById('train-btn');
      if (s.done) {
        clearInterval(state.trainingPollId);
        document.getElementById('train-status-text').textContent = '✅ Training complete! Model saved.';
        document.getElementById('train-progress-bar').style.width = '100%';
        btn.disabled = false;
        btn.innerHTML = '<i class="fa-solid fa-play"></i> Re-Train Model';
        loadStats();
        loadModelInfo();
      } else if (s.error) {
        clearInterval(state.trainingPollId);
        document.getElementById('train-status-text').textContent = `❌ ${s.error}`;
        btn.disabled = false;
        btn.innerHTML = '<i class="fa-solid fa-play"></i> Retry Training';
      } else if (s.running) {
        btn.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i> Training…';
      }
    } catch (e) {
      console.warn('Poll error:', e);
    }
  }, 2500);
}

// ══════════════════════════════════════════════════════════════
// SETTINGS
// ══════════════════════════════════════════════════════════════
async function loadModelInfo() {
  try {
    const m = await apiFetch('/api/models');
    const box = document.getElementById('model-info-box');
    box.innerHTML = `
      <div><strong>Local model:</strong> ${m.local_model_exists ? '✅ Trained & loaded' : '⚠️ Not trained yet'}</div>
      <div><strong>Default OpenRouter:</strong> ${m.default}</div>
      <div><strong>Available free models:</strong></div>
      ${Object.entries(m.free_models).map(([k,v]) =>
        `<div style="margin-left:12px;color:var(--blue)">• [${k}] ${v}</div>`
      ).join('')}
    `;
  } catch (e) {
    console.warn('Model info failed:', e);
  }
}

function loadSettings() {
  const saved = JSON.parse(localStorage.getItem('railsense-settings') || '{}');
  if (saved.zone)  document.getElementById('s-default-zone').value  = saved.zone;
  if (saved.depot) document.getElementById('s-default-depot').value = saved.depot;
  if (saved.model) document.getElementById('s-default-model').value = saved.model;
}

function saveSettings() {
  const settings = {
    zone:  document.getElementById('s-default-zone').value,
    depot: document.getElementById('s-default-depot').value,
    model: document.getElementById('s-default-model').value,
  };
  localStorage.setItem('railsense-settings', JSON.stringify(settings));

  // Apply defaults to the inspector form
  if (settings.zone)  document.getElementById('inp-zone').value  = settings.zone;
  if (settings.depot) document.getElementById('inp-depot').value = settings.depot;
  if (settings.model) document.getElementById('inp-ai-model').value = settings.model;

  showToast('Settings saved!');
}

// ══════════════════════════════════════════════════════════════
// EXPORT REPORT
// ══════════════════════════════════════════════════════════════
function exportReport() {
  const r = state.lastResult;
  if (!r) return;

  const now = new Date().toLocaleString('en-IN');
  const win = window.open('', '_blank');
  win.document.write(`
    <html>
    <head>
      <title>RAIL-SENSE Inspection Report — Coach ${r.coach_number || 'N/A'}</title>
      <style>
        body { font-family: Arial, sans-serif; padding: 30px; max-width: 860px; margin: 0 auto; color: #111; }
        h1 { color: #003366; font-size: 22px; border-bottom: 3px solid #003366; padding-bottom: 10px; }
        h2 { color: #003366; font-size: 15px; margin-top: 24px; }
        .header-bar { display: flex; justify-content: space-between; align-items: flex-start; }
        .logo-area { display: flex; flex-direction: column; }
        .badge { display: inline-block; padding: 4px 14px; border-radius: 4px; font-weight: bold; font-size: 14px; }
        .FIT     { background: #d4edda; color: #155724; }
        .UNFIT   { background: #f8d7da; color: #721c24; }
        .MONITOR { background: #fff3cd; color: #856404; }
        table { width: 100%; border-collapse: collapse; margin-top: 12px; }
        td, th { border: 1px solid #ccc; padding: 8px 12px; font-size: 13px; }
        th { background: #003366; color: #fff; text-align: left; }
        .footer { margin-top: 40px; border-top: 2px solid #ccc; padding-top: 16px; font-size: 12px; color: #666; }
        .sig-box { margin-top: 48px; border-top: 1px solid #333; width: 200px; text-align: center; padding-top: 6px; font-size: 12px; }
        img.coupler-img { max-width: 300px; border: 2px solid #ccc; border-radius: 6px; }
        @media print { body { padding: 10px; } }
      </style>
    </head>
    <body>
      <div class="header-bar">
        <div class="logo-area">
          <h1>🚂 RAIL-SENSE — CBC Coupler Inspection Report</h1>
          <p style="color:#555;font-size:13px">Indian Railways | RDSO Compliant | AI-Assisted Mechanical Inspection</p>
        </div>
        <div>
          <span class="badge ${r.status}">${r.status === 'FIT' ? '✅ FIT FOR RUN' : r.status === 'UNFIT' ? '🚨 UNFIT — SEND TO WORKSHOP' : '⚠️ MONITOR CLOSELY'}</span>
          <div style="font-size:12px;margin-top:6px;color:#666">Report ID: #${r.id || 'N/A'}</div>
        </div>
      </div>

      <h2>Coach & Inspection Metadata</h2>
      <table>
        <tr><th>Parameter</th><th>Value</th><th>Parameter</th><th>Value</th></tr>
        <tr><td>Coach Number</td><td>${r.coach_number || '—'}</td><td>Coach Type</td><td>${r.coach_type || 'LHB'}</td></tr>
        <tr><td>Depot / Workshop</td><td>${r.depot || '—'}</td><td>Railway Zone</td><td>${r.zone || '—'}</td></tr>
        <tr><td>Inspector</td><td>${r.inspector_name || '—'}</td><td>Inspection Date</td><td>${now}</td></tr>
      </table>

      <h2>AI Analysis Results</h2>
      <table>
        <tr><th>Parameter</th><th>Value</th></tr>
        <tr><td>Classification Status</td><td>${r.status}</td></tr>
        <tr><td>Model Confidence</td><td>${r.confidence}%</td></tr>
        <tr><td>Defect Score</td><td>${r.defect_score}%</td></tr>
        <tr><td>Rust / Corrosion Level</td><td>${r.rust_level}%</td></tr>
        <tr><td>Edge Anomaly Density</td><td>${r.edge_density}%</td></tr>
        <tr><td>Coupler Alignment</td><td>${r.alignment_ok ? 'NORMAL' : 'DEVIATION DETECTED'}</td></tr>
        <tr><td>Bounding Box</td><td>${r.bbox ? `xmin=${r.bbox.xmin}, ymin=${r.bbox.ymin}, xmax=${r.bbox.xmax}, ymax=${r.bbox.ymax}` : 'None'}</td></tr>
        <tr><td>Risk Assessment</td><td>${r.risk_assessment || '—'}</td></tr>
        <tr><td>AI Model Used</td><td>${r.ai_model || 'Local CNN only'}</td></tr>
        <tr><td>Workshop Code</td><td>${r.workshop_code || 'NONE'}</td></tr>
      </table>

      ${r.ai_checklist && Object.keys(r.ai_checklist).length ? `
      <h2>Mechanical Diagnostic Checklist</h2>
      <table>
        <tr><th>Component</th><th>Status</th><th>Details</th></tr>
        ${Object.entries(r.ai_checklist).map(([k, v]) => `
          <tr><td>${k.replace(/_/g, ' ').toUpperCase()}</td><td>${v.status || '—'}</td><td>${v.detail || '—'}</td></tr>
        `).join('')}
      </table>` : ''}

      ${r.ai_diagnosis ? `<h2>AI Diagnosis</h2><p style="font-size:13px;line-height:1.7">${r.ai_diagnosis}</p>` : ''}
      ${r.ai_action    ? `<h2>Recommended Immediate Action</h2><p style="font-size:13px;color:#721c24;font-weight:bold">${r.ai_action}</p>` : ''}

      <h2>Final Decision</h2>
      <p style="font-size:15px;font-weight:bold">${r.final_decision || r.status}</p>

      <div style="display:flex;gap:48px;margin-top:48px">
        <div class="sig-box">Inspector's Signature</div>
        <div class="sig-box">Supervisor's Signature</div>
        <div class="sig-box">Station Master / TXR</div>
      </div>

      <div class="footer">
        <p>Generated by RAIL-SENSE CBC Coupler AI Inspection System &nbsp;|&nbsp; ${now}</p>
        <p>This report is AI-assisted. Final safety decision must be validated by a certified railway mechanical engineer.</p>
      </div>
      <script>window.onload = () => window.print();<\/script>
    </body>
    </html>
  `);
  win.document.close();
}

// ══════════════════════════════════════════════════════════════
// UTILITIES
// ══════════════════════════════════════════════════════════════
function formatDate(iso, short = false) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (isNaN(d)) return iso;
  if (short) return d.toLocaleDateString('en-IN', { month: 'short', day: 'numeric' });
  return d.toLocaleString('en-IN', {
    day: '2-digit', month: 'short', year: 'numeric',
    hour: '2-digit', minute: '2-digit', hour12: false,
  });
}

function showToast(msg) {
  const t = document.createElement('div');
  t.textContent = msg;
  t.style.cssText = `
    position:fixed;bottom:24px;right:24px;z-index:9999;
    background:hsl(142,68%,45%);color:#fff;padding:10px 20px;
    border-radius:8px;font-family:Outfit,sans-serif;font-size:14px;
    font-weight:600;box-shadow:0 4px 20px rgba(0,0,0,0.4);
    animation:fadeIn 0.2s ease;
  `;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 2800);
}
