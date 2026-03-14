/**
 * ChronicCare Planner — Frontend Application
 * Connects to FastAPI backend for real-time health monitoring
 */

const API = window.location.origin + '/api';

// ─── State ───────────────────────────────────────────────────────────────────
const state = {
    patientId: 'P001',
    patients: [],
    readings: [],
    glucoseHistory: [],
    bpHistory: [],
    hrHistory: [],
    tickCount: 0,
    streaming: true,
    eventSource: null,
    currentPage: 'monitor',
};

// ─── DOM References ──────────────────────────────────────────────────────────
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

// ─── Init ────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    loadPatients();
    setupNavigation();
    setupEventTriggers();
    setupChat();
    startVitalStream();
    checkSystemStatus();
    updateClock();
    setupThemeToggle();
    setInterval(updateClock, 1000);
    setInterval(checkSystemStatus, 15000);
});

// ─── Navigation ──────────────────────────────────────────────────────────────
function setupNavigation() {
    $$('.nav-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const page = btn.dataset.page;
            switchPage(page);
        });
    });

    // Menu toggles for mobile
    $$('.menu-toggle').forEach(btn => {
        btn.addEventListener('click', () => {
            $('#sidebar').classList.toggle('open');
        });
    });

    // Patient selector
    $('#patientSelect').addEventListener('change', (e) => {
        state.patientId = e.target.value;
        state.readings = [];
        state.glucoseHistory = [];
        state.bpHistory = [];
        state.hrHistory = [];
        state.tickCount = 0;
        updatePatientInfo();
        restartStream();
        renderPatientCards();
    });
}

function switchPage(page) {
    state.currentPage = page;
    $$('.nav-btn').forEach(b => b.classList.remove('active'));
    $(`[data-page="${page}"]`).classList.add('active');
    $$('.page').forEach(p => p.classList.remove('active'));
    $(`#page${page.charAt(0).toUpperCase() + page.slice(1)}`).classList.add('active');

    // Close sidebar on mobile
    $('#sidebar').classList.remove('open');
}

// ─── Theme Toggling ──────────────────────────────────────────────────────────
function setupThemeToggle() {
    const btn = $('#themeToggle');
    const moon = $('#moonIcon');
    const sun = $('#sunIcon');

    // Check saved theme or default to light
    const savedTheme = localStorage.getItem('chroniccare-theme');

    if (savedTheme === 'dark') {
        document.body.setAttribute('data-theme', 'dark');
        moon.style.display = 'none';
        sun.style.display = 'inline-block';
    } else {
        document.body.removeAttribute('data-theme');
        moon.style.display = 'inline-block';
        sun.style.display = 'none';
    }

    if (btn) {
        btn.addEventListener('click', () => {
            const isDark = document.body.getAttribute('data-theme') === 'dark';

            if (isDark) {
                document.body.removeAttribute('data-theme');
                localStorage.setItem('chroniccare-theme', 'light');
                moon.style.display = 'inline-block';
                sun.style.display = 'none';
            } else {
                document.body.setAttribute('data-theme', 'dark');
                localStorage.setItem('chroniccare-theme', 'dark');
                moon.style.display = 'none';
                sun.style.display = 'inline-block';
            }
        });
    }
}

// ─── Load Patients ───────────────────────────────────────────────────────────
async function loadPatients() {
    try {
        const res = await fetch(`${API}/patients`);
        const data = await res.json();
        state.patients = data.patients;
        updatePatientSelect();
        updatePatientInfo();
        renderPatientCards();
    } catch (e) {
        console.log('Using local patient data');
        state.patients = [
            { id: 'P001', name: 'Arjun Sharma', age: 52, gender: 'Male', conditions: ['Type 2 Diabetes', 'Hypertension'], targets: { glucose_min: 80, glucose_max: 130, bp_systolic: 130, bp_diastolic: 80 }, medications: [{ name: 'Metformin', dose: '500mg', frequency: 'twice daily' }], lifestyle: { diet: 'Vegetarian, low carb', exercise: '30 min walk, 4x/week', stress_level: 'High' } },
            { id: 'P002', name: 'Priya Mehta', age: 45, gender: 'Female', conditions: ['Type 1 Diabetes'], targets: { glucose_min: 70, glucose_max: 120, bp_systolic: 120, bp_diastolic: 75 }, medications: [{ name: 'Insulin Glargine', dose: '20 units', frequency: 'bedtime' }], lifestyle: { diet: 'Balanced, carb counting', exercise: 'Yoga 3x/week', stress_level: 'Moderate' } },
            { id: 'P003', name: 'Rajesh Kumar', age: 65, gender: 'Male', conditions: ['Type 2 Diabetes', 'Hypertension', 'CKD'], targets: { glucose_min: 90, glucose_max: 150, bp_systolic: 130, bp_diastolic: 80 }, medications: [{ name: 'Insulin Glargine', dose: '30 units', frequency: 'bedtime' }], lifestyle: { diet: 'Low protein', exercise: 'Gentle walk', stress_level: 'Low' } },
            { id: 'P004', name: 'Sneha Reddy', age: 38, gender: 'Female', conditions: ['Gestational Diabetes', 'Mild Hypertension'], targets: { glucose_min: 70, glucose_max: 110, bp_systolic: 120, bp_diastolic: 75 }, medications: [{ name: 'Insulin Aspart', dose: 'per sliding scale', frequency: 'with meals' }], lifestyle: { diet: '6 small meals', exercise: 'Prenatal yoga', stress_level: 'Moderate-High' } },
        ];
        updatePatientSelect();
        updatePatientInfo();
        renderPatientCards();
    }
}

function updatePatientSelect() {
    const select = $('#patientSelect');
    if (!select) return;
    select.innerHTML = state.patients.map(p =>
        `<option value="${p.id}" ${p.id === state.patientId ? 'selected' : ''}>${p.id}: ${p.name} — ${p.conditions.join(' + ')}</option>`
    ).join('');
}

function updatePatientInfo() {
    const patient = state.patients.find(p => p.id === state.patientId);
    if (patient) {
        $('#patientInfo').textContent = `Patient: ${patient.name} · ${patient.conditions.join(' + ')}`;
        const targets = patient.targets || {};
        $('#glucoseTarget').textContent = `Target: ${targets.glucose_min || 80}-${targets.glucose_max || 130}`;
        $('#bpTarget').textContent = `Target: <${targets.bp_systolic || 130}/${targets.bp_diastolic || 80}`;
    }
}

// ─── Vital Stream ────────────────────────────────────────────────────────────
function startVitalStream() {
    if (state.eventSource) {
        state.eventSource.close();
    }

    state.eventSource = new EventSource(`${API}/vitals/${state.patientId}/stream`);

    state.eventSource.onmessage = (event) => {
        const reading = JSON.parse(event.data);
        state.tickCount++;
        state.readings.push(reading);
        if (state.readings.length > 200) state.readings.shift();

        state.glucoseHistory.push(reading.glucose_mgdl);
        state.bpHistory.push(reading.systolic_bp);
        state.hrHistory.push(reading.heart_rate);
        if (state.glucoseHistory.length > 60) state.glucoseHistory.shift();
        if (state.bpHistory.length > 60) state.bpHistory.shift();
        if (state.hrHistory.length > 60) state.hrHistory.shift();

        updateVitalCards(reading);
        updateSparklines();
        updateCharts();
        updateAlerts(reading);
    };

    state.eventSource.onerror = () => {
        console.log('SSE error, falling back to polling');
        state.eventSource.close();
        startPolling();
    };
}

function startPolling() {
    setInterval(async () => {
        try {
            const res = await fetch(`${API}/vitals/${state.patientId}`);
            const reading = await res.json();
            state.tickCount++;
            state.readings.push(reading);
            if (state.readings.length > 200) state.readings.shift();

            state.glucoseHistory.push(reading.glucose_mgdl);
            state.bpHistory.push(reading.systolic_bp);
            state.hrHistory.push(reading.heart_rate);
            if (state.glucoseHistory.length > 60) state.glucoseHistory.shift();
            if (state.bpHistory.length > 60) state.bpHistory.shift();
            if (state.hrHistory.length > 60) state.hrHistory.shift();

            updateVitalCards(reading);
            updateSparklines();
            updateCharts();
            updateAlerts(reading);
        } catch (e) {
            console.log('Polling error, will retry');
        }
    }, 2000);
}

function restartStream() {
    if (state.eventSource) state.eventSource.close();
    startVitalStream();
}

// ─── Update Vitals ───────────────────────────────────────────────────────────
function updateVitalCards(r) {
    // Glucose
    const gVal = $('#glucoseValue');
    gVal.textContent = r.glucose_mgdl.toFixed(1);
    gVal.style.color = colorForGlucose(r.glucose_mgdl);

    const gCard = $('#glucoseCard');
    gCard.className = 'vital-card' + (r.glucose_mgdl > 250 || r.glucose_mgdl < 70 ? ' alert-critical' : r.glucose_mgdl > 180 ? ' alert-warning' : '');

    // Blood Pressure
    const bpVal = $('#bpValue');
    bpVal.textContent = `${r.systolic_bp.toFixed(0)}/${r.diastolic_bp.toFixed(0)}`;
    bpVal.style.color = colorForBP(r.systolic_bp);

    const bpCard = $('#bpCard');
    bpCard.className = 'vital-card' + (r.systolic_bp > 180 ? ' alert-critical' : r.systolic_bp > 140 ? ' alert-warning' : '');

    // Heart Rate
    const hrVal = $('#hrValue');
    hrVal.textContent = r.heart_rate.toFixed(0);
    hrVal.style.color = colorForHR(r.heart_rate);

    // Trends
    if (state.glucoseHistory.length > 2) {
        const prev = state.glucoseHistory[state.glucoseHistory.length - 2];
        const diff = r.glucose_mgdl - prev;
        $('#glucoseTrend').textContent = diff > 0 ? `↑ ${diff.toFixed(1)}` : diff < 0 ? `↓ ${Math.abs(diff).toFixed(1)}` : '→';
        $('#glucoseTrend').style.color = diff > 5 ? '#ff4d6d' : diff < -5 ? '#00ff9d' : '#94a3b8';
    }

    if (state.bpHistory.length > 2) {
        const prev = state.bpHistory[state.bpHistory.length - 2];
        const diff = r.systolic_bp - prev;
        $('#bpTrend').textContent = diff > 0 ? `↑ ${diff.toFixed(0)}` : diff < 0 ? `↓ ${Math.abs(diff).toFixed(0)}` : '→';
        $('#bpTrend').style.color = diff > 3 ? '#ff4d6d' : diff < -3 ? '#00ff9d' : '#94a3b8';
    }

    if (state.hrHistory.length > 2) {
        const prev = state.hrHistory[state.hrHistory.length - 2];
        const diff = r.heart_rate - prev;
        $('#hrTrend').textContent = diff > 0 ? `↑ ${diff.toFixed(0)}` : diff < 0 ? `↓ ${Math.abs(diff).toFixed(0)}` : '→';
    }

    // Status
    const events = {
        normal: ['✅ Normal', '#00ff9d'],
        post_meal_spike: ['🍚 Post-Meal Spike', '#ffb800'],
        stress_spike: ['😰 Stress Spike', '#ff8c42'],
        hypoglycemia: ['⚠️ Hypoglycemia', '#ff4d6d'],
        hypertensive_crisis: ['🔴 HTN Crisis', '#ff4d6d'],
        exercise: ['🏃 Exercise', '#00d4ff'],
    };
    const [label, color] = events[r.event] || ['❓ Unknown', '#94a3b8'];
    const statusEl = $('#eventStatus');
    statusEl.textContent = label;
    statusEl.style.color = color;

    const alertCount = (r.alerts || []).length;
    $('#statusInfo').textContent = alertCount ? `${alertCount} active alert(s)` : 'No active alerts';
    $('#tickCount').textContent = `Tick #${state.tickCount}`;
}

function updateAlerts(r) {
    const alerts = r.alerts || [];
    const banner = $('#alertBanner');
    const badge = $('#alertBadge');

    // Check for autonomous monitor intervention
    const autoDecision = r.autonomous_decision || {};
    const monitorStats = r.monitor_stats || {};

    if (autoDecision.should_intervene) {
        // Autonomous agent decided to intervene!
        const autoHtml = `<div class="alert-item critical" style="background:rgba(168,85,247,0.2);border-left:3px solid #a855f7">
            🤖 <strong>AUTONOMOUS AGENT:</strong> ${autoDecision.reason}
        </div>`;
        banner.style.display = 'block';
        badge.style.display = 'flex';
        $('#alertCount').textContent = (alerts.length + 1);
        const alertsHtml = alerts.map(a => {
            const icon = a.level === 'critical' ? '🚨' : '⚠️';
            return `<div class="alert-item ${a.level}">${icon} ${a.msg}</div>`;
        }).join('');
        $('#alertBannerContent').innerHTML = autoHtml + alertsHtml;
    } else if (alerts.length > 0) {
        banner.style.display = 'block';
        badge.style.display = 'flex';
        $('#alertCount').textContent = alerts.length;
        const html = alerts.map(a => {
            const icon = a.level === 'critical' ? '🚨' : '⚠️';
            return `<div class="alert-item ${a.level}">${icon} ${a.msg}</div>`;
        }).join('');
        $('#alertBannerContent').innerHTML = html;
    } else {
        banner.style.display = 'none';
        badge.style.display = 'none';
    }

    // Update system status with monitor stats
    if (monitorStats.time_in_range_pct !== undefined) {
        const tir = monitorStats.time_in_range_pct;
        const tirEl = document.getElementById('tirDisplay');
        if (tirEl) tirEl.textContent = `TIR: ${tir.toFixed(0)}%`;
    }
    if (r.data_source) {
        const srcEl = document.getElementById('dataSourceDisplay');
        if (srcEl) srcEl.textContent = r.data_source === 'pima_real_dataset' ? '📊 PIMA Dataset' : '📡 Simulator';
    }
}

// ─── Sparkline Charts ────────────────────────────────────────────────────────
function updateSparklines() {
    drawSparkline('glucoseSparkline', state.glucoseHistory, '#00d4ff');
    drawSparkline('bpSparkline', state.bpHistory, '#a78bfa');
    drawSparkline('hrSparkline', state.hrHistory, '#ff4d6d');
}

function drawSparkline(canvasId, data, color) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || data.length < 2) return;

    const ctx = canvas.getContext('2d');
    const w = canvas.width = canvas.offsetWidth * 2;
    const h = canvas.height = 120;
    ctx.clearRect(0, 0, w, h);

    const min = Math.min(...data) - 5;
    const max = Math.max(...data) + 5;
    const range = max - min || 1;

    const points = data.map((v, i) => ({
        x: (i / (data.length - 1)) * w,
        y: h - ((v - min) / range) * (h * 0.85) - h * 0.05,
    }));

    // Gradient fill
    const gradient = ctx.createLinearGradient(0, 0, 0, h);
    gradient.addColorStop(0, color + '30');
    gradient.addColorStop(1, color + '00');

    ctx.beginPath();
    ctx.moveTo(points[0].x, h);
    points.forEach(p => ctx.lineTo(p.x, p.y));
    ctx.lineTo(points[points.length - 1].x, h);
    ctx.fillStyle = gradient;
    ctx.fill();

    // Line
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length; i++) {
        const prev = points[i - 1];
        const curr = points[i];
        const cpx = (prev.x + curr.x) / 2;
        ctx.quadraticCurveTo(prev.x + (curr.x - prev.x) * 0.5, prev.y, cpx, (prev.y + curr.y) / 2);
    }
    ctx.lineTo(points[points.length - 1].x, points[points.length - 1].y);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.stroke();

    // Endpoint dot
    const last = points[points.length - 1];
    ctx.beginPath();
    ctx.arc(last.x, last.y, 4, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.beginPath();
    ctx.arc(last.x, last.y, 7, 0, Math.PI * 2);
    ctx.strokeStyle = color + '50';
    ctx.lineWidth = 2;
    ctx.stroke();
}

// ─── Main Charts ─────────────────────────────────────────────────────────────
function updateCharts() {
    drawChart('glucoseChart', state.glucoseHistory, '#00d4ff', 'Glucose (mg/dL)', [40, 350]);
    drawChart('bpChart', state.bpHistory, '#a78bfa', 'Systolic BP (mmHg)', [80, 220]);
}

function drawChart(canvasId, data, color, label, yRange) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || data.length < 2) return;

    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 2;
    const rect = canvas.parentElement.getBoundingClientRect();
    const w = canvas.width = rect.width * dpr;
    const h = canvas.height = 300;
    canvas.style.width = '100%';
    canvas.style.height = (300 / dpr) + 'px';
    ctx.scale(1, 1);
    ctx.clearRect(0, 0, w, h);

    const pad = { top: 25, right: 15, bottom: 30, left: 50 };
    const plotW = w - pad.left - pad.right;
    const plotH = h - pad.top - pad.bottom;

    const [yMin, yMax] = yRange;
    const yRng = yMax - yMin;

    // Grid lines
    ctx.strokeStyle = 'rgba(255,255,255,0.06)';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
        const y = pad.top + (plotH / 4) * i;
        ctx.beginPath();
        ctx.moveTo(pad.left, y);
        ctx.lineTo(w - pad.right, y);
        ctx.stroke();

        const val = yMax - (yRng / 4) * i;
        ctx.fillStyle = '#64748b';
        ctx.font = '11px JetBrains Mono, monospace';
        ctx.textAlign = 'right';
        ctx.fillText(val.toFixed(0), pad.left - 6, y + 4);
    }

    // Data points
    const points = data.map((v, i) => ({
        x: pad.left + (i / (data.length - 1)) * plotW,
        y: pad.top + plotH - ((v - yMin) / yRng) * plotH,
    }));

    // Gradient fill under line
    const gradient = ctx.createLinearGradient(0, pad.top, 0, h - pad.bottom);
    gradient.addColorStop(0, color + '20');
    gradient.addColorStop(1, 'transparent');

    ctx.beginPath();
    ctx.moveTo(points[0].x, h - pad.bottom);
    points.forEach(p => ctx.lineTo(p.x, p.y));
    ctx.lineTo(points[points.length - 1].x, h - pad.bottom);
    ctx.closePath();
    ctx.fillStyle = gradient;
    ctx.fill();

    // Smooth line
    ctx.beginPath();
    points.forEach((p, i) => {
        if (i === 0) { ctx.moveTo(p.x, p.y); return; }
        const prev = points[i - 1];
        const cpx = (prev.x + p.x) / 2;
        ctx.quadraticCurveTo(prev.x, prev.y, cpx, (prev.y + p.y) / 2);
    });
    ctx.lineTo(points[points.length - 1].x, points[points.length - 1].y);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.stroke();

    // Endpoint glow
    const last = points[points.length - 1];
    ctx.beginPath();
    ctx.arc(last.x, last.y, 4, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.beginPath();
    ctx.arc(last.x, last.y, 8, 0, Math.PI * 2);
    ctx.strokeStyle = color + '40';
    ctx.lineWidth = 2;
    ctx.stroke();
}

// ─── Event Triggers ──────────────────────────────────────────────────────────
function setupEventTriggers() {
    $$('.event-btn').forEach(btn => {
        btn.addEventListener('click', async () => {
            const event = btn.dataset.event;
            const dur = parseInt(btn.dataset.dur);

            btn.style.transform = 'scale(0.95)';
            setTimeout(() => btn.style.transform = '', 200);

            try {
                await fetch(`${API}/events/trigger`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ patient_id: state.patientId, event_type: event, duration: dur }),
                });
            } catch (e) {
                console.log('Trigger error:', e);
            }
        });
    });
}

// ─── AI Agent ────────────────────────────────────────────────────────────────
$('#runAgentBtn').addEventListener('click', runAgent);
$('#runReflexionBtn').addEventListener('click', runReflexion);

async function runAgent() {
    const btn = $('#runAgentBtn');
    const status = $('#agentStatus');
    btn.disabled = true;
    status.className = 'agent-status running';
    status.querySelector('span') || (status.innerHTML = '<div class="agent-status-dot"></div>Analyzing...');
    addLog('Starting AI analysis...');

    try {
        const res = await fetch(`${API}/agent/analyze`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ patient_id: state.patientId }),
        });
        const data = await res.json();

        addLog(`Situation: ${data.situation}`);

        // Render RAG
        if (data.tree_of_thoughts?.rag_context) {
            $('#ragDocs').innerHTML = data.tree_of_thoughts.rag_context
                .map(doc => `<div class="rag-item">"${doc}"</div>`)
                .join('');
            addLog(`Retrieved ${data.tree_of_thoughts.rag_context.length} medical guidelines`);
        }

        // Render Branches
        if (data.tree_of_thoughts?.branches) {
            renderBranches(data.tree_of_thoughts.branches);
            addLog(`Generated ${data.tree_of_thoughts.branches.length} strategy branches`);
            const selected = data.tree_of_thoughts.branches.find(b => b.selected);
            if (selected) addLog(`Selected: ${selected.strategy_name}`);
        }

        // Care Summary
        if (data.quick_response) {
            $('#careSummary').innerHTML = `
                <div style="padding: 0.5rem; line-height: 1.7;">
                    <div style="color: var(--green); font-weight: 600; margin-bottom: 0.4rem;">🩺 AI Recommendation</div>
                    <div>${data.quick_response}</div>
                </div>
            `;
        }

        if (data.logs) data.logs.forEach(l => addLog(l));
        addLog('Analysis complete ✓');

    } catch (e) {
        addLog(`Error: ${e.message}`);
    }

    btn.disabled = false;
    status.className = 'agent-status';
    status.innerHTML = '<div class="agent-status-dot"></div>Ready';
}

function renderBranches(branches) {
    const container = $('#totBranches');
    container.innerHTML = branches.map(b => `
        <div class="branch-card ${b.selected ? 'selected' : ''}">
            <div class="branch-name">${b.strategy_name}</div>
            <div class="branch-desc">${b.description}</div>
            <div class="branch-actions">
                ${b.immediate_actions.slice(0, 3).map(a => `<div class="branch-action">• ${a}</div>`).join('')}
            </div>
            <div class="branch-scores">
                <span class="score-tag" style="color: ${scoreColor(b.effectiveness_score)}">Effectiveness: ${(b.effectiveness_score * 100).toFixed(0)}%</span>
                <span class="score-tag" style="color: ${scoreColor(b.safety_score)}">Safety: ${(b.safety_score * 100).toFixed(0)}%</span>
                <span class="score-tag" style="color: ${scoreColor(b.total_score)}">Score: ${b.total_score.toFixed(2)}</span>
            </div>
        </div>
    `).join('');
}

async function runReflexion() {
    const btn = $('#runReflexionBtn');
    btn.disabled = true;
    addLog('Starting Reflexion self-evaluation...');

    try {
        const res = await fetch(`${API}/agent/reflexion`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ patient_id: state.patientId }),
        });
        const data = await res.json();
        renderReflexion(data);
        addLog(`Reflexion complete — score: ${(data.performance_score * 100).toFixed(0)}%`);
    } catch (e) {
        addLog(`Reflexion error: ${e.message}`);
    }

    btn.disabled = false;
}

function renderReflexion(data) {
    const panel = $('#reflexionPanel');
    panel.style.display = 'block';

    const color = scoreColor(data.performance_score);
    const content = $('#reflexionContent');
    content.innerHTML = `
        <div class="reflexion-score-display">
            <div class="reflexion-score-value" style="color: ${color}">${(data.performance_score * 100).toFixed(0)}%</div>
            <div class="reflexion-score-label">Performance</div>
            <div style="font-size: 0.72rem; color: var(--text-muted); margin-top: 0.5rem;">${data.evaluation_date}</div>
        </div>
        <div class="reflexion-details">
            <div class="reflexion-section">
                <div class="reflexion-section-title" style="color: var(--green);">✅ What Worked</div>
                ${data.what_worked.map(w => `<div>• ${w}</div>`).join('')}
            </div>
            <div class="reflexion-section">
                <div class="reflexion-section-title" style="color: var(--red);">❌ What Failed</div>
                ${data.what_failed.map(w => `<div>• ${w}</div>`).join('')}
            </div>
            <div class="reflexion-section">
                <div class="reflexion-section-title" style="color: var(--amber);">🔧 Improvements</div>
                ${data.improvement_actions.map(a => `<div>• ${a}</div>`).join('')}
            </div>
            <div class="reflexion-note">💭 Agent Note: ${data.agent_note}</div>
        </div>
    `;
}

function addLog(msg) {
    const log = $('#agentLog');
    const entry = document.createElement('div');
    entry.className = 'log-entry';
    const time = new Date().toLocaleTimeString('en-US', { hour12: false });
    entry.textContent = `[${time}] ${msg}`;
    log.appendChild(entry);
    log.scrollTop = log.scrollHeight;
}

// ─── Chat ────────────────────────────────────────────────────────────────────
function setupChat() {
    const input = $('#chatInput');
    const sendBtn = $('#chatSendBtn');

    const send = () => {
        const msg = input.value.trim();
        if (!msg) return;
        input.value = '';
        sendChatMessage(msg);
    };

    sendBtn.addEventListener('click', send);
    input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') send();
    });

    // Suggestion buttons
    $$('.suggestion-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const msg = btn.dataset.msg;
            sendChatMessage(msg);
        });
    });
}

async function sendChatMessage(msg) {
    const messages = $('#chatMessages');

    // Remove welcome if present
    const welcome = messages.querySelector('.chat-welcome');
    if (welcome) welcome.remove();

    // Add user message
    const userMsg = document.createElement('div');
    userMsg.className = 'chat-msg user';
    userMsg.textContent = msg;
    messages.appendChild(userMsg);

    // Add loading
    const loading = document.createElement('div');
    loading.className = 'chat-msg loading';
    loading.innerHTML = '<div class="typing-dots"><span></span><span></span><span></span></div>';
    messages.appendChild(loading);
    messages.scrollTop = messages.scrollHeight;

    try {
        const res = await fetch(`${API}/agent/chat`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ patient_id: state.patientId, message: msg }),
        });
        const data = await res.json();

        loading.remove();
        const assistantMsg = document.createElement('div');
        assistantMsg.className = 'chat-msg assistant';
        assistantMsg.textContent = data.response;
        messages.appendChild(assistantMsg);
    } catch (e) {
        loading.remove();
        const errMsg = document.createElement('div');
        errMsg.className = 'chat-msg assistant';
        errMsg.textContent = 'Unable to connect to the AI agent. Please ensure the backend server is running.';
        messages.appendChild(errMsg);
    }

    messages.scrollTop = messages.scrollHeight;
}

// ─── Patient Cards ───────────────────────────────────────────────────────────
function renderPatientCards() {
    const grid = $('#patientsGrid');
    const avatars = { M: '👨‍⚕️', F: '👩‍⚕️' };
    const conditionClass = (c) => {
        if (c.toLowerCase() === 'prediabetes') return 'prediabetes';
        if (c.toLowerCase().includes('diabetes')) return 'diabetes';
        if (c.toLowerCase().includes('hypertension') || c.toLowerCase().includes('htn')) return 'hypertension';
        if (c.toLowerCase().includes('ckd') || c.toLowerCase().includes('kidney')) return 'ckd';
        if (c.toLowerCase().includes('gestational')) return 'gestational';
        if (c.toLowerCase().includes('obesity')) return 'obesity';
        if (c.toLowerCase().includes('healthy')) return 'healthy';
        return 'default-condition';
    };

    // Build managed patients section
    let html = `
        <div class="patients-section-header">
            <h3 class="patients-section-title">🩺 Active Managed Patients</h3>
            <span class="patients-section-badge">${state.patients.length} monitored</span>
        </div>
        <div class="patients-managed-grid">
    `;

    html += state.patients.map(p => `
        <div class="patient-card ${p.id === state.patientId ? 'active-patient' : ''}" data-pid="${p.id}">
            <div class="patient-avatar" style="background: ${p.id === state.patientId ? 'var(--cyan-dim)' : 'rgba(255,255,255,0.04)'}">
                ${p.gender === 'Male' ? '👨' : '👩'}
            </div>
            <div class="patient-name">${p.name}</div>
            <div class="patient-meta">${p.age} yrs · ${p.gender} · ${p.id}</div>
            <div class="patient-conditions">
                ${p.conditions.map(c => `<span class="condition-tag ${conditionClass(c)}">${c}</span>`).join('')}
            </div>
            <div class="patient-details">
                <div>
                    <div class="patient-detail-label">Glucose Target</div>
                    <div>${p.targets?.glucose_min || '80'}-${p.targets?.glucose_max || '130'} mg/dL</div>
                </div>
                <div>
                    <div class="patient-detail-label">BP Target</div>
                    <div>&lt;${p.targets?.bp_systolic || '130'}/${p.targets?.bp_diastolic || '80'} mmHg</div>
                </div>
                <div>
                    <div class="patient-detail-label">Diet</div>
                    <div>${p.lifestyle?.diet || 'N/A'}</div>
                </div>
                <div>
                    <div class="patient-detail-label">Exercise</div>
                    <div>${p.lifestyle?.exercise || 'N/A'}</div>
                </div>
            </div>
        </div>
    `).join('');

    html += `</div>`;

    // PIMA dataset section placeholder
    html += `
        <div class="patients-section-header" style="margin-top:2rem">
            <h3 class="patients-section-title">📊 UCI PIMA Diabetes Dataset</h3>
            <span class="patients-section-badge pima-badge">Real Data</span>
        </div>
        <div id="pimaStatsBar" class="pima-stats-bar">Loading dataset...</div>
        <div id="pimaGrid" class="pima-patients-grid">
            <div class="pima-loading">
                <div class="typing-dots"><span></span><span></span><span></span></div>
                <p>Loading 768 real patient records...</p>
            </div>
        </div>
    `;

    grid.innerHTML = html;

    // Click to select managed patient
    grid.querySelectorAll('.patient-card').forEach(card => {
        card.addEventListener('click', () => {
            const pid = card.dataset.pid;
            state.patientId = pid;
            $('#patientSelect').value = pid;
            state.readings = [];
            state.glucoseHistory = [];
            state.bpHistory = [];
            state.hrHistory = [];
            state.tickCount = 0;
            updatePatientInfo();
            restartStream();
            renderPatientCards();
        });
    });

    // Load PIMA data
    loadPimaData();
}

async function loadPimaData() {
    try {
        const res = await fetch(`${API}/pima`);
        const data = await res.json();

        const info = data.dataset_info;
        const stats = data.statistics;
        const patients = data.sample_patients;

        // Stats bar
        const statsBar = document.getElementById('pimaStatsBar');
        if (statsBar) {
            statsBar.innerHTML = `
                <div class="pima-stat">
                    <span class="pima-stat-value">${info.total_records}</span>
                    <span class="pima-stat-label">Total Patients</span>
                </div>
                <div class="pima-stat">
                    <span class="pima-stat-value" style="color:#ff4d6d">${info.diabetic}</span>
                    <span class="pima-stat-label">Diabetic</span>
                </div>
                <div class="pima-stat">
                    <span class="pima-stat-value" style="color:#00ff9d">${info.non_diabetic}</span>
                    <span class="pima-stat-label">Non-Diabetic</span>
                </div>
                <div class="pima-stat">
                    <span class="pima-stat-value">${stats.glucose_mean}</span>
                    <span class="pima-stat-label">Avg Glucose</span>
                </div>
                <div class="pima-stat">
                    <span class="pima-stat-value">${stats.bmi_mean}</span>
                    <span class="pima-stat-label">Avg BMI</span>
                </div>
                <div class="pima-stat">
                    <span class="pima-stat-value">${stats.age_range[0]}-${stats.age_range[1]}</span>
                    <span class="pima-stat-label">Age Range</span>
                </div>
            `;
        }

        // Patient grid
        const pimaGrid = document.getElementById('pimaGrid');
        if (pimaGrid) {
            pimaGrid.innerHTML = patients.map(p => {
                const riskColor = p.risk_level === 'High' ? '#ff4d6d' : p.risk_level === 'Moderate' ? '#ffb800' : '#00ff9d';
                const diabIcon = p.diabetic ? '🔴' : '🟢';
                return `
                    <div class="pima-patient-card">
                        <div class="pima-patient-top">
                            <div class="pima-avatar">👩</div>
                            <div>
                                <div class="pima-name">${p.name}</div>
                                <div class="pima-id">${p.pima_id} · ${p.age} yrs · F</div>
                            </div>
                            <div class="pima-risk" style="background:${riskColor}20;color:${riskColor};border:1px solid ${riskColor}40">${p.risk_level}</div>
                        </div>
                        <div class="pima-vitals">
                            <div class="pima-vital">
                                <span class="pima-vital-label">Glucose</span>
                                <span class="pima-vital-value" style="color:${p.glucose_ogtt > 140 ? '#ff4d6d' : p.glucose_ogtt > 120 ? '#ffb800' : '#00ff9d'}">${p.glucose_ogtt}</span>
                            </div>
                            <div class="pima-vital">
                                <span class="pima-vital-label">BP</span>
                                <span class="pima-vital-value">${p.bp_diastolic}</span>
                            </div>
                            <div class="pima-vital">
                                <span class="pima-vital-label">BMI</span>
                                <span class="pima-vital-value" style="color:${p.bmi > 30 ? '#ffb800' : '#00ff9d'}">${p.bmi}</span>
                            </div>
                            <div class="pima-vital">
                                <span class="pima-vital-label">Insulin</span>
                                <span class="pima-vital-value">${p.insulin}</span>
                            </div>
                        </div>
                        <div class="pima-conditions">
                            ${diabIcon} ${p.diabetic ? 'Diabetic' : 'Non-Diabetic'}${p.conditions.length > 1 ? ' · ' + p.conditions.filter(c => c !== 'Type 2 Diabetes').join(', ') : ''}
                        </div>
                    </div>
                `;
            }).join('');
        }

    } catch (e) {
        console.log('Could not load PIMA data:', e);
        const pimaGrid = document.getElementById('pimaGrid');
        if (pimaGrid) {
            pimaGrid.innerHTML = '<div class="pima-loading">Could not load PIMA dataset. Check backend connection.</div>';
        }
    }
}

// ─── System Status ───────────────────────────────────────────────────────────
async function checkSystemStatus() {
    try {
        const res = await fetch(`${API}/status`);
        const data = await res.json();

        const dot = $('#ollamaStatus');
        const label = $('#ollamaLabel');

        if (data.ollama) {
            dot.className = 'status-dot active';
            label.textContent = 'ChronicCare-LLM Active';
        } else {
            dot.className = 'status-dot';
            label.textContent = 'ChronicCare-LLM Offline';
        }
    } catch (e) {
        $('#ollamaStatus').className = 'status-dot';
        $('#ollamaLabel').textContent = 'Backend Offline';
    }
}

// ─── Helpers ─────────────────────────────────────────────────────────────────
function colorForGlucose(val) {
    if (val < 70 || val > 250) return '#ff4d6d';
    if (val < 80 || val > 180) return '#ffb800';
    return '#00ff9d';
}

function colorForBP(sys) {
    if (sys > 180) return '#ff4d6d';
    if (sys > 140) return '#ffb800';
    return '#00ff9d';
}

function colorForHR(hr) {
    if (hr > 120 || hr < 50) return '#ff4d6d';
    if (hr > 100) return '#ffb800';
    return '#00d4ff';
}

function scoreColor(score) {
    if (score >= 0.8) return '#00ff9d';
    if (score >= 0.6) return '#ffb800';
    return '#ff4d6d';
}

function updateClock() {
    const now = new Date();
    $('#currentTime').textContent = now.toLocaleTimeString('en-US', { hour12: false });
}
