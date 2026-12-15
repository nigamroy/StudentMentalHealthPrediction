/**
 * ============================================================================
 * MindPulse Sanctuary — Interactive Therapeutic Dashboard Logic (Vanilla JS)
 * ============================================================================
 * Powers:
 *  1. Live FastAPI Health & R² / MAE Metrics Pill (`GET /api/health`)
 *  2. Soothing Botanical Sage Daylight <-> Evening Forest Theme Toggle
 *  3. Live 24-Hour Circadian Time-Allocation Stacked Bar
 *  4. Real-Time Morphing 5-Axis SVG Wellness Radar Chart
 *  5. Animated Keras MLP (`12D -> 128 -> 64 -> 32 -> Score`) Synaptic Pulse SVG
 *  6. Interactive What-If Habit Optimizer (Counterfactual AI Simulation)
 *  7. Recent Inference Runs Comparison Strip & Auto-Initial Prediction
 * ============================================================================
 */

(function () {
  if (window.__SMHP_APP_INIT__) return;
  window.__SMHP_APP_INIT__ = true;

  const SVG_NS = "http://www.w3.org/2000/svg";
  const API_ENDPOINTS = {
    health: "/api/health",
    predict: "/api/predict",
  };

  const GAUGE_RADIUS = 76;
  const GAUGE_CIRCUMFERENCE = 2 * Math.PI * GAUGE_RADIUS;

  const SAMPLE_PRESETS = {
    balanced: {
      label: "Balanced Student",
      data: {
        Age: 21,
        Gender: "Male",
        Country: "India",
        Academic_Level: "Undergraduate",
        Most_Used_Platform: "Instagram",
        Purpose_Of_Use: "Entertainment",
        Avg_Daily_Usage_Hours: 4.2,
        Daily_Unlocks: 135,
        Study_Hours: 4.0,
        Physical_Activity_Hours: 1.8,
        Sleep_Hours_Per_Night: 7.2,
        Stress_Level: "Medium",
      },
    },
    scroller: {
      label: "Heavy Scroller / Sleep Deprived",
      data: {
        Age: 19,
        Gender: "Female",
        Country: "USA",
        Academic_Level: "Undergraduate",
        Most_Used_Platform: "TikTok",
        Purpose_Of_Use: "Entertainment",
        Avg_Daily_Usage_Hours: 7.8,
        Daily_Unlocks: 245,
        Study_Hours: 1.2,
        Physical_Activity_Hours: 0.4,
        Sleep_Hours_Per_Night: 4.8,
        Stress_Level: "Very High",
      },
    },
    grad: {
      label: "Focused Grad Student",
      data: {
        Age: 24,
        Gender: "Female",
        Country: "Canada",
        Academic_Level: "Graduate",
        Most_Used_Platform: "LinkedIn",
        Purpose_Of_Use: "Education",
        Avg_Daily_Usage_Hours: 1.8,
        Daily_Unlocks: 75,
        Study_Hours: 6.5,
        Physical_Activity_Hours: 2.4,
        Sleep_Hours_Per_Night: 8.2,
        Stress_Level: "Low",
      },
    },
  };

  const SLIDER_FORMATTERS = {
    Age: (v) => `${parseInt(v, 10)} yrs`,
    Avg_Daily_Usage_Hours: (v) => `${parseFloat(v).toFixed(1)} hrs/day`,
    Daily_Unlocks: (v) => `${parseInt(v, 10)} unlocks`,
    Sleep_Hours_Per_Night: (v) => `${parseFloat(v).toFixed(1)} hrs/night`,
    Study_Hours: (v) => `${parseFloat(v).toFixed(1)} hrs/day`,
    Physical_Activity_Hours: (v) => `${parseFloat(v).toFixed(1)} hrs/day`,
  };

  let currentDisplayedScore = 0;
  let scoreAnimationFrameId = null;
  let lastPredictedPayload = null;
  let lastPredictedScore = null;
  let pendingOptimizedPayload = null;
  const recentRuns = [];
  let mlpGraph = { layers: [], edges: [] };

  const dom = {};

  function cacheDom() {
    dom.healthBadge = document.getElementById("health-badge");
    dom.healthText = document.getElementById("health-text");
    dom.metricsPill = document.getElementById("metrics-pill");
    dom.artifactsBanner = document.getElementById("artifacts-banner");
    dom.recheckHealthBtn = document.getElementById("recheck-health-btn");

    dom.themeToggle = document.getElementById("theme-toggle");
    dom.iconSun = document.getElementById("icon-sun");
    dom.iconMoon = document.getElementById("icon-moon");
    dom.themeLabel = document.getElementById("theme-label");

    dom.dayLoadBadge = document.getElementById("day-load-badge");
    dom.segSleep = document.getElementById("seg-sleep");
    dom.segScreen = document.getElementById("seg-screen");
    dom.segStudy = document.getElementById("seg-study");
    dom.segExercise = document.getElementById("seg-exercise");
    dom.segFree = document.getElementById("seg-free");
    dom.legSleep = document.getElementById("leg-sleep");
    dom.legScreen = document.getElementById("leg-screen");
    dom.legStudy = document.getElementById("leg-study");
    dom.legExercise = document.getElementById("leg-exercise");
    dom.legFree = document.getElementById("leg-free");

    dom.form = document.getElementById("prediction-form");
    dom.predictBtn = document.getElementById("predict-btn");
    dom.predictBtnText = document.getElementById("predict-btn-text");
    dom.btnSpinner = document.getElementById("btn-spinner");
    dom.resetBtn = document.getElementById("reset-btn");
    dom.presetButtons = document.querySelectorAll(".preset-btn");
    dom.presetStatusChip = document.getElementById("preset-status-chip");
    dom.stressPills = document.querySelectorAll(".stress-pill");
    dom.stressSelect = document.getElementById("Stress_Level");

    dom.resultsCard = document.getElementById("results-card");
    dom.tierBadge = document.getElementById("tier-badge");
    dom.errorBox = document.getElementById("error-box");
    dom.errorTitle = document.getElementById("error-title");
    dom.errorMessage = document.getElementById("error-message");

    dom.gaugeProgress = document.getElementById("gauge-progress");
    dom.scoreNumber = document.getElementById("score-number");
    dom.gaugeSublabel = document.getElementById("gauge-sublabel");

    dom.snapScreen = document.getElementById("snap-screen");
    dom.snapSleep = document.getElementById("snap-sleep");
    dom.snapStress = document.getElementById("snap-stress");

    dom.whatifPanel = document.getElementById("whatif-panel");
    dom.whatifBtn = document.getElementById("whatif-btn");
    dom.whatifBtnLabel = document.getElementById("whatif-btn-label");
    dom.whatifResult = document.getElementById("whatif-result");
    dom.whatifBaseScore = document.getElementById("whatif-base-score");
    dom.whatifOptScore = document.getElementById("whatif-opt-score");
    dom.whatifDeltaBadge = document.getElementById("whatif-delta-badge");
    dom.whatifTweaksDesc = document.getElementById("whatif-tweaks-desc");
    dom.whatifApplyBtn = document.getElementById("whatif-apply-btn");

    dom.recentRunsPanel = document.getElementById("recent-runs-panel");
    dom.recentRunsList = document.getElementById("recent-runs-list");

    dom.radarGridRings = document.getElementById("radar-grid-rings");
    dom.radarSpokes = document.getElementById("radar-spokes");
    dom.radarBenchmarkPoly = document.getElementById("radar-benchmark-poly");
    dom.radarStudentPoly = document.getElementById("radar-student-poly");
    dom.radarDots = document.getElementById("radar-dots");
    dom.radarLabels = document.getElementById("radar-labels");

    dom.mlpCard = document.querySelector(".mlp-card");
    dom.mlpStatusPill = document.getElementById("mlp-status-pill");
    dom.mlpEdges = document.getElementById("mlp-edges");
    dom.mlpPulses = document.getElementById("mlp-pulses");
    dom.mlpNodes = document.getElementById("mlp-nodes");
    dom.mlpLayerLabels = document.getElementById("mlp-layer-labels");

    dom.resultSummary = document.getElementById("result-summary");
    dom.insightsList = document.getElementById("insights-list");
    dom.jsonRequestPreview = document.getElementById("json-request-preview");
    dom.jsonResponsePreview = document.getElementById("json-response-preview");
  }

  // --------------------------------------------------------------------------
  // Theme Switcher (Default: Soothing Botanical Light <-> Evening Forest Dark)
  // --------------------------------------------------------------------------
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    if (!dom.themeToggle) return;
    if (theme === "dark") {
      dom.iconSun.classList.remove("hidden");
      dom.iconMoon.classList.add("hidden");
      dom.themeLabel.textContent = "Sage Daylight";
    } else {
      dom.iconSun.classList.add("hidden");
      dom.iconMoon.classList.remove("hidden");
      dom.themeLabel.textContent = "Evening Calm";
    }
  }

  function toggleTheme() {
    const current = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(current === "light" ? "dark" : "light");
  }

  // --------------------------------------------------------------------------
  // 5-Axis SVG Behavioral Radar Chart
  // --------------------------------------------------------------------------
  const RADAR_AXES = [
    { label: "Sleep", angleDeg: -90 },
    { label: "Screen Calm", angleDeg: -18 },
    { label: "Study Flow", angleDeg: 54 },
    { label: "Movement", angleDeg: 126 },
    { label: "Low Stress", angleDeg: 198 },
  ];
  const RADAR_CX = 130;
  const RADAR_CY = 124;
  const RADAR_MAX_R = 76;

  function polarToXY(angleDeg, radius) {
    const rad = (angleDeg * Math.PI) / 180;
    return [RADAR_CX + radius * Math.cos(rad), RADAR_CY + radius * Math.sin(rad)];
  }

  function initRadarScaffold() {
    if (!dom.radarGridRings) return;
    dom.radarGridRings.innerHTML = "";
    dom.radarSpokes.innerHTML = "";
    dom.radarLabels.innerHTML = "";

    [0.25, 0.5, 0.75, 1.0].forEach((level) => {
      const poly = document.createElementNS(SVG_NS, "polygon");
      const pts = RADAR_AXES.map((a) => polarToXY(a.angleDeg, RADAR_MAX_R * level).join(",")).join(" ");
      poly.setAttribute("points", pts);
      poly.setAttribute("class", "radar-grid-ring");
      dom.radarGridRings.appendChild(poly);
    });

    RADAR_AXES.forEach((a) => {
      const [x2, y2] = polarToXY(a.angleDeg, RADAR_MAX_R);
      const line = document.createElementNS(SVG_NS, "line");
      line.setAttribute("x1", String(RADAR_CX));
      line.setAttribute("y1", String(RADAR_CY));
      line.setAttribute("x2", x2.toFixed(1));
      line.setAttribute("y2", y2.toFixed(1));
      line.setAttribute("class", "radar-spoke");
      dom.radarSpokes.appendChild(line);

      const [lx, ly] = polarToXY(a.angleDeg, RADAR_MAX_R + 19);
      const txt = document.createElementNS(SVG_NS, "text");
      txt.setAttribute("x", lx.toFixed(1));
      txt.setAttribute("y", (ly + 3).toFixed(1));
      txt.setAttribute("text-anchor", "middle");
      txt.setAttribute("class", "radar-axis-label");
      txt.textContent = a.label;
      dom.radarLabels.appendChild(txt);
    });

    const benchScores = [0.9, 0.85, 0.82, 0.85, 0.88];
    const benchPts = RADAR_AXES.map((a, i) =>
      polarToXY(a.angleDeg, RADAR_MAX_R * benchScores[i]).join(",")
    ).join(" ");
    dom.radarBenchmarkPoly.setAttribute("points", benchPts);
  }

  function updateRadarChart(payload) {
    if (!dom.radarStudentPoly) return;

    const sleepNorm = Math.max(0.12, Math.min(1, 1 - Math.abs(payload.Sleep_Hours_Per_Night - 8.2) / 5.2));
    const screenNorm = Math.max(
      0.1,
      Math.min(1, 1 - (payload.Avg_Daily_Usage_Hours / 11.5) * 0.72 - (payload.Daily_Unlocks / 300) * 0.28)
    );
    const studyNorm = Math.max(0.15, Math.min(1, 1 - Math.abs(payload.Study_Hours - 5.5) / 6.5));
    const moveNorm = Math.max(0.12, Math.min(1, payload.Physical_Activity_Hours / 2.6));
    const stressMap = { Low: 0.96, Medium: 0.7, High: 0.4, "Very High": 0.16 };
    const stressNorm = stressMap[payload.Stress_Level] || 0.5;

    const scores = [sleepNorm, screenNorm, studyNorm, moveNorm, stressNorm];
    const coords = RADAR_AXES.map((a, i) => polarToXY(a.angleDeg, RADAR_MAX_R * scores[i]));
    dom.radarStudentPoly.setAttribute(
      "points",
      coords.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ")
    );

    dom.radarDots.innerHTML = "";
    coords.forEach(([x, y]) => {
      const dot = document.createElementNS(SVG_NS, "circle");
      dot.setAttribute("cx", x.toFixed(1));
      dot.setAttribute("cy", y.toFixed(1));
      dot.setAttribute("r", "3.6");
      dot.setAttribute("class", "radar-vertex-dot");
      dom.radarDots.appendChild(dot);
    });
  }

  // --------------------------------------------------------------------------
  // Live 24-Hour Day Allocation Stacked Bar
  // --------------------------------------------------------------------------
  function updateDayAllocationBar(payload) {
    if (!dom.segSleep) return;
    const sleep = payload.Sleep_Hours_Per_Night;
    const screen = payload.Avg_Daily_Usage_Hours;
    const study = payload.Study_Hours;
    const exercise = payload.Physical_Activity_Hours;
    const tracked = sleep + screen + study + exercise;
    const denom = Math.max(24, tracked);
    const free = Math.max(0, 24 - tracked);

    dom.segSleep.style.width = `${((sleep / denom) * 100).toFixed(1)}%`;
    dom.segScreen.style.width = `${((screen / denom) * 100).toFixed(1)}%`;
    dom.segStudy.style.width = `${((study / denom) * 100).toFixed(1)}%`;
    dom.segExercise.style.width = `${((exercise / denom) * 100).toFixed(1)}%`;
    dom.segFree.style.width = `${((free / denom) * 100).toFixed(1)}%`;

    dom.legSleep.textContent = `${sleep.toFixed(1)}h`;
    dom.legScreen.textContent = `${screen.toFixed(1)}h`;
    dom.legStudy.textContent = `${study.toFixed(1)}h`;
    dom.legExercise.textContent = `${exercise.toFixed(1)}h`;
    dom.legFree.textContent = `${free.toFixed(1)}h`;

    dom.dayLoadBadge.classList.remove("load-healthy", "load-caution", "load-overload");
    if (tracked > 24.0) {
      dom.dayLoadBadge.classList.add("load-overload");
      dom.dayLoadBadge.textContent = `${tracked.toFixed(1)}h > 24h • Overlapping Schedule`;
    } else if (screen >= 6.0 || sleep < 6.0) {
      dom.dayLoadBadge.classList.add("load-caution");
      dom.dayLoadBadge.textContent = `${tracked.toFixed(1)}h Tracked • Recovery Strain`;
    } else {
      dom.dayLoadBadge.classList.add("load-healthy");
      dom.dayLoadBadge.textContent = `${tracked.toFixed(1)}h Tracked • Restorative Rhythm`;
    }
  }

  // --------------------------------------------------------------------------
  // Animated Keras MLP Forward-Pass Topology (`12D -> 128 -> 64 -> 32 -> 1`)
  // --------------------------------------------------------------------------
  function initMlpTopology() {
    if (!dom.mlpNodes) return;
    const specs = [
      { x: 30, count: 5, label: "12D In" },
      { x: 96, count: 6, label: "128 ReLU" },
      { x: 162, count: 5, label: "64 ReLU" },
      { x: 218, count: 4, label: "32 ReLU" },
      { x: 258, count: 1, label: "Score" },
    ];

    dom.mlpEdges.innerHTML = "";
    dom.mlpNodes.innerHTML = "";
    dom.mlpLayerLabels.innerHTML = "";
    mlpGraph = { layers: [], edges: [] };

    specs.forEach((spec, layerIdx) => {
      const nodes = [];
      const span = (spec.count - 1) * 26;
      const startY = 92 - span / 2;
      for (let i = 0; i < spec.count; i++) {
        const y = startY + i * 26;
        const circle = document.createElementNS(SVG_NS, "circle");
        circle.setAttribute("cx", String(spec.x));
        circle.setAttribute("cy", String(y));
        circle.setAttribute("r", layerIdx === specs.length - 1 ? "7" : "4.6");
        circle.setAttribute(
          "class",
          layerIdx === specs.length - 1 ? "mlp-node node-output" : "mlp-node"
        );
        dom.mlpNodes.appendChild(circle);
        nodes.push({ x: spec.x, y, el: circle });
      }
      mlpGraph.layers.push(nodes);

      const lbl = document.createElementNS(SVG_NS, "text");
      lbl.setAttribute("x", String(spec.x));
      lbl.setAttribute("y", "192");
      lbl.setAttribute("class", "mlp-layer-text");
      lbl.textContent = spec.label;
      dom.mlpLayerLabels.appendChild(lbl);
    });

    for (let l = 0; l < mlpGraph.layers.length - 1; l++) {
      const curr = mlpGraph.layers[l];
      const next = mlpGraph.layers[l + 1];
      curr.forEach((a) => {
        next.forEach((b) => {
          const edge = document.createElementNS(SVG_NS, "line");
          edge.setAttribute("x1", String(a.x));
          edge.setAttribute("y1", String(a.y));
          edge.setAttribute("x2", String(b.x));
          edge.setAttribute("y2", String(b.y));
          edge.setAttribute("class", "mlp-edge");
          dom.mlpEdges.appendChild(edge);
          mlpGraph.edges.push({ stage: l, x1: a.x, y1: a.y, x2: b.x, y2: b.y });
        });
      });
    }
  }

  function triggerMlpPulseAnimation(finalScore) {
    if (!dom.mlpPulses || mlpGraph.layers.length === 0) return;
    dom.mlpCard.classList.add("is-pulsing");
    dom.mlpStatusPill.classList.add("mlp-firing");
    dom.mlpStatusPill.textContent = "Forward Pass…";
    dom.mlpPulses.innerHTML = "";

    const sampledEdges = mlpGraph.edges.filter((_, idx) => idx % 3 === 0);
    const particles = sampledEdges.map((e) => {
      const dot = document.createElementNS(SVG_NS, "circle");
      dot.setAttribute("r", "2.4");
      dot.setAttribute("class", "mlp-signal-dot");
      dot.style.opacity = "0";
      dom.mlpPulses.appendChild(dot);
      return { ...e, el: dot };
    });

    const stageMs = 150;
    const totalStages = mlpGraph.layers.length - 1;
    const start = performance.now();

    function tick(now) {
      const elapsed = now - start;
      const activeLayer = Math.min(mlpGraph.layers.length - 1, Math.floor(elapsed / stageMs));

      mlpGraph.layers.forEach((nodes, idx) => {
        nodes.forEach((n) => n.el.classList.toggle("node-active", idx === activeLayer));
      });

      particles.forEach((p) => {
        const local = (elapsed - p.stage * stageMs) / stageMs;
        if (local >= 0 && local <= 1) {
          const x = p.x1 + (p.x2 - p.x1) * local;
          const y = p.y1 + (p.y2 - p.y1) * local;
          p.el.setAttribute("cx", x.toFixed(1));
          p.el.setAttribute("cy", y.toFixed(1));
          p.el.style.opacity = "0.95";
        } else {
          p.el.style.opacity = "0";
        }
      });

      if (elapsed < totalStages * stageMs + 140) {
        requestAnimationFrame(tick);
      } else {
        dom.mlpPulses.innerHTML = "";
        mlpGraph.layers.forEach((nodes) => nodes.forEach((n) => n.el.classList.remove("node-active")));
        dom.mlpCard.classList.remove("is-pulsing");
        dom.mlpStatusPill.classList.remove("mlp-firing");
        dom.mlpStatusPill.textContent =
          typeof finalScore === "number" ? `Out: ${finalScore.toFixed(2)} / 10` : "Idle • 4 Layers";
      }
    }

    requestAnimationFrame(tick);
  }

  // --------------------------------------------------------------------------
  // Health Probe (`GET /api/health`)
  // --------------------------------------------------------------------------
  function formatMetricsText(metricsObj) {
    if (!metricsObj || typeof metricsObj !== "object") return null;
    const src = metricsObj.test_metrics || metricsObj.metrics || metricsObj;
    const r2 = typeof src.r2 === "number" ? src.r2 : src.r2_score;
    const mae = typeof src.mae === "number" ? src.mae : src.test_mae;
    const parts = [];
    if (typeof r2 === "number") parts.push(`R² ${r2.toFixed(3)}`);
    if (typeof mae === "number") parts.push(`MAE ${mae.toFixed(2)}`);
    return parts.length ? parts.join(" · ") : null;
  }

  function applyHealthUI({ state, metrics = null }) {
    dom.healthBadge.classList.remove("status-loading", "status-ready", "status-awaiting", "status-offline");
    if (state === "ready") {
      dom.healthBadge.classList.add("status-ready");
      dom.healthText.textContent = "Model Ready";
      dom.artifactsBanner.classList.add("hidden");
      const label = formatMetricsText(metrics);
      if (label) {
        dom.metricsPill.textContent = label;
        dom.metricsPill.classList.remove("hidden");
      }
    } else if (state === "awaiting") {
      dom.healthBadge.classList.add("status-awaiting");
      dom.healthText.textContent = "Awaiting Colab Artifacts";
      dom.metricsPill.classList.add("hidden");
      dom.artifactsBanner.classList.remove("hidden");
    } else {
      dom.healthBadge.classList.add("status-offline");
      dom.healthText.textContent = "API Offline";
      dom.metricsPill.classList.add("hidden");
    }
  }

  async function checkModelHealth(autoPredictOnReady = false) {
    try {
      const res = await fetch(API_ENDPOINTS.health, { headers: { Accept: "application/json" } });
      if (!res.ok) {
        applyHealthUI({ state: "offline" });
        return;
      }
      const data = await res.json();
      if (data.artifacts_loaded === true) {
        applyHealthUI({ state: "ready", metrics: data.metrics });
        if (autoPredictOnReady && lastPredictedScore === null) {
          runInference(buildRequestPayload(), { recordHistory: true });
        }
      } else {
        applyHealthUI({ state: "awaiting" });
      }
    } catch (_e) {
      applyHealthUI({ state: "offline" });
    }
  }

  // --------------------------------------------------------------------------
  // Form State, Stress Pills & Live Visual Sync
  // --------------------------------------------------------------------------
  function updateSliderUI(sliderEl) {
    const min = parseFloat(sliderEl.min) || 0;
    const max = parseFloat(sliderEl.max) || 100;
    const val = parseFloat(sliderEl.value) || 0;
    const pct = ((val - min) / (max - min)) * 100;
    sliderEl.style.setProperty("--fill-percent", `${Math.max(0, Math.min(100, pct))}%`);

    const out = document.getElementById(`${sliderEl.id}-value`);
    const fmt = SLIDER_FORMATTERS[sliderEl.id];
    if (out && fmt) out.textContent = fmt(sliderEl.value);
  }

  function syncStressPillsUI(stressVal) {
    dom.stressPills.forEach((pill) => {
      pill.classList.toggle("active", pill.dataset.stress === stressVal);
    });
  }

  function buildRequestPayload() {
    return {
      Age: parseInt(document.getElementById("Age").value, 10),
      Gender: document.getElementById("Gender").value,
      Country: document.getElementById("Country").value,
      Academic_Level: document.getElementById("Academic_Level").value,
      Most_Used_Platform: document.getElementById("Most_Used_Platform").value,
      Purpose_Of_Use: document.getElementById("Purpose_Of_Use").value,
      Avg_Daily_Usage_Hours: Number(parseFloat(document.getElementById("Avg_Daily_Usage_Hours").value).toFixed(1)),
      Daily_Unlocks: parseInt(document.getElementById("Daily_Unlocks").value, 10),
      Study_Hours: Number(parseFloat(document.getElementById("Study_Hours").value).toFixed(1)),
      Physical_Activity_Hours: Number(parseFloat(document.getElementById("Physical_Activity_Hours").value).toFixed(1)),
      Sleep_Hours_Per_Night: Number(parseFloat(document.getElementById("Sleep_Hours_Per_Night").value).toFixed(1)),
      Stress_Level: document.getElementById("Stress_Level").value,
    };
  }

  function populateFormFromPayload(payload, chipText = "Custom Student Profile") {
    Object.entries(payload).forEach(([id, val]) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.value = String(val);
      if (el.type === "range") updateSliderUI(el);
    });
    syncStressPillsUI(payload.Stress_Level);
    dom.presetStatusChip.textContent = chipText;
    syncLiveTelemetry();
  }

  function syncLiveTelemetry() {
    const payload = buildRequestPayload();
    dom.snapScreen.textContent = `${payload.Avg_Daily_Usage_Hours.toFixed(1)}h / day`;
    dom.snapSleep.textContent = `${payload.Sleep_Hours_Per_Night.toFixed(1)}h / night`;
    dom.snapStress.textContent = `${payload.Physical_Activity_Hours.toFixed(1)}h • ${payload.Stress_Level}`;
    dom.jsonRequestPreview.textContent = JSON.stringify(payload, null, 2);
    updateDayAllocationBar(payload);
    updateRadarChart(payload);
  }

  function applyPreset(presetKey, autoRun = false) {
    const preset = SAMPLE_PRESETS[presetKey];
    if (!preset) return;
    dom.presetButtons.forEach((b) => b.classList.toggle("active", b.dataset.preset === presetKey));
    populateFormFromPayload(preset.data, `Preset: ${preset.label}`);
    if (autoRun) runInference(buildRequestPayload(), { recordHistory: true });
  }

  // --------------------------------------------------------------------------
  // Gauge, Tier Themes, What-If Habit Optimizer & Recent Runs
  // --------------------------------------------------------------------------
  function resolveTierTheme(categoryStr, score) {
    const norm = (categoryStr || "").trim().toLowerCase();
    if (norm === "thriving" || (!norm && score >= 7.5)) {
      return { label: "Thriving", cardClass: "tier-thriving", badgeClass: "badge-thriving", sublabel: "Restorative Harmony" };
    }
    if (norm === "balanced" || (!norm && score >= 6.0)) {
      return { label: "Balanced", cardClass: "tier-balanced", badgeClass: "badge-balanced", sublabel: "Steady Daily Rhythm" };
    }
    if (norm === "strained" || (!norm && score >= 4.8)) {
      return { label: "Strained", cardClass: "tier-strained", badgeClass: "badge-strained", sublabel: "Needs Gentle Recovery" };
    }
    return { label: categoryStr || "High Risk", cardClass: "tier-risk", badgeClass: "badge-risk", sublabel: "Prioritize Rest & Care" };
  }

  function animateScoreGauge(targetScore) {
    const clamped = Math.max(0, Math.min(10, Number(targetScore) || 0));
    const dashOffset = GAUGE_CIRCUMFERENCE * (1 - clamped / 10);
    dom.gaugeProgress.style.strokeDasharray = `${GAUGE_CIRCUMFERENCE.toFixed(2)}`;
    dom.gaugeProgress.style.strokeDashoffset = `${dashOffset.toFixed(2)}`;

    if (scoreAnimationFrameId) cancelAnimationFrame(scoreAnimationFrameId);
    const startScore = currentDisplayedScore;
    const startTime = performance.now();
    const duration = 680;

    function step(now) {
      const t = Math.min(1, (now - startTime) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      const val = startScore + (clamped - startScore) * eased;
      dom.scoreNumber.textContent = val.toFixed(2);
      if (t < 1) {
        scoreAnimationFrameId = requestAnimationFrame(step);
      } else {
        currentDisplayedScore = clamped;
        dom.scoreNumber.textContent = clamped.toFixed(2);
      }
    }
    scoreAnimationFrameId = requestAnimationFrame(step);
  }

  function buildWhatIfCandidate(base) {
    const tweaks = [];
    const next = { ...base };

    if (next.Avg_Daily_Usage_Hours > 2.5) {
      const cut = Math.min(2.0, Number((next.Avg_Daily_Usage_Hours - 2.0).toFixed(1)));
      next.Avg_Daily_Usage_Hours = Number((next.Avg_Daily_Usage_Hours - cut).toFixed(1));
      next.Daily_Unlocks = Math.max(45, Math.round(next.Daily_Unlocks * 0.72));
      tweaks.push(`-${cut.toFixed(1)}h screen`);
    }
    if (next.Sleep_Hours_Per_Night < 8.0) {
      const add = Math.min(1.5, Number((8.2 - next.Sleep_Hours_Per_Night).toFixed(1)));
      next.Sleep_Hours_Per_Night = Number((next.Sleep_Hours_Per_Night + add).toFixed(1));
      tweaks.push(`+${add.toFixed(1)}h sleep`);
    }
    if (next.Physical_Activity_Hours < 1.8) {
      next.Physical_Activity_Hours = Number(Math.min(2.5, next.Physical_Activity_Hours + 0.8).toFixed(1));
      tweaks.push("+45m movement");
    }
    if (next.Stress_Level === "Very High") {
      next.Stress_Level = "Medium";
      tweaks.push("mindful decompression");
    } else if (next.Stress_Level === "High") {
      next.Stress_Level = "Low";
      tweaks.push("stress relief");
    }

    if (tweaks.length === 0) {
      next.Sleep_Hours_Per_Night = Math.min(8.6, Number((next.Sleep_Hours_Per_Night + 0.4).toFixed(1)));
      next.Avg_Daily_Usage_Hours = Math.max(1.2, Number((next.Avg_Daily_Usage_Hours - 0.5).toFixed(1)));
      tweaks.push("-0.5h screen", "+0.4h sleep");
    }
    return { candidate: next, summary: tweaks.join(" · ") };
  }

  function refreshWhatIfPrompt(payload, score) {
    if (!dom.whatifPanel) return;
    lastPredictedPayload = payload;
    lastPredictedScore = score;
    const { candidate, summary } = buildWhatIfCandidate(payload);
    pendingOptimizedPayload = { candidate, summary };
    dom.whatifBtnLabel.textContent = `Simulate Gentle Reset (${summary})`;
    dom.whatifResult.classList.add("hidden");
    dom.whatifPanel.classList.remove("hidden");
  }

  async function handleWhatIfSimulation() {
    if (!pendingOptimizedPayload || lastPredictedScore === null) return;
    dom.whatifBtn.disabled = true;
    try {
      const res = await fetch(API_ENDPOINTS.predict, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify(pendingOptimizedPayload.candidate),
      });
      if (!res.ok) return;
      const data = await res.json();
      const optScore = Number(data.predicted_score || 0);
      const delta = optScore - lastPredictedScore;
      dom.whatifBaseScore.textContent = lastPredictedScore.toFixed(2);
      dom.whatifOptScore.textContent = optScore.toFixed(2);
      dom.whatifDeltaBadge.textContent =
        delta >= 0 ? `+${delta.toFixed(2)} pts Wellness Lift` : `${delta.toFixed(2)} pts Shift`;
      dom.whatifTweaksDesc.textContent = `Simulated adjustments: ${pendingOptimizedPayload.summary}`;
      dom.whatifResult.classList.remove("hidden");
    } finally {
      dom.whatifBtn.disabled = false;
    }
  }

  function recordRecentRun(payload, score, tierLabel) {
    if (!dom.recentRunsPanel) return;
    recentRuns.unshift({ payload: { ...payload }, score, tierLabel });
    if (recentRuns.length > 3) recentRuns.pop();

    dom.recentRunsList.innerHTML = "";
    recentRuns.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "recent-run-chip";
      btn.innerHTML = `
        <div class="recent-chip-top">
          <span>${item.score.toFixed(2)}/10</span>
          <span>${item.tierLabel}</span>
        </div>
        <div class="recent-chip-meta">${item.payload.Most_Used_Platform} ${item.payload.Avg_Daily_Usage_Hours}h · ${item.payload.Sleep_Hours_Per_Night}h sleep</div>
      `;
      btn.addEventListener("click", () => {
        dom.presetButtons.forEach((b) => b.classList.remove("active"));
        populateFormFromPayload(item.payload, "Reloaded Run");
        runInference(item.payload, { recordHistory: false });
      });
      dom.recentRunsList.appendChild(btn);
    });
    dom.recentRunsPanel.classList.remove("hidden");
  }

  function classifyInsightTone(text) {
    const lower = text.toLowerCase();
    const cautions = ["try ", "timer", "fragments", "burnout", "deficit", "extra load", "adding even", "exhaustion", "ease"];
    return cautions.some((k) => lower.includes(k))
      ? { itemClass: "insight-caution", icon: "!" }
      : { itemClass: "insight-positive", icon: "✓" };
  }

  function renderPredictionResult(data, payload, recordHistory = true) {
    dom.errorBox.classList.add("hidden");
    const score = Number(data.predicted_score ?? 0);
    const tier = resolveTierTheme(data.category, score);

    dom.resultsCard.classList.remove("tier-neutral", "tier-thriving", "tier-balanced", "tier-strained", "tier-risk");
    dom.resultsCard.classList.add(tier.cardClass);
    dom.tierBadge.className = `tier-badge ${tier.badgeClass}`;
    dom.tierBadge.textContent = tier.label;
    dom.gaugeSublabel.textContent = tier.sublabel;

    animateScoreGauge(score);
    triggerMlpPulseAnimation(score);

    dom.resultSummary.textContent =
      data.summary || `Predicted Mental Health Score: ${score.toFixed(2)} / 10 (${tier.label}).`;

    dom.insightsList.innerHTML = "";
    (Array.isArray(data.insights) ? data.insights : []).forEach((note) => {
      const tone = classifyInsightTone(note);
      const li = document.createElement("li");
      li.className = `insight-item ${tone.itemClass}`;
      const ic = document.createElement("span");
      ic.className = "insight-icon";
      ic.textContent = tone.icon;
      const sp = document.createElement("span");
      sp.textContent = note;
      li.appendChild(ic);
      li.appendChild(sp);
      dom.insightsList.appendChild(li);
    });

    refreshWhatIfPrompt(payload, score);
    if (recordHistory) recordRecentRun(payload, score, tier.label);
    applyHealthUI({ state: "ready", metrics: data.model_metrics || null });
  }

  async function runInference(payload, { recordHistory = true } = {}) {
    dom.errorBox.classList.add("hidden");
    dom.jsonRequestPreview.textContent = JSON.stringify(payload, null, 2);
    dom.predictBtn.disabled = true;
    dom.btnSpinner.classList.remove("hidden");
    dom.predictBtnText.textContent = "Reflecting with Neural Model…";

    try {
      const res = await fetch(API_ENDPOINTS.predict, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify(payload),
      });
      const body = await res.json().catch(() => null);
      dom.jsonResponsePreview.textContent = body ? JSON.stringify(body, null, 2) : `// HTTP ${res.status}`;

      if (!res.ok) {
        dom.errorTitle.textContent = res.status === 503 ? "Awaiting Model Artifacts" : `Error (HTTP ${res.status})`;
        dom.errorMessage.textContent = (body && body.detail) || "Could not complete prediction.";
        dom.errorBox.classList.remove("hidden");
        return;
      }
      renderPredictionResult(body, payload, recordHistory);
    } catch (_err) {
      applyHealthUI({ state: "offline" });
      dom.errorTitle.textContent = "Cannot Reach FastAPI Server";
      dom.errorMessage.textContent = "Ensure Uvicorn is running at http://127.0.0.1:8000.";
      dom.errorBox.classList.remove("hidden");
    } finally {
      dom.predictBtn.disabled = false;
      dom.btnSpinner.classList.add("hidden");
      dom.predictBtnText.textContent = "Predict Mental Health Score";
    }
  }

  // --------------------------------------------------------------------------
  // Bootstrap
  // --------------------------------------------------------------------------
  function init() {
    cacheDom();
    applyTheme("light");
    initRadarScaffold();
    initMlpTopology();

    dom.gaugeProgress.style.strokeDasharray = `${GAUGE_CIRCUMFERENCE.toFixed(2)}`;
    dom.gaugeProgress.style.strokeDashoffset = `${GAUGE_CIRCUMFERENCE.toFixed(2)}`;

    if (dom.themeToggle) {
      dom.themeToggle.addEventListener("click", toggleTheme);
    }

    dom.form.querySelectorAll('input[type="range"]').forEach((slider) => {
      updateSliderUI(slider);
      slider.addEventListener("input", () => {
        updateSliderUI(slider);
        dom.presetStatusChip.textContent = "Custom Student Profile";
        dom.presetButtons.forEach((b) => b.classList.remove("active"));
        syncLiveTelemetry();
      });
    });

    dom.form.querySelectorAll("select").forEach((sel) => {
      sel.addEventListener("change", () => {
        if (sel.id === "Stress_Level") syncStressPillsUI(sel.value);
        dom.presetStatusChip.textContent = "Custom Student Profile";
        dom.presetButtons.forEach((b) => b.classList.remove("active"));
        syncLiveTelemetry();
      });
    });

    dom.stressPills.forEach((pill) => {
      pill.addEventListener("click", () => {
        dom.stressSelect.value = pill.dataset.stress;
        syncStressPillsUI(pill.dataset.stress);
        dom.presetStatusChip.textContent = "Custom Student Profile";
        dom.presetButtons.forEach((b) => b.classList.remove("active"));
        syncLiveTelemetry();
      });
    });

    dom.presetButtons.forEach((btn) => {
      btn.addEventListener("click", () => applyPreset(btn.dataset.preset, true));
    });

    dom.resetBtn.addEventListener("click", () => applyPreset("balanced", true));
    dom.healthBadge.addEventListener("click", () => checkModelHealth(false));
    if (dom.recheckHealthBtn) dom.recheckHealthBtn.addEventListener("click", () => checkModelHealth(true));
    if (dom.whatifBtn) dom.whatifBtn.addEventListener("click", handleWhatIfSimulation);
    if (dom.whatifApplyBtn) {
      dom.whatifApplyBtn.addEventListener("click", () => {
        if (!pendingOptimizedPayload) return;
        dom.presetButtons.forEach((b) => b.classList.remove("active"));
        populateFormFromPayload(pendingOptimizedPayload.candidate, "What-If Reset Applied");
        runInference(pendingOptimizedPayload.candidate, { recordHistory: true });
      });
    }

    dom.form.addEventListener("submit", (e) => {
      e.preventDefault();
      runInference(buildRequestPayload(), { recordHistory: true });
    });

    applyPreset("balanced", false);
    checkModelHealth(true);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
