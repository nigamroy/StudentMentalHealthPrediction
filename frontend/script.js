/**
 * ============================================================================
 * MindSpace — Calm Student Wellness Site (Vanilla JS)
 * ============================================================================
 * 1. Checks FastAPI model readiness (`GET /api/health`) and shows real R² stat.
 * 2. Guides the user through a simple 3-step check-in (About You → Digital
 *    Habits → Rest & Mind) and submits to `POST /api/predict`.
 * 3. Renders a clear, uncluttered report:
 *      • Score ring + 4-tier scale marker + warm summary
 *      • 24-hour daily rhythm donut graph
 *      • "You vs. healthy goal" horizontal comparison bars
 *      • 5-pillar balance wheel (radar)
 *      • Personalized reflection cards
 *      • "Gentle Reset" what-if preview using the real model
 * ============================================================================
 */

(function () {
  if (window.__MINDSPACE_INIT__) return;
  window.__MINDSPACE_INIT__ = true;

  const SVG_NS = "http://www.w3.org/2000/svg";
  const API = { health: "/api/health", predict: "/api/predict" };
  const RING_CIRC = 2 * Math.PI * 74;

  const PRESETS = {
    balanced: {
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
    scroller: {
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
    grad: {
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
  };

  const FORMATTERS = {
    Age: (v) => `${parseInt(v, 10)} years`,
    Avg_Daily_Usage_Hours: (v) => `${parseFloat(v).toFixed(1)} hrs / day`,
    Daily_Unlocks: (v) => `${parseInt(v, 10)} pickups`,
    Sleep_Hours_Per_Night: (v) => `${parseFloat(v).toFixed(1)} hrs / night`,
    Study_Hours: (v) => `${parseFloat(v).toFixed(1)} hrs / day`,
    Physical_Activity_Hours: (v) => `${parseFloat(v).toFixed(1)} hrs / day`,
  };

  const TIERS = {
    Thriving: {
      cls: "tier-thriving",
      headline: "Thriving & well-rested",
      marker: (s) => 75 + ((Math.min(s, 10) - 7.5) / 2.5) * 25,
    },
    Balanced: {
      cls: "tier-balanced",
      headline: "Steady daily balance",
      marker: (s) => 50 + ((s - 6.0) / 1.5) * 25,
    },
    Strained: {
      cls: "tier-strained",
      headline: "Feeling a little stretched",
      marker: (s) => 25 + ((s - 4.8) / 1.2) * 25,
    },
    "High Risk": {
      cls: "tier-risk",
      headline: "Time to prioritize rest & care",
      marker: (s) => Math.max(4, (s / 4.8) * 25),
    },
  };

  const state = {
    currentStep: 1,
    lastPayload: null,
    lastScore: null,
    resetCandidate: null,
  };

  const $ = (id) => document.getElementById(id);

  // --------------------------------------------------------------------------
  // Health check
  // --------------------------------------------------------------------------
  async function checkHealth() {
    const dot = $("nav-model-dot");
    try {
      const res = await fetch(API.health, { headers: { Accept: "application/json" } });
      const data = await res.json();
      if (data.artifacts_loaded) {
        dot.className = "nav-model-dot is-ready";
        dot.title = "Prediction model ready";
        $("setup-banner").classList.add("hidden");
        $("footer-model-status").textContent = "Keras Neural Model · Ready";
        const m = data.metrics && (data.metrics.test_metrics || data.metrics);
        if (m && typeof m.r2 === "number") {
          $("hero-accuracy-stat").textContent = `${Math.round(m.r2 * 100)}%`;
        }
        return true;
      }
      dot.className = "nav-model-dot is-waiting";
      $("setup-banner").classList.remove("hidden");
      $("footer-model-status").textContent = "Model warming up";
      return false;
    } catch (_e) {
      dot.className = "nav-model-dot is-waiting";
      $("footer-model-status").textContent = "API offline";
      return false;
    }
  }

  // --------------------------------------------------------------------------
  // Form helpers
  // --------------------------------------------------------------------------
  function paintSlider(el) {
    const min = parseFloat(el.min);
    const max = parseFloat(el.max);
    const pct = ((parseFloat(el.value) - min) / (max - min)) * 100;
    el.style.setProperty("--fill", `${pct}%`);
    const out = $(`${el.id}-value`);
    if (out && FORMATTERS[el.id]) out.textContent = FORMATTERS[el.id](el.value);
  }

  function setStress(value) {
    $("Stress_Level").value = value;
    document.querySelectorAll(".stress-choice").forEach((b) => {
      b.classList.toggle("active", b.dataset.stress === value);
    });
  }

  function readPayload() {
    const f = (id) => Number(parseFloat($(id).value).toFixed(1));
    return {
      Age: parseInt($("Age").value, 10),
      Gender: $("Gender").value,
      Country: $("Country").value,
      Academic_Level: $("Academic_Level").value,
      Most_Used_Platform: $("Most_Used_Platform").value,
      Purpose_Of_Use: $("Purpose_Of_Use").value,
      Avg_Daily_Usage_Hours: f("Avg_Daily_Usage_Hours"),
      Daily_Unlocks: parseInt($("Daily_Unlocks").value, 10),
      Study_Hours: f("Study_Hours"),
      Physical_Activity_Hours: f("Physical_Activity_Hours"),
      Sleep_Hours_Per_Night: f("Sleep_Hours_Per_Night"),
      Stress_Level: $("Stress_Level").value,
    };
  }

  function fillForm(payload) {
    Object.entries(payload).forEach(([k, v]) => {
      const el = $(k);
      if (!el) return;
      el.value = String(v);
      if (el.type === "range") paintSlider(el);
    });
    setStress(payload.Stress_Level);
  }

  function goToStep(step) {
    state.currentStep = step;
    document.querySelectorAll(".step-pane").forEach((p) => {
      p.classList.toggle("active", Number(p.dataset.step) === step);
    });
    document.querySelectorAll(".step-tab").forEach((t) => {
      const n = Number(t.dataset.stepTarget);
      t.classList.toggle("active", n === step);
      t.classList.toggle("done", n < step);
      t.setAttribute("aria-selected", n === step ? "true" : "false");
    });
  }

  // --------------------------------------------------------------------------
  // Graph 1: 24-hour donut
  // --------------------------------------------------------------------------
  function renderDonut(p) {
    const parts = [
      { label: "Sleep", hrs: p.Sleep_Hours_Per_Night, color: "#7B5CFA" },
      { label: "Study", hrs: p.Study_Hours, color: "#1849B6" },
      { label: "Social Media", hrs: p.Avg_Daily_Usage_Hours, color: "#E59A7B" },
      { label: "Movement", hrs: p.Physical_Activity_Hours, color: "#1F9D74" },
    ];
    const tracked = parts.reduce((a, b) => a + b.hrs, 0);
    const free = Math.max(0, 24 - tracked);
    parts.push({ label: "Free & Other", hrs: free, color: "#D6E2F5" });
    const total = Math.max(24, tracked);

    const r = 58;
    const circ = 2 * Math.PI * r;
    const group = $("donut-segments");
    group.innerHTML = "";
    let offset = 0;
    parts.forEach((part) => {
      const len = (part.hrs / total) * circ;
      const seg = document.createElementNS(SVG_NS, "circle");
      seg.setAttribute("cx", "80");
      seg.setAttribute("cy", "80");
      seg.setAttribute("r", String(r));
      seg.setAttribute("fill", "none");
      seg.setAttribute("stroke", part.color);
      seg.setAttribute("stroke-width", "18");
      seg.setAttribute("class", "donut-seg");
      seg.setAttribute("stroke-dasharray", `${Math.max(0, len - 2)} ${circ}`);
      seg.setAttribute("stroke-dashoffset", String(-offset));
      group.appendChild(seg);
      offset += len;
    });

    $("donut-tracked-hrs").textContent = `${tracked.toFixed(1)}h`;
    const legend = $("donut-legend");
    legend.innerHTML = "";
    parts.forEach((part) => {
      const li = document.createElement("li");
      li.innerHTML = `<span class="lg-dot" style="background:${part.color}"></span><span>${part.label}</span><span class="lg-val">${part.hrs.toFixed(1)}h</span>`;
      legend.appendChild(li);
    });

    const status = $("rhythm-status");
    if (p.Avg_Daily_Usage_Hours > p.Sleep_Hours_Per_Night) {
      status.textContent = "Screens outweigh sleep";
    } else if (p.Sleep_Hours_Per_Night >= 7) {
      status.textContent = "Rest-first rhythm";
    } else {
      status.textContent = "24-Hour Balance";
    }
  }

  // --------------------------------------------------------------------------
  // Graph 2: You vs healthy goal bars
  // --------------------------------------------------------------------------
  function renderBenchmarks(p) {
    const rows = [
      { label: "Sleep", val: p.Sleep_Hours_Per_Night, unit: "h", max: 11, goal: [7.5, 9], goalText: "7.5–9h" },
      { label: "Social media", val: p.Avg_Daily_Usage_Hours, unit: "h", max: 12, goal: [0, 3], goalText: "under 3h" },
      { label: "Phone pickups", val: p.Daily_Unlocks, unit: "", max: 300, goal: [0, 100], goalText: "under 100" },
      { label: "Focused study", val: p.Study_Hours, unit: "h", max: 12, goal: [3, 7], goalText: "3–7h" },
      { label: "Movement", val: p.Physical_Activity_Hours, unit: "h", max: 5, goal: [1.5, 3], goalText: "1.5–3h" },
    ];
    const box = $("benchmark-bars");
    box.innerHTML = "";
    rows.forEach((r) => {
      const ok = r.val >= r.goal[0] && r.val <= r.goal[1];
      const fillPct = Math.min(100, (r.val / r.max) * 100);
      const gl = (r.goal[0] / r.max) * 100;
      const gw = ((r.goal[1] - r.goal[0]) / r.max) * 100;
      const valText = r.unit ? `${r.val.toFixed(1)}${r.unit}` : `${r.val}`;
      const row = document.createElement("div");
      row.innerHTML = `
        <div class="bm-row-head">
          <span class="bm-label">${r.label}</span>
          <span class="bm-values">You: <strong>${valText}</strong> · Goal: ${r.goalText}</span>
        </div>
        <div class="bm-track">
          <span class="bm-goal-zone" style="left:${gl}%;width:${gw}%"></span>
          <span class="bm-fill ${ok ? "" : "off-target"}"></span>
        </div>
        <div class="bm-status ${ok ? "ok" : "warn"}">${ok ? "Within a healthy range" : "Room to gently adjust"}</div>
      `;
      box.appendChild(row);
      requestAnimationFrame(() => {
        row.querySelector(".bm-fill").style.width = `${fillPct}%`;
      });
    });
  }

  // --------------------------------------------------------------------------
  // Graph 3: 5-pillar balance wheel
  // --------------------------------------------------------------------------
  const AXES = ["Restful Sleep", "Screen Calm", "Study Focus", "Movement", "Inner Calm"];
  const CX = 150;
  const CY = 128;
  const R = 86;

  function pt(i, ratio) {
    const ang = (-90 + i * 72) * (Math.PI / 180);
    return [CX + R * ratio * Math.cos(ang), CY + R * ratio * Math.sin(ang)];
  }

  function initRadar() {
    const rings = $("clean-radar-rings");
    const axes = $("clean-radar-axes");
    rings.innerHTML = "";
    axes.innerHTML = "";
    [0.25, 0.5, 0.75, 1].forEach((lv) => {
      const poly = document.createElementNS(SVG_NS, "polygon");
      poly.setAttribute("points", AXES.map((_, i) => pt(i, lv).join(",")).join(" "));
      poly.setAttribute("class", "radar-ring");
      rings.appendChild(poly);
    });
    AXES.forEach((_, i) => {
      const [x, y] = pt(i, 1);
      const line = document.createElementNS(SVG_NS, "line");
      line.setAttribute("x1", String(CX));
      line.setAttribute("y1", String(CY));
      line.setAttribute("x2", x.toFixed(1));
      line.setAttribute("y2", y.toFixed(1));
      line.setAttribute("class", "radar-axis");
      axes.appendChild(line);
    });
    $("clean-radar-ideal").setAttribute(
      "points",
      [0.9, 0.85, 0.8, 0.85, 0.9].map((v, i) => pt(i, v).join(",")).join(" ")
    );
  }

  function pillarScores(p) {
    const clamp = (v) => Math.max(0.08, Math.min(1, v));
    const stressMap = { Low: 0.95, Medium: 0.68, High: 0.4, "Very High": 0.15 };
    return [
      clamp(1 - Math.abs(p.Sleep_Hours_Per_Night - 8.2) / 5),
      clamp(1 - (p.Avg_Daily_Usage_Hours / 12) * 0.7 - (p.Daily_Unlocks / 300) * 0.3),
      clamp(1 - Math.abs(p.Study_Hours - 5) / 6),
      clamp(p.Physical_Activity_Hours / 2.5),
      stressMap[p.Stress_Level] || 0.5,
    ];
  }

  function renderRadar(p) {
    const scores = pillarScores(p);
    const coords = scores.map((s, i) => pt(i, s));
    $("clean-radar-user").setAttribute(
      "points",
      coords.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ")
    );
    const pts = $("clean-radar-points");
    pts.innerHTML = "";
    coords.forEach(([x, y]) => {
      const c = document.createElementNS(SVG_NS, "circle");
      c.setAttribute("cx", x.toFixed(1));
      c.setAttribute("cy", y.toFixed(1));
      c.setAttribute("r", "4.5");
      c.setAttribute("class", "radar-point");
      pts.appendChild(c);
    });

    const labels = $("clean-radar-labels");
    labels.innerHTML = "";
    AXES.forEach((name, i) => {
      const [lx, ly] = pt(i, 1.22);
      const anchor = Math.abs(lx - CX) < 8 ? "middle" : lx > CX ? "start" : "end";
      const t = document.createElementNS(SVG_NS, "text");
      t.setAttribute("x", lx.toFixed(1));
      t.setAttribute("y", ly.toFixed(1));
      t.setAttribute("text-anchor", anchor);
      t.setAttribute("class", "radar-label");
      t.textContent = name;
      labels.appendChild(t);

      const v = document.createElementNS(SVG_NS, "text");
      v.setAttribute("x", lx.toFixed(1));
      v.setAttribute("y", (ly + 14).toFixed(1));
      v.setAttribute("text-anchor", anchor);
      v.setAttribute("class", "radar-label-val");
      v.textContent = `${Math.round(scores[i] * 100)}%`;
      labels.appendChild(v);
    });
  }

  // --------------------------------------------------------------------------
  // Score card + reflections + gentle reset
  // --------------------------------------------------------------------------
  function renderScore(data) {
    const score = Number(data.predicted_score);
    const tierName = TIERS[data.category] ? data.category : "Balanced";
    const tier = TIERS[tierName];

    const card = $("score-hero-card");
    card.classList.remove("tier-thriving", "tier-balanced", "tier-strained", "tier-risk");
    card.classList.add(tier.cls);

    $("tier-pill").textContent = tierName === "High Risk" ? "Needs Care" : tierName;
    $("score-headline").textContent = tier.headline;
    $("score-summary").textContent = data.summary.replace(/^Predicted score:[^.]*\.\s*/, "");

    $("score-ring-arc").style.strokeDashoffset = String(RING_CIRC * (1 - Math.min(score, 10) / 10));
    animateNumber($("score-value"), score);
    $("scale-marker").style.left = `${Math.max(3, Math.min(97, tier.marker(score)))}%`;
  }

  function animateNumber(el, target) {
    const start = parseFloat(el.textContent) || 0;
    const t0 = performance.now();
    const dur = 900;
    function tick(now) {
      const k = Math.min(1, (now - t0) / dur);
      const eased = 1 - Math.pow(1 - k, 3);
      el.textContent = (start + (target - start) * eased).toFixed(1);
      if (k < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  function renderReflections(insights) {
    const grid = $("insights-grid");
    grid.innerHTML = "";
    const gentleWords = ["try", "timer", "fragments", "burnout", "deficit", "load", "adding", "exhaustion", "ease", "shifting", "batching"];
    insights.forEach((text, i) => {
      const isGentle = gentleWords.some((w) => text.toLowerCase().includes(w));
      const card = document.createElement("div");
      card.className = `reflection-card ${isGentle ? "gentle" : "positive"}`;
      card.style.animationDelay = `${i * 80}ms`;
      card.innerHTML = `<span class="reflection-icon">${isGentle ? "↗" : "✓"}</span><p></p>`;
      card.querySelector("p").textContent = text;
      grid.appendChild(card);
    });
  }

  function buildResetCandidate(p) {
    const next = { ...p };
    const tweaks = [];
    if (next.Avg_Daily_Usage_Hours > 2.5) {
      const cut = Math.min(2, next.Avg_Daily_Usage_Hours - 2);
      next.Avg_Daily_Usage_Hours = Number((next.Avg_Daily_Usage_Hours - cut).toFixed(1));
      next.Daily_Unlocks = Math.max(45, Math.round(next.Daily_Unlocks * 0.72));
      tweaks.push(`${cut.toFixed(1)}h less screen time`);
    }
    if (next.Sleep_Hours_Per_Night < 8) {
      const add = Math.min(1.5, 8.2 - next.Sleep_Hours_Per_Night);
      next.Sleep_Hours_Per_Night = Number((next.Sleep_Hours_Per_Night + add).toFixed(1));
      tweaks.push(`${add.toFixed(1)}h more sleep`);
    }
    if (next.Physical_Activity_Hours < 1.5) {
      next.Physical_Activity_Hours = Number((next.Physical_Activity_Hours + 0.8).toFixed(1));
      tweaks.push("a daily walk");
    }
    if (next.Stress_Level === "Very High") {
      next.Stress_Level = "Medium";
      tweaks.push("stress relief breaks");
    } else if (next.Stress_Level === "High") {
      next.Stress_Level = "Medium";
      tweaks.push("stress relief breaks");
    }
    if (tweaks.length === 0) {
      next.Sleep_Hours_Per_Night = Math.min(9, Number((next.Sleep_Hours_Per_Night + 0.4).toFixed(1)));
      tweaks.push("a little extra rest");
    }
    return { payload: next, text: tweaks.join(", ") };
  }

  function prepareReset(p, score) {
    state.lastPayload = p;
    state.lastScore = score;
    state.resetCandidate = buildResetCandidate(p);
    $("reset-suggestion-text").textContent = `Preview: ${state.resetCandidate.text}.`;
    $("reset-outcome-row").classList.add("hidden");
  }

  async function simulateReset() {
    if (!state.resetCandidate) return;
    const btn = $("simulate-reset-btn");
    btn.disabled = true;
    try {
      const data = await callPredict(state.resetCandidate.payload);
      const after = Number(data.predicted_score);
      const gain = after - state.lastScore;
      $("reset-before").textContent = state.lastScore.toFixed(2);
      $("reset-after").textContent = after.toFixed(2);
      $("reset-gain-pill").textContent = `${gain >= 0 ? "+" : ""}${gain.toFixed(2)} pts`;
      $("reset-outcome-row").classList.remove("hidden");
    } catch (_e) {
      /* silent */
    } finally {
      btn.disabled = false;
    }
  }

  // --------------------------------------------------------------------------
  // Prediction flow
  // --------------------------------------------------------------------------
  async function callPredict(payload) {
    const res = await fetch(API.predict, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await res.json().catch(() => null);
    if (!res.ok) {
      const detail = body && body.detail;
      const msg = Array.isArray(detail)
        ? detail.map((d) => `${d.loc[d.loc.length - 1]}: ${d.msg}`).join(" | ")
        : detail || `Request failed (HTTP ${res.status})`;
      throw new Error(msg);
    }
    return body;
  }

  function renderAllGraphs(p) {
    renderDonut(p);
    renderBenchmarks(p);
    renderRadar(p);
  }

  async function runAnalysis({ scroll = true } = {}) {
    const payload = readPayload();
    const btn = $("predict-btn");
    const errBox = $("form-error-alert");
    errBox.classList.add("hidden");
    btn.disabled = true;
    $("predict-spinner").classList.remove("hidden");
    $("predict-btn-label").textContent = "Analyzing…";

    try {
      const data = await callPredict(payload);
      renderScore(data);
      renderAllGraphs(payload);
      renderReflections(data.insights || []);
      prepareReset(payload, Number(data.predicted_score));
      if (scroll) $("insights").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      errBox.textContent = err.message || "Could not reach the analysis server.";
      errBox.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      $("predict-spinner").classList.add("hidden");
      $("predict-btn-label").textContent = "View My Wellness Analysis ↗";
    }
  }

  // --------------------------------------------------------------------------
  // Init
  // --------------------------------------------------------------------------
  function init() {
    initRadar();

    document.querySelectorAll(".calm-slider").forEach((s) => {
      paintSlider(s);
      s.addEventListener("input", () => {
        paintSlider(s);
        document.querySelectorAll(".persona-pill").forEach((b) => b.classList.remove("active"));
      });
    });

    document.querySelectorAll(".stress-choice").forEach((b) => {
      b.addEventListener("click", () => setStress(b.dataset.stress));
    });

    document.querySelectorAll(".step-tab").forEach((t) => {
      t.addEventListener("click", () => goToStep(Number(t.dataset.stepTarget)));
    });
    document.querySelectorAll(".next-step-btn").forEach((b) => {
      b.addEventListener("click", () => goToStep(Number(b.dataset.next)));
    });
    document.querySelectorAll(".prev-step-btn").forEach((b) => {
      b.addEventListener("click", () => goToStep(Number(b.dataset.prev)));
    });

    document.querySelectorAll(".persona-pill").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll(".persona-pill").forEach((x) => x.classList.toggle("active", x === b));
        fillForm(PRESETS[b.dataset.preset]);
        goToStep(3);
        runAnalysis({ scroll: true });
      });
    });

    $("prediction-form").addEventListener("submit", (e) => {
      e.preventDefault();
      runAnalysis({ scroll: true });
    });

    $("simulate-reset-btn").addEventListener("click", simulateReset);
    $("apply-reset-btn").addEventListener("click", () => {
      if (!state.resetCandidate) return;
      fillForm(state.resetCandidate.payload);
      document.querySelectorAll(".persona-pill").forEach((b) => b.classList.remove("active"));
      runAnalysis({ scroll: true });
    });
    $("retry-health-btn").addEventListener("click", checkHealth);

    fillForm(PRESETS.balanced);
    renderAllGraphs(PRESETS.balanced);

    checkHealth().then((ready) => {
      if (ready) runAnalysis({ scroll: false });
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
