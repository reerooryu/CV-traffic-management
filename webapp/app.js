/*
 * app.js
 *
 * Wires controllers.js + simulation.js + render.js together: tab switching,
 * the Fixed-vs-Adaptive side-by-side panels (sharing one seed so the
 * comparison is fair), the animation loop, and the metrics readout.
 */

const AXIS_OF = { N: "A", S: "A", E: "B", W: "B" };
const DEFAULT_LANE_RATES = { N: 0.25, E: 0.2, S: 0.25, W: 0.2 }; // vehicles/sec, used if real stats unavailable
const SIM_SPEED = 6; // simulated seconds per real second, so a 30s cycle isn't glacial to watch

let laneRates = { ...DEFAULT_LANE_RATES };
let currentSeed = Date.now() & 0xffffffff;

const panels = {}; // { fixed: {...}, adaptive: {...} }

function makePanel(kind, canvasId, seed) {
  const rng = mulberry32(seed);
  const engine = new SimulationEngine(rng, laneRates, AXIS_OF);
  const controller =
    kind === "fixed" ? new FixedTimerController(30, "A") : new AdaptiveLightController({}, "A");
  return {
    kind,
    engine,
    controller,
    canvas: document.getElementById(canvasId),
    ctx: document.getElementById(canvasId).getContext("2d"),
  };
}

function stepPanel(panel, dt) {
  let state;
  if (panel.kind === "fixed") {
    state = panel.controller.step(dt);
  } else {
    const countA = panel.engine.cars.N.length + panel.engine.cars.S.length;
    const countB = panel.engine.cars.E.length + panel.engine.cars.W.length;
    // No ambulance simulation in the theoretical panel (no ambulance signal
    // exists in a randomly-generated car stream) - always false.
    state = panel.controller.step(dt, countA, countB, false, false);
  }
  panel.engine.step(dt, state.activeAxis);
  return state;
}

function fmtSec(x) {
  return `${x.toFixed(1)}s`;
}

function updateMetricsDom(panel, state) {
  const m = panel.engine.metrics();
  const prefix = panel.kind;
  document.getElementById(`${prefix}-avgwait`).textContent = fmtSec(m.avgWaitSec);
  document.getElementById(`${prefix}-cleared`).textContent = m.totalCleared;
  document.getElementById(`${prefix}-queued`).textContent = m.currentlyQueued;
  document.getElementById(`${prefix}-switches`).textContent = panel.controller.switchCount;
  document.getElementById(`${prefix}-idle`).textContent = fmtSec(m.totalIdleSeconds);
  return m;
}

function updateComparison() {
  const fixedM = panels.fixed.engine.metrics();
  const adaptiveM = panels.adaptive.engine.metrics();
  const el = document.getElementById("comparison-summary");
  if (fixedM.avgWaitSec > 0.01) {
    const pct = ((fixedM.avgWaitSec - adaptiveM.avgWaitSec) / fixedM.avgWaitSec) * 100;
    const verb = pct >= 0 ? "lower" : "higher";
    el.textContent = `Adaptive average wait is ${Math.abs(pct).toFixed(0)}% ${verb} than the fixed timer, over ${fixedM.totalCleared + adaptiveM.totalCleared} cars processed so far.`;
  } else {
    el.textContent = "Collecting data...";
  }
}

let lastTs = null;
function animate(ts) {
  if (lastTs === null) lastTs = ts;
  let dtReal = (ts - lastTs) / 1000;
  lastTs = ts;
  dtReal = Math.min(dtReal, 0.25); // clamp huge jumps (tab backgrounded etc.)
  const dt = dtReal * SIM_SPEED;

  if (dt > 0) {
    const sFixed = stepPanel(panels.fixed, dt);
    const sAdaptive = stepPanel(panels.adaptive, dt);
    drawIntersection(panels.fixed.ctx, panels.fixed.canvas, panels.fixed.engine, AXIS_OF, sFixed);
    drawIntersection(panels.adaptive.ctx, panels.adaptive.canvas, panels.adaptive.engine, AXIS_OF, sAdaptive);
    updateMetricsDom(panels.fixed, sFixed);
    updateMetricsDom(panels.adaptive, sAdaptive);
    updateComparison();
  }

  requestAnimationFrame(animate);
}

function restartSimulation(newSeed) {
  currentSeed = newSeed !== undefined ? newSeed : (Date.now() & 0xffffffff);
  panels.fixed = makePanel("fixed", "canvas-fixed", currentSeed);
  panels.adaptive = makePanel("adaptive", "canvas-adaptive", currentSeed);
  document.getElementById("seed-display").textContent = currentSeed;
  lastTs = null;
}

async function loadLaneStats() {
  try {
    const resp = await fetch("/lane_stats.json");
    if (!resp.ok) throw new Error("no stats endpoint");
    const data = await resp.json();
    // Scale raw average vehicle counts down to a plausible spawn probability
    // per second - these are relative weights from real footage, not a
    // literal physical arrival rate, so this is a proportional calibration
    // rather than a unit-accurate one.
    const scale = 0.04;
    laneRates = {
      N: Math.max(0.02, (data.lane1_avg || 5) * scale),
      E: Math.max(0.02, (data.lane2_avg || 5) * scale),
      S: Math.max(0.02, (data.lane3_avg || 5) * scale),
      W: Math.max(0.02, (data.lane4_avg || 5) * scale),
    };
    document.getElementById("calibration-note").textContent =
      `Spawn rates calibrated from real footage: N=${data.lane1_avg?.toFixed(1)}, E=${data.lane2_avg?.toFixed(1)}, S=${data.lane3_avg?.toFixed(1)}, W=${data.lane4_avg?.toFixed(1)} avg vehicles/sample (Lane1-4 from your last simulate run).`;
  } catch (e) {
    laneRates = { ...DEFAULT_LANE_RATES };
    document.getElementById("calibration-note").textContent =
      "No real footage stats found yet - using default spawn rates. Run `python adaptive_traffic.py simulate` first to calibrate this from your actual videos.";
  }
}

function setupTabs() {
  const buttons = document.querySelectorAll(".tab-button");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      buttons.forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
    });
  });
}

async function init() {
  setupTabs();
  await loadLaneStats();
  restartSimulation();
  document.getElementById("restart-btn").addEventListener("click", () => restartSimulation());
  requestAnimationFrame(animate);
}

window.addEventListener("DOMContentLoaded", init);
