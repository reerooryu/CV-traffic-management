/*
 * controllers.js
 *
 * JS port of the light-decision logic from adaptive_traffic.py, plus a
 * FixedTimerController baseline for comparison. Kept dependency-free and
 * side-effect-free (no DOM/canvas here) so it can be unit-tested headlessly
 * with node, the same way the Python side has a `selftest` subcommand.
 *
 * Also includes a small seeded PRNG (mulberry32) - JS's Math.random() can't
 * be seeded, and the Fixed vs Adaptive comparison needs both panels to see
 * the *exact same* sequence of arriving cars for the comparison to mean
 * anything (a difference in outcomes should come from the light logic, not
 * from one side getting luckier random draws).
 */

// ---------------------------------------------------------------------------
// Seeded PRNG
// ---------------------------------------------------------------------------

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// AdaptiveLightController - mirrors AdaptiveLightController in adaptive_traffic.py
// ---------------------------------------------------------------------------

const DEFAULT_CONFIG = {
  minGreen: 20.0,
  baseGreen: 30.0,
  maxGreen: 75.0,
  k: 3.0,
  smoothingWindowSec: 2.0,
  switchPersistenceSec: 2.0,
  ambulancePersistenceSec: 2.0,
  ambulanceClearance: 10.0,
};

class AdaptiveLightController {
  constructor(config = {}, startAxis = "A") {
    this.cfg = { ...DEFAULT_CONFIG, ...config };
    this.activeAxis = startAxis;

    this.windowA = []; // [{t, v}]
    this.windowB = [];

    this.elapsedGreen = 0.0;
    this.switchStreak = 0.0;
    this.ambulanceStreak = 0.0;

    this.inPreemption = false;
    this.preemptionElapsed = 0.0;
    this.savedAxis = null;

    this.totalTime = 0.0;
    this.switchCount = 0;
    this.ambulancePreemptionCount = 0;
  }

  _other(axis) {
    return axis === "A" ? "B" : "A";
  }

  _smoothed() {
    const avg = (w) => (w.length ? w.reduce((s, e) => s + e.v, 0) / w.length : 0.0);
    return [avg(this.windowA), avg(this.windowB)];
  }

  step(dt, countA, countB, ambulanceA = false, ambulanceB = false) {
    const cfg = this.cfg;
    this.totalTime += dt;
    this.windowA.push({ t: this.totalTime, v: countA });
    this.windowB.push({ t: this.totalTime, v: countB });
    const cutoff = this.totalTime - cfg.smoothingWindowSec;
    this.windowA = this.windowA.filter((e) => e.t >= cutoff);
    this.windowB = this.windowB.filter((e) => e.t >= cutoff);
    const [smoothedA, smoothedB] = this._smoothed();

    if (this.inPreemption) {
      this.preemptionElapsed += dt;
      let event;
      if (this.preemptionElapsed >= cfg.ambulanceClearance) {
        this.inPreemption = false;
        this.activeAxis = this.savedAxis;
        this.savedAxis = null;
        this.preemptionElapsed = 0.0;
        event = "ambulance_preempt_end";
      } else {
        event = "ambulance_preempt_hold";
      }
      return {
        time: this.totalTime, activeAxis: this.activeAxis,
        elapsedGreen: this.elapsedGreen, targetGreen: null,
        smoothedA, smoothedB, event, inPreemption: this.inPreemption,
      };
    }

    const redAxis = this._other(this.activeAxis);
    const ambulanceOnRed = redAxis === "B" ? ambulanceB : ambulanceA;
    // Decay rather than hard-reset on a miss - a real per-frame ambulance
    // signal flickers, and zeroing on any single missed frame meant a
    // realistic ~85% detection rate averaged ~5.6s (worst case 24s+) to
    // actually trigger preemption, with some runs never triggering at all.
    if (ambulanceOnRed) {
      this.ambulanceStreak = Math.min(this.ambulanceStreak + dt, cfg.ambulancePersistenceSec);
    } else {
      this.ambulanceStreak = Math.max(0.0, this.ambulanceStreak - dt);
    }

    if (this.ambulanceStreak >= cfg.ambulancePersistenceSec) {
      this.inPreemption = true;
      this.preemptionElapsed = 0.0;
      this.savedAxis = this.activeAxis;
      this.activeAxis = redAxis;
      this.ambulanceStreak = 0.0;
      this.ambulancePreemptionCount += 1;
      return {
        time: this.totalTime, activeAxis: this.activeAxis,
        elapsedGreen: this.elapsedGreen, targetGreen: null,
        smoothedA, smoothedB, event: "ambulance_preempt_start", inPreemption: true,
      };
    }

    const activeCount = this.activeAxis === "A" ? smoothedA : smoothedB;
    const otherCount = this.activeAxis === "A" ? smoothedB : smoothedA;
    const diff = activeCount - otherCount;

    const targetGreen = Math.max(cfg.minGreen, Math.min(cfg.maxGreen, cfg.baseGreen + cfg.k * diff));
    this.elapsedGreen += dt;

    const otherHasMore = otherCount > activeCount;
    this.switchStreak = otherHasMore ? this.switchStreak + dt : 0.0;

    const forced = this.elapsedGreen >= cfg.maxGreen;
    const ready = this.elapsedGreen >= targetGreen;
    const shouldSwitch = forced || (ready && this.switchStreak >= cfg.switchPersistenceSec);

    let event = "hold";
    if (shouldSwitch) {
      this.activeAxis = this._other(this.activeAxis);
      this.elapsedGreen = 0.0;
      this.switchStreak = 0.0;
      this.switchCount += 1;
      event = forced ? "switch_forced" : "switch";
    }

    return {
      time: this.totalTime, activeAxis: this.activeAxis,
      elapsedGreen: this.elapsedGreen, targetGreen,
      smoothedA, smoothedB, event, inPreemption: false,
    };
  }
}

// ---------------------------------------------------------------------------
// FixedTimerController - the "dumb" baseline: alternates a flat cycle
// regardless of traffic. No ambulance preemption either - that's part of
// the point of the comparison.
// ---------------------------------------------------------------------------

class FixedTimerController {
  constructor(cycleSec = 30.0, startAxis = "A") {
    this.cycleSec = cycleSec;
    this.activeAxis = startAxis;
    this.elapsedGreen = 0.0;
    this.totalTime = 0.0;
    this.switchCount = 0;
  }

  _other(axis) {
    return axis === "A" ? "B" : "A";
  }

  step(dt) {
    this.totalTime += dt;
    this.elapsedGreen += dt;
    let event = "hold";
    if (this.elapsedGreen >= this.cycleSec) {
      this.activeAxis = this._other(this.activeAxis);
      this.elapsedGreen = 0.0;
      this.switchCount += 1;
      event = "switch";
    }
    return {
      time: this.totalTime, activeAxis: this.activeAxis,
      elapsedGreen: this.elapsedGreen, targetGreen: this.cycleSec,
      event, inPreemption: false,
    };
  }
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { mulberry32, AdaptiveLightController, FixedTimerController, DEFAULT_CONFIG };
}
