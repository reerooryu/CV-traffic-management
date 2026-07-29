/*
 * simulation.js
 *
 * Pure simulation logic for the 4-way intersection demo: car spawning,
 * queueing, and wait-time tracking. Deliberately has zero Canvas/DOM code so
 * it can be unit-tested headlessly (see test_simulation.js) - rendering
 * lives in render.js and just reads this engine's state each frame.
 *
 * Approaches are named N/E/S/W. Each approach belongs to one of two axes
 * ("A" or "S" for AdaptiveLightController/FixedTimerController's activeAxis
 * values "A"/"B"). Correct traffic-engineering pairing is opposite
 * approaches sharing a phase (N+S together, E+W together) since adjacent
 * approaches cross each other's paths - this intentionally differs from the
 * Lane1+2/Lane3+4 pairing used elsewhere in this project for the counting
 * pipeline, which was never meant to depict a physically real intersection.
 */

class SimulationEngine {
  constructor(rng, laneRates, axisOf, speed = 0.45) {
    this.rng = rng;
    this.laneRates = laneRates; // {N,E,S,W} -> spawn probability per second
    this.axisOf = axisOf; // {N,E,S,W} -> 'A' | 'B'
    this.speed = speed; // lane-fraction per second at free flow
    this.minGap = 0.09; // fraction of lane reserved per queued car

    this.cars = { N: [], E: [], S: [], W: [] };
    this.nextId = 0;
    this.totalSpawned = 0;
    this.totalCleared = 0;
    this.completedWaitTimes = [];
    this.totalIdleSeconds = 0; // sum of dt across all cars while waiting, this tick
  }

  step(dt, activeAxis) {
    for (const lane of ["N", "E", "S", "W"]) {
      if (this.rng() < this.laneRates[lane] * dt) {
        this.cars[lane].push({ id: this.nextId++, dist: 0, waitTime: 0, waiting: false });
        this.totalSpawned += 1;
      }

      const green = this.axisOf[lane] === activeAxis;
      const stopLine = 1.0 - this.minGap;

      // Car-following: each car is capped by the position of the car directly
      // ahead of it (minus minGap), not by a fixed slot computed purely from
      // its static queue index. The old fixed-slot version meant only the
      // very front car (i===0) ever moved - every other queued car sat
      // frozen in place even during a long green phase, since its cap never
      // updated as the car(s) ahead pulled away. That's what made a queue
      // look completely stuck despite a green light, and it also wasted
      // crossing capacity on frequent light switches (as with the
      // demand-driven controller), since only one car per lane could ever
      // benefit from any given green phase, however long it lasted.
      let aheadDist = null;
      for (let i = 0; i < this.cars[lane].length; i++) {
        const car = this.cars[lane][i];
        const followCap = aheadDist === null ? 1.2 : aheadDist - this.minGap;
        const cap = green ? followCap : Math.min(followCap, stopLine);
        const target = Math.max(0, Math.min(cap, car.dist + dt * this.speed));
        car.waiting = target >= cap - 1e-3 && target < stopLine + 1e-3;
        car.dist = target;
        aheadDist = target;
      }

      for (const car of this.cars[lane]) {
        if (car.waiting) {
          car.waitTime += dt;
          this.totalIdleSeconds += dt;
        }
      }

      const stillHere = [];
      for (const car of this.cars[lane]) {
        if (car.dist >= 1.15) {
          this.completedWaitTimes.push(car.waitTime);
          this.totalCleared += 1;
        } else {
          stillHere.push(car);
        }
      }
      this.cars[lane] = stillHere;
    }
  }

  metrics() {
    const n = this.completedWaitTimes.length;
    const avgWait = n ? this.completedWaitTimes.reduce((a, b) => a + b, 0) / n : 0;
    const currentlyQueued = Object.values(this.cars).reduce(
      (s, arr) => s + arr.filter((c) => c.waiting).length, 0
    );
    return {
      totalSpawned: this.totalSpawned,
      totalCleared: this.totalCleared,
      avgWaitSec: avgWait,
      currentlyQueued,
      totalIdleSeconds: this.totalIdleSeconds,
    };
  }
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { SimulationEngine };
}
