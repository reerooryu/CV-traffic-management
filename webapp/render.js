/*
 * render.js
 *
 * Canvas drawing for the plus-shaped intersection. Pure rendering - reads a
 * SimulationEngine + current light state and draws it, no simulation logic
 * lives here. Kept separate from simulation.js/controllers.js so those stay
 * unit-testable in node without a DOM.
 *
 * Visual rule (per spec): the axis with the green light is drawn as one
 * continuous rectangle straight through the intersection square. The red
 * axis's two arms stop at the edges of that square instead of crossing it -
 * visually "cut off" by the green road passing over/through the middle.
 */

const ROAD_COLOR = "#3a3a3a";
const BG_COLOR = "#dfe7d8";
const GREEN_TINT = "rgba(46, 204, 113, 0.55)";
const RED_TINT = "rgba(231, 76, 60, 0.45)";
const LANE_LINE = "#e8e8e0";

function drawIntersection(ctx, canvas, engine, axisOf, lightState) {
  const W = canvas.width;
  const H = canvas.height;
  const cx = W / 2;
  const cy = H / 2;
  const roadHalf = Math.min(W, H) * 0.11;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = BG_COLOR;
  ctx.fillRect(0, 0, W, H);

  // Base asphalt for both roads (always drawn, regardless of light state)
  ctx.fillStyle = ROAD_COLOR;
  ctx.fillRect(cx - roadHalf, 0, roadHalf * 2, H); // N-S road
  ctx.fillRect(0, cy - roadHalf, W, roadHalf * 2); // E-W road

  const activeAxis = lightState.activeAxis;
  const nsGreen = axisOf.N === activeAxis;
  const greenAxisIsNS = nsGreen;

  // Red axis: two separate arm segments that stop at the intersection square
  ctx.fillStyle = RED_TINT;
  if (greenAxisIsNS) {
    // E-W is red: west arm + east arm, both stopping at the square's edges
    ctx.fillRect(0, cy - roadHalf, cx - roadHalf, roadHalf * 2);
    ctx.fillRect(cx + roadHalf, cy - roadHalf, W - (cx + roadHalf), roadHalf * 2);
  } else {
    // N-S is red: north arm + south arm
    ctx.fillRect(cx - roadHalf, 0, roadHalf * 2, cy - roadHalf);
    ctx.fillRect(cx - roadHalf, cy + roadHalf, roadHalf * 2, H - (cy + roadHalf));
  }

  // Green axis: one continuous rectangle straight through the square
  ctx.fillStyle = GREEN_TINT;
  if (greenAxisIsNS) {
    ctx.fillRect(cx - roadHalf, 0, roadHalf * 2, H);
  } else {
    ctx.fillRect(0, cy - roadHalf, W, roadHalf * 2);
  }

  // Lane divider lines (dashed centerlines on each arm)
  ctx.strokeStyle = LANE_LINE;
  ctx.lineWidth = 2;
  ctx.setLineDash([10, 8]);
  ctx.beginPath();
  ctx.moveTo(cx, 0); ctx.lineTo(cx, cy - roadHalf);
  ctx.moveTo(cx, cy + roadHalf); ctx.lineTo(cx, H);
  ctx.moveTo(0, cy); ctx.lineTo(cx - roadHalf, cy);
  ctx.moveTo(cx + roadHalf, cy); ctx.lineTo(W, cy);
  ctx.stroke();
  ctx.setLineDash([]);

  // Intersection square outline
  ctx.strokeStyle = "#222";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(cx - roadHalf, cy - roadHalf, roadHalf * 2, roadHalf * 2);

  drawCars(ctx, engine, W, H, cx, cy, roadHalf);
  drawLightIndicators(ctx, cx, cy, roadHalf, axisOf, lightState);
}

function laneCarPosition(lane, dist, W, H, cx, cy, roadHalf) {
  const off = roadHalf * 0.5;
  switch (lane) {
    case "N": return { x: cx - off, y: dist * H, angle: Math.PI / 2 };
    case "S": return { x: cx + off, y: H - dist * H, angle: -Math.PI / 2 };
    case "E": return { x: W - dist * W, y: cy - off, angle: Math.PI };
    case "W": return { x: dist * W, y: cy + off, angle: 0 };
    default: return { x: cx, y: cy, angle: 0 };
  }
}

function drawCars(ctx, engine, W, H, cx, cy, roadHalf) {
  const carLen = roadHalf * 0.55;
  const carWid = roadHalf * 0.42;

  for (const lane of ["N", "E", "S", "W"]) {
    for (const car of engine.cars[lane]) {
      const { x, y, angle } = laneCarPosition(lane, car.dist, W, H, cx, cy, roadHalf);
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(angle);
      ctx.fillStyle = car.waiting ? "#c0392b" : "#2c3e50";
      ctx.fillRect(-carLen / 2, -carWid / 2, carLen, carWid);
      ctx.restore();
    }
  }
}

function drawLightIndicators(ctx, cx, cy, roadHalf, axisOf, lightState) {
  const r = Math.max(6, roadHalf * 0.22);
  const positions = {
    N: { x: cx, y: cy - roadHalf - r - 6 },
    S: { x: cx, y: cy + roadHalf + r + 6 },
    E: { x: cx + roadHalf + r + 6, y: cy },
    W: { x: cx - roadHalf - r - 6, y: cy },
  };

  for (const lane of ["N", "E", "S", "W"]) {
    const pos = positions[lane];
    const isActive = axisOf[lane] === lightState.activeAxis;
    let color = "#7f1d1d"; // red
    if (isActive) {
      color = lightState.inPreemption ? "#2563eb" : "#16a34a"; // blue during ambulance preemption, else green
    }
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, r, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.strokeStyle = "#111";
    ctx.lineWidth = 1;
    ctx.stroke();
  }
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { drawIntersection, laneCarPosition };
}
