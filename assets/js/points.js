// Views of the overview's animation of the data-aided passes: the equalized symbols of a receiver
// and a constellation that morphs between two receivers, drawn for the same 420 x 330 box.
import { FAIL, FONT, OURS, PILOT as SAND } from "./palette.js?v=709fb8abea";

export const RED = FAIL;
export const BLUE = OURS;
export const BOX = { width: 420, height: 330 };
const SUBCARRIERS_PER_PRB = 12;
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// Opacity that encodes how much the decoder is told to trust a bit (|LLR|), as on the other pages
export const reliabilityAlpha = llr => 0.12 + 0.83 * (1 - Math.exp(-(llr ?? 0) / 14));
export const PILOT = SAND;

// Equalized data symbols of one receiver (all of the allocation's PRBs, or only `prbs`), in the
// export's order, with their cell, bit reliability and whether the jammer hit that cell.
export function symbols(slot, receiver, prbs = null) {
  const rx = slot.receivers[receiver];
  const points = slot.x_hat[rx.x_hat];
  const llrs = slot.abs_llr[rx.abs_llr];
  const [start, width] = slot.metadata.alloc;
  const dmrs = slot.metadata.config.dmrs_symbol;
  const rowLength = width * SUBCARRIERS_PER_PRB;
  const keep = prbs ? new Set(prbs) : null;
  const out = [];
  for (const [index, point] of points.entries()) {
    const prb = start + Math.floor((index % rowLength) / SUBCARRIERS_PER_PRB);
    if ((keep && !keep.has(prb)) || point.some(v => v == null)) continue;
    const ordinal = Math.floor(index / rowLength);
    const symbol = ordinal + Number(ordinal >= dmrs);
    const llr = llrs[index] ?? 0;
    out.push({
      index, prb, symbol, x: point[0], y: point[1], llr, alpha: reliabilityAlpha(llr),
      jammed: Boolean(slot.grids.truth[prb][symbol]),
    });
  }
  return out;
}

export const mean = values => values.reduce((a, b) => a + b, 0) / Math.max(values.length, 1);

// Tween `draw(t)` from t = 0 to 1 with an ease-in-out; instant with reduced motion. It stops
// without drawing again as soon as `alive()` turns false (the viewer moved to another step).
export function tween(duration, draw, alive = () => true) {
  if (reduceMotion || duration <= 0) {
    if (alive()) draw(1);
    return Promise.resolve();
  }
  return new Promise(resolve => {
    const begin = performance.now();
    const frame = now => {
      if (!alive()) return resolve();
      const k = Math.min(1, (now - begin) / duration);
      draw(k < 0.5 ? 4 * k ** 3 : 1 - (-2 * k + 2) ** 3 / 2);
      if (k < 1) requestAnimationFrame(frame);
      else resolve();
    };
    requestAnimationFrame(frame);
  });
}

// A constellation in the shared box: a square plot area, axes at +-limit
export function constellationView(canvas, limit = 2.5) {
  const { width, height } = BOX;
  const density = Math.min(3, window.devicePixelRatio || 1);
  canvas.width = Math.round(width * density);
  canvas.height = Math.round(height * density);
  const ctx = canvas.getContext("2d");
  ctx.scale(density, density);
  const size = height - 60;
  const left = (width - size) / 2 + 8;
  const top = 22;
  const scale = size / (2 * limit);
  return {
    ctx, width, height, left, top, size, limit,
    px: v => left + size / 2 + scale * v,
    py: v => top + size / 2 - scale * v,
  };
}

// One frame of the points morphing from `from` (t = 0) to `to` (t = 1), with the four QPSK points
// and the number of points that lie outside the axes in this frame.
export function drawFrame(view, from, to, t) {
  const { ctx, width, height, left, top, size, limit, px, py } = view;
  const serif = FONT;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = "#e6e6e6";
  ctx.lineWidth = 0.6;
  const ticks = [-limit, -limit / 2, 0, limit / 2, limit];
  for (const tick of ticks.slice(1, -1)) {
    ctx.beginPath();
    ctx.moveTo(px(tick), top);
    ctx.lineTo(px(tick), top + size);
    ctx.moveTo(left, py(tick));
    ctx.lineTo(left + size, py(tick));
    ctx.stroke();
  }
  ctx.strokeStyle = "#000";
  ctx.lineWidth = 0.8;
  ctx.strokeRect(left, top, size, size);
  ctx.fillStyle = "#1a1a1a";
  ctx.font = `11px ${serif}`;
  for (const tick of [-limit, 0, limit]) {
    const label = String(tick).replace("-", "−");
    ctx.textAlign = "center";
    ctx.fillText(label, px(tick), top + size + 14);
    ctx.textAlign = "right";
    ctx.fillText(label, left - 5, py(tick) + 4);
  }
  ctx.textAlign = "center";
  ctx.font = `italic 12px ${serif}`;
  ctx.fillText("In-phase", left + size / 2, top + size + 30);
  ctx.save();
  ctx.translate(left - 30, top + size / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Quadrature", 0, 0);
  ctx.restore();

  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, size, size);
  ctx.clip();
  const ease = t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2;
  let outside = 0;
  // Clean points first, so the jammed ones stay visible on top
  for (const pass of [false, true]) {
    for (let i = 0; i < from.length; i++) {
      const a = from[i];
      if (a.jammed !== pass) continue;
      const b = to[i];
      const x = a.x + (b.x - a.x) * ease;
      const y = a.y + (b.y - a.y) * ease;
      if (Math.abs(x) > limit || Math.abs(y) > limit) outside++;
      ctx.globalAlpha = a.alpha + (b.alpha - a.alpha) * ease;
      ctx.fillStyle = a.jammed ? RED : BLUE;
      ctx.beginPath();
      ctx.arc(px(x), py(y), 1.6, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  ctx.restore();
  ctx.globalAlpha = 1;
  ctx.strokeStyle = "#000";
  ctx.lineWidth = 1.2;
  for (const [x, y] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
    const cx = px(x / Math.SQRT2);
    const cy = py(y / Math.SQRT2);
    ctx.beginPath();
    ctx.moveTo(cx - 6, cy);
    ctx.lineTo(cx + 6, cy);
    ctx.moveTo(cx, cy - 6);
    ctx.lineTo(cx, cy + 6);
    ctx.stroke();
  }
  ctx.fillStyle = "#555";
  ctx.font = `11px ${serif}`;
  ctx.textAlign = "right";
  ctx.fillText(outside ? `${outside} of ${from.length} points outside the axes` : `${from.length} points`,
    left + size, top - 7);
  return outside;
}
