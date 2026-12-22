// The panels that the story and the demonstrator share: the allocation's resource grid and the
// channel on the pilot symbol. Both are drawn at one size, so a panel looks the same wherever it
// appears, and a reader who has met it in the story knows it in the demonstrator.
import { svgNode } from "./svg.js?v=b3f179f115";
import { element } from "./nav.js?v=b3f179f115";
import { EMPTY, FAIL, INK, JAMMED_PRB, JAM_DB, MUTED, OURS, PILOT, STANDARD, TRUTH, jamColor, jammedDb } from "./palette.js?v=b3f179f115";

// The receivers that know nothing of the jammer, drawn in ink and dashed
export const BASELINES = new Set(["standard", "lmmse"]);

// Panels share one size, drawn at about the scale of the other figures on the page
export const BOX = { width: 280, height: 220, left: 30, right: 6, top: 6, bottom: 32 };
// Room for the pilot weights, a column right of a grid or a row under a channel plot
const WEIGHT_COLUMN = 40;
export const WEIGHT_ROW = 30;

export function percentText(value) {
  if (value >= 10) return `${Math.round(value)}%`;
  if (value >= 1) return `${value.toFixed(1)}%`;
  return `${value.toFixed(2)}%`;
}

// The site's jamming scale; a cell below its first value counts as clean
export const powerColor = db => (jammedDb(db) ? jamColor(db) : EMPTY);

// The bar colour of a receiver's pilot weights
const weightColor = name => (BASELINES.has(name) ? STANDARD : OURS);

function axisTitles(svg, xTitle, yTitle, { xMid, height }) {
  const { top, bottom } = BOX;
  const yMid = top + (BOX.height - top - bottom) / 2;
  svg.append(svgNode("text", { x: xMid, y: height - 4, "text-anchor": "middle", "font-size": 11 }, xTitle));
  svg.append(svgNode("text", { x: 10, y: yMid, "text-anchor": "middle", "font-size": 11, transform: `rotate(-90 10 ${yMid})` }, yTitle));
}

// A PRB-by-symbol grid of the allocation: PRBs upwards, OFDM symbols to the right. With
// `weights` (one per PRB) a column on the right shows how much each PRB's pilots count;
// `weightColumn` keeps that room free when a panel next to it has weights and this one has none.
export function cellGrid({
  values, color, meta, jammed = null, flagged = null, dots = null, note = null, label,
  weights = null, receiver = null, weightColumn = weights != null,
}) {
  const { width, height, left, right, top, bottom } = BOX;
  const [start, count] = meta.alloc;
  const symbols = meta.num_symbols;
  const pilots = new Set(meta.dmrs_symbols);
  const gridRight = width - right - (weightColumn ? WEIGHT_COLUMN : 0);
  const cw = (gridRight - left) / symbols, ch = (height - top - bottom) / count;
  const svg = svgNode("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label });
  const x = s => left + s * cw;
  const y = p => top + (count - 1 - p) * ch;
  for (let p = 0; p < count; p += 1) {
    for (let s = 0; s < symbols; s += 1) {
      const v = values[p][s];
      // a pilot cell stays sand unless jamming is shown on it
      const clean = v == null || (color === powerColor && !jammedDb(v));
      const fill = clean ? (pilots.has(s) ? PILOT : EMPTY) : color(v);
      svg.append(svgNode("rect", { x: x(s), y: y(p), width: cw, height: ch, fill, stroke: "#fff", "stroke-width": 0.8 }));
    }
  }
  // The jammed cells, then the cells of the receiver's map, as outlines on the cell's edge. A thin
  // white line just inside keeps each outline visible on the darkest cells.
  const frame = (p, s, inset, stroke, strokeWidth) => svg.append(svgNode("rect", {
    x: x(s) + inset, y: y(p) + inset, width: cw - 2 * inset, height: ch - 2 * inset, fill: "none", stroke, "stroke-width": strokeWidth,
  }));
  for (const [mask, stroke, strokeWidth] of [[jammed, INK, 1.1], [flagged, OURS, 1.8]]) {
    if (!mask) continue;
    for (let p = 0; p < count; p += 1) {
      for (let s = 0; s < symbols; s += 1) {
        if (!mask[p][s]) continue;
        frame(p, s, strokeWidth / 2, stroke, strokeWidth);
        frame(p, s, strokeWidth + 0.35, "#fff", 0.7);
      }
    }
  }
  if (dots) {
    for (let p = 0; p < count; p += 1) {
      for (let s = 0; s < symbols; s += 1) {
        const share = dots[p][s];
        if (!share) continue;
        svg.append(svgNode("circle", {
          cx: x(s) + cw / 2, cy: y(p) + ch / 2, r: 1.2 + 4.5 * Math.sqrt(Math.min(1, share)), fill: FAIL, "fill-opacity": 0.85,
        }));
      }
    }
  }
  // A note sits on a white label, so the outlines under it do not cross the words
  if (note) {
    const cx = left + (symbols * cw) / 2, cy = top + (count * ch) / 2, w = 6 * note.length + 14;
    svg.append(svgNode("rect", { x: cx - w / 2, y: cy - 10, width: w, height: 20, rx: 4, fill: "#fff", stroke: "#d5d9e0" }));
    svg.append(svgNode("text", { x: cx, y: cy + 4, "text-anchor": "middle", "font-size": 11, fill: MUTED }, note));
  }
  // Pilot weights, one bar per PRB on an empty track, so a weight of zero still shows
  if (weights) {
    const x0 = gridRight + 7, span = width - right - x0;
    for (let p = 0; p < count; p += 1) {
      svg.append(svgNode("rect", { x: x0, y: y(p) + 2, width: span, height: ch - 4, rx: 1.5, fill: EMPTY }));
      svg.append(svgNode("rect", { x: x0, y: y(p) + 2, width: Math.max(0.8, span * Math.min(1, weights[p])), height: ch - 4, rx: 1.5, fill: weightColor(receiver) }));
    }
    svg.append(svgNode("text", { x: x0 + span / 2, y: height - bottom + 12, "text-anchor": "middle", "font-size": 9 }, "weight"));
  }
  for (const s of [0, ...meta.dmrs_symbols, symbols - 1]) {
    svg.append(svgNode("text", {
      x: x(s) + cw / 2, y: height - bottom + 12, "text-anchor": "middle", "font-size": 10, "font-weight": pilots.has(s) ? 700 : 400,
    }, String(s)));
  }
  for (const p of [0, count - 1]) {
    svg.append(svgNode("text", { x: left - 4, y: y(p) + ch / 2 + 3.5, "text-anchor": "end", "font-size": 10 }, String(start + p)));
  }
  axisTitles(svg, `OFDM symbol (pilots on ${meta.dmrs_symbols.join(", ")})`, "PRB", { xMid: (left + gridRight) / 2, height });
  return svg;
}

// A pilot is ink, or the colour of its jamming when the jammer hit it
export function pilotColor(slot, prb, dmrs) {
  return slot.jammed[prb][dmrs] ? jamColor(slot.jamming_db[prb][dmrs] ?? JAM_DB[1]) : INK;
}

// The channel on the pilot symbol. The true response is a light band, the receiver's estimate a
// line on top of it, and each LS pilot a dot filled as far as the receiver counts it, so a pilot
// that is weighted down is a ring. Jammed pilots take the colour of their jamming. Without a
// receiver (`name` null) only the channel and the pilots are drawn. With `weights` a row under
// the plot shows how much each PRB's pilots count.
export function channelPlot(slot, name, meta, { weights = false } = {}) {
  const { width, left, right, top, bottom } = BOX;
  const height = BOX.height + (weights ? WEIGHT_ROW : 0);
  const plotBottom = BOX.height - bottom;
  const rx = name ? slot.receivers[name] : null;
  const count = meta.alloc[1];
  const dmrs = meta.dmrs_symbols[0];
  const magnitude = ([re, im]) => Math.hypot(re, im);
  const truth = slot.channel.true.map(magnitude);
  const ceiling = 2.2 * Math.max(...truth);
  const label = rx ? "Channel magnitude on the pilot symbol, true and estimated, with the pilots" : "Channel magnitude on the pilot symbol, with the pilots";
  const svg = svgNode("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label });
  const x = k => left + ((k + 0.5) / (12 * count)) * (width - left - right);
  const y = v => top + (1 - Math.min(v, ceiling) / ceiling) * (plotBottom - top);
  for (let p = 0; p < count; p += 1) {
    if (slot.jammed[p][dmrs]) {
      svg.append(svgNode("rect", { x: x(12 * p - 0.5), y: top, width: x(12 * p + 11.5) - x(12 * p - 0.5), height: plotBottom - top, fill: JAMMED_PRB }));
    }
  }
  for (let v = 1; v < ceiling; v += 1) {
    svg.append(svgNode("line", { x1: left, x2: width - right, y1: y(v), y2: y(v), stroke: "#e3e6eb" }));
    svg.append(svgNode("text", { x: left - 4, y: y(v) + 3.5, "text-anchor": "end", "font-size": 10 }, String(v)));
  }
  svg.append(svgNode("text", { x: left - 4, y: y(0) + 3.5, "text-anchor": "end", "font-size": 10 }, "0"));
  svg.append(svgNode("rect", { x: left, y: top, width: width - left - right, height: plotBottom - top, fill: "none", stroke: "#bbb" }));
  const path = values => values.map((v, k) => `${k ? "L" : "M"}${x(k).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  svg.append(svgNode("path", { d: path(truth), fill: "none", stroke: TRUTH, "stroke-width": 6, "stroke-linejoin": "round", "stroke-linecap": "round" }));
  slot.channel.pilot_sc.forEach((k, i) => {
    const prb = Math.floor(k / 12);
    const value = magnitude(slot.channel.ls[i]);
    const colour = pilotColor(slot, prb, dmrs);
    const paint = { fill: colour, "fill-opacity": rx ? Math.min(1, rx.weight[prb]) : 1, stroke: colour, "stroke-width": 0.9 };
    // a pilot above the plot is a small triangle on its top edge
    svg.append(value > ceiling
      ? svgNode("path", { d: `M${x(k).toFixed(1)} ${top + 0.5}l2.6 4.5h-5.2z`, ...paint })
      : svgNode("circle", { cx: x(k), cy: y(value), r: 2, ...paint }));
  });
  if (rx) {
    const estimate = rx.h.map(magnitude);
    svg.append(svgNode("path", BASELINES.has(name)
      ? { d: path(estimate), fill: "none", stroke: INK, "stroke-width": 1.6, "stroke-dasharray": "5 3" }
      : { d: path(estimate), fill: "none", stroke: OURS, "stroke-width": 2 }));
  }
  // Pilot weights under the plot, one bar per PRB on an empty track
  if (weights && rx) {
    const row = plotBottom + 6, tall = WEIGHT_ROW - 10;
    for (let p = 0; p < count; p += 1) {
      const x0 = x(12 * p - 0.5) + 1.5, span = x(12 * p + 11.5) - x(12 * p - 0.5) - 3;
      const share = Math.min(1, rx.weight[p]);
      svg.append(svgNode("rect", { x: x0, y: row, width: span, height: tall, rx: 1.5, fill: EMPTY }));
      svg.append(svgNode("rect", { x: x0, y: row + tall * (1 - share), width: span, height: Math.max(0.8, tall * share), rx: 1.5, fill: weightColor(name) }));
    }
    svg.append(svgNode("text", { x: 2, y: row + tall / 2 + 3, "font-size": 9 }, "weight"));
  }
  for (const p of [0, count - 1]) {
    svg.append(svgNode("text", { x: x(12 * p + 5.5), y: height - bottom + 12, "text-anchor": "middle", "font-size": 10 }, String(meta.alloc[0] + p)));
  }
  axisTitles(svg, "PRB", "Channel magnitude", { xMid: left + (width - left - right) / 2, height });
  return svg;
}

// "Decoded" or "Lost" for one slot, with a mark so the outcome never rests on colour alone
export function outcomeBadge(decoded) {
  const badge = element("span", null, `badge ${decoded ? "pass" : "fail"}`);
  const mark = element("span", decoded ? "✓ " : "✗ ");
  mark.setAttribute("aria-hidden", "true");
  badge.append(mark, decoded ? "Decoded" : "Lost");
  return badge;
}

// A key of [label, swatch style] pairs
export function legend(items) {
  const list = element("ul", null, "legend");
  for (const [label, style] of items) {
    const item = element("li");
    const swatch = element("i", null, "swatch");
    swatch.setAttribute("aria-hidden", "true");
    swatch.setAttribute("style", style);
    item.append(swatch, label);
    list.append(item);
  }
  return list;
}
