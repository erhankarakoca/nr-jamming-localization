// The data-aided passes on a slot whose every pilot is jammed. Two rows show the same slot after
// the first attempt and after the pass that decodes it, each with the cells used as pilots, the
// channel estimate and the equalized symbols, so the reader compares them without any motion.
import { conditions, loadCase, selectionText } from "./data.js?v=75e139349a";
import { svgNode } from "./svg.js?v=75e139349a";
import { element, reportError } from "./nav.js?v=75e139349a";
import { EMPTY, INK, TRUTH, jamColor } from "./palette.js?v=75e139349a";
import { outcomeBadge } from "./panels.js?v=75e139349a";
import { BLUE, BOX, PILOT, constellationView, drawFrame, mean, symbols } from "./points.js?v=75e139349a";

// Every pilot here is jammed hard, so they share one colour from the jamming scale
const JAMMED = jamColor(20);
const WORDS = ["no", "one", "two", "three", "four", "five"];
const abs = ([re, im]) => Math.hypot(re, im);
const sqErr = (est, ref, ks) => mean(ks.map(k => (est[k][0] - ref[k][0]) ** 2 + (est[k][1] - ref[k][1]) ** 2));

// The channel across the allocation's subcarriers (magnitude): the true channel, the
// least-squares pilot estimates (faint, since every one is jammed) and one pass's estimate.
// Pilots above the axis are drawn as triangles at its top.
function channelPanel(slot, channel, estimate) {
  const { width, height } = BOX;
  const n = channel.num_sc;
  const [start] = slot.metadata.alloc;
  const left = 50;
  const right = width - 10;
  const top = 22;
  const bottom = height - 58;
  const lines = [channel.true, channel.standard, channel.map].flatMap(v => v.map(abs));
  const ymax = Math.min(3, Math.max(1, Math.ceil(Math.max(...lines) * 1.15)));
  const x = k => left + ((k + 0.5) / n) * (right - left);
  const y = v => bottom - (Math.min(v, ymax) / ymax) * (bottom - top);
  const svg = svgNode("svg", { viewBox: `0 0 ${width} ${height}`, class: "viz", role: "img",
    "aria-label": "Channel magnitude across the user's subcarriers, true and estimated" });
  for (let b = 0; b <= n / 12; b++) {
    svg.append(svgNode("line", { x1: x(b * 12 - 0.5), x2: x(b * 12 - 0.5), y1: top, y2: bottom, stroke: "#e6e6e6", "stroke-width": 0.6 }));
  }
  for (const v of [0, ymax / 2, ymax]) {
    svg.append(svgNode("text", { x: left - 5, y: y(v) + 3.5, "text-anchor": "end", "font-size": 10 }, String(v)));
  }
  for (let b = 0; b < n / 12; b++) {
    svg.append(svgNode("text", { x: x(b * 12 + 5.5), y: bottom + 14, "text-anchor": "middle", "font-size": 10 }, start + b));
  }
  svg.append(svgNode("text", { x: (left + right) / 2, y: bottom + 30, "text-anchor": "middle", "font-size": 11 }, "PRB (12 subcarriers each)"));
  const midY = (top + bottom) / 2;
  svg.append(svgNode("text", { x: 13, y: midY, "text-anchor": "middle", "font-size": 11, transform: `rotate(-90 13 ${midY})` }, "Channel magnitude"));
  svg.append(svgNode("rect", { x: left, y: top, width: right - left, height: bottom - top, fill: "none", stroke: "#000", "stroke-width": 0.8 }));

  const path = values => values.map((v, k) => `${k ? "L" : "M"}${x(k).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  svg.append(svgNode("path", { d: path(channel.true.map(abs)), fill: "none", stroke: TRUTH, "stroke-width": 6, "stroke-linejoin": "round", "stroke-linecap": "round" }));
  let above = 0;
  channel.pilot_sc.forEach((k, i) => {
    const v = abs(channel.ls[i]);
    const style = { fill: JAMMED, stroke: JAMMED, "stroke-width": 1.2, opacity: 0.35 };
    if (v > ymax) {
      above++;
      svg.append(svgNode("path", { d: `M${x(k) - 3.5},${top + 7} L${x(k) + 3.5},${top + 7} L${x(k)},${top + 1} Z`, ...style }));
    } else {
      svg.append(svgNode("circle", { cx: x(k), cy: y(v), r: 3, ...style }));
    }
  });
  if (above) {
    svg.append(svgNode("text", { x: right - 4, y: top - 7, "text-anchor": "end", "font-size": 10, fill: "#555" },
      `${above} pilot estimates above ${ymax.toFixed(1)} are triangles at the top`));
  }
  svg.append(svgNode("path", { d: path(estimate.map(abs)), fill: "none", stroke: BLUE, "stroke-width": 1.8 }));
  return svg;
}

// The user's grid during a pass: the jammed pilot column, and each data cell shaded blue by how
// sure the decoder was of its symbols, which is how much it counts as a pilot (no certainty: no
// data cell is used yet).
function passGrid(slot, certainty) {
  const { width, height } = BOX;
  const [start, count] = slot.metadata.alloc;
  const cols = slot.metadata.config.num_symbols;
  const dmrs = slot.metadata.config.dmrs_symbol;
  const x0 = 50;
  const y0 = 24;
  const cw = (width - x0 - 8) / cols;
  const ch = (height - y0 - 34) / count;
  const svg = svgNode("svg", { viewBox: `0 0 ${width} ${height}`, class: "viz", role: "img",
    "aria-label": "The user's resource grid with the cells used as pilots" });
  for (let b = 0; b < count; b++) {
    for (let s = 0; s < cols; s++) {
      const x = x0 + s * cw;
      const y = y0 + (count - 1 - b) * ch;
      svg.append(svgNode("rect", { x, y, width: cw, height: ch, fill: s === dmrs ? PILOT : EMPTY, stroke: "#fff", "stroke-width": 1 }));
      if (s === dmrs) {
        svg.append(svgNode("rect", { x: x + 1, y: y + 1, width: cw - 2, height: ch - 2, fill: "none", stroke: INK, "stroke-width": 1.2 }));
      } else if (certainty?.[b][s]) {
        svg.append(svgNode("rect", { x: x + 1, y: y + 1, width: cw - 2, height: ch - 2, fill: BLUE, opacity: 0.8 * certainty[b][s] }));
      }
    }
    if (count <= 16 || b % 2 === 0) {
      svg.append(svgNode("text", { x: x0 - 5, y: y0 + (count - 1 - b) * ch + ch / 2 + 3.5, "text-anchor": "end", "font-size": 10 }, start + b));
    }
  }
  for (let s = 0; s < cols; s++) {
    svg.append(svgNode("text", { x: x0 + s * cw + cw / 2, y: y0 - 6, "text-anchor": "middle", "font-size": 10, "font-weight": s === dmrs ? 700 : 400 }, s));
  }
  svg.append(svgNode("text", { x: x0 + (cols * cw) / 2, y: height - 8, "text-anchor": "middle", "font-size": 11 }, `OFDM symbol (time), pilots on symbol ${dmrs}`));
  const mid = y0 + (count * ch) / 2;
  svg.append(svgNode("text", { x: 12, y: mid, "text-anchor": "middle", "font-size": 11, transform: `rotate(-90 12 ${mid})` }, "PRB (frequency)"));
  svg.append(svgNode("rect", { x: x0, y: y0, width: cols * cw, height: count * ch, fill: "none", stroke: "#000", "stroke-width": 0.8 }));
  return svg;
}

function legendItems(items) {
  const list = element("ul", null, "legend");
  for (const [className, label, style] of items) {
    const li = element("li");
    const mark = element("i", null, `swatch ${className}`);
    if (style) Object.assign(mark.style, style);
    mark.setAttribute("aria-hidden", "true");
    li.append(mark, label);
    list.append(li);
  }
  return list;
}

function column(title, figure) {
  const box = element("div", null, "panel-col");
  const frame = element("div", null, "viz-box");
  frame.append(figure);
  box.append(element("p", title, "panel-title"), frame);
  return box;
}

async function aidedPasses(host) {
  const slot = await loadCase("aided_flip");
  const { channel, passes } = slot;
  if (!channel || !passes) throw new Error("The recorded slot has no data-aided passes.");
  const firstPass = passes.findIndex((p, i) => i > 0 && p.crc);
  const shown = [0, firstPass > 0 ? firstPass : passes.length - 1];
  const errors = passes.map(p => sqErr(p.h, channel.true, Array.from({ length: channel.num_sc }, (_, k) => k)));
  const error = v => (v < 0.001 ? "below 0.001" : v.toFixed(3));

  const rows = shown.map(i => {
    const pass = passes[i];
    // A pass's symbols are stored like a receiver's; add a pseudo-receiver entry for it
    const name = `__pass${i}`;
    slot.receivers[name] = { x_hat: pass.x_hat, abs_llr: pass.abs_llr ?? slot.receivers.fused_soft.abs_llr, crc: pass.crc };
    const canvas = element("canvas", null, "viz");
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", "Equalized data symbols in the complex plane");
    const view = constellationView(canvas, 2.5);
    const points = symbols(slot, name);
    drawFrame(view, points, points, 0);

    const row = element("div", null, "aided-row");
    const head = element("div", null, "aided-head");
    const times = WORDS[i] ?? String(i);
    head.append(element("h3", i === 0 ? "First attempt" : `After ${i === 1 ? "one pass" : `${times} passes`}`), outcomeBadge(pass.crc));
    const text = i === 0
      ? `All the pilots (sand column, outlined) are jammed. Even weighted down, they leave the estimate (blue line) far from the true channel (grey band), with a mean squared error of ${error(errors[0])}. The data symbols spread and the block is lost.`
      : `The decoder's output says which symbol each data cell most likely carried, and how sure it is. Dividing a cell's received samples by those symbols gives one more look at the channel, so the data cells count as extra pilots (blue, darker when the decoder is surer). With them the estimate moves towards the channel (error ${error(errors[i])}), and the block ${pass.crc ? "decodes" : "is still lost"}.`;
    const panels = element("div", null, "aided-panels");
    panels.append(
      column("Cells used as pilots", passGrid(slot, pass.certainty ?? null)),
      column("Channel estimate", channelPanel(slot, channel, pass.h)),
      column("Equalized data symbols", canvas),
    );
    row.append(head, element("p", text, "aided-text"), panels);
    return row;
  });
  host.querySelector(".aided-rows").replaceChildren(...rows);
  host.querySelector(".aided-key").replaceChildren(legendItems([
    ["pilot jammed-frame", "pilot cell, all jammed"], ["used-cell", "data cell used as a pilot, darker when the decoder is surer"],
    ["line truth-line", "true channel"], ["line ours-line", "estimate"], ["dot", "jammed pilot", { background: JAMMED, borderColor: JAMMED }],
    ["dot blue-dot", "data symbol"],
  ]));
  host.querySelector(".aided-note").replaceChildren(`${conditions(slot)}, every pilot of the allocation jammed. ${selectionText(slot)} The receiver stops at the first pass whose CRC passes.`);
  host.setAttribute("aria-busy", "false");
}

const aidedHost = document.querySelector("#aided");
if (aidedHost) aidedPasses(aidedHost).catch(error => reportError(aidedHost.querySelector(".aided-rows") ?? aidedHost, error));
