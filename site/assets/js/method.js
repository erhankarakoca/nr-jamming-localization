// The data-aided passes on a slot whose every pilot is jammed, step by step. Every step is a
// complete state of the three panels (the cells used as pilots, the channel and the symbols), so
// any step can be reached from any other; only a move to the next step is animated.
import { conditions, loadCase, selectionText } from "./data.js";
import { svgNode } from "./svg.js";
import { element, reportError } from "./nav.js";
import { PASS, STANDARD } from "./palette.js";
import { BLUE, BOX, PILOT, RED, constellationView, drawFrame, mean, symbols, tween } from "./points.js";

const crcBadge = passed => element("span", passed ? "CRC pass" : "CRC fail", `badge ${passed ? "pass" : "fail"}`);

const GREY = STANDARD;
const PASS_GREEN = PASS;
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const abs = ([re, im]) => Math.hypot(re, im);
const sqErr = (est, ref, ks) => mean(ks.map(k => (est[k][0] - ref[k][0]) ** 2 + (est[k][1] - ref[k][1]) ** 2));

// The channel across the allocation's subcarriers (magnitude): true channel, least-squares pilot
// estimates and one receiver's estimate. Pilots above the axis are drawn as triangles at its top.
function channelPanel(slot, channel, { jammedPRBs = [] } = {}) {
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
    "aria-label": "Channel magnitude across the user's subcarriers" });
  for (const b of jammedPRBs) {
    svg.append(svgNode("rect", { x: x(12 * (b - start) - 0.5), y: top, width: x(12) - x(0), height: bottom - top, fill: "#fbe3e3" }));
  }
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
  const trueLine = svgNode("path", { d: path(channel.true.map(abs)), fill: "none", stroke: GREY, "stroke-width": 3.2, opacity: 0 });
  const ghost = svgNode("path", { d: path(channel.standard.map(abs)), fill: "none", stroke: "#000", "stroke-width": 1.2, "stroke-dasharray": "5 3", opacity: 0 });
  const estimate = svgNode("path", { d: path(channel.standard.map(abs)), fill: "none", stroke: "#000", "stroke-width": 1.8, "stroke-dasharray": "5 3", opacity: 0 });
  const pilots = svgNode("g", { opacity: 0 });
  let above = 0;
  const dots = channel.pilot_sc.map((k, i) => {
    const jammed = channel.pilot_jammed[i];
    const v = abs(channel.ls[i]);
    const style = { fill: jammed ? RED : "#fff", stroke: jammed ? RED : BLUE, "stroke-width": 1.2 };
    let dot;
    if (v > ymax) {
      above++;
      const cx = x(k);
      dot = svgNode("path", { d: `M${cx - 3.5},${top + 7} L${cx + 3.5},${top + 7} L${cx},${top + 1} Z`, ...style });
    } else {
      dot = svgNode("circle", { cx: x(k), cy: y(v), r: 3, ...style });
    }
    pilots.append(dot);
    return dot;
  });
  const aboveNote = svgNode("text", { x: right - 4, y: top - 7, "text-anchor": "end", "font-size": 10, fill: "#555", opacity: 0 },
    above ? `${above} pilot estimates above ${ymax.toFixed(1)}: triangles at the top` : "");
  svg.append(trueLine, ghost, pilots, estimate, aboveNote);
  return { svg, trueLine, ghost, estimate, pilots, dots, aboveNote, path };
}

// Back / Play / Next, numbered steps and (optionally) a bar of stages above the panels. Each
// step's `render(animate, from)` draws its complete state; ?<param>=N opens step N.
function stepper(host, steps, { param, stages = null, dwell = 5200 } = {}) {
  const caption = host.querySelector(".anim-caption");
  const prev = host.querySelector(".anim-prev");
  const next = host.querySelector(".anim-next");
  const play = host.querySelector(".anim-play");
  const dots = host.querySelector(".anim-dots");
  const stageBar = host.querySelector(".anim-stages");
  let index = -1;
  let timer = null;
  const buttons = steps.map((step, i) => {
    const b = element("button", String(i + 1));
    b.type = "button";
    b.title = step.title;
    b.setAttribute("aria-label", `Step ${i + 1}: ${step.title}`);
    b.addEventListener("click", () => { stop(); go(i); });
    return b;
  });
  dots.replaceChildren(...buttons);
  const stageItems = (stages ?? []).map((name, s) => {
    const li = element("li");
    const b = element("button", name);
    b.type = "button";
    b.addEventListener("click", () => { stop(); go(steps.findIndex(step => step.stage === s)); });
    li.append(b);
    return li;
  });
  if (stageBar) stageBar.replaceChildren(...stageItems);

  async function go(i) {
    const from = index;
    index = Math.max(0, Math.min(steps.length - 1, i));
    buttons.forEach((b, k) => b.setAttribute("aria-pressed", String(k === index)));
    stageItems.forEach((li, s) => li.classList.toggle("current", steps[index].stage === s));
    prev.disabled = index === 0;
    next.disabled = index === steps.length - 1;
    caption.replaceChildren(element("h3", `${index + 1}. ${steps[index].title}`), element("p", steps[index].text));
    await steps[index].render(from === index - 1 && !reduceMotion, from);
  }
  function stop() {
    clearTimeout(timer);
    timer = null;
    play.textContent = "Play";
  }
  async function run() {
    play.textContent = "Pause";
    while (timer !== null && index < steps.length - 1) {
      await go(index + 1);
      await new Promise(resolve => { timer = setTimeout(resolve, dwell); });
    }
    stop();
  }
  prev.addEventListener("click", () => { stop(); go(index - 1); });
  next.addEventListener("click", () => { stop(); go(index + 1); });
  play.addEventListener("click", () => {
    if (timer !== null) return stop();
    if (index >= steps.length - 1) go(0);
    timer = 0;
    run();
  });
  const linked = Number(new URLSearchParams(location.search).get(param));
  go(linked >= 1 ? linked - 1 : 0);
  if (!(linked >= 1) && !reduceMotion) {
    // Play once when the animation first comes into view
    let started = false;
    new IntersectionObserver((entries, observer) => {
      if (started || !entries.some(e => e.isIntersecting)) return;
      started = true;
      observer.disconnect();
      timer = 0;
      setTimeout(run, 900);
    }, { threshold: 0.6 }).observe(host.querySelector(".anim-stage"));
  }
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

// The user's grid during the data-aided passes: the jammed pilot column, and each data cell shaded
// green by how sure the decoder was of its symbols, which is how much it counts as a pilot.
function passGrid(slot) {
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
  const green = [];
  for (let b = 0; b < count; b++) {
    const prb = start + b;
    green[b] = [];
    for (let s = 0; s < cols; s++) {
      const x = x0 + s * cw;
      const y = y0 + (count - 1 - b) * ch;
      svg.append(svgNode("rect", { x, y, width: cw, height: ch, fill: s === dmrs ? PILOT : "#e6e6e6", stroke: "#fff", "stroke-width": 1 }));
      if (s === dmrs) {
        svg.append(svgNode("rect", { x: x + 1, y: y + 1, width: cw - 2, height: ch - 2, fill: "none", stroke: RED, "stroke-width": 2 }));
      } else {
        const cell = svgNode("rect", { x: x + 1, y: y + 1, width: cw - 2, height: ch - 2, fill: PASS_GREEN, opacity: 0 });
        green[b][s] = cell;
        svg.append(cell);
      }
    }
    if (count <= 16 || b % 2 === 0) {
      svg.append(svgNode("text", { x: x0 - 5, y: y0 + (count - 1 - b) * ch + ch / 2 + 3.5, "text-anchor": "end", "font-size": 10 }, prb));
    }
  }
  for (let s = 0; s < cols; s++) {
    svg.append(svgNode("text", { x: x0 + s * cw + cw / 2, y: y0 - 6, "text-anchor": "middle", "font-size": 10, "font-weight": s === dmrs ? 700 : 400 }, s));
  }
  svg.append(svgNode("text", { x: x0 + (cols * cw) / 2, y: height - 8, "text-anchor": "middle", "font-size": 11 }, `OFDM symbol (time); pilots on symbol ${dmrs}`));
  const mid = y0 + (count * ch) / 2;
  svg.append(svgNode("text", { x: 12, y: mid, "text-anchor": "middle", "font-size": 11, transform: `rotate(-90 12 ${mid})` }, "PRB (frequency)"));
  svg.append(svgNode("rect", { x: x0, y: y0, width: cols * cw, height: count * ch, fill: "none", stroke: "#000", "stroke-width": 0.8 }));
  // One frame between two certainty grids (null: no data cell used yet)
  const paint = (from, to, t) => {
    for (let b = 0; b < count; b++) {
      for (let s = 0; s < cols; s++) {
        if (!green[b][s]) continue;
        const a = from?.[b][s] ?? 0;
        const z = to?.[b][s] ?? 0;
        green[b][s].setAttribute("opacity", String(a + (z - a) * t));
      }
    }
  };
  return { svg, paint };
}

// The data-aided passes on a slot whose every pilot is jammed, in three aligned panels: which cells
// act as pilots, the channel estimate, and the equalized symbols, after the first attempt and
// after each pass, with that pass's CRC.
async function aidedAnimation(host) {
  const slot = await loadCase("aided_flip");
  const { channel, passes } = slot;
  if (!channel || !passes) throw new Error("The recorded slot has no data-aided passes.");
  const [start, width] = slot.metadata.alloc;
  const grid = passGrid(slot);
  const plot = channelPanel(slot, channel, { jammedPRBs: Array.from({ length: width }, (_, i) => start + i) });
  plot.trueLine.setAttribute("opacity", 1);
  plot.pilots.setAttribute("opacity", 1);
  plot.aboveNote.setAttribute("opacity", 1);
  plot.dots.forEach(d => d.setAttribute("opacity", 0.35));
  plot.estimate.setAttribute("opacity", 1);
  plot.estimate.setAttribute("stroke", RED);
  plot.estimate.setAttribute("stroke-dasharray", "");
  const canvas = element("canvas", null, "viz");
  canvas.setAttribute("role", "img");
  host.querySelector(".anim-grid").replaceChildren(grid.svg);
  host.querySelector(".anim-left").replaceChildren(plot.svg);
  host.querySelector(".anim-right").replaceChildren(canvas);
  const view = constellationView(canvas, 2.5);
  // A pass's symbols are stored like a receiver's; build a pseudo-receiver entry per pass
  const passSymbols = passes.map((p, i) => {
    const name = `__pass${i}`;
    slot.receivers[name] = { x_hat: p.x_hat, abs_llr: p.abs_llr ?? slot.receivers.fused_soft.abs_llr, crc: p.crc };
    return symbols(slot, name);
  });
  const legend = host.querySelector(".anim-legend");
  const firstPass = passes.findIndex(p => p.crc);
  const estimate = i => passes[i].h.map(abs);
  const errors = passes.map(p => sqErr(p.h, channel.true, Array.from({ length: channel.num_sc }, (_, k) => k)));
  const error = v => (v < 0.001 ? "below 0.001" : v.toFixed(3));
  let token = 0;
  const render = async (i, animate, from) => {
    const mine = ++token;
    const alive = () => mine === token;
    const crcLine = element("p", null, "crc-line");
    passes.slice(0, i + 1).forEach((p, k) => {
      const span = element("span", null, "pass-crc");
      span.append(k === 0 ? "first attempt " : `pass ${k} `, crcBadge(p.crc));
      crcLine.append(span);
    });
    legend.replaceChildren(legendItems([
      ["pilot", "pilot cell (all jammed)"], ["pass-green", "data cell used as a pilot (darker means the decoder is surer)"],
      ["line grey-line", "true channel"], ["line red-line", "estimate"], ["dot", "jammed pilot"], ["dot blue-dot", "data symbol"],
    ]), crcLine);
    if (!animate || from < 0) {
      grid.paint(null, passes[i].certainty, 1);
      plot.estimate.setAttribute("d", plot.path(estimate(i)));
      drawFrame(view, passSymbols[i], passSymbols[i], 0);
      return;
    }
    const a = estimate(from);
    const b = estimate(i);
    await Promise.all([
      tween(1400, t => grid.paint(passes[from].certainty, passes[i].certainty, t), alive),
      tween(1400, t => plot.estimate.setAttribute("d", plot.path(a.map((v, k) => v + (b[k] - v) * t))), alive),
      tween(1400, t => drawFrame(view, passSymbols[from], passSymbols[i], t), alive),
    ]);
  };
  const steps = passes.map((p, i) => ({
    title: i === 0 ? "Every pilot is jammed, so the first estimate is poor" : `Pass ${i}`,
    text: i === 0
      ? `All the pilots (yellow column, outlined red) are jammed. Even down-weighted, they leave the estimate (red line) far from the true channel (grey), with a mean squared error of ${error(errors[0])}. The data points spread and the CRC fails.`
      : i <= firstPass || firstPass < 0
        ? `The decoder's output says which symbol each data cell most likely carried, and how sure it is. Dividing a cell's received samples by those symbols gives one more look at the channel, so the data cells now count as extra pilots (green, darker when the decoder is surer, left out when it is nearly unsure). With them the estimate moves towards the channel (error ${error(errors[i])}) and the slot is decoded again.${p.crc ? " The CRC passes, so the receiver stops here." : ""}`
        : `The block already decoded at pass ${firstPass}, so the receiver stops there. This pass is shown only to watch the estimate settle (error ${error(errors[i])}).`,
    render: (animate, from) => render(i, animate, from),
  }));
  stepper(host, steps, { param: "pass", dwell: 4600 });
  host.querySelector(".anim-note").replaceChildren(`${conditions(slot)}, every pilot of the allocation jammed. ${selectionText(slot)}`);
  host.setAttribute("aria-busy", "false");
}

const aidedHost = document.querySelector("#aided-anim");
if (aidedHost) aidedAnimation(aidedHost).catch(error => reportError(aidedHost.querySelector(".anim-left") ?? aidedHost, error));
