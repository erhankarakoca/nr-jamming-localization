// The overview's story: three chapters, each following one slot of the demonstrator through the
// receivers of the paper. The reader steps through a chapter with Back and Next, and the figure
// changes only then, so it always shows what the text beside it describes. Each step names what
// the figure shows (data-grid, data-rx) next to its text, and every number, count and outcome in
// the text is filled in from the slot, so the words cannot drift from the data.
import { svgNode } from "./svg.js?v=709fb8abea";
import { element, reportError } from "./nav.js?v=709fb8abea";
import {
  EMPTY, INK, JAMMED_PRB, JAM_DB, MUTED, OURS, PILOT, STANDARD, TRUST_GRADIENT, TRUTH,
  jamColor, jamGradient, jammedDb, trustColor,
} from "./palette.js?v=709fb8abea";

const NAMES = {
  standard: "Standard receiver",
  lmmse: "LMMSE with equal pilot weights",
  nomap_pw: "Pilot weights from the residual",
  nomap_prb: "One value per PRB",
  nomap_shrink: "Shrinkage without a map",
  evm_shrink: "Shrinkage with the EVM map",
  p_r_e_shrink: "Shrinkage with the U-Net map",
  true_shrink: "Shrinkage with the oracle map",
};
const BASELINES = new Set(["standard", "lmmse"]);
const WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen"];
const word = n => WORDS[n] ?? String(n);

// The grid: PRBs upwards, OFDM symbols to the right, pilot weights in a column on the right
const G = { left: 44, top: 8, cw: 31, ch: 21, width: 560 };
const LOWER = { height: 168, top: 22, bottom: 136 };

function percentText(value) {
  if (value >= 10) return `${Math.round(value)}%`;
  if (value >= 1) return `${value.toFixed(1)}%`;
  return `${value.toFixed(2)}%`;
}

function ratioText(r) {
  const n = Math.round(r);
  if (Math.abs(r - n) < 0.25 && n >= 2) return n === 2 ? "about twice" : `about ${word(n)} times`;
  return `${r.toFixed(1)} times`;
}

const mean = values => values.reduce((a, b) => a + b, 0) / Math.max(1, values.length);

// A receiver's name inside a sentence ("one value per PRB", but "LMMSE with ...")
const inSentence = name => (/^[A-Z]{2}/.test(name) ? name : name[0].toLowerCase() + name.slice(1));

async function loadScenario(name) {
  const response = await fetch(`data/demo/${name}.json`);
  if (!response.ok) throw new Error(`Could not load the slot (${response.status}).`);
  return response.json();
}

// The first slot in which receiver `lost` fails and receiver `decoded` decodes
function pick(slots, selector) {
  const [lost, decoded] = selector.split(" ");
  const index = slots.findIndex(s => !s.receivers[lost].crc && s.receivers[decoded].crc);
  return { index: Math.max(0, index), lost, decoded, found: index >= 0 };
}

async function chapter(section) {
  // The first step's text shows while the slot loads
  section.querySelector(".step")?.classList.add("current");
  const document_ = await loadScenario(section.dataset.scenario);
  const meta = document_.metadata;
  const choice = pick(document_.slots, section.dataset.select);
  const slot = document_.slots[choice.index];
  const [start, count] = meta.alloc;
  const symbols = meta.num_symbols;
  const pilotSymbols = new Set(meta.dmrs_symbols);
  const isPilot = s => pilotSymbols.has(s);
  const lower = section.dataset.lower;
  const steps = [...section.querySelectorAll(".step")];

  // Facts quoted by the text
  const jammed = slot.jammed;
  const dataCells = [];
  for (let p = 0; p < count; p += 1) for (let s = 0; s < symbols; s += 1) if (!isPilot(s)) dataCells.push([p, s]);
  const hitsOf = p => jammed[p].filter((v, s) => v && !isPilot(s)).length;
  const followed = [...Array(count).keys()].sort((a, b) => hitsOf(b) - hitsOf(a))[0];
  const confidence = rx => dataCells.map(([p, s]) => [jammed[p][s], slot.receivers[rx].confidence[p][s]]).filter(([, c]) => c != null);
  const trustRatio = rx => {
    const cells = confidence(rx);
    return mean(cells.filter(([j]) => j).map(([, c]) => c)) / mean(cells.filter(([j]) => !j).map(([, c]) => c));
  };
  const dmrs = meta.dmrs_symbols[0];
  // Mean distance of a receiver's channel estimate from the true channel on the PRBs whose pilots
  // the jammer hit
  const hitPilot = [...Array(count).keys()].filter(p => jammed[p][dmrs]);
  const estimateError = rx => mean(hitPilot.flatMap(p => [...Array(12).keys()].map(k => {
    const [a, b] = slot.receivers[rx].h[12 * p + k];
    const [c, d] = slot.channel.true[12 * p + k];
    return Math.hypot(a - c, b - d);
  })));
  const facts = {
    "jammed-data": () => `${dataCells.filter(([p, s]) => jammed[p][s]).length} of the ${dataCells.length}`,
    prb: () => String(start + followed),
    hits: () => word(hitsOf(followed)),
    "trust-ratio": rx => ratioText(trustRatio(rx)),
    "clean-down": rx => word(slot.receivers[rx].weight.filter((w, p) => !jammed[p][dmrs] && w < 0.5).length),
    "false-cells": rx => String(slot.receivers[rx].assumed_db.flatMap((row, p) => row.filter((db, s) => !jammed[p][s] && jammedDb(db))).length),
    "error-cut": rx => `about ${Math.round(10 * (1 - estimateError(rx) / estimateError(choice.lost)))}0%`,
  };
  for (const step of steps) {
    const rx = step.dataset.rx;
    step.querySelectorAll("[data-fact]").forEach(n => { n.textContent = facts[n.dataset.fact](rx); });
    step.querySelectorAll("[data-bler]").forEach(n => { n.textContent = percentText(meta.paper_bler[n.dataset.bler]); });
    step.querySelectorAll("[data-outcome]").forEach(n => {
      n.textContent = slot.receivers[rx].crc ? "The block decodes." : "The block is lost.";
    });
  }

  // Bit confidence on a log scale shared by every receiver of this slot
  const allConfidence = Object.keys(slot.receivers).flatMap(rx => confidence(rx).map(([, c]) => c)).filter(c => c > 0).sort((a, b) => a - b);
  const confHigh = allConfidence[Math.floor(0.95 * (allConfidence.length - 1))] || 1;
  const confLow = confHigh / 300;
  const trust = c => Math.log(Math.max(c, confLow) / confLow) / Math.log(confHigh / confLow);

  // The figure: a title with the CRC, the grid, the lower panel, a key and a note
  const figure = section.querySelector(".stage-figure");
  const title = element("p", null, "stage-title");
  const crc = element("span", null, "stage-crc");
  const head = element("div", null, "stage-head");
  head.append(title, crc);
  const gridHeight = G.top + count * G.ch + 36;
  const grid = svgNode("svg", { class: "stage-grid", viewBox: `0 0 ${G.width} ${gridHeight}`, role: "img" });
  const lowerSvg = svgNode("svg", { class: "stage-lower", viewBox: `0 0 ${G.width} ${LOWER.height}`, role: "img" });
  const key = element("ul", null, "legend stage-key");
  const note = element("figcaption", null, "stage-note context");
  const conditions = `${meta.modulation} at ${meta.snr_db} dB SNR, jammer ${meta.jsr_db} dB above the user, 3GPP TDL-C`;
  note.textContent = choice.found
    ? `Slot ${choice.index + 1} of the demonstrator's ${document_.slots.length} for this jammer, the first in which ${inSentence(NAMES[choice.lost])} fails and ${inSentence(NAMES[choice.decoded])} decodes. ${conditions}.`
    : `Slot 1 of the demonstrator's ${document_.slots.length} for this jammer. ${conditions}.`;
  figure.replaceChildren(head, grid, lowerSvg, key, note);
  figure.setAttribute("aria-busy", "false");

  // Persistent cells, so a change of step fades their colours
  const x = s => G.left + s * G.cw;
  const y = p => G.top + (count - 1 - p) * G.ch;
  const cells = [];
  for (let p = 0; p < count; p += 1) {
    cells.push([]);
    for (let s = 0; s < symbols; s += 1) {
      // --s staggers the colour change along the symbols (style.css)
      const rect = svgNode("rect", { x: x(s) + 1, y: y(p) + 1, width: G.cw - 2, height: G.ch - 2, rx: 3, class: "cell", style: `--s: ${s}` });
      grid.append(rect);
      cells[p].push(rect);
    }
    grid.append(svgNode("text", { x: G.left - 8, y: y(p) + G.ch / 2 + 4, "text-anchor": "end" }, String(start + p)));
  }
  for (let s = 0; s < symbols; s += 1) {
    grid.append(svgNode("text", { x: x(s) + G.cw / 2, y: G.top + count * G.ch + 14, "text-anchor": "middle", "font-weight": isPilot(s) ? 700 : 400 }, String(s)));
  }
  grid.append(svgNode("text", { x: G.left + (symbols * G.cw) / 2, y: gridHeight - 4, "text-anchor": "middle" }, "OFDM symbol (time)"));
  const mid = G.top + (count * G.ch) / 2;
  grid.append(svgNode("text", { x: 11, y: mid, "text-anchor": "middle", transform: `rotate(-90 11 ${mid})` }, "PRB (frequency)"));
  const overlay = svgNode("g");
  grid.append(overlay);

  function paintGrid(view, rx) {
    const r = rx ? slot.receivers[rx] : null;
    for (let p = 0; p < count; p += 1) {
      for (let s = 0; s < symbols; s += 1) {
        let fill = isPilot(s) ? PILOT : EMPTY;
        const value = view === "truth" ? slot.jamming_db[p][s] : (view === "assumed" || view === "flagged") ? r.assumed_db[p][s] : null;
        if (jammedDb(value)) fill = jamColor(value);
        if (view === "trust" && !isPilot(s)) fill = trustColor(trust(r.confidence[p][s] ?? 0));
        cells[p][s].style.fill = fill;
      }
    }
    overlay.replaceChildren();
    const outline = (p, s, stroke, inset, width) => overlay.append(svgNode("rect", {
      x: x(s) + inset, y: y(p) + inset, width: G.cw - 2 * inset, height: G.ch - 2 * inset, rx: 3,
      fill: "none", stroke, "stroke-width": width,
    }));
    if (view !== "slot" && view !== "truth") {
      for (let p = 0; p < count; p += 1) for (let s = 0; s < symbols; s += 1) if (jammed[p][s]) outline(p, s, INK, 1, 1.4);
    }
    if (view === "flagged" && r.flagged) {
      for (let p = 0; p < count; p += 1) for (let s = 0; s < symbols; s += 1) if (r.flagged[p][s]) outline(p, s, OURS, 3.2, 2.2);
    }
    if (lower === "strip" && view !== "slot") {
      overlay.append(svgNode("rect", {
        x: G.left - 2, y: y(followed) - 1, width: symbols * G.cw + 4, height: G.ch + 2, rx: 5,
        fill: "none", stroke: MUTED, "stroke-width": 1.4, "stroke-dasharray": "4 3",
      }));
    }
    // Pilot weights of the receiver, one bar per PRB
    if (lower === "channel" && r) {
      const x0 = G.left + symbols * G.cw + 14, span = G.width - x0 - 6;
      overlay.append(svgNode("text", { x: x0, y: G.top + count * G.ch + 14 }, "pilot weight"));
      for (let p = 0; p < count; p += 1) {
        overlay.append(svgNode("rect", { x: x0, y: y(p) + 5, width: span, height: G.ch - 10, rx: 2, fill: EMPTY }));
        overlay.append(svgNode("rect", {
          x: x0, y: y(p) + 5, width: Math.max(1, span * Math.min(1, r.weight[p])), height: G.ch - 10, rx: 2,
          fill: BASELINES.has(rx) ? STANDARD : OURS,
        }));
      }
    }
  }

  // Chapter 1: the followed PRB over the slot, the jamming that hit and what the receiver assumes
  function paintStrip(view, rx) {
    const { top, bottom } = LOWER;
    const yDb = db => bottom - (Math.max(0, Math.min(JAM_DB[1], db)) / JAM_DB[1]) * (bottom - top);
    const nodes = [svgNode("text", { x: G.left, y: 12 }, `PRB ${start + followed} over the slot, jamming power in dB above the noise`)];
    for (const db of [0, 10, 20, 30]) {
      nodes.push(svgNode("line", { x1: G.left, x2: G.left + symbols * G.cw, y1: yDb(db), y2: yDb(db), stroke: db ? "#eef0f3" : "#c9cdd4" }));
      nodes.push(svgNode("text", { x: G.left - 8, y: yDb(db) + 4, "text-anchor": "end" }, String(db)));
    }
    for (let s = 0; s < symbols; s += 1) {
      nodes.push(svgNode("text", { x: x(s) + G.cw / 2, y: bottom + 14, "text-anchor": "middle", "font-weight": isPilot(s) ? 700 : 400 }, String(s)));
    }
    if (view !== "slot") {
      for (let s = 0; s < symbols; s += 1) {
        if (isPilot(s)) {
          nodes.push(svgNode("rect", { x: x(s) + 4, y: top, width: G.cw - 8, height: bottom - top, fill: PILOT, opacity: 0.45 }));
          continue;
        }
        const db = slot.jamming_db[followed][s];
        if (jammedDb(db)) nodes.push(svgNode("rect", { x: x(s) + 6, y: yDb(db), width: G.cw - 12, height: bottom - yDb(db), rx: 2, fill: jamColor(db) }));
      }
    }
    if (view === "assumed") {
      const assumed = slot.receivers[rx].assumed_db[followed];
      const points = [];
      for (let s = 0; s < symbols; s += 1) if (!isPilot(s)) points.push([x(s) + G.cw / 2, yDb(assumed[s] ?? 0)]);
      if (BASELINES.has(rx) || rx === "nomap_prb") {
        nodes.push(svgNode("polyline", { points: points.map(p => p.join(",")).join(" "), fill: "none", stroke: INK, "stroke-width": 1.6, "stroke-dasharray": "5 4" }));
        for (const [px, py] of points) nodes.push(svgNode("rect", { x: px - 4, y: py - 4, width: 8, height: 8, fill: "#fff", stroke: INK, "stroke-width": 1.4 }));
      } else {
        for (const [px, py] of points) nodes.push(svgNode("path", { d: `M${px} ${py - 6}L${px + 6} ${py}L${px} ${py + 6}L${px - 6} ${py}Z`, fill: OURS }));
      }
    }
    lowerSvg.replaceChildren(...nodes);
    lowerSvg.setAttribute("aria-label", `Jamming power that hit PRB ${start + followed} in each OFDM symbol${view === "assumed" ? ", and the power the receiver assumes" : ""}`);
  }

  // Chapters 2 and 3: the channel on the pilot symbol, the pilots and the receiver's estimate
  function paintChannel(view, rx) {
    const { top, bottom } = LOWER;
    const left = G.left, right = G.left + symbols * G.cw;
    const magnitude = ([re, im]) => Math.hypot(re, im);
    const truth = slot.channel.true.map(magnitude);
    const ceiling = 2.2 * Math.max(...truth);
    const xs = k => left + ((k + 0.5) / (12 * count)) * (right - left);
    const yv = v => bottom - (Math.min(v, ceiling) / ceiling) * (bottom - top);
    const r = rx ? slot.receivers[rx] : null;
    const nodes = [svgNode("text", { x: left, y: 12 }, "Channel on the pilot symbol, magnitude")];
    for (let p = 0; p < count; p += 1) {
      if (jammed[p][dmrs]) nodes.push(svgNode("rect", { x: xs(12 * p - 0.5), y: top, width: xs(12 * p + 11.5) - xs(12 * p - 0.5), height: bottom - top, fill: JAMMED_PRB }));
    }
    nodes.push(svgNode("line", { x1: left, x2: right, y1: bottom, y2: bottom, stroke: "#c9cdd4" }));
    const path = values => values.map((v, k) => `${k ? "L" : "M"}${xs(k).toFixed(1)},${yv(v).toFixed(1)}`).join(" ");
    nodes.push(svgNode("path", { d: path(truth), fill: "none", stroke: TRUTH, "stroke-width": 7, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    // Each pilot is filled as far as the receiver counts it, so a pilot weighted down is a ring
    slot.channel.pilot_sc.forEach((k, i) => {
      const prb = Math.floor(k / 12);
      const value = magnitude(slot.channel.ls[i]);
      const hit = jammed[prb][dmrs];
      const colour = hit ? jamColor(slot.jamming_db[prb][dmrs] ?? JAM_DB[1]) : INK;
      const paint = { fill: colour, "fill-opacity": r ? Math.min(1, r.weight[prb]) : 1, stroke: colour, "stroke-width": 1 };
      nodes.push(value > ceiling
        ? svgNode("path", { d: `M${xs(k)} ${top - 1}l3 5h-6z`, ...paint })
        : svgNode("circle", { cx: xs(k), cy: yv(value), r: 2.1, ...paint }));
    });
    if (r) {
      const estimate = r.h.map(magnitude);
      nodes.push(svgNode("path", BASELINES.has(rx)
        ? { d: path(estimate), fill: "none", stroke: INK, "stroke-width": 1.6, "stroke-dasharray": "5 3" }
        : { d: path(estimate), fill: "none", stroke: OURS, "stroke-width": 2 }));
    }
    for (const p of [0, Math.floor(count / 2), count - 1]) {
      nodes.push(svgNode("text", { x: xs(12 * p + 5.5), y: bottom + 14, "text-anchor": "middle" }, String(start + p)));
    }
    nodes.push(svgNode("text", { x: (left + right) / 2, y: bottom + 28, "text-anchor": "middle" }, "PRB (frequency)"));
    lowerSvg.replaceChildren(...nodes);
    lowerSvg.setAttribute("aria-label", `Channel magnitude on the pilot symbol, the true channel, the pilots${r ? " and the estimate" : ""}`);
  }

  function paintKey(view, rx) {
    const items = [["pilots (DMRS)", `background:${PILOT}`]];
    if (view === "truth" || view === "assumed" || view === "flagged") items.push([`jamming, ${JAM_DB[0]} to ${JAM_DB[1]} dB above the noise`, `width:2.6rem;background:${jamGradient()}`]);
    if (view === "trust") items.push(["bit confidence, low to high", `width:2.6rem;background:${TRUST_GRADIENT}`]);
    if (view !== "slot" && view !== "truth") items.push(["cell the jammer hit", `background:#fff;border:1.5px solid ${INK}`]);
    if (view === "flagged") items.push(["flagged by the map", `background:#fff;border:2px solid ${OURS}`]);
    if (lower === "strip" && view !== "slot") items.push([`PRB ${start + followed}, followed below`, `background:#fff;border:1.5px dashed ${MUTED}`]);
    if (lower === "channel") {
      items.push(["true channel", `background:${TRUTH};height:6px;border:0`], ["pilot", `background:${INK};border-radius:50%;width:0.5rem;height:0.5rem;border:0`]);
      if (rx) items.push(["pilot weighted down", `background:#fff;border:1px solid ${INK};border-radius:50%;width:0.5rem;height:0.5rem`]);
      if (hitPilot.length) {
        items.push(
          ["jammed pilot", `background:${jamColor(slot.jamming_db[hitPilot[0]][dmrs] ?? JAM_DB[1])};border-radius:50%;width:0.5rem;height:0.5rem;border:0`],
          ["PRB with a jammed pilot", `background:${JAMMED_PRB};border:0`],
        );
      }
      if (rx) items.push([BASELINES.has(rx) ? "estimate (dashed)" : "estimate", BASELINES.has(rx) ? `border:0;border-top:2px dashed ${INK};height:0` : `background:${OURS};height:2px;border:0`]);
    }
    key.replaceChildren(...items.map(([label, style]) => {
      const item = element("li");
      const swatch = element("i", null, "swatch");
      swatch.setAttribute("style", style);
      swatch.setAttribute("aria-hidden", "true");
      item.append(swatch, label);
      return item;
    }));
  }

  function show(index) {
    const step = steps[index];
    const { grid: view, rx } = step.dataset;
    steps.forEach((s, i) => s.classList.toggle("current", i === index));
    counter.textContent = `Step ${index + 1} of ${steps.length}`;
    dots.forEach((dot, i) => dot.setAttribute("aria-current", i === index ? "step" : "false"));
    back.disabled = index === 0;
    next.textContent = index < steps.length - 1 ? "Next" : after.label;
    const titles = {
      slot: "The user's slot",
      truth: rx ? NAMES[rx] : "Jamming that hit each cell",
      trust: `${NAMES[rx]}, bit confidence`,
      assumed: `${NAMES[rx]}, jamming it assumes`,
      flagged: `${NAMES[rx]}, its map`,
    };
    title.textContent = titles[view];
    crc.className = "stage-crc";
    crc.textContent = "";
    if (rx) {
      const decoded = slot.receivers[rx].crc;
      crc.className = `stage-crc badge ${decoded ? "pass" : "fail"}`;
      crc.textContent = decoded ? "CRC passes" : "CRC fails";
    }
    grid.setAttribute("aria-label", `${titles[view]}, over PRBs ${start} to ${start + count - 1} and ${symbols} OFDM symbols${rx ? `. ${crc.textContent}` : ""}`);
    paintGrid(view, rx);
    (lower === "strip" ? paintStrip : paintChannel)(view, rx);
    paintKey(view, rx);
  }

  let current = -1;
  const select = index => { if (index !== current) { current = index; show(index); } };

  // The left column: a step counter, the steps in one grid cell (so the column keeps the height of
  // the longest step and the buttons stay put) and Back, one dot per step, Next
  const list = section.querySelector(".steps");
  const panel = element("div", null, "step-panel");
  const counter = element("p", null, "step-count");
  const nav = element("nav", null, "step-nav");
  nav.setAttribute("aria-label", `Steps of the chapter ${section.querySelector("h2").textContent}`);
  const back = element("button", "Back", "step-back");
  const next = element("button", null, "step-next");
  const dots = steps.map((step, i) => {
    const dot = element("button", null, "step-dot");
    dot.setAttribute("aria-label", `Step ${i + 1}, ${step.querySelector("h3").textContent}`);
    dot.addEventListener("click", () => select(i));
    return dot;
  });
  const dotRow = element("div", null, "step-dots");
  dotRow.append(...dots);
  for (const button of [back, next, ...dots]) button.type = "button";
  nav.append(back, dotRow, next);
  list.setAttribute("aria-live", "polite");
  list.replaceWith(panel);
  panel.append(counter, list, nav);

  // After the last step, Next leads on to the following chapter or to the demonstrator
  const following = section.nextElementSibling;
  const after = following?.matches(".chapter")
    ? { target: following, label: "Next chapter" }
    : { target: document.getElementById("demo-heading")?.closest("section"), label: "Try the receiver" };
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
  back.addEventListener("click", () => select(Math.max(0, current - 1)));
  next.addEventListener("click", () => {
    if (current < steps.length - 1) select(current + 1);
    else after.target?.scrollIntoView({ behavior: reduced.matches ? "auto" : "smooth", block: "start" });
  });
  // The arrow keys step too, while the focus is in the chapter
  section.addEventListener("keydown", event => {
    if (event.target.closest("input, select, textarea")) return;
    if (event.key === "ArrowRight" && current < steps.length - 1) select(current + 1);
    else if (event.key === "ArrowLeft" && current > 0) select(current - 1);
    else return;
    event.preventDefault();
  });

  // ?step=<chapter id>:<step> opens a step, for links and screenshots
  const linked = new URLSearchParams(window.location.search).get("step");
  const index = linked?.startsWith(`${section.id}:`) ? Number(linked.split(":")[1]) - 1 : 0;
  select(steps[index] ? index : 0);
}

for (const section of document.querySelectorAll(".chapter")) {
  chapter(section).catch(error => reportError(section.querySelector(".stage-figure"), error));
}
