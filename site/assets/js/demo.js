// The receiver demonstrator: one simulated slot of a jammer from the paper's main table, as each
// receiver of that table sees it. Everything was decoded offline (python -m jamloc.site demo);
// the page only replays it.
import { svgNode } from "./grid.js";
import { element, reportError } from "./nav.js";

const RED = "#cc0000";
const BLUE = "#0033cc";
const BITS = { "QPSK": 2, "16-QAM": 4, "64-QAM": 6 };
const DB_RANGE = [-5, 30]; // colour scale of the jamming power, dB above the noise

// What each receiver adds, in the order of the paper's main table
const RECEIVERS = {
  standard: {
    label: "Standard",
    group: "map-free",
    text: "The standard receiver interpolates the channel linearly between all pilots and trusts every bit. It assumes no jamming.",
  },
  lmmse: {
    label: "LMMSE",
    group: "map-free",
    text: "An LMMSE estimate replaces the linear interpolation. Every pilot still counts the same, and no jamming is assumed.",
  },
  nomap_pw: {
    label: "+ pilot weights",
    group: "map-free",
    text: "Each pilot now counts by the jamming power of its PRB, which the receiver reads from the pilot energy outside the channel subspace. No threshold decides which pilots are jammed. The data cells get no jamming power yet.",
  },
  nomap_prb: {
    label: "+ one value per PRB",
    group: "map-free",
    text: "On top of the pilot weights, each PRB gets one jamming power for the whole slot, the mean excess power of its data cells. A jammer that moves is smeared over the row, so jammed cells get too little and clean cells too much.",
  },
  nomap_shrink: {
    label: "+ shrinkage",
    group: "map-free",
    text: "On top of the pilot weights, each cell gets its own jamming power from its excess received power. Empirical Bayes shrinkage pulls it towards the mean of its PRB only as far as the data warrant. This is the receiver without a map.",
  },
  evm_shrink: {
    label: "EVM map",
    group: "map",
    text: "Shrinkage only on the cells an EVM threshold flags (outlined in blue). The EVM is measured on the data, so this map never flags a jammed pilot.",
  },
  p_r_e_shrink: {
    label: "U-Net map",
    group: "map",
    text: "Shrinkage only on the cells a small U-Net flags (outlined in blue). It also reads the pilot residual, so it finds jammed pilots as well.",
  },
  true_shrink: {
    label: "Oracle map",
    group: "map",
    text: "Shrinkage only on the cells the jammer really hit (outlined in blue). No map can do better.",
  },
};

const cache = new Map();
function loadScenario(file) {
  if (!cache.has(file)) {
    cache.set(file, fetch(`data/demo/${file}`).then(response => {
      if (!response.ok) throw new Error(`Could not load the demonstrator slots (${response.status}).`);
      return response.json();
    }));
  }
  return cache.get(file);
}

function percentText(value) {
  if (value >= 10) return `${Math.round(value)}%`;
  if (value >= 1) return `${value.toFixed(1)}%`;
  return `${value.toFixed(2)}%`;
}

// White through yellow and orange to dark red, like the hot colour map of the paper's figures
const HOT = [[255, 255, 255], [255, 224, 102], [255, 140, 0], [214, 32, 0], [90, 0, 0]];
function hotColor(db) {
  const t = Math.min(1, Math.max(0, (db - DB_RANGE[0]) / (DB_RANGE[1] - DB_RANGE[0])));
  const position = t * (HOT.length - 1);
  const i = Math.min(HOT.length - 2, Math.floor(position));
  const f = position - i;
  return `rgb(${HOT[i].map((v, k) => Math.round(v + f * (HOT[i + 1][k] - v))).join(",")})`;
}

function grayColor(t) {
  const v = Math.round(255 - 215 * Math.min(1, Math.max(0, t)));
  return `rgb(${v},${v},${v})`;
}

// Panels share one size, drawn at about the scale of the other figures on the page
const BOX = { width: 280, height: 220, left: 30, right: 6, top: 6, bottom: 32 };

function axisTitles(svg, xTitle, yTitle) {
  const { width, height, left, right, top, bottom } = BOX;
  const mid = top + (height - top - bottom) / 2;
  svg.append(svgNode("text", { x: left + (width - left - right) / 2, y: height - 4, "text-anchor": "middle", "font-size": 11 }, xTitle));
  svg.append(svgNode("text", { x: 10, y: mid, "text-anchor": "middle", "font-size": 11, transform: `rotate(-90 10 ${mid})` }, yTitle));
}

// A PRB-by-symbol grid of the allocation: PRBs upwards, OFDM symbols to the right
function cellGrid({ values, color, meta, jammed = null, flagged = null, dots = null, note = null, label }) {
  const { width, height, left, right, top, bottom } = BOX;
  const [start, count] = meta.alloc;
  const symbols = meta.num_symbols;
  const cw = (width - left - right) / symbols, ch = (height - top - bottom) / count;
  const svg = svgNode("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label });
  const x = s => left + s * cw;
  const y = p => top + (count - 1 - p) * ch;
  for (let p = 0; p < count; p += 1) {
    for (let s = 0; s < symbols; s += 1) {
      const v = values[p][s];
      svg.append(svgNode("rect", {
        x: x(s), y: y(p), width: cw, height: ch, fill: v == null ? "#fff" : color(v), stroke: "#e2e2e2", "stroke-width": 0.5,
      }));
    }
  }
  for (const s of meta.dmrs_symbols) {
    svg.append(svgNode("rect", { x: x(s), y: top, width: cw, height: count * ch, fill: "none", stroke: "#999", "stroke-width": 1, "stroke-dasharray": "2 2" }));
  }
  // The jammed cells, then the cells of the receiver's map, as outlines
  for (const [mask, stroke, inset] of [[jammed, "#000", 0.6], [flagged, BLUE, 1.6]]) {
    if (!mask) continue;
    for (let p = 0; p < count; p += 1) {
      for (let s = 0; s < symbols; s += 1) {
        if (!mask[p][s]) continue;
        svg.append(svgNode("rect", {
          x: x(s) + inset, y: y(p) + inset, width: cw - 2 * inset, height: ch - 2 * inset,
          fill: "none", stroke, "stroke-width": stroke === BLUE ? 2 : 1,
        }));
      }
    }
  }
  if (dots) {
    for (let p = 0; p < count; p += 1) {
      for (let s = 0; s < symbols; s += 1) {
        const share = dots[p][s];
        if (!share) continue;
        svg.append(svgNode("circle", {
          cx: x(s) + cw / 2, cy: y(p) + ch / 2, r: 1.2 + 4.5 * Math.sqrt(share), fill: RED, "fill-opacity": 0.85,
        }));
      }
    }
  }
  if (note) {
    svg.append(svgNode("text", { x: left + (symbols * cw) / 2, y: top + (count * ch) / 2 + 4, "text-anchor": "middle", "font-size": 11, fill: "#555" }, note));
  }
  const pilots = new Set(meta.dmrs_symbols);
  for (const s of [0, ...meta.dmrs_symbols, symbols - 1]) {
    svg.append(svgNode("text", {
      x: x(s) + cw / 2, y: height - bottom + 12, "text-anchor": "middle", "font-size": 10, "font-weight": pilots.has(s) ? 700 : 400,
    }, String(s)));
  }
  for (const p of [0, count - 1]) {
    svg.append(svgNode("text", { x: left - 4, y: y(p) + ch / 2 + 3.5, "text-anchor": "end", "font-size": 10 }, String(start + p)));
  }
  axisTitles(svg, `OFDM symbol (pilots on ${meta.dmrs_symbols.join(", ")})`, "PRB");
  return svg;
}

// The channel on the pilot symbol: true response, the receiver's estimate and the LS pilots,
// each pilot faded by the weight the receiver gives it
function channelPlot(slot, rx, meta) {
  const { width, height, left, right, top, bottom } = BOX;
  const count = meta.alloc[1];
  const dmrs = meta.dmrs_symbols[0];
  const magnitude = ([re, im]) => Math.hypot(re, im);
  const truth = slot.channel.true.map(magnitude);
  const estimate = rx.h.map(magnitude);
  const top_ = 2.2 * Math.max(...truth);
  const svg = svgNode("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Channel magnitude on the pilot symbol, true and estimated, with the pilots" });
  const x = k => left + ((k + 0.5) / (12 * count)) * (width - left - right);
  const y = v => top + (1 - Math.min(v, top_) / top_) * (height - top - bottom);
  for (let p = 0; p < count; p += 1) {
    if (slot.jammed[p][dmrs]) {
      svg.append(svgNode("rect", { x: x(12 * p) - 1, y: top, width: x(12 * p + 11) - x(12 * p) + 2, height: height - top - bottom, fill: RED, "fill-opacity": 0.08 }));
    }
  }
  svg.append(svgNode("rect", { x: left, y: top, width: width - left - right, height: height - top - bottom, fill: "none", stroke: "#bbb" }));
  const path = values => values.map((v, k) => `${k ? "L" : "M"}${x(k).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  svg.append(svgNode("path", { d: path(truth), fill: "none", stroke: "#999", "stroke-width": 2.5 }));
  slot.channel.pilot_sc.forEach((k, i) => {
    const prb = Math.floor(k / 12);
    const value = magnitude(slot.channel.ls[i]);
    const clipped = value > top_;
    const fill = slot.jammed[prb][dmrs] ? RED : "#444";
    const opacity = 0.15 + 0.85 * Math.min(1, rx.weight[prb]);
    svg.append(svgNode(clipped ? "rect" : "circle", clipped
      ? { x: x(k) - 1.5, y: y(top_) - 1, width: 3, height: 2.5, fill, "fill-opacity": opacity }
      : { cx: x(k), cy: y(value), r: 1.7, fill, "fill-opacity": opacity }));
  });
  svg.append(svgNode("path", { d: path(estimate), fill: "none", stroke: BLUE, "stroke-width": 1.4 }));
  for (const p of [0, count - 1]) {
    svg.append(svgNode("text", { x: x(12 * p + 5.5), y: height - bottom + 12, "text-anchor": "middle", "font-size": 10 }, String(meta.alloc[0] + p)));
  }
  axisTitles(svg, "PRB", "Channel magnitude");
  return svg;
}

function legend(items) {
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

function gradient(color, from, to) {
  return Array.from({ length: 8 }, (_, i) => color(from + (i / 7) * (to - from))).join(",");
}

function panel(title, figure, ...content) {
  const box = element("div", null, "demo-panel");
  const frame = element("div", null, "demo-figure");
  frame.append(figure);
  box.append(element("p", title, "panel-title"), frame, ...content);
  return box;
}

function selectChoice(label, entries, current, onChoose) {
  const wrap = element("label", null, "demo-choice");
  const select = element("select");
  for (const { value, text, disabled = false } of entries) {
    const option = new Option(text, value, false, value === current);
    option.disabled = disabled;
    select.append(option);
  }
  select.addEventListener("change", () => onChoose(select.value));
  wrap.append(element("span", label, "demo-choice-label"), select);
  return wrap;
}

function toggleGroup(label, entries, current, onChoose) {
  const wrap = element("div", null, "demo-choice");
  wrap.append(element("span", label, "demo-choice-label"));
  const group = element("div", null, "toggle wrap");
  group.setAttribute("role", "group");
  group.setAttribute("aria-label", label);
  for (const { value, text, disabled = false, mark = null } of entries) {
    const button = element("button", text);
    button.type = "button";
    button.disabled = disabled;
    button.setAttribute("aria-pressed", String(value === current));
    if (mark != null) {
      const sign = element("span", mark ? "✓" : "✗", `mark ${mark ? "pass" : "fail"}`);
      sign.setAttribute("aria-hidden", "true");
      const hidden = element("span", mark ? " (decodes this slot)" : " (fails on this slot)", "visually-hidden");
      button.append(" ", sign, hidden);
    }
    button.addEventListener("click", () => onChoose(value));
    group.append(button);
  }
  wrap.append(group);
  return wrap;
}

async function demonstrator(host) {
  const response = await fetch("data/demo/manifest.json");
  if (!response.ok) throw new Error(`Could not load the demonstrator (${response.status}).`);
  const manifest = await response.json();
  const scenarios = manifest.scenarios;
  const modulations = [...new Set(scenarios.map(s => s.modulation))];
  const jammers = [...new Set(scenarios.map(s => s.jammer))];
  const state = { modulation: "QPSK", jammer: "Hopping on the data", slot: 0, receiver: "standard" };
  // A link can choose the view: ?scenario=q_hop_data&rx=nomap_shrink&slot=2
  const params = new URLSearchParams(window.location.search);
  const linked = scenarios.find(s => s.name === params.get("scenario"));
  if (linked) Object.assign(state, { modulation: linked.modulation, jammer: linked.jammer });
  if (manifest.receivers.includes(params.get("rx"))) state.receiver = params.get("rx");
  const linkedSlot = Number.parseInt(params.get("slot"), 10);
  if (linkedSlot >= 1) state.slot = linkedSlot - 1;
  if (!scenarios.some(s => s.modulation === state.modulation && s.jammer === state.jammer)) {
    Object.assign(state, { modulation: scenarios[0].modulation, jammer: scenarios[0].jammer });
  }
  let interacted = false;
  const controls = element("div", null, "demo-controls");
  const ladder = element("div", null, "demo-controls demo-ladder");
  const panels = element("div", null, "demo-panels");
  const caption = element("div", null, "demo-caption");
  caption.setAttribute("aria-live", "polite");
  host.replaceChildren(controls, ladder, panels, caption);

  async function render() {
    const scenario = scenarios.find(s => s.modulation === state.modulation && s.jammer === state.jammer);
    const document_ = await loadScenario(scenario.file);
    const meta = document_.metadata;
    state.slot = Math.min(state.slot, document_.slots.length - 1);
    const slot = document_.slots[state.slot];
    const rx = slot.receivers[state.receiver];
    const info = RECEIVERS[state.receiver];
    if (interacted) {
      const url = new URL(window.location.href);
      url.searchParams.set("scenario", scenario.name);
      url.searchParams.set("rx", state.receiver);
      url.searchParams.set("slot", String(state.slot + 1));
      window.history.replaceState(null, "", url);
    }

    const groups = [["map-free", "Receiver without a map"], ["map", "Shrinkage with a map"]];
    controls.replaceChildren(
      selectChoice("Jammer", jammers.map(j => ({
        value: j, text: j, disabled: !scenarios.some(s => s.modulation === state.modulation && s.jammer === j),
      })), state.jammer, value => { state.jammer = value; interacted = true; render(); }),
      toggleGroup("Modulation", modulations.map(m => ({ value: m, text: m })), state.modulation, value => {
        state.modulation = value;
        if (!scenarios.some(s => s.modulation === value && s.jammer === state.jammer)) {
          state.jammer = scenarios.find(s => s.modulation === value).jammer;
        }
        interacted = true;
        render();
      }),
      toggleGroup("Slot", document_.slots.map((_, i) => ({ value: i, text: String(i + 1) })), state.slot, value => {
        state.slot = value;
        interacted = true;
        render();
      }),
    );
    ladder.replaceChildren(
      ...groups.map(([group, label]) => toggleGroup(
        label,
        manifest.receivers.filter(name => RECEIVERS[name]?.group === group).map(name => ({
          value: name, text: RECEIVERS[name].label, mark: slot.receivers[name].crc,
        })),
        state.receiver,
        value => { state.receiver = value; interacted = true; render(); },
      )),
    );

    const bitsPerCell = 12 * BITS[meta.modulation];
    const finite = Object.values(slot.receivers).flatMap(r => r.confidence.flat()).filter(Number.isFinite).sort((a, b) => a - b);
    const top = finite[Math.floor(0.95 * (finite.length - 1))] || 1;
    // The share of a fully trusted cell's confidence that sits on wrong bits
    const misled = rx.misled.map(row => row.map(v => (v == null || v / (bitsPerCell * top) < 0.01 ? null : v / (bitsPerCell * top))));
    const wrongBits = rx.wrong.flat().reduce((a, v) => a + (v ?? 0), 0);
    const assumesNothing = rx.assumed_db.every(row => row.every(v => v == null));
    const powerScale = [`${DB_RANGE[0]} to ${DB_RANGE[1]} dB above the noise`, `width:3.5rem;background:linear-gradient(to right, ${gradient(hotColor, ...DB_RANGE)})`];

    panels.replaceChildren(
      panel("Jamming that hit the slot",
        cellGrid({ values: slot.jamming_db, color: hotColor, meta, jammed: slot.jammed, label: "Jamming power that reached each cell" }),
        legend([powerScale, ["jammed cell", "border:1.5px solid #000;background:#fff"]])),
      panel("Jamming the receiver assumes",
        cellGrid({
          values: rx.assumed_db, color: hotColor, meta, flagged: rx.flagged, note: assumesNothing ? "No jamming assumed" : null,
          label: `Jamming power that the ${info.label} receiver assumes in each cell`,
        }),
        legend([["same colours", "width:1.6rem;background:linear-gradient(to right, #fff, #ff8c00, #5a0000)"], ["flagged by the map", `border:2px solid ${BLUE};background:#fff`]])),
      panel("Channel on the pilot symbol", channelPlot(slot, rx, meta),
        legend([
          ["true", "background:#999;height:3px;border:0"],
          ["estimate", `background:${BLUE};height:2px;border:0`],
          ["pilot, faded when weighted down", "background:#444;border-radius:50%;width:0.55rem;height:0.55rem"],
          ["jammed pilot", `background:${RED};border-color:${RED};border-radius:50%;width:0.55rem;height:0.55rem`],
        ])),
      panel("The decoder's trust in each bit",
        cellGrid({ values: rx.confidence, color: v => grayColor(v / top), meta, jammed: slot.jammed, dots: misled, label: "Mean bit confidence of each cell, with the confidence given to wrong bits marked" }),
        legend([
          ["darker is surer", `width:2.2rem;background:linear-gradient(to right, ${gradient(grayColor, 0, 1)})`],
          ["sure of wrong bits", `background:${RED};border-color:${RED};border-radius:50%;width:0.55rem;height:0.55rem`],
        ])),
    );

    const outcome = element("p", null, "demo-outcome");
    outcome.append(
      element("span", rx.crc ? "This slot decodes. " : "This slot is lost. ", rx.crc ? "pass" : "fail"),
      `${wrongBits} coded bits are wrong before decoding. Over all test slots in the paper, this receiver loses ${percentText(meta.paper_bler[state.receiver])} of the blocks under this jammer.`,
    );
    caption.replaceChildren(element("h3", info.label.replace(/^\+ /, "Adding ")), element("p", info.text), outcome);
  }

  await render();
  host.setAttribute("aria-busy", "false");
}

const host = document.getElementById("demo");
if (host) demonstrator(host).catch(error => reportError(host, error));
