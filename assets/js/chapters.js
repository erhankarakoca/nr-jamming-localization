// The overview's story: three chapters, each following one slot of the demonstrator through the
// receivers of the paper. A chapter shows its panels side by side, what the jammer hit first and
// then each receiver, like the panels of a figure, so the reader compares them at a glance and
// nothing changes on its own. The panels are the demonstrator's, and every number, count and
// outcome in the text is filled in from the slot, so the words cannot drift from the data.
import { element, reportError } from "./nav.js?v=b3f179f115";
import { INK, JAMMED_PRB, JAM_DB, OURS, PILOT, TRUTH, jamColor, jamGradient, jammedDb } from "./palette.js?v=b3f179f115";
import { cellGrid, channelPlot, legend, outcomeBadge, percentText, powerColor } from "./panels.js?v=b3f179f115";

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
const WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen"];
const word = n => WORDS[n] ?? String(n);

function ratioText(r) {
  const n = Math.round(r);
  if (Math.abs(r - n) < 0.25 && n >= 2) return n === 2 ? "about twice" : `about ${word(n)} times`;
  return `${r.toFixed(1)} times`;
}

const mean = values => values.reduce((a, b) => a + b, 0) / Math.max(1, values.length);
const median = values => [...values].sort((a, b) => a - b)[Math.floor((values.length - 1) / 2)];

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
  const document_ = await loadScenario(section.dataset.scenario);
  const meta = document_.metadata;
  const choice = pick(document_.slots, section.dataset.select);
  const slot = document_.slots[choice.index];
  const [start, count] = meta.alloc;
  const symbols = meta.num_symbols;
  const pilotSymbols = new Set(meta.dmrs_symbols);
  const isPilot = s => pilotSymbols.has(s);
  const dmrs = meta.dmrs_symbols[0];
  const plots = new Set(section.dataset.plots.split(" "));
  const panels = [...section.querySelectorAll(".panel")];
  const jammed = slot.jammed;

  // Facts quoted by the text
  const dataCells = [];
  for (let p = 0; p < count; p += 1) for (let s = 0; s < symbols; s += 1) if (!isPilot(s)) dataCells.push([p, s]);
  const confidence = rx => dataCells.map(([p, s]) => [jammed[p][s], slot.receivers[rx].confidence[p][s]]).filter(([, c]) => c != null);
  const trustRatio = rx => {
    const cells = confidence(rx);
    return mean(cells.filter(([j]) => j).map(([, c]) => c)) / mean(cells.filter(([j]) => !j).map(([, c]) => c));
  };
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
    "hit-prbs": () => `${start + hitPilot[0]} to ${start + hitPilot[hitPilot.length - 1]}`,
    "trust-ratio": rx => ratioText(trustRatio(rx)),
    "clean-down": rx => word(slot.receivers[rx].weight.filter((w, p) => !jammed[p][dmrs] && w < 0.5).length),
    "false-cells": rx => String(slot.receivers[rx].assumed_db.flatMap((row, p) => row.filter((db, s) => !jammed[p][s] && jammedDb(db))).length),
    "error-cut": rx => `about ${Math.round(10 * (1 - estimateError(rx) / estimateError(choice.lost)))}0%`,
  };
  const fill = (node, rx) => {
    node.querySelectorAll("[data-fact]").forEach(n => { n.textContent = facts[n.dataset.fact](rx); });
    node.querySelectorAll("[data-bler]").forEach(n => { n.textContent = percentText(meta.paper_bler[n.dataset.bler]); });
  };
  fill(section.querySelector(".chapter-lede"));

  // One panel per receiver, after the panel of what the jammer hit (no data-rx)
  for (const panel of panels) {
    const name = panel.dataset.rx ?? null;
    const rx = name ? slot.receivers[name] : null;
    fill(panel, name);
    const title = panel.querySelector("h3").textContent;
    if (rx) panel.querySelector(".panel-head").append(outcomeBadge(rx.crc));
    const figures = [];
    if (plots.has("grid")) {
      const assumesNothing = rx && rx.assumed_db.every(row => row.every(v => v == null || !jammedDb(v)));
      figures.push(cellGrid({
        values: rx ? rx.assumed_db : slot.jamming_db,
        color: powerColor, meta, jammed: rx ? jammed : null, flagged: rx?.flagged ?? null,
        note: assumesNothing ? "No jamming assumed" : null,
        weights: plots.has("weights") && rx ? rx.weight : null, receiver: name, weightColumn: plots.has("weights"),
        label: rx ? `${title}, the jamming it assumes in each cell` : "Jamming power that hit each cell",
      }));
    }
    if (plots.has("channel")) figures.push(channelPlot(slot, name, meta, { weights: true }));
    panel.querySelector(".panel-plot").replaceChildren(...figures);
    if (rx) {
      panel.querySelector("figcaption").append(element("p", `Loses ${percentText(meta.paper_bler[name])} of the blocks in the paper's tests.`, "panel-rate"));
    }
  }

  // One key for the whole row, since the panels share their colours and marks
  const items = [];
  if (plots.has("grid")) {
    items.push(
      [`jamming, ${JAM_DB[0]} to ${JAM_DB[1]} dB above the noise`, `width:2.6rem;background:${jamGradient()};border:0`],
      ["pilots (DMRS)", `background:${PILOT};border-color:${PILOT}`],
      ["cell the jammer hit", `background:#fff;border:1.5px solid ${INK}`],
    );
    if (panels.some(p => slot.receivers[p.dataset.rx]?.flagged)) items.push(["flagged by the map", `background:#fff;border:2px solid ${OURS}`]);
  }
  if (plots.has("channel")) {
    const pilotHit = hitPilot.map(p => slot.jamming_db[p][dmrs]).filter(db => db != null);
    items.push(
      ["true channel", `background:${TRUTH};height:5px;border:0;width:1.4rem`],
      ["pilot", `background:${INK};border:0;border-radius:50%;width:0.5rem;height:0.5rem`],
      ...(pilotHit.length ? [
        ["jammed pilot", `background:${jamColor(median(pilotHit))};border:0;border-radius:50%;width:0.5rem;height:0.5rem`],
        ["PRB with a jammed pilot", `background:${JAMMED_PRB};border:0`],
      ] : []),
      ["pilot weighted down", `background:#fff;border:1px solid ${INK};border-radius:50%;width:0.5rem;height:0.5rem`],
      ["estimate with equal weights", `border:0;border-top:2px dashed ${INK};height:0;width:1.4rem`],
      ["our estimate", `background:${OURS};height:2px;border:0;width:1.4rem`],
    );
  }
  if (plots.has("weights") || plots.has("channel")) {
    items.push(["pilot weight of each PRB, a full bar counts fully", `background:${OURS};border:0;width:0.9rem;height:0.55rem;border-radius:2px`]);
  }
  section.querySelector(".strip-key").replaceChildren(legend(items));

  // Where the slot comes from, and a link that opens it in the demonstrator
  const conditions = `${meta.modulation} at ${meta.snr_db} dB SNR, jammer ${meta.jsr_db} dB above the user, 3GPP TDL-C`;
  const note = section.querySelector(".strip-note");
  const link = element("a", "Open this slot in the demonstrator");
  link.href = `?scenario=${section.dataset.scenario}&rx=${choice.decoded}&slot=${choice.index + 1}#demo-heading`;
  note.replaceChildren(
    `✓ and ✗ say whether each receiver decodes this slot. ${choice.found
      ? `It is slot ${choice.index + 1} of the demonstrator's ${document_.slots.length} for “${meta.jammer_title}”, the first in which ${inSentence(NAMES[choice.lost])} fails and ${inSentence(NAMES[choice.decoded])} decodes.`
      : `It is slot 1 of the demonstrator's ${document_.slots.length} for “${meta.jammer_title}”.`} ${conditions}. `,
    link, ".",
  );
  section.querySelector(".strip").setAttribute("aria-busy", "false");
}

for (const section of document.querySelectorAll(".chapter")) {
  chapter(section).catch(error => reportError(section.querySelector(".strip"), error));
}
