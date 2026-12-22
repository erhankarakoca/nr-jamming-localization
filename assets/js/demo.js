// The receiver demonstrator: one simulated slot of a jammer from the paper's main table, as each
// receiver of that table sees it. Everything was decoded offline (python -m jamloc.site demo);
// the page only replays it.
import { element, reportError } from "./nav.js?v=75e139349a";
import { FAIL, INK, JAMMED_PRB, JAM_DB, OURS, PILOT, TRUST_GRADIENT, TRUTH, jamColor, jamGradient, trustColor } from "./palette.js?v=75e139349a";
import { BASELINES, cellGrid, channelPlot, legend, percentText, powerColor } from "./panels.js?v=75e139349a";

const BITS = { "QPSK": 2, "16-QAM": 4, "64-QAM": 6 };
// Target code rate of each MCS index, PUSCH MCS table 1 of TS 38.214 (Table 5.1.3.1-1), times 1024
const RATE_1024 = [
  120, 157, 193, 251, 308, 379, 449, 526, 602, 679, 340, 378, 434, 490, 553, 616, 658,
  438, 466, 517, 567, 616, 666, 719, 772, 822, 873, 910, 948,
];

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

const median = values => [...values].sort((a, b) => a - b)[Math.floor((values.length - 1) / 2)];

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
  for (const { value, text, disabled = false, mark = null, rate = null } of entries) {
    const button = element("button", text);
    button.type = "button";
    button.disabled = disabled;
    button.setAttribute("aria-pressed", String(value === current));
    if (mark != null) {
      const sign = element("span", mark ? "✓" : "✗", `mark ${mark ? "pass" : "fail"}`);
      sign.setAttribute("aria-hidden", "true");
      const hidden = element("span", mark ? " (decodes this slot" : " (fails on this slot", "visually-hidden");
      button.append(" ", sign, hidden);
      if (rate != null) {
        const share = element("span", rate, "rate");
        share.setAttribute("aria-hidden", "true");
        button.append(" ", share, element("span", `, loses ${rate} of all test blocks)`, "visually-hidden"));
      } else {
        button.append(element("span", ")", "visually-hidden"));
      }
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
  const point = element("p", null, "demo-point");
  const ladder = element("div", null, "demo-controls demo-ladder");
  const ladderKey = element("p", "✓ decodes the slot shown and ✗ loses it. The percentage is the share of blocks the receiver loses over all of the paper's test slots.", "demo-point");
  const panels = element("div", null, "demo-panels");
  const caption = element("div", null, "demo-caption");
  caption.setAttribute("aria-live", "polite");
  host.replaceChildren(controls, point, ladder, ladderKey, panels, caption);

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
    const rate = RATE_1024[meta.mcs_index];
    point.textContent = `${meta.modulation} uses MCS ${meta.mcs_index}${rate ? ` with code rate ${(rate / 1024).toFixed(2)}` : ""} at ${meta.snr_db} dB SNR, and the jammer is ${meta.jsr_db} dB above the user. Each modulation has its own SNR and code rate, as in the paper, so compare receivers within one modulation.`;
    ladder.replaceChildren(
      ...groups.map(([group, label]) => toggleGroup(
        label,
        manifest.receivers.filter(name => RECEIVERS[name]?.group === group).map(name => ({
          value: name, text: RECEIVERS[name].label, mark: slot.receivers[name].crc,
          rate: meta.paper_bler?.[name] != null ? percentText(meta.paper_bler[name]) : null,
        })),
        state.receiver,
        value => { state.receiver = value; interacted = true; render(); },
      )),
    );

    const bitsPerCell = 12 * BITS[meta.modulation];
    // Trust is shaded against the confidence the receivers give the cells the jammer missed, the
    // same for every receiver of this slot. A receiver that is surer of a jammed cell than of a
    // clean one is shown at full trust there.
    const clean = Object.values(slot.receivers)
      .flatMap(r => r.confidence.flatMap((row, p) => row.filter((v, s) => Number.isFinite(v) && !slot.jammed[p][s])))
      .sort((a, b) => a - b);
    const top = clean[Math.floor(0.95 * (clean.length - 1))] || 1;
    // The share of a fully trusted cell's confidence that sits on wrong bits. Shares below 5% are
    // left out, since noise alone puts a few wrong bits of low confidence in many clean cells.
    const misled = rx.misled.map(row => row.map(v => (v == null || v / (bitsPerCell * top) < 0.05 ? null : v / (bitsPerCell * top))));
    const wrongBits = rx.wrong.flat().reduce((a, v) => a + (v ?? 0), 0);
    const assumesNothing = rx.assumed_db.every(row => row.every(v => v == null));
    const powerScale = [`${JAM_DB[0]} to ${JAM_DB[1]} dB above the noise`, `width:3.5rem;background:${jamGradient()}`];
    // Jamming on the pilots the jammer hit, for the colour of the jammed pilot in the key
    const dmrs = meta.dmrs_symbols[0];
    const pilotHit = slot.jamming_db.filter((row, p) => slot.jammed[p][dmrs] && row[dmrs] != null).map(row => row[dmrs]);

    panels.replaceChildren(
      panel("Jamming that hit the slot",
        cellGrid({ values: slot.jamming_db, color: powerColor, meta, jammed: slot.jammed, label: "Jamming power that reached each cell" }),
        legend([powerScale, ["jammed cell", `border:1.5px solid ${INK};background:#fff`], ["pilots", `background:${PILOT};border-color:${PILOT}`]])),
      panel("Jamming the receiver assumes",
        cellGrid({
          values: rx.assumed_db, color: powerColor, meta, flagged: rx.flagged, note: assumesNothing ? "No jamming assumed" : null,
          label: `Jamming power that the ${info.label} receiver assumes in each cell`,
        }),
        legend([["same colours", `width:1.6rem;background:${jamGradient()}`], ["flagged by the map", `border:2px solid ${OURS};background:#fff`]])),
      panel("Channel on the pilot symbol", channelPlot(slot, state.receiver, meta),
        legend([
          ["true", `background:${TRUTH};height:5px;border:0`],
          BASELINES.has(state.receiver)
            ? ["estimate", `border:0;border-top:2px dashed ${INK};height:0;width:1.2rem`]
            : ["estimate", `background:${OURS};height:2px;border:0;width:1.2rem`],
          ["pilot", `background:${INK};border:0;border-radius:50%;width:0.5rem;height:0.5rem`],
          ["weighted down", `background:#fff;border:1px solid ${INK};border-radius:50%;width:0.5rem;height:0.5rem`],
          ...(pilotHit.length ? [
            ["jammed pilot", `background:${jamColor(median(pilotHit))};border:0;border-radius:50%;width:0.5rem;height:0.5rem`],
            ["PRB with a jammed pilot", `background:${JAMMED_PRB};border:0`],
          ] : []),
        ])),
      panel("The decoder's trust in each bit",
        cellGrid({ values: rx.confidence, color: v => trustColor(v / top), meta, jammed: slot.jammed, dots: misled, label: "Mean bit confidence of each cell, with the confidence given to wrong bits marked" }),
        legend([
          ["darker is surer", `width:2.2rem;background:${TRUST_GRADIENT}`],
          ["jammed cell", `border:1.5px solid ${INK};background:#fff`],
          ["sure of wrong bits", `background:${FAIL};border-color:${FAIL};border-radius:50%;width:0.55rem;height:0.55rem`],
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
