// The earlier detection study: one chart per finding, with the tables and CSV files folded away
// under "How this was measured". Blue is the U-Net with power, residual and EVM inputs (the
// inputs of the map in the paper) and the receivers that use its map, grey the baselines.
import { detectors, loadCase, loadResults, percent, receiverName, signedDb } from "./data.js?v=b3f179f115";
import { svgNode } from "./svg.js?v=b3f179f115";
import { element, options, reportError } from "./nav.js?v=b3f179f115";
import { FONT, GRID, INK, MUTED, ORANGE, OURS, STANDARD, TEAL, jamColor } from "./palette.js?v=b3f179f115";

// An attack is named by its pattern and its target, as in the paper
const jammers = { nominal: "Block", pulsed: "Pulsed", hopping: "Hopping" };
const targets = { pilot: "pilot", data: "data", partial: "both" };
function attackName(attack, jammer = "nominal") {
  if (attack === "all") return "All attacks";
  if (attack === "pilot_whole_allocation") return "Every pilot";
  return targets[attack] ? `${jammers[jammer] ?? jammer}, ${targets[attack]}` : attack;
}
const detectorName = name => detectors[name] ?? name;
const decimal = (value, digits = 3) => value == null ? "—" : value.toFixed(digits).replace("-", "−");
const interval = (lo, hi, format = decimal) => lo == null && hi == null ? "—" : `[${format(lo)}, ${format(hi)}]`;
const percentagePoints = value => decimal(value == null ? null : value * 100, 2);
const integer = value => value.toLocaleString("en-US");
const narrow = host => host.clientWidth < 640;

function table(caption, labels, rows) {
  const node = element("table");
  node.createCaption().textContent = caption;
  const head = node.createTHead().insertRow();
  labels.forEach(label => {
    const cell = element("th", label);
    cell.scope = "col";
    head.append(cell);
  });
  const body = node.createTBody();
  rows.forEach(row => {
    const tr = body.insertRow();
    row.forEach((value, i) => {
      const cell = element(i === 0 ? "th" : "td");
      if (i === 0) cell.scope = "row";
      cell.append(element("span", value, i ? "numeric" : null));
      tr.append(cell);
    });
  });
  const scroll = element("div", null, "table-scroll");
  scroll.setAttribute("tabindex", "0");
  scroll.setAttribute("role", "region");
  scroll.setAttribute("aria-label", caption);
  scroll.append(node);
  return scroll;
}

function sectionContent(id, section) {
  const host = document.getElementById(id);
  host.querySelector(".population").textContent = section.population;
  const links = section.downloads.map(path => {
    const link = element("a", path.split("/").at(-1));
    link.href = path;
    link.download = "";
    return link;
  });
  host.querySelector(".downloads").replaceChildren(...links);
}

// A legend of marks drawn in HTML: [label, colour, shape], shape "line", "dash", "dot", "ring"
// (a hollow dot), "diamond" or "box"
function legend(host, items) {
  host.replaceChildren(...items.map(([label, color, shape = "dot"]) => {
    const item = element("li");
    const mark = element("i", null, `swatch mark-${shape}`);
    mark.style.setProperty("--mark", color);
    item.append(mark, label);
    return item;
  }));
}

// The detector styles: colour, marker and dash. The four drawn at first take the series hues,
// the rest (hidden until picked in the legend) are grey.
const STYLE = {
  fused: [OURS, "circle", "solid"],
  no_residual: [ORANGE, "square", "dash"],
  block_test: [TEAL, "diamond", "solid"],
  evm_threshold: [INK, "triangle-right", "dot"],
  power: [STANDARD, "triangle-up", "dashdot"],
  evm: [STANDARD, "triangle-down", "dot"],
  residual_threshold: [MUTED, "x", "dash"],
  power_threshold: [STANDARD, "star", "dot"],
  residual_cfar: [MUTED, "x", "dashdot"],
  fused_nj1: [STANDARD, "diamond", "dot"],
  fused_pixel: [STANDARD, "hexagon", "dash"],
  fused_pixel_wide: [STANDARD, "hexagon2", "dash"],
  fused_comb: [STANDARD, "pentagon", "solid"],
};
const OTHER = [STANDARD, "cross", "longdash"];
const priority = ["fused", "no_residual", "block_test", "evm_threshold", "residual_threshold"];
const PLOTTED = ["fused", "no_residual", "power", "evm", "block_test", "evm_threshold", "residual_cfar", "power_threshold"];
const SHOWN = new Set(["fused", "no_residual", "block_test", "evm_threshold"]);
// The receivers of the block error chart; every receiver is in the table below it
const KEY_RECEIVERS = [
  "standard", "lmmse", "block_soft", "p_r_e_soft", "p_r_e_full", "p_r_e_atk_soft", "cell_full", "true_soft",
];
// Blue for the receivers that use the U-Net map, grey for the baselines, ink for the rest
const receiverColor = name => /^(p_r_e|fused)/.test(name) ? OURS
  : ["standard", "lmmse", "lmmse_da"].includes(name) ? STANDARD : INK;
const LINE = "#c4c9d2";
const axis = title => ({
  title: { text: title, standoff: 8, font: { color: MUTED, size: 12 } }, showline: true, linecolor: LINE,
  linewidth: 1, ticks: "outside", ticklen: 4, tickcolor: LINE, tickfont: { color: MUTED, size: 11 },
  gridcolor: GRID, zeroline: false, automargin: true,
});
const LOG_TICKS = { tickvals: [1e-4, 1e-3, 1e-2, 1e-1, 1], ticktext: ["0.01%", "0.1%", "1%", "10%", "100%"] };
const SPARSE_TICKS = { tickvals: [1e-4, 1e-2, 1], ticktext: ["0.01%", "1%", "100%"] };
const marker = (color, symbol, size = 8) => ({ symbol, size, color, line: { width: 1, color: "#fff" } });

function renderPlot(id, traces, x, y, extras = {}) {
  const host = document.getElementById(id);
  if (!window.Plotly) {
    host.textContent = "Chart unavailable. The data table and CSV are available below.";
    host.classList.add("context");
    const details = host.closest(".card, section")?.querySelector("details.more");
    if (details) details.open = true;
    return;
  }
  const layout = {
    autosize: true,
    height: 320,
    margin: { l: 56, r: 12, t: 8, b: 44, autoexpand: true },
    paper_bgcolor: "#fff",
    plot_bgcolor: "#fff",
    font: { family: FONT, size: 12, color: INK },
    xaxis: axis(x),
    yaxis: axis(y),
    // Legend above the plot: below it, many entries collide with the x-axis title on a phone
    legend: {
      orientation: "h", x: 0, y: 1.02, xanchor: "left", yanchor: "bottom", groupclick: "togglegroup",
      font: { size: 11, color: INK },
    },
    hoverlabel: { font: { family: FONT, size: 12 }, bgcolor: "#fff", bordercolor: LINE },
    hovermode: "closest",
    ...extras,
  };
  window.Plotly.react(host, traces, layout, { responsive: true, displayModeBar: false, scrollZoom: false })
    .catch(error => reportError(host, error));
}

// Small multiples: `panels` of [title, categories, xaxis], `cols` to a row. Each panel gets its own
// axes, laid out in pixels: a title, one row per category, then the x-axis labels. The category
// labels show on the first column only when every panel has the same ones. On a phone the titles
// align right, over the plot, as the labels take most of the width.
function facets(panels, cols, { rowHeight = 30, gap = 0.06, shared = true, titleHeight = 30, axisHeight = 50, right = false } = {}) {
  const rows = Math.ceil(panels.length / cols);
  const perRow = [...Array(rows).keys()].map(r =>
    Math.max(...panels.slice(r * cols, (r + 1) * cols).map(([, categories]) => categories.length)));
  const heights = perRow.map(n => titleHeight + n * rowHeight + axisHeight);
  const height = heights.reduce((a, b) => a + b, 0);
  const layout = { annotations: [], showlegend: false, height: height + 8 };
  const refs = [];
  panels.forEach(([title, categories, xaxis], k) => {
    const r = Math.floor(k / cols);
    const c = k % cols;
    const above = heights.slice(0, r).reduce((a, b) => a + b, 0);
    const y1 = 1 - (above + titleHeight) / height;
    const y0 = 1 - (above + titleHeight + perRow[r] * rowHeight) / height;
    const suffix = k ? String(k + 1) : "";
    const span = (1 - gap * (cols - 1)) / cols;
    const x0 = c * (span + gap);
    layout[`xaxis${suffix}`] = { ...xaxis, domain: [x0, x0 + span], anchor: `y${suffix}` };
    layout[`yaxis${suffix}`] = {
      ...axis(""), type: "category", categoryorder: "array", categoryarray: categories, autorange: "reversed",
      domain: [y0, y1], anchor: `x${suffix}`, showticklabels: !shared || c === 0, showline: false, ticks: "",
      showgrid: true, tickfont: { color: INK, size: 11.5 },
    };
    layout.annotations.push({
      text: `<b>${title}</b>`, xref: "paper", yref: "paper", x: right ? x0 + span : x0, y: 1 - above / height,
      xanchor: right ? "right" : "left", yanchor: "top", showarrow: false, font: { size: 12, color: INK },
    });
    refs.push({ x: `x${suffix}`, y: `y${suffix}` });
  });
  return { layout, refs };
}

// The margins of a chart of small multiples: the y labels grow the left one
const FACET_MARGIN = { l: 8, r: 16, t: 4, b: 4, autoexpand: true };

function detection(section) {
  sectionContent("detection", section);
  const picker = document.querySelector("#pd-attack");
  const target = document.querySelector("#pd-table");
  const levels = [...new Set(section.rows.map(row => row.attack))];
  const names = [...new Set(section.rows.map(row => row.detector))];
  const ordered = [...priority.filter(name => names.includes(name)), ...names.filter(name => !priority.includes(name))];
  options(picker, levels.map(key => [key, attackName(key)]));

  function show() {
    const key = picker.value;
    const rows = section.rows.filter(r => r.attack === key);
    const traces = [];
    PLOTTED.filter(name => names.includes(name)).forEach(name => {
      const series = rows.filter(r => r.detector === name).sort((a, b) => a.jsr_db - b.jsr_db);
      if (!series.length) return;
      const [color, symbol, dash] = STYLE[name] ?? OTHER;
      traces.push({
        x: series.map(r => r.jsr_db), y: series.map(r => r.pd_mean),
        customdata: series.map(r => [r.pd_std, r.num_cells, r.n_seeds]),
        type: "scatter", mode: "lines+markers", legendgroup: name, name: detectorName(name),
        line: { color, dash, width: 2 }, marker: marker(color, symbol),
        visible: SHOWN.has(name) ? true : "legendonly",
        hovertemplate: "%{x} dB JSR<br>Pd %{y:.3f} ± %{customdata[0]:.3f} (SD over seeds)<br>%{customdata[1]} jammed cells · %{customdata[2]} seeds<extra>%{fullData.name}</extra>",
      });
    });
    renderPlot("pd-chart", traces, "JSR (dB)", "Detection probability", {
      yaxis: { ...axis("Detection probability"), range: [-0.02, 1.02] },
    });
    target.replaceChildren(table(`Detection on the scheduled cells (${attackName(key)})`,
      ["Detector", "JSR", "Mean Pd ± SD", "Jammed cells", "Seeds"],
      ordered.flatMap(name => rows.filter(r => r.detector === name)
        .sort((a, b) => a.jsr_db - b.jsr_db)
        .map(r => [detectorName(name), signedDb(r.jsr_db), `${decimal(r.pd_mean)} ± ${decimal(r.pd_std)}`, integer(r.num_cells), r.n_seeds])),
    ));
  }
  picker.addEventListener("change", show);
  show();
}

function marginEstimate(row) {
  return `${row.point_any_attack_censored ? "≤ " : ""}${decimal(row.margin_db, 2)}`;
}

function marginInterval(row) {
  const lower = row.margin_lo_db == null ? "−∞" : decimal(row.margin_lo_db, 2);
  const upper = row.margin_hi_db == null ? "−∞" : decimal(row.margin_hi_db, 2);
  return `[${lower}, ${upper}]`;
}

function margins(section) {
  sectionContent("margin", section);
  const traces = [];
  const annotations = [];
  const ordered = [...section.rows].sort((a, b) =>
    a.channel.localeCompare(b.channel) || b.slot_fa_target - a.slot_fa_target || a.snr_db - b.snr_db,
  );
  for (const channel of new Set(ordered.map(r => r.channel))) {
    const data = ordered.filter(r => r.channel === channel);
    const color = channel === "C" ? OURS : ORANGE;
    for (const target of new Set(data.map(r => r.slot_fa_target))) {
      const rows = data.filter(r => r.slot_fa_target === target);
      const key = `${channel}-${target}`;
      const shape = target >= 0.01 ? "circle" : "diamond";
      const line = { color, dash: target >= 0.01 ? "solid" : "dash", width: 2 };
      const xOf = row => row.snr_db;
      const finite = rows.filter(r => r.margin_lo_db != null && r.margin_hi_db != null);
      traces.push({
        type: "scatter", mode: "lines+markers", x: rows.map(xOf), y: rows.map(r => r.margin_db),
        name: `TDL-${channel} · ${percent(target)} slot false alarms`, legendgroup: key, line,
        marker: {
          size: 9, color: rows.map(r => r.point_any_attack_censored ? "#fff" : color),
          symbol: shape, line: { width: 2, color },
        },
        text: rows.map(r => `${r.snr_db} dB SNR<br>Margin ${marginEstimate(r)} dB<br>95% interval ${marginInterval(r)} dB`),
        hovertemplate: "%{text}<extra>%{fullData.name}</extra>",
      }, {
        type: "scatter", mode: "markers", x: finite.map(xOf),
        y: finite.map(r => (r.margin_lo_db + r.margin_hi_db) / 2),
        legendgroup: key, showlegend: false, hoverinfo: "skip",
        marker: { size: 0.1, color },
        error_y: {
          type: "data", array: finite.map(r => (r.margin_hi_db - r.margin_lo_db) / 2),
          color, thickness: 1.5, width: 3,
        },
      });
      for (const r of rows.filter(row => row.margin_lo_db == null && row.margin_hi_db != null)) {
        // The cap is the finite endpoint. A downward triangle marks the unbounded side.
        traces.push({
          type: "scatter", mode: "markers", x: [xOf(r), xOf(r)], y: [r.margin_hi_db, r.margin_hi_db - 0.65],
          marker: { symbol: ["line-ew", "triangle-down"], color, size: [7, 7], line: { width: 1.5, color } },
          legendgroup: key, showlegend: false, hoverinfo: "skip",
        }, {
          type: "scatter", mode: "lines", x: [xOf(r), xOf(r)], y: [r.margin_hi_db, r.margin_hi_db - 0.65],
          line: { color, width: 1.5 }, legendgroup: key, showlegend: false, hoverinfo: "skip",
        });
      }
    }
  }
  if (ordered.some(r => r.margin_lo_db == null)) {
    annotations.push({
      xref: "paper", yref: "paper", x: 0.01, y: 0.99, xanchor: "left", yanchor: "top", showarrow: false,
      text: "▼ lower end of the interval unbounded",
      font: { size: 11, color: MUTED },
    });
  }
  renderPlot("margin-chart", traces, "SNR (dB)", "Smallest margin (dB)", {
    xaxis: { ...axis("SNR (dB)"), tickvals: [...new Set(ordered.map(r => r.snr_db))].sort((a, b) => a - b) },
    yaxis: { ...axis("Smallest margin (dB)"), zeroline: true, zerolinecolor: MUTED, zerolinewidth: 1 },
    annotations,
  });
  document.querySelector("#margin-table").replaceChildren(table("Fused U-Net margin in dB",
    ["Channel", "Slot false-alarm target", "SNR", "Estimate", "95% interval", "Draws"],
    ordered.map(r => [`TDL-${r.channel}`, percent(r.slot_fa_target), `${r.snr_db} dB`,
      marginEstimate(r), marginInterval(r), integer(r.boot_draws)]),
  ));
}

// A BLER on a log axis. A rate without errors is drawn hollow at one block in the sample.
const blerPoint = row => (row.block_errors ? row.bler : 1 / row.blocks);
const blerText = row => row.block_errors
  ? `BLER ${percent(row.bler, 2)} (${integer(row.block_errors)} of ${integer(row.blocks)} blocks)`
  : `no block error in ${integer(row.blocks)} blocks`;

function recovery(section) {
  sectionContent("recovery", section);
  const picker = document.querySelector("#recovery-jammer");
  const host = document.querySelector("#recovery-chart");
  options(picker, [...new Set(section.rows.map(r => r.jammer))].map(key => [key, jammers[key] ?? key]));
  legend(document.querySelector("#recovery-legend"), [
    ["Receivers with the U-Net map", OURS], ["Standard and LMMSE", STANDARD], ["Other receivers", INK],
    ["No block error, drawn at one block in the sample", INK, "ring"],
  ]);

  function show() {
    const key = picker.value;
    const rows = section.rows.filter(r => r.jammer === key);
    const groups = [...new Set(rows.map(r => r.attack))];
    const receivers = [...new Set(rows.map(r => r.receiver))];
    const shown = KEY_RECEIVERS.filter(name => receivers.includes(name));
    const categories = shown.map(receiverName);
    const cols = narrow(host) ? 1 : Math.min(groups.length, 4);
    const xaxis = { ...axis("BLER"), type: "log", range: [-4.3, 0.08], ...(narrow(host) || cols > 3 ? SPARSE_TICKS : LOG_TICKS) };
    const { layout, refs } = facets(groups.map(g => [attackName(g, key), categories, xaxis]), cols, { right: narrow(host) });
    const traces = groups.map((group, k) => {
      const points = shown.map(name => rows.find(r => r.receiver === name && r.attack === group)).filter(Boolean);
      return {
        type: "scatter", mode: "markers", xaxis: refs[k].x, yaxis: refs[k].y,
        x: points.map(blerPoint), y: points.map(r => receiverName(r.receiver)),
        text: points.map(blerText),
        marker: {
          size: 10, symbol: "circle",
          color: points.map(r => r.block_errors ? receiverColor(r.receiver) : "#fff"),
          line: { width: 2, color: points.map(r => receiverColor(r.receiver)) },
        },
        hovertemplate: "%{y}<br>%{text}<extra>" + attackName(group, key) + "</extra>",
      };
    });
    renderPlot("recovery-chart", traces, "", "", {
      ...layout, margin: FACET_MARGIN,
    });
    const cells = (names, counts) => names.map(name => [receiverName(name), ...groups.map(group => {
      const row = rows.find(r => r.receiver === name && r.attack === group);
      if (!row) return "—";
      return counts ? `${percent(row.bler, 2)} (${integer(row.block_errors)}/${integer(row.blocks)})` : percent(row.bler, 2);
    })]);
    const labels = ["Receiver", ...groups.map(group => attackName(group, key))];
    document.querySelector("#recovery-table").replaceChildren(table(`BLER, ${(jammers[key] ?? key).toLowerCase()} jammer`,
      labels, cells(shown, false)));
    document.querySelector("#recovery-all").replaceChildren(table("All receivers, BLER (block errors/blocks)",
      labels, cells(receivers, true)));
    const pairs = section.paired.filter(r => r.jammer === key);
    document.querySelector("#recovery-paired").replaceChildren(table(
      "First receiver minus second in percentage points",
      ["First receiver", "Second receiver", "Attack", "Common slots", "Difference", "95% interval"],
      pairs.map(r => [receiverName(r.first), receiverName(r.second), attackName(r.attack, key), integer(r.slots),
        percentagePoints(r.delta), interval(r.delta_lo, r.delta_hi, percentagePoints)]),
    ));
  }
  picker.addEventListener("change", show);
  show();
}

// Localization after decoding (experiments.decoded_map): the replayed test grids and the maps
const GRIDS = {
  test: "Block", sched: "Scheduling-aware", combjam: "Pilot-comb", qpskjam: "QPSK jammer",
  neighbor: "Neighbor UE", hopjam: "Hopping", pulsejam: "Pulsed", tonejam: "Multi-tone",
  spoofjam: "Pilot spoofing", spoofpart: "Partial spoofing",
};
const MAPS = [
  ["unet", "U-Net, before decoding", OURS],
  ["post", "Exact tests, after decoding", ORANGE],
  ["fused", "Both, U-Net as prior", TEAL],
  ["genie", "Exact tests, perfect decoding", STANDARD],
];

function afterDecoding(section) {
  const host = document.getElementById("after");
  if (!section) {
    host.remove();
    return;
  }
  sectionContent("after", section);
  const grids = Object.keys(GRIDS).filter(grid => section.rows.some(r => r.split === grid));
  const row = (grid, map) => section.rows.find(r => r.split === grid && r.map === map);
  const traces = MAPS.map(([key, name, color]) => ({
    type: "bar", name, marker: { color, line: { color: "#fff", width: 1 } },
    x: grids.map(grid => GRIDS[grid]),
    y: grids.map(grid => row(grid, key)?.f1_mean ?? null),
    hovertemplate: `%{x}: F1 %{y:.3f}<extra>${name}</extra>`,
  }));
  renderPlot("after-chart", traces, "Test grid", "Cell-level F1",
    { barmode: "group", bargap: 0.25, yaxis: { ...axis("Cell-level F1"), range: [0, 1] } });
  const f1 = r => r ? `${r.f1_mean.toFixed(3)} (${r.f1_min.toFixed(3)}–${r.f1_max.toFixed(3)})` : "—";
  document.querySelector("#after-table").replaceChildren(table(
    "F1 over all cells, mean over the seeds with their range, and false alarms on the grid's benign slots",
    ["Test grid", ...MAPS.map(m => m[1]), "False alarms, exact tests"],
    grids.map(grid => [GRIDS[grid], ...MAPS.map(([key]) => f1(row(grid, key))),
      row(grid, "post")?.benign_fa == null ? "—" : percent(row(grid, "post").benign_fa, 2)]),
  ));
}

function matched(section) {
  sectionContent("matched", section);
  const picker = document.querySelector("#matched-attack");
  const host = document.querySelector("#matched-chart");
  const groups = [...new Set(section.rows.map(r => r.attack))].sort();
  options(picker, groups.map(key => [key, attackName(key)]));
  const target = document.querySelector("#matched-table");

  function show() {
    const key = picker.value;
    const rows = section.rows.filter(r => r.attack === key).sort((a, b) => b.f1 - a.f1);
    const numberAndCI = (row, field, format = decimal) => row[field] == null ? "—" :
      `${format(row[field])} ${interval(row[field + "_lo"], row[field + "_hi"], format)}`;
    const jsr = rows[0]?.jsr_db;
    const faintest = jsr == null ? "at the weakest JSR of each attack" : `at ${signedDb(jsr)} JSR`;
    const label = r => r.detector === "fused" ? `<b>${detectorName(r.detector)}</b>` : detectorName(r.detector);
    const categories = rows.map(label);
    const unit = { ...axis(""), range: [0, 1.02] };
    const cols = narrow(host) ? 1 : 2;
    const panels = [["Cell F1", categories, { ...unit, title: { ...unit.title, text: "F1" } }],
      [`Detection probability ${faintest}`, categories, { ...unit, title: { ...unit.title, text: "Pd" } }]];
    const { layout, refs } = facets(panels, cols, { rowHeight: 24, gap: 0.05, right: narrow(host) });
    const traces = ["f1", "pd"].map((field, k) => {
      const points = rows.filter(r => r[field] != null);
      const colors = points.map(r => r.detector === "fused" ? OURS : INK);
      return {
        type: "scatter", mode: "markers", xaxis: refs[k].x, yaxis: refs[k].y,
        x: points.map(r => r[field]), y: points.map(label),
        error_x: {
          type: "data", symmetric: false, color: STANDARD, thickness: 1.5, width: 0,
          array: points.map(r => (r[`${field}_hi`] ?? r[field]) - r[field]),
          arrayminus: points.map(r => r[field] - (r[`${field}_lo`] ?? r[field])),
        },
        marker: { size: 9, color: colors, line: { width: 1, color: "#fff" } },
        customdata: points.map(r => interval(r[`${field}_lo`], r[`${field}_hi`])),
        hovertemplate: `%{y}<br>${field === "f1" ? "F1" : "Pd"} %{x:.3f}, 95% interval %{customdata}<extra></extra>`,
      };
    });
    renderPlot("matched-chart", traces, "", "", { ...layout, margin: FACET_MARGIN });
    target.replaceChildren(table(`${attackName(key)} · mean and 95% interval`,
      ["Detector", "Cell F1", "Scored cell false alarms", `Scheduled cell Pd ${faintest}`],
      rows.map(r => [detectorName(r.detector), numberAndCI(r, "f1"),
        numberAndCI(r, "fa_scored", v => percent(v, 2)), numberAndCI(r, "pd")]),
    ));
    document.querySelector("#matched-paired").replaceChildren(table("First detector minus second",
      ["First detector", "Second detector", "Metric", "Difference", "95% interval"],
      section.paired.filter(r => r.attack === key).map(r => [detectorName(r.first), detectorName(r.second),
        r.metric === "pd" ? `Pd ${r.jsr_db == null ? faintest : `at ${signedDb(r.jsr_db)} JSR`}` : "F1",
        decimal(r.delta), interval(r.delta_lo, r.delta_hi)]),
    ));
  }
  picker.addEventListener("change", show);
  show();
}

function finding(title, value, note) {
  const article = element("article");
  article.append(element("h3", title));
  if (value) article.append(element("strong", value));
  article.append(element("p", note));
  return article;
}

function dmrsRow(section, count, detector) {
  return section.rows.find(r => r.dmrs_count === count && r.detector === detector);
}

// Pilot jamming of the whole allocation: no clean pilot is left. BLER of the receivers with and
// without data-aided passes, as grouped bars per SNR and JSR. Hollow bars are without the passes.
const AIDED = [
  ["standard", "Standard", STANDARD, false],
  ["lmmse", "No map", TEAL, false],
  ["lmmse_da", "No map, data-aided", TEAL, true],
  ["p_r_e_soft", "U-Net map", OURS, false],
  ["p_r_e_soft_da", "U-Net map, data-aided", OURS, true],
  ["true_soft", "True map", INK, false],
  ["true_soft_da", "True map, data-aided", INK, true],
];

function aidedBars(rows) {
  const points = [...new Set(rows.map(r => `${r.snr_db}|${r.jsr_db}`))]
    .map(key => key.split("|").map(Number)).sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  const groupWidth = 165;
  const width = 50 + groupWidth * points.length;
  const height = 210;
  const top = 12;
  const bottom = 160;
  const y = v => bottom - v * (bottom - top);
  const svg = svgNode("svg", { class: "bars", viewBox: `0 0 ${width} ${height}`, role: "img",
    "aria-label": "Block error rate with every pilot jammed, by receiver" });
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    svg.append(svgNode("line", { x1: 44, x2: width - 4, y1: y(v), y2: y(v), stroke: GRID, "stroke-width": 1 }));
    svg.append(svgNode("text", { x: 40, y: y(v) + 3.5, "text-anchor": "end", "font-size": 10, fill: MUTED }, `${v * 100}%`));
  }
  points.forEach(([snr, jsr], g) => {
    const x0 = 50 + g * groupWidth + 8;
    AIDED.forEach(([rx, label, color, filled], i) => {
      const row = rows.find(r => r.snr_db === snr && r.jsr_db === jsr && r.receiver === rx);
      if (!row) return;
      const x = x0 + i * 20;
      const bar = svgNode("rect", {
        x, y: y(row.bler), width: 15, height: Math.max(0.5, bottom - y(row.bler)), rx: 2,
        fill: filled ? color : "#fff", stroke: color, "stroke-width": 1.5,
      });
      bar.append(svgNode("title", {}, `${label}: ${percent(row.bler, 2)} (${integer(row.block_errors)}/${integer(row.blocks)})`));
      svg.append(bar);
    });
    svg.append(svgNode("text", { x: x0 + 68, y: bottom + 16, "text-anchor": "middle", "font-size": 10.5 }, `${signedDb(jsr)} JSR`));
    svg.append(svgNode("text", { x: x0 + 68, y: bottom + 30, "text-anchor": "middle", "font-size": 10.5, fill: MUTED }, `${snr} dB SNR`));
  });
  svg.append(svgNode("line", { x1: 44, x2: width - 4, y1: bottom, y2: bottom, stroke: LINE, "stroke-width": 1 }));
  const key = element("ul", null, "legend");
  legend(key, AIDED.map(([, label, color, filled]) => [label, color, filled ? "box" : "frame"]));
  const wrap = element("div", null, "card");
  wrap.append(svg, key);
  return wrap;
}

function dataAided(section) {
  const host = document.querySelector("#data-aided");
  if (!section) {
    host.textContent = "This experiment is still running. Its results will appear here.";
    return;
  }
  sectionContent("no-clean-pilot", section);
  const whole = section.rows.filter(r => r.attack === "pilot_whole_allocation");
  host.replaceChildren(element("p", section.summary), aidedBars(whole));
  document.querySelector("#data-aided-table").replaceChildren(table("BLER with and without data-aided passes",
    ["Receiver", "Attack", "SNR", "JSR", "BLER", "Errors / blocks"],
    section.rows.map(r => [receiverName(r.receiver), attackName(r.attack), `${r.snr_db} dB`, signedDb(r.jsr_db),
      percent(r.bler, 2), `${integer(r.block_errors)}/${integer(r.blocks)}`])));
}

// BLER against the jammer's width (jammed PRBs of the UE's allocation), and the U-Net's Pd
// against the width of the test set's jammer blocks
// The true map is a wide light band under the U-Net map's line, since the two nearly coincide
const BAND = "#cdd2da";
const WIDTH_STYLE = {
  standard: [STANDARD, "circle", "dot"],
  lmmse: [TEAL, "triangle-down", "dot"],
  true_soft: [BAND, null, "solid"],
  true_soft_da: [BAND, null, "dash"],
  p_r_e_soft: [OURS, "circle", "solid"],
  p_r_e_soft_da: [OURS, "square", "dash"],
};
// Jammer power on the site's one scale for jamming, from −15 dB (orange) to +9 dB JSR (dark
// purple). The palest part of the scale is left out, since these are lines on white.
const jsrColor = jsr => jamColor(12 + ((jsr + 15) * 21) / 24);
const JSRS = [-15, -9, -3, 3, 9];

function widthSweep(section) {
  const summary = document.querySelector("#width-summary");
  if (!section) {
    summary.textContent = "This experiment is still running. Its results will appear here.";
    return;
  }
  sectionContent("width", section);
  const attackPick = document.querySelector("#width-attack");
  const jsrPick = document.querySelector("#width-jsr");
  const total = section.alloc_prb;
  const levels = ["partial", "pilot", "data"].filter(a => section.rows.some(r => r.attack === a));
  const jsrs = [...new Set(section.rows.map(r => r.jsr_db))].sort((a, b) => b - a);
  options(attackPick, levels.map(key => [key, attackName(key)]));
  options(jsrPick, jsrs.map(j => [String(j), signedDb(j)]));
  jsrPick.value = String(jsrs.includes(3) ? 3 : jsrs[0]);
  const widths = [...new Set(section.rows.map(r => r.jam_prb))].sort((a, b) => a - b);
  const what = key => key === "pilot" ? "pilots" : key === "data" ? "data cells" : "pilots and data cells";

  function show() {
    const key = attackPick.value;
    const jsr = Number(jsrPick.value);
    const rows = section.rows.filter(r => r.attack === key && r.jsr_db === jsr);
    const traces = Object.keys(WIDTH_STYLE).flatMap(rx => {
      const series = rows.filter(r => r.receiver === rx).sort((a, b) => a.jam_prb - b.jam_prb);
      if (!series.length) return [];
      const [color, symbol, dash] = WIDTH_STYLE[rx];
      return [{
        x: series.map(r => r.jam_prb),
        y: series.map(blerPoint),
        customdata: series.map(r => [r.block_errors, r.blocks, Math.round(100 * r.jam_prb / total)]),
        type: "scatter", mode: symbol ? "lines+markers" : "lines", name: receiverName(rx),
        line: { color, dash, width: symbol ? 2 : 7 }, ...(symbol ? { marker: marker(color, symbol) } : {}),
        hovertemplate: "%{x} of " + total + " PRBs jammed (%{customdata[2]}%)<br>BLER %{y:.2%} (%{customdata[0]} of %{customdata[1]} blocks, with no error drawn at one block in the sample)<extra>%{fullData.name}</extra>",
      }];
    });
    renderPlot("width-chart", traces, `Jammed PRBs of the UE's ${total}`, "BLER", {
      xaxis: { ...axis(`Jammed PRBs of the UE's ${total}`), tickvals: widths },
      yaxis: { ...axis("BLER"), type: "log", range: [-4.2, 0.1], ...LOG_TICKS },
    });
    const det = (section.detection ?? []).filter(r => r.attack === key);
    const pdTraces = JSRS.flatMap(j => {
      const series = det.filter(r => r.jsr_db === j).sort((a, b) => a.jam_prb - b.jam_prb);
      if (!series.length) return [];
      const color = jsrColor(j);
      return [{
        x: series.map(r => r.jam_prb), y: series.map(r => r.pd),
        customdata: series.map(r => [r.pd_std ?? 0, r.num_cells, r.num_slots]),
        type: "scatter", mode: "lines+markers", name: `${signedDb(j)} JSR`,
        line: { color, width: 2 }, marker: marker(color, "circle", 7),
        hovertemplate: "%{x}-PRB blocks<br>Pd %{y:.3f} ± %{customdata[0]:.3f} (SD over seeds)<br>%{customdata[1]} jammed cells in %{customdata[2]} slots<extra>%{fullData.name}</extra>",
      }];
    });
    if (pdTraces.length) {
      renderPlot("width-pd-chart", pdTraces, "Jammer block width (PRBs of the 24-PRB carrier)", "Pd", {
        yaxis: { ...axis("Detection probability (U-Net)"), range: [-0.02, 1.02] },
      });
    }
    const at = (rx, w) => rows.find(r => r.receiver === rx && r.jam_prb === w);
    // The widest jammer up to which every narrower one also leaves the U-Net map under 1% BLER
    let widest = null;
    for (const w of widths) {
      if (!(at("p_r_e_soft", w)?.bler < 0.01)) break;
      widest = w;
    }
    const helped = widths.filter(w => at("p_r_e_soft_da", w) && at("p_r_e_soft", w) && at("p_r_e_soft_da", w).bler < at("p_r_e_soft", w).bler);
    const why = key === "pilot"
      ? "Wider than that, fewer clean pilots are left to carry the channel estimate across the jammed band"
      : "Wider than that, the clean cells soon carry too few coded bits for the code (rate about 0.37) to fill in the jammed ones. With 8 of 12 PRBs jammed, the clean third holds fewer coded bits than the block has information bits";
    const head = `With a block jammer on ${key === "partial" ? "both pilots and data" : key === "pilot" ? "the pilots" : "the data"} at ${signedDb(jsr)} JSR`;
    const passes = helped.length ? `. The data-aided passes lower the BLER at ${helped.join(", ")} PRBs.` : ".";
    summary.replaceChildren(element("p", widest === null
      ? `${head}, even the narrowest jammer costs the receiver with the U-Net map 1% of blocks or more${passes}`
      : widest === widths.at(-1)
        ? `${head}, the U-Net map keeps the BLER under 1% even with every PRB of the allocation jammed${passes}`
        : `${head} and up to ${widest} of the UE's ${total} PRBs jammed (${Math.round(100 * widest / total)}% of its ${what(key)}), the U-Net map keeps the BLER under 1%. ${why}${passes}`));
  }
  attackPick.addEventListener("change", show);
  jsrPick.addEventListener("change", show);
  show();
  document.querySelector("#width-table").replaceChildren(table("BLER against the jammer's width",
    ["Receiver", "Attack", "JSR", "Jammed PRBs", "BLER", "Errors / blocks"],
    section.rows.map(r => [receiverName(r.receiver), attackName(r.attack), signedDb(r.jsr_db),
      `${r.jam_prb} of ${total}`, percent(r.bler, 2), `${integer(r.block_errors)}/${integer(r.blocks)}`])));
}

// One or two DMRS symbols, as dumbbells: detection of pilot jamming, then the BLER under it
const DMRS_SETUPS = [
  [1, "all", "One DMRS symbol", "ring"],
  [2, "all", "Two DMRS symbols", "dot"],
  [2, "first", "Two, jammer on the first only", "diamond"],
];
const SHAPES = { ring: "circle", dot: "circle", diamond: "diamond" };

function dmrs(section) {
  sectionContent("dmrs", section);
  const blerRow = (count, jammer, receiver) => section.recovery.find(r => r.dmrs_count === count &&
    r.jammer_dmrs === jammer && r.attack === "pilot" && r.receiver === receiver);
  const detectionRows = [
    ["U-Net P+R+E, F1", "fused", "f1_pilot"],
    ["U-Net P+R+E, Pd at −15 dB JSR", "fused", "pd_pilot_m15"],
    ["Block test, F1", "block_test", "f1_pilot"],
  ];
  const blerReceivers = ["standard", "lmmse", "p_r_e_soft"];
  const small = narrow(document.querySelector("#dmrs-chart"));
  const top = detectionRows.map(([label]) => label);
  const bottom = blerReceivers.map(rx => `${receiverName(rx)}, BLER`);
  const { layout, refs } = facets([
    ["Detecting pilot jamming", top, { ...axis(""), range: [0, 1.02] }],
    ["Block errors under pilot jamming at +9 dB JSR", bottom, { ...axis("BLER"), type: "log", range: [-4.3, 0.08], ...(small ? SPARSE_TICKS : LOG_TICKS) }],
  ], 1, { rowHeight: 30, shared: false, right: small });
  const traces = [];
  // Detection: one and two DMRS symbols, joined by a line
  detectionRows.forEach(([label, detector, field]) => {
    const [one, two] = [1, 2].map(count => dmrsRow(section, count, detector)?.[field]);
    if (one == null || two == null) return;
    const color = detector === "fused" ? OURS : TEAL;
    traces.push({
      type: "scatter", mode: "lines+markers", xaxis: refs[0].x, yaxis: refs[0].y, x: [one, two], y: [label, label],
      line: { color: STANDARD, width: 2 },
      marker: { size: 10, symbol: "circle", color: ["#fff", color], line: { width: 2, color } },
      text: ["one DMRS symbol", "two DMRS symbols"],
      hovertemplate: `${label}<br>%{text}, %{x:.3f}<extra></extra>`,
    });
  });
  blerReceivers.forEach((rx, i) => {
    const color = receiverColor(rx);
    const points = DMRS_SETUPS.map(([count, jammer, name, shape]) => [blerRow(count, jammer, rx), name, shape])
      .filter(([row]) => row);
    if (!points.length) return;
    traces.push({
      type: "scatter", mode: "lines+markers", xaxis: refs[1].x, yaxis: refs[1].y,
      x: points.map(([row]) => blerPoint(row)), y: points.map(() => bottom[i]),
      line: { color: STANDARD, width: 2 },
      marker: {
        size: 10, symbol: points.map(([, , shape]) => SHAPES[shape]),
        color: points.map(([row, , shape]) => shape === "ring" || !row.block_errors ? "#fff" : color),
        line: { width: 2, color },
      },
      text: points.map(([row, name]) => `${name}, ${blerText(row)}`),
      hovertemplate: `${receiverName(rx)}<br>%{text}<extra></extra>`,
    });
  });
  renderPlot("dmrs-chart", traces, "", "", { ...layout, margin: FACET_MARGIN });
  legend(document.querySelector("#dmrs-legend"), DMRS_SETUPS.map(([, , name, shape]) => [name, INK, shape]));
  const value = (count, detector, field) => {
    const row = dmrsRow(section, count, detector);
    return row ? percent(row[field]) : "—";
  };
  const bler = (count, jammer, receiver) => {
    const row = blerRow(count, jammer, receiver);
    return row ? percent(row.bler, 2) : "—";
  };
  const rows = DMRS_SETUPS.map(([count, jammer, label]) => [label,
    jammer === "all" ? value(count, "fused", "f1_pilot") : "—",
    jammer === "all" ? value(count, "fused", "pd_pilot_m15") : "—",
    jammer === "all" ? value(count, "block_test", "f1_pilot") : "—",
    bler(count, jammer, "standard"), bler(count, jammer, "lmmse"), bler(count, jammer, "p_r_e_soft")]);
  document.querySelector("#dmrs-table").replaceChildren(table("Pilot jamming",
    ["DMRS symbols", "U-Net F1", "U-Net Pd, −15 dB", "Block test F1", "BLER standard, +9 dB",
      "BLER LMMSE", "BLER with U-Net map"], rows));
}

function hitCount(slot, detector) {
  return slot.grids.truth.flatMap((row, prb) => row.map((hit, symbol) =>
    hit && slot.detectors[detector].decisions[prb][symbol],
  )).filter(Boolean).length;
}

async function failures(host, data) {
  const [spoof, whole] = await Promise.all(["spoof", "pilot_whole_comb"].map(loadCase));
  const jammed = spoof.grids.truth.flat().filter(Boolean).length;
  const crc = whole.metadata.batch_crc.true_soft;
  const hoppingRows = data.recovery.rows.filter(r => r.jammer === "hopping" && r.attack === "data");
  const block = hoppingRows.find(r => r.receiver === "p_r_e_soft");
  const mixed = hoppingRows.find(r => r.receiver === "p_r_e_atk_soft");
  host.replaceChildren(
    finding("Pilot spoofing", `${hitCount(spoof, "fused")} of ${jammed}`,
      `spoofed pilot cells flagged in one slot by the U-Net trained on block jammers, and ${hitCount(spoof, "fused_atk2")} of ${jammed} after training with spoofing.`),
    finding("Every pilot", `${crc.failures} of ${crc.slots}`,
      "blocks of one batch fail even with the true map (15 dB SNR, +3 dB JSR, noise power estimated from the empty pilot comb, which the jammer inflates)."),
    ...(block && mixed ? [finding("Hopping, data", `${percent(block.bler)} → ${percent(mixed.bler)}`,
      `BLER at ${signedDb(block.jsr_db)} JSR with the block-trained map, then with the map trained on mixed attacks.`)] : []),
  );
}

const resultsHost = document.querySelector("#paper-results");
if (resultsHost) {
  loadResults().then(data => {
    detection(data.pd);
    margins(data.margin);
    recovery(data.recovery);
    afterDecoding(data.after_decoding);
    dmrs(data.dmrs);
    dataAided(data.data_aided);
    widthSweep(data.width_sweep);
    matched(data.matched);
    resultsHost.setAttribute("aria-busy", "false");
    const target = document.querySelector("#failure-results");
    failures(target, data).catch(error => reportError(target, error));
  }).catch(error => reportError(resultsHost, error));
}
