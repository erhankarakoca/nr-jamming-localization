// The overview's opening figure: slots of the hopping jammer arriving one OFDM symbol at a time,
// the jamming that hit each cell next to the jamming power our receiver assumes, and a running
// count of the slots each receiver lost. Every slot was decoded offline
// (python -m jamloc.site stream); the page only plays them back.
import { element, reportError } from "./nav.js?v=75e139349a";
import { FONT, jamColorDark, jammedDb } from "./palette.js?v=75e139349a";

const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const ROW_MS = 70; // one OFDM symbol per frame step, about one slot per second
// Canvas layout in CSS pixels: slot numbers, two panels of PRB columns, then the verdicts
const W = 636, H = 372, TOP = 34, LEFT = 30, CW = 19, CH = 8, GAP = 16;
const CLEAN = "#1d232c", PILOT = "#3b3526", TEXT = "#8f98a8";
const LOST = "#f87171", DECODED = "#4ade80";

function percentText(value) {
  return value >= 10 ? `${Math.round(value)}%` : `${value.toFixed(1)}%`;
}

async function waterfall(host) {
  const response = await fetch("data/stream.json");
  if (!response.ok) throw new Error(`Could not load the slots (${response.status}).`);
  const stream = await response.json();
  const meta = stream.metadata;
  const slots = stream.slots;
  const [start, count] = meta.alloc;
  const symbols = meta.num_symbols;
  const pilots = new Set(meta.dmrs_symbols);
  const panelW = count * CW;
  const panels = [LEFT, LEFT + panelW + GAP];
  const verdictX = LEFT + 2 * panelW + GAP + 14;
  const visibleRows = Math.floor((H - TOP) / CH);
  const totalRows = slots.length * symbols;
  const lost = {
    standard: slots.filter(s => !s.crc.standard).length,
    ours: slots.filter(s => !s.crc.nomap_shrink).length,
  };

  const canvas = element("canvas");
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", `Waterfall of ${slots.length} simulated slots of a hopping jammer, `
    + `one row per OFDM symbol, PRBs ${start} to ${start + count - 1} across. Left, the jamming that `
    + `hit each cell. Right, the jamming power our receiver assumes. Of the ${slots.length} slots the `
    + `standard receiver lost ${lost.standard} and our receiver ${lost.ours}.`);
  const density = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = W * density;
  canvas.height = H * density;
  const ctx = canvas.getContext("2d");
  ctx.scale(density, density);
  host.replaceChildren(canvas);
  host.setAttribute("aria-busy", "false");

  const bars = { standard: document.getElementById("tally-standard"), ours: document.getElementById("tally-ours") };
  const counts = { standard: document.getElementById("count-standard"), ours: document.getElementById("count-ours") };
  function tally(rows) {
    const done = slots.slice(0, Math.floor(rows / symbols));
    const n = done.length;
    for (const [key, rx] of [["standard", "standard"], ["ours", "nomap_shrink"]]) {
      const failures = done.filter(s => !s.crc[rx]).length;
      bars[key].style.width = `${n ? (100 * failures) / n : 0}%`;
      counts[key].textContent = `lost ${failures} of ${n}`;
    }
  }

  function verdict(x, y, label, decoded) {
    ctx.fillStyle = decoded ? DECODED : LOST;
    ctx.beginPath();
    ctx.arc(x + 4, y - 3, 3.5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.fillStyle = TEXT;
    ctx.textAlign = "left";
    ctx.fillText(`${label} ${decoded ? "decoded" : "lost"}`, x + 12, y);
  }

  // `head` rows have arrived; the newest is drawn at the top and older ones move down
  function draw(head) {
    ctx.clearRect(0, 0, W, H);
    ctx.font = `11px ${FONT}`;
    ctx.fillStyle = "#c9d1dc";
    ctx.textAlign = "left";
    ctx.fillText("Jamming that hit each cell", panels[0], 12);
    ctx.fillText("Jamming our receiver assumes", panels[1], 12);
    ctx.font = `10px ${FONT}`;
    ctx.fillStyle = TEXT;
    for (const x0 of panels) {
      ctx.textAlign = "left";
      ctx.fillText(`PRB ${start}`, x0, 27);
      ctx.textAlign = "right";
      ctx.fillText(`${start + count - 1}`, x0 + panelW, 27);
    }
    ctx.textAlign = "left";
    ctx.fillText("slot", 0, 27);
    for (let v = 0; v < visibleRows; v += 1) {
      const row = head - 1 - v;
      if (row < 0) break;
      const s = Math.floor(row / symbols) % slots.length, l = row % symbols;
      const slot = slots[s];
      const y = TOP + v * CH;
      for (let p = 0; p < count; p += 1) {
        const cells = [slot.jamming_db[p][l], slot.assumed_db[p][l]];
        cells.forEach((db, k) => {
          ctx.fillStyle = pilots.has(l) && !jammedDb(db) ? PILOT : jammedDb(db) ? jamColorDark(db) : CLEAN;
          ctx.fillRect(panels[k] + p * CW, y, CW - 1, CH - 1);
        });
      }
      if (l === 0 && v > 0) {  // the boundary below a slot's first symbol
        ctx.fillStyle = "#3a4452";
        ctx.fillRect(LEFT, y + CH - 1, 2 * panelW + GAP, 1);
      }
      if (l === Math.floor(symbols / 2)) {
        ctx.fillStyle = TEXT;
        ctx.textAlign = "right";
        ctx.fillText(String(s + 1), LEFT - 8, y + 4);
        if (row - l + symbols <= head) {  // the whole slot has arrived and was decoded
          verdict(verdictX, y - 2, "standard", slot.crc.standard);
          verdict(verdictX, y + 12, "ours", slot.crc.nomap_shrink);
        }
      }
    }
  }

  const button = document.getElementById("waterfall-play");
  let head = reduceMotion ? 3 * symbols : symbols + 4;
  let playing = !reduceMotion;
  let visible = true;
  let timer = null;
  function schedule() {
    clearInterval(timer);
    timer = null;
    if (!playing || !visible) return;
    timer = setInterval(() => {
      head += 1;  // the stream wraps around, and the counts restart with each pass
      draw(head);
      tally(((head - 1) % totalRows) + 1);
    }, ROW_MS);
  }
  function setPlaying(value) {
    playing = value;
    button.textContent = playing ? "Pause" : "Play";
    button.setAttribute("aria-pressed", String(!playing));
    schedule();
  }
  button.disabled = false;
  button.addEventListener("click", () => setPlaying(!playing));
  new IntersectionObserver(entries => {
    visible = entries.some(e => e.isIntersecting);
    schedule();
  }).observe(canvas);
  draw(head);
  tally(head);
  setPlaying(playing);

  const bler = meta.paper_bler;
  document.getElementById("waterfall-caption").replaceChildren(
    `Each row is one OFDM symbol of PRBs ${start} to ${start + count - 1}, the newest at the top. `
    + `In this example the jammer hops over the data symbols ${meta.jsr_db} dB above the user, QPSK at ${meta.snr_db} dB SNR, 3GPP TDL-${meta.channel}. `
    + `All ${slots.length} slots were simulated and decoded in advance, and the standard receiver lost ${lost.standard} of them and ours ${lost.ours}. `
    + `Over the paper's test slots the two lose ${percentText(bler.standard)} and ${percentText(bler.nomap_shrink)} of the blocks.`,
  );
}

const host = document.getElementById("waterfall");
if (host) waterfall(host).catch(error => reportError(host, error));
