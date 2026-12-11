// One visual language for every figure of the site. Jamming power always has the same colour
// scale, pilots are sand, our receiver is blue, the standard receiver grey, and red and green
// only say whether a block was lost or decoded.
export const FONT = 'ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif';
export const INK = "#16181d";
export const MUTED = "#5b616e";
export const OURS = "#2563eb";
export const STANDARD = "#8b93a1";
export const FAIL = "#dc2626";
export const PASS = "#15803d";
export const PILOT = "#e8d49a";
export const EMPTY = "#eceef2"; // a cell without jamming
// Two more series hues for the charts of the earlier study, after blue. With blue they stay
// apart for every pair, also with red-green colour blindness. Further series are ink or grey.
export const ORANGE = "#dd5f1d";
export const TEAL = "#00a383";
export const GRID = "#eceef2";

// Jamming power in dB above the noise. Below the first value a cell counts as clean.
export const JAM_DB = [3, 33];
const STOPS = [
  [0, [64, 24, 110]],
  [0.35, [180, 45, 90]],
  [0.7, [240, 120, 40]],
  [1, [250, 222, 90]],
];

export const jammedDb = db => db != null && db > JAM_DB[0];

export function jamColor(db) {
  const t = Math.max(0, Math.min(1, (db - JAM_DB[0]) / (JAM_DB[1] - JAM_DB[0])));
  let i = 0;
  while (i < STOPS.length - 2 && t > STOPS[i + 1][0]) i += 1;
  const [t0, c0] = STOPS[i];
  const [t1, c1] = STOPS[i + 1];
  const k = (t - t0) / (t1 - t0);
  return `rgb(${c0.map((c, j) => Math.round(c + (c1[j] - c) * k)).join(",")})`;
}

// CSS gradient of the jamming scale, for legends
export function jamGradient() {
  const colours = Array.from({ length: 9 }, (_, i) => jamColor(JAM_DB[0] + (i / 8) * (JAM_DB[1] - JAM_DB[0])));
  return `linear-gradient(to right, ${colours.join(",")})`;
}

// How far the decoder trusts a cell's bits, from 0 (not at all, light) to 1 (fully, dark)
export function trustColor(t) {
  const v = Math.round(240 - 205 * Math.max(0, Math.min(1, t)));
  return `rgb(${v},${v + 1},${v + 4})`;
}
export const TRUST_GRADIENT = `linear-gradient(to right, ${trustColor(0)}, ${trustColor(1)})`;
