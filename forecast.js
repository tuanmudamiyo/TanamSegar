/* TanamSegar - in-browser LSTM forecast and baby eggplant advice.

   Runs the two LSTMs (moisture and EC) with TensorFlow.js, so there is no
   backend: analyze.html reads recent /Logs from Firebase, this module turns
   them into the model's input window, predicts the next hour, and turns the
   forecast into advice.

   No Firebase in here on purpose. The same file is used by analyze.html and by
   the Node parity test (Back end/verify), which checks that a window and a
   forecast made here match the ones Back end/LSTM.py makes. Every step below
   mirrors a numbered section of LSTM.py - change one, change the other, and
   re-run the test. */

const STALE_AFTER_SEC = 15 * 60;   // no forecast from data this old
const isNum = v => typeof v === 'number' && Number.isFinite(v);

/* ---- loading ---- */

export async function loadForecaster(tf, base = 'model/'){
  const contract = await (await fetch(base + 'contract.json', { cache: 'no-cache' })).json();
  const models = {};
  for (const [t, spec] of Object.entries(contract.models))
    models[t] = await tf.loadLayersModel(base + spec.path + 'model.json');
  return { tf, models, contract };
}

/* ---- LSTM.py section 4: 5-minute averages ---- */
function resample(records, channels, stepSec, firstBin, lastBin){
  const sums = new Map();
  for (const r of records){
    const b = Math.floor(r.ts / stepSec) * stepSec;
    if (b < firstBin || b > lastBin) continue;
    let s = sums.get(b);
    if (!s){ s = {}; for (const c of channels) s[c] = [0, 0]; sums.set(b, s); }
    for (const c of channels){
      const v = r.m[c];
      if (isNum(v)){ s[c][0] += v; s[c][1] += 1; }
    }
  }
  const grid = [];
  for (let t = firstBin; t <= lastBin; t += stepSec){
    const s = sums.get(t), rec = { ts: t };
    for (const c of channels) rec[c] = (s && s[c][1]) ? s[c][0] / s[c][1] : null;
    grid.push(rec);
  }
  return grid;
}

/* ---- LSTM.py section 4: fill only short holes (up to max_fill_steps bins) ---- */
function fillGaps(grid, channels, maxSteps){
  for (const c of channels){
    const idx = [];
    grid.forEach((r, i) => { if (r[c] !== null) idx.push(i); });
    for (let j = 0; j < idx.length - 1; j++){
      const a = idx[j], b = idx[j + 1], hole = b - a - 1;
      if (hole <= 0 || hole > maxSteps) continue;
      const va = grid[a][c], vb = grid[b][c];
      for (let k = 1; k <= hole; k++) grid[a + k][c] = va + (vb - va) * k / (hole + 1);
    }
  }
}

/* ---- LSTM.py section 4: time of day (Malaysia time) ---- */
function addHour(grid, tz){
  for (const r of grid){
    const frac = ((r.ts + tz) % 86400) / 86400;
    r.hour_sin = Math.sin(2 * Math.PI * frac);
    r.hour_cos = Math.cos(2 * Math.PI * frac);
  }
}

/* Builds the 2-hour input window ending at the last complete 5-minute bin.
   records: [{ ts, m: {moisture, soilTemp, temperature, humidity, ldr, ec, ph} }]
   sorted by ts. Returns { ok:false, reason } when an honest forecast is not
   possible (stale data, a gap, or too little history) rather than padding. */
export function buildWindow(records, contract, nowSec){
  const stepSec = contract.step_min * 60;
  const L = contract.lookback;
  const F = contract.features;
  const channels = F.filter(f => f !== 'hour_sin' && f !== 'hour_cos');

  if (!records.length) return { ok: false, reason: 'No readings yet.' };
  const lastRec = records[records.length - 1].ts;
  if (nowSec - lastRec > STALE_AFTER_SEC){
    return { ok: false, reason: 'Last reading was ' + Math.round((nowSec - lastRec) / 60) +
      ' min ago - the forecast needs live data. Check the ESP32.' };
  }

  const lastBin = Math.floor(nowSec / stepSec) * stepSec - stepSec;   // last complete bin
  const winStart = lastBin - (L - 1) * stepSec;
  // a few bins in front so a short hole at the window's start can be filled
  const firstBin = winStart - (contract.max_fill_steps + 1) * stepSec;

  if (records[0].ts > winStart){
    const haveMin = Math.max(0, Math.round((lastRec - records[0].ts) / 60));
    return { ok: false, reason: 'The forecast needs ' + (L * contract.step_min) +
      ' min of readings - ' + haveMin + ' min so far.' };
  }

  const grid = resample(records, channels, stepSec, firstBin, lastBin);
  fillGaps(grid, channels, contract.max_fill_steps);
  addHour(grid, contract.tz_offset_sec);

  const win = grid.slice(grid.length - L);
  const nf = F.length;
  const X = new Float32Array(L * nf);
  for (let i = 0; i < L; i++){
    for (let k = 0; k < nf; k++){
      const v = win[i][F[k]];
      if (v === null || !Number.isFinite(v)){
        const ago = Math.round((lastBin - win[i].ts) / 60);
        const what = channels.every(c => win[i][c] === null) ? 'no readings' : F[k] + ' missing';
        return { ok: false, reason: 'Gap in the readings about ' + ago + ' min ago (' + what +
          '). The forecast needs ' + (L * contract.step_min) + ' min of continuous data.' };
      }
      X[i * nf + k] = v;
    }
  }
  return { ok: true, X, last: win[L - 1], lastBin };
}

/* LSTM.py sections 13 and 14: scale the window, run both models, and add the
   predicted change to the last value. Returns 12 values per target, one per
   5 minutes for the next hour. */
export function predict(fc, records, nowSec){
  const { tf, models, contract } = fc;
  const w = buildWindow(records, contract, nowSec);
  if (!w.ok) return w;

  const L = contract.lookback, nf = contract.features.length;
  const Xs = new Float32Array(w.X.length);
  for (let i = 0; i < L; i++)
    for (let k = 0; k < nf; k++)
      Xs[i * nf + k] = (w.X[i * nf + k] - contract.scaler_mean[k]) / contract.scaler_scale[k];

  const forecast = {};
  for (const [t, spec] of Object.entries(contract.models)){
    const raw = tf.tidy(() => models[t].predict(tf.tensor3d(Xs, [1, L, nf])).dataSync().slice());
    forecast[t] = Array.from(raw, d => w.last[t] + d * spec.scale);
  }
  const stepSec = contract.step_min * 60;
  return { ok: true, lastBin: w.lastBin, issuedAt: w.lastBin + stepSec, current: w.last,
           forecast, times: forecast.moisture.map((_, h) => w.lastBin + (h + 1) * stepSec) };
}

/* ---- LSTM.py section 15: recommendation for baby eggplant ---- */

export function status(v, [low, high]){
  return v < low ? 'LOW' : v > high ? 'HIGH' : 'SUITABLE';
}

export function recommend(p, contract){
  const L = contract.limits, cur = p.current;
  const moistMin = Math.min(cur.moisture, ...p.forecast.moisture);
  const ecAvg = p.forecast.ec.reduce((a, b) => a + b, 0) / p.forecast.ec.length;

  const water = moistMin < L.moisture[0];
  let fert, why;
  if (water){ fert = false; why = 'soil is dry: water first, then check EC again'; }
  else if (ecAvg < L.ec[0]){ fert = true; why = 'EC is low'; }
  else { fert = false; why = 'EC is not low'; }

  return {
    water, fert, why, moistMin, ecAvg,
    moistStatus: status(moistMin, L.moisture),
    ecStatus: status(ecAvg, L.ec),
    phStatus: status(cur.ph, L.ph)
  };
}
