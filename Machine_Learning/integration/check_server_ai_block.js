// Uji blok AI server.js terisolasi: ekstrak teks, jalankan di vm dengan stub (tanpa MQTT/Influx).
// node server_ai_harness.js <path server.js> [realApiUrl]
'use strict';
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const http = require('http');
const src = fs.readFileSync(process.argv[2], 'utf8').replace(/\r\n/g, '\n');
const block = src.slice(src.indexOf('let latestAIRecommendation = {'), src.indexOf('// Start AI polling'));
const realUrl = process.argv[3];

function postJson(url, body) {
  return new Promise((res, rej) => {
    const u = new URL(url), data = JSON.stringify(body);
    const r = http.request({ hostname: u.hostname, port: u.port, path: u.pathname, method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(data) } }, (resp) => {
      let b = ''; resp.on('data', c => b += c); resp.on('end', () => res({ status: resp.statusCode, data: JSON.parse(b) }));
    });
    r.on('error', rej); r.end(data);
  });
}

function makeCtx(axiosPost, env = {}) {
  const emitted = [], sent = [];
  const ctx = {
    console: { log() {}, warn() {} }, Date, Math, Number, JSON, Error, URL,
    process: { env },
    latestData: { gps: { speed: 0, satellites: 0 }, pzem: { current: 0 } },
    io: { emit: (ev, d) => emitted.push(JSON.parse(JSON.stringify(d))) },
    axios: { post: async (url, body, opts) => { sent.push(body); return axiosPost(url, body, opts); } },
  };
  vm.createContext(ctx);
  vm.runInContext(block + '\nthis.__ai = { askRaceStrategy, setRx: (t) => { gpsSpeedRxMs = t; }, newAISession, sid: () => aiSessionId, resetCall: () => { lastAICallTime = 0; } };', ctx);
  return { ctx, emitted, sent, ai: ctx.__ai };
}

const okResp = (eff, extra = {}) => ({ status: 200, data: { success: true, prediction: { inference_time_ms: 1,
  anomaly: { status: 'NOT_EVALUABLE', detected: null },
  recommendation: { status: 'OK', action: eff, effective_action: eff, v_low_kmh: 19.8, v_high_kmh: 27.4, burn_current_a: 11.3, strategy_id: 'x', ...extra } } } });

(async () => {
  let n = 0;
  const step = async (t, gps, rxAgo = 0) => {
    t.ctx.latestData.gps = gps; t.ai.setRx(gps.rx === null ? null : Date.now() - rxAgo); t.ai.resetCall();
    await t.ai.askRaceStrategy(); return t.emitted[t.emitted.length - 1];
  };

  // 1) payload v2: satuan eksplisit, sumber gps, timestamp = waktu terima
  let t = makeCtx(async () => okResp('BURN'));
  let e = await step(t, { speed: 20, satellites: 8 });
  assert.strictEqual(e.action, 'BURN'); n++;
  const p = t.sent[0];
  assert.deepStrictEqual([p.speed, p.speed_unit, p.speed_source, p.gps_valid, p.gps_sats, p.mode], [20, 'kmh', 'gps', true, 8, 'live']); n++;
  assert.ok(p.session_id && p.timestamp_ms && p.vehicle_id); n++;
  assert.ok(!('gps_speed_mps' in p) && !('speed_meters_per_sec' in p)); n++;

  // 2) GPS basi / tidak ada → tidak memanggil API, action null
  const before = t.sent.length;
  e = await step(t, { speed: 20, satellites: 8 }, 5000);
  assert.strictEqual(e.action, null); assert.deepStrictEqual(e.reasons, ['STALE_DATA']); n++;
  e = await step(t, { speed: 20, satellites: 8, rx: null });
  assert.strictEqual(e.action, null); assert.strictEqual(t.sent.length, before); n++;
  e = await step(t, { speed: NaN, satellites: 8 });
  assert.strictEqual(e.action, null); n++;

  // 3) UNAVAILABLE → action null + alasan, tidak ada default COAST
  t = makeCtx(async () => ({ status: 200, data: { success: true, prediction: { recommendation: {
    status: 'UNAVAILABLE', action: null, effective_action: null, reasons: ['GPS_LOW_SATS'], messages: ['satelit GPS kurang'] } } } }));
  e = await step(t, { speed: 20, satellites: 2 });
  assert.strictEqual(e.action, null); assert.deepStrictEqual(e.reasons, ['GPS_LOW_SATS']); assert.match(e.message, /satelit/); n++;
  assert.strictEqual(t.sent[0].gps_valid, false); n++;

  // 4) HOLD tanpa effective_action / status OK aneh → tidak GAS
  t = makeCtx(async () => okResp('BURN', { status: 'OK', effective_action: null, action: 'HOLD' }));
  e = await step(t, { speed: 23, satellites: 8 });
  assert.strictEqual(e.action, null); n++;

  // 5) 400 dan offline → netral
  t = makeCtx(async () => ({ status: 400, data: { success: false, error: 'speed_unit tidak dikenal' } }));
  e = await step(t, { speed: 20, satellites: 8 });
  assert.strictEqual(e.action, null); assert.match(e.message, /ditolak/); n++;
  t = makeCtx(async () => { const er = new Error('connect ECONNREFUSED'); er.code = 'ECONNREFUSED'; throw er; });
  e = await step(t, { speed: 20, satellites: 8 });
  assert.strictEqual(e.action, null); assert.deepStrictEqual(e.reasons, ['AI_OFFLINE']); n++;

  // 6) sesi baru setiap reconnect
  const s1 = t.ai.sid(); t.ai.newAISession('test'); assert.notStrictEqual(s1, t.ai.sid()); n++;

  // 7) satuan dari env
  t = makeCtx(async () => okResp('COAST'), { GPS_SPEED_UNIT: 'knot' });
  e = await step(t, { speed: 13, satellites: 8 });
  assert.strictEqual(t.sent[0].speed_unit, 'knot'); assert.strictEqual(e.action, 'COAST'); n++;
  assert.throws(() => makeCtx(async () => okResp('BURN'), { GPS_SPEED_UNIT: 'mph' })); n++;

  console.log(`mock: ${n} assertion lulus`);

  // 8) API Python lokal (model & strategi dari data asli, mode live)
  if (realUrl) {
    t = makeCtx((url, body) => postJson(realUrl, body), { AI_URL: realUrl });
    const seq = [[25, 8], [18, 8], [23, 8], [28, 8], [23, 8], [23, 2], [23, 8]];
    const out = [];
    for (const [kmh, sats] of seq) { const r = await step(t, { speed: kmh, satellites: sats }); out.push(`${kmh}km/h/${sats}sat→${r.action || '—'}${r.reasons.length ? '(' + r.reasons.join(',') + ')' : ''}`); }
    console.log('API lokal:', out.join(' | '));
    // 25 di pita tanpa state → —; 18 → BURN; 23 → BURN (hold); 28 → COAST; 23 → COAST; sats 2 → —; 23 setelah invalid → —
    const acts = out.map(s => s.split('→')[1].split('(')[0]);
    assert.deepStrictEqual(acts, ['—', 'BURN', 'BURN', 'COAST', 'COAST', '—', '—']);
    console.log('API lokal: urutan histeresis sesuai');
  }
})().catch(e => { console.error('GAGAL', e); process.exit(1); });
