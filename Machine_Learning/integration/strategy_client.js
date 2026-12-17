/*
 * Klien referensi kontrak API v2 (docs/INTEGRATION.md) — logika MURNI tanpa I/O, diuji dengan
 *   node --test integration/strategy_client.test.js
 *
 * Dipakai/di-copy oleh:
 *   - server.js  (dashboard Node): buildPayload() + indicatorFromResponse()
 *   - Mobile.html (HP, tanpa server Python): localDecide() dengan ambang manual
 * Jika salah satu diubah, ubah juga salinannya dan jalankan tes ini.
 *
 * Prinsip: indikator GAS hanya muncul bila SEMUA syarat valid. Data tidak valid/kedaluwarsa,
 * server offline, atau status UNAVAILABLE → indikator "—" (netral) + alasan, dan state histeresis dihapus.
 * Sistem hanya memberi SARAN ke driver; tidak ada perintah ke VESC.
 */
'use strict';

const SPEED_TO_MPS = { mps: 1, kmh: 1 / 3.6, knot: 0.514444 };
const DEFAULTS = { minSats: 4, maxAgeMs: 2000 };

/** Payload v2 dari sampel GPS terakhir. Return {payload} atau {payload:null, reason}. */
function buildPayload(s, opts = {}) {
  const o = { ...DEFAULTS, ...opts };
  if (!(s.unit in SPEED_TO_MPS)) return { payload: null, reason: `satuan kecepatan tidak dikenal: ${s.unit}` };
  if (typeof s.speed !== 'number' || !Number.isFinite(s.speed) || s.speed < 0)
    return { payload: null, reason: 'kecepatan GPS tidak valid' };
  if (typeof s.rxMs !== 'number' || !Number.isFinite(s.rxMs)) return { payload: null, reason: 'belum ada data GPS' };
  if (s.nowMs - s.rxMs > o.maxAgeMs) return { payload: null, reason: 'data GPS kedaluwarsa' };
  return {
    payload: {
      speed: s.speed, speed_unit: s.unit, speed_source: 'gps',
      gps_valid: s.gpsValid === true && Number(s.sats) >= o.minSats,
      gps_sats: Number.isInteger(s.sats) ? s.sats : undefined,
      timestamp_ms: s.rxMs, session_id: s.sessionId, vehicle_id: s.vehicleId || 'default', mode: 'live',
    },
    reason: null,
  };
}

/** Indikator driver dari respons server (atau null bila offline/timeout). */
function indicatorFromResponse(resp, receivedAtMs, nowMs, opts = {}) {
  const o = { ...DEFAULTS, ...opts };
  const off = (reason) => ({ show: '—', action: null, reason });
  if (!resp || resp.success !== true || !resp.prediction) return off('AI offline — ikuti strategi manual');
  if (nowMs - receivedAtMs > o.maxAgeMs) return off('rekomendasi kedaluwarsa');
  const rec = resp.prediction.recommendation;
  if (!rec || rec.status !== 'OK') {
    const msg = rec && Array.isArray(rec.messages) && rec.messages.length ? rec.messages.join('; ') : 'rekomendasi tidak tersedia';
    return off(msg);
  }
  const eff = rec.effective_action;
  if (eff === 'BURN') return { show: 'GAS', action: 'BURN', reason: null, rec };
  if (eff === 'COAST') return { show: 'LEPAS', action: 'COAST', reason: null, rec };
  return off('aksi tidak dikenal');
}

/**
 * Keputusan lokal (Mobile.html, ambang manual) dengan histeresis.
 * state: 'burn' | 'coast' | null. Input tidak valid → state null + indikator netral.
 */
function localDecide(state, inp, opts = {}) {
  const o = { ...DEFAULTS, ...opts };
  const reset = (reason) => ({ state: null, show: '—', reason });
  if (!inp.enabled) return { state: null, show: 'OFF', reason: '' };
  if (!(Number.isFinite(inp.lo) && Number.isFinite(inp.hi) && inp.lo < inp.hi))
    return reset('ambang tidak valid (GAS harus < LEPAS)');
  if (inp.gpsValid !== true) return reset('GPS tidak valid');
  if (!(Number(inp.sats) >= o.minSats)) return reset(`satelit < ${o.minSats}`);
  if (!(Number.isFinite(inp.ageMs) && inp.ageMs >= 0 && inp.ageMs <= o.maxAgeMs)) return reset('data GPS kedaluwarsa');
  if (!(Number.isFinite(inp.speedKmh) && inp.speedKmh >= 0)) return reset('kecepatan GPS tidak valid');
  let s = state;
  if (inp.speedKmh <= inp.lo) s = 'burn';
  else if (inp.speedKmh >= inp.hi) s = 'coast';
  if (s === null) return { state: null, show: '—', reason: 'di dalam pita — tunggu melewati ambang' };
  return { state: s, show: s === 'burn' ? 'GAS' : 'LEPAS', reason: null };
}

if (typeof module !== 'undefined') module.exports = { SPEED_TO_MPS, buildPayload, indicatorFromResponse, localDecide };
