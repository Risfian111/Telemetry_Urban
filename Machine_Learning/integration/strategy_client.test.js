// node --test integration/strategy_client.test.js
'use strict';
const test = require('node:test');
const assert = require('node:assert');
const { buildPayload, indicatorFromResponse, localDecide } = require('./strategy_client.js');

const NOW = 1_800_000_000_000;
const ok = (eff, extra = {}) => ({ success: true, prediction: { recommendation: { status: 'OK', effective_action: eff, ...extra } } });

test('payload v2 eksplisit satuan & sumber', () => {
  const { payload } = buildPayload({ speed: 13, unit: 'knot', sats: 7, gpsValid: true, rxMs: NOW, nowMs: NOW, sessionId: 's' });
  assert.deepStrictEqual([payload.speed_unit, payload.speed_source, payload.gps_valid, payload.mode], ['knot', 'gps', true, 'live']);
  assert.strictEqual(buildPayload({ speed: 13, unit: 'mph', rxMs: NOW, nowMs: NOW }).payload, null);
  assert.strictEqual(buildPayload({ speed: -1, unit: 'kmh', rxMs: NOW, nowMs: NOW }).payload, null);
  assert.strictEqual(buildPayload({ speed: 20, unit: 'kmh', rxMs: NOW - 5000, nowMs: NOW }).payload, null);
  assert.strictEqual(buildPayload({ speed: 20, unit: 'kmh', sats: 2, gpsValid: true, rxMs: NOW, nowMs: NOW }).payload.gps_valid, false);
});

test('GAS hanya dari respons OK yang segar', () => {
  assert.strictEqual(indicatorFromResponse(ok('BURN'), NOW, NOW).show, 'GAS');
  assert.strictEqual(indicatorFromResponse(ok('COAST'), NOW, NOW).show, 'LEPAS');
  const unavailable = { success: true, prediction: { recommendation: { status: 'UNAVAILABLE', action: null, effective_action: null, messages: ['GPS tidak valid'] } } };
  for (const r of [null, { success: false }, unavailable, ok('BURN', { status: 'UNAVAILABLE' }), ok(null)]) {
    assert.notStrictEqual(indicatorFromResponse(r, NOW, NOW).show, 'GAS');
  }
  assert.notStrictEqual(indicatorFromResponse(ok('BURN'), NOW - 5000, NOW).show, 'GAS');   // basi
  assert.match(indicatorFromResponse(unavailable, NOW, NOW).reason, /GPS tidak valid/);
});

test('histeresis lokal: tidak ada HOLD tanpa aksi sebelumnya, reset saat invalid', () => {
  const base = { enabled: true, lo: 20.7, hi: 26.2, gpsValid: true, sats: 8, ageMs: 100 };
  let r = localDecide(null, { ...base, speedKmh: 23 });
  assert.deepStrictEqual([r.state, r.show], [null, '—']);
  r = localDecide(r.state, { ...base, speedKmh: 20 });
  assert.strictEqual(r.show, 'GAS');
  r = localDecide(r.state, { ...base, speedKmh: 23 });
  assert.strictEqual(r.show, 'GAS');                                     // HOLD burn
  r = localDecide(r.state, { ...base, speedKmh: 23, gpsValid: false });
  assert.deepStrictEqual([r.state, r.show], [null, '—']);
  r = localDecide(r.state, { ...base, speedKmh: 23 });
  assert.strictEqual(r.show, '—');                                       // state hilang setelah invalid
});

test('input tidak valid tidak pernah menghasilkan GAS', () => {
  const base = { enabled: true, lo: 20.7, hi: 26.2, gpsValid: true, sats: 8, ageMs: 100, speedKmh: 10 };
  const bad = [{ gpsValid: false }, { sats: 2 }, { ageMs: 5000 }, { ageMs: NaN }, { speedKmh: NaN },
    { speedKmh: -3 }, { lo: 27 }, { enabled: false }];
  for (const b of bad) {
    for (const prev of [null, 'burn', 'coast']) {
      assert.notStrictEqual(localDecide(prev, { ...base, ...b }).show, 'GAS', JSON.stringify(b));
    }
  }
});
