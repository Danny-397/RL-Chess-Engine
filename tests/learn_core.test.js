// Unit tests for the pure parts of the Learn and Puzzles tabs (LearnCore in web/static/learn.js).
// Run with:  node tests/learn_core.test.js   (pytest runs it too: test_review_core.py)
'use strict';
const assert = require('assert');
const path = require('path');
const C = require(path.join(__dirname, '..', 'web', 'static', 'learn.js'));

// ---- calendar days ----
assert.strictEqual(C.dayKey(new Date(2026, 0, 5)), '2026-01-05');
assert.strictEqual(C.addDays('2026-12-31', 1), '2027-01-01');
assert.strictEqual(C.addDays('2024-03-01', -1), '2024-02-29');          // leap year
assert.strictEqual(C.addDays('2026-03-29', 1), '2026-03-30');           // across a DST change in Europe

// ---- the daily puzzle ----
const pool = Array.from({ length: 70 }, (_, i) => ({ id: 'p' + i }));
const a = C.dailyPick('2026-12-16', pool), b = C.dailyPick('2026-12-16', pool);
assert.strictEqual(a, b, 'the same day always gives the same puzzle');
let k = '2026-01-01', prev = null;
const seen = new Set();
for (let i = 0; i < 365; i++) {
  const p = C.dailyPick(k, pool);
  assert.ok(pool.includes(p));
  assert.notStrictEqual(p, prev, `two days in a row got ${p.id} (${k})`);
  seen.add(p.id); prev = p; k = C.addDays(k, 1);
}
assert.ok(seen.size > 50, `a year of daily puzzles should use most of the pool, used ${seen.size}`);
assert.strictEqual(C.dailyPick('2026-12-16', []), null);
assert.strictEqual(C.dailyPick('2026-12-16', [pool[0]]), pool[0]);

// ---- streaks ----
const days = (...ks) => Object.fromEntries(ks.map(x => [x, { id: 'p1', clean: true }]));
assert.deepStrictEqual(C.streak({}, '2026-12-16'), { current: 0, best: 0, today: false });
assert.deepStrictEqual(C.streak(days('2026-12-16'), '2026-12-16'), { current: 1, best: 1, today: true });
// Today not solved yet: the streak up to yesterday still stands.
assert.deepStrictEqual(C.streak(days('2026-12-14', '2026-12-15'), '2026-12-16'), { current: 2, best: 2, today: false });
// A whole missed day breaks it, but the best run is remembered.
assert.deepStrictEqual(C.streak(days('2026-12-10', '2026-12-11', '2026-12-12', '2026-12-14'), '2026-12-16'),
  { current: 0, best: 3, today: false });
// Runs across a month and a year boundary.
assert.deepStrictEqual(C.streak(days('2026-12-30', '2026-12-31', '2027-01-01'), '2027-01-01'), { current: 3, best: 3, today: true });

console.log('learn_core: all tests passed');
