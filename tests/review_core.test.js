// Unit tests for the Game Review grading core (web/static/review.js).
// Run with:  node tests/review_core.test.js   (pytest runs it too: test_review_core.py)
'use strict';
const assert = require('assert');
const path = require('path');
const C = require(path.join(__dirname, '..', 'web', 'static', 'review.js'));

const base = { legal: 30, bestWp: 0.55, playedWp: 0.55, secondWp: 0.54, isBest: false, book: false,
  isRecapture: false, givesMate: false, sacrifice: false, prevLabel: null };
const k = (o) => C.classify(Object.assign({}, base, o));

// Loss thresholds: the same 0.05 / 0.12 / 0.25 cut-offs as "Rate my moves".
assert.strictEqual(k({ isBest: true }), 'best');
assert.strictEqual(k({ playedWp: 0.54 }), 'excellent');
assert.strictEqual(k({ playedWp: 0.52 }), 'good');
assert.strictEqual(k({ playedWp: 0.47 }), 'inaccuracy');
assert.strictEqual(k({ playedWp: 0.40 }), 'mistake');
assert.strictEqual(k({ playedWp: 0.20 }), 'blunder');
// A move scored as high as the top move is best even if it isn't listed first.
assert.strictEqual(k({ playedWp: 0.55 }), 'best');

// Book and forced win over everything else.
assert.strictEqual(k({ book: true, playedWp: 0.1 }), 'book');
assert.strictEqual(k({ legal: 1 }), 'forced');

// Great: the only move that holds, but not a recapture, a mate in one, or punishing an error.
assert.strictEqual(k({ isBest: true, secondWp: 0.30 }), 'great');
assert.strictEqual(k({ isBest: true, secondWp: 0.30, isRecapture: true }), 'best');
assert.strictEqual(k({ isBest: true, secondWp: 0.30, givesMate: true }), 'best');
assert.strictEqual(k({ isBest: true, secondWp: 0.30, prevLabel: 'blunder' }), 'best');
assert.strictEqual(k({ isBest: true, bestWp: 0.1, playedWp: 0.1, secondWp: 0.0 }), 'best');   // only move in a lost position

// Brilliant: a sound sacrifice, not when already completely winning.
assert.strictEqual(k({ isBest: true, sacrifice: true, bestWp: 0.7, playedWp: 0.7 }), 'brilliant');
assert.strictEqual(k({ isBest: true, sacrifice: true, bestWp: 0.99, playedWp: 0.99, secondWp: 0.98 }), 'best');
assert.strictEqual(k({ isBest: true, sacrifice: true, bestWp: 1, playedWp: 1, secondWp: 0.6 }), 'brilliant');   // the only way to win
assert.strictEqual(k({ sacrifice: true, bestWp: 0.7, playedWp: 0.5 }), 'mistake');              // unsound

// Miss: letting the opponent's error go, when there was something to take.
assert.strictEqual(k({ prevLabel: 'blunder', bestWp: 0.8, playedWp: 0.6 }), 'miss');
assert.strictEqual(k({ prevLabel: 'blunder', bestWp: 0.8, playedWp: 0.4 }), 'blunder');         // still a blunder
assert.strictEqual(k({ prevLabel: 'good', bestWp: 0.8, playedWp: 0.6 }), 'mistake');

// Accuracy: 100 for no loss, falls with the loss, half-harmonic mean punishes a blunder.
assert(Math.abs(C.moveAccuracy(60, 60) - 100) < 0.01);
assert(C.moveAccuracy(60, 50) < C.moveAccuracy(60, 58));
assert(C.moveAccuracy(90, 10) < 0.5);
const clean = C.gameAccuracy([100, 95, 98, 97]);
const oneBlunder = C.gameAccuracy([100, 95, 98, 5]);
assert(clean > 95 && oneBlunder < 60, `clean ${clean}, one blunder ${oneBlunder}`);
assert.strictEqual(C.gameAccuracy([]), null);

// Evaluation text.
assert.strictEqual(C.fmtEval(134, null), '+1.3');
assert.strictEqual(C.fmtEval(-40, null), '−0.4');
assert.strictEqual(C.fmtEval(0, null), '0.0');
assert.strictEqual(C.fmtEval(10000, 3), 'M3');
assert.strictEqual(C.fmtEval(-10000, -2), '\u2212M2');

// The win-probability mapping matches search.cp_to_win_probability.
assert(Math.abs(C.cpToWp(0) - 0.5) < 1e-12);
assert(Math.abs(C.cpToWp(400) - (Math.tanh(1) + 1) / 2) < 1e-12);

console.log('review core: all tests passed');
