// Unit tests for the Analysis tab's pure helpers (AnalysisCore in web/static/analysis.js).
// Run with:  node tests/analysis_core.test.js   (pytest runs it too: test_review_core.py)
'use strict';
const assert = require('assert');
const path = require('path');
const C = require(path.join(__dirname, '..', 'web', 'static', 'analysis.js'));

// ---- FEN placement round trip ----
const start = C.parsePlacement(C.START.split(' ')[0]);
assert.strictEqual(Object.keys(start).length, 32);
assert.strictEqual(start.e1, 'wK'); assert.strictEqual(start.d8, 'bQ'); assert.strictEqual(start.h7, 'bP');
assert.strictEqual(C.placementOf(start), C.START.split(' ')[0]);
assert.strictEqual(C.placementOf({}), '8/8/8/8/8/8/8/8');
assert.strictEqual(C.parsePlacement('8/8/8/8/8/8/8'), null);          // seven ranks
assert.strictEqual(C.parsePlacement('9/8/8/8/8/8/8/8'), null);
assert.strictEqual(C.parsePlacement('ppppppppp/8/8/8/8/8/8/8'), null);  // nine files
assert.strictEqual(C.parsePlacement('x7/8/8/8/8/8/8/8'), null);

// ---- castling: only what the pieces still allow ----
assert.strictEqual(C.possibleCastling(start), 'KQkq');
const p = Object.assign({}, start); delete p.h1;
assert.strictEqual(C.possibleCastling(p), 'Qkq');
assert.strictEqual(C.buildFen(p, 'b', 'KQkq'), 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1 b Qkq - 0 1');
assert.strictEqual(C.buildFen({ e1: 'wK', e8: 'bK' }, 'w', 'KQ'), '4k3/8/8/8/8/8/8/4K3 w - - 0 1');

// ---- what stops a set-up position ----
const never = () => false;
assert.deepStrictEqual(C.problems(start, 'w', never), []);
assert.deepStrictEqual(C.problems({ e1: 'wK' }, 'w', never), ['Place a black king.']);
assert.deepStrictEqual(C.problems({ e1: 'wK', a1: 'wK', e8: 'bK' }, 'w', never), ['There can only be one white king.']);
assert.ok(C.problems({ e1: 'wK', e8: 'bK', a8: 'wP' }, 'w', never)[0].includes('first or last rank'));
// The side not to move must not be in check: ask the callback about the other side.
let asked = null;
const bad = C.problems({ e1: 'wK', e8: 'bK', e2: 'bQ' }, 'b', (fen) => { asked = fen; return true; });
assert.strictEqual(asked.split(' ')[1], 'w');
assert.ok(/White is in check/.test(bad[0]));

// ---- scores: from the side to move to White's view ----
assert.deepStrictEqual(C.whiteScore({ cp: 50, mate: null }, 'b'), { cp: -50, mate: null });
assert.deepStrictEqual(C.whiteScore({ cp: 10000, mate: 3 }, 'b'), { cp: null, mate: -3 });
assert.strictEqual(C.label({ cp: 35, mate: null }), '+0.35');
assert.strictEqual(C.label({ cp: -120, mate: null }), '−1.20');
assert.strictEqual(C.label({ cp: 0, mate: null }), '0.00');
assert.strictEqual(C.label({ cp: null, mate: -2 }), '−M2');
assert.strictEqual(C.barShare({ cp: 0, mate: null }), 0.5);
assert.ok(C.barShare({ cp: 300, mate: null }) > 0.7);
assert.strictEqual(C.barShare({ cp: null, mate: 1 }), 1);

// ---- FENs in the URL ----
const fen = 'r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3';
assert.strictEqual(C.fromHash(C.toHash(fen)), fen);
assert.ok(!C.toHash(fen).includes(' '));

// ---- pasted games ----
assert.deepStrictEqual(C.moveTokens('[Event "x"]\n\n1. e4 {best} e5 (1... c5 (1... e6) 2. Nf3) 2.Nf3! $1 Nc6 ; note\n3. Bb5 a6 1/2-1/2'),
  ['e4', 'e5', 'Nf3', 'Nc6', 'Bb5', 'a6']);
// Castling written with zeros, next to results that look like it.
assert.deepStrictEqual(C.moveTokens('4. 0-0 Nf6 5.Re1 0-0-0+ 1-0'), ['O-O', 'Nf6', 'Re1', 'O-O-O+']);
assert.deepStrictEqual(C.moveTokens('4... 0-0! 5. O-O 0-1'), ['O-O', 'O-O']);

console.log('analysis_core: all tests passed');
