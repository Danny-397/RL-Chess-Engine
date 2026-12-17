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

// Near-level scores don't show a signed zero.
assert.strictEqual(C.fmtEval(-3, null), '0.0');
assert.strictEqual(C.fmtEval(-6, null), '\u22120.1');

// Opening lessons: positions are plain strings here ('a1' = line a after 1 ply).
const line = (id, moves, wrong) => ({ id, wrong, moves: moves.split(' ').map(s => [s, '']) });
const lesson = { id: 'op' }, A = line('a', 'e4 c5 Nf3 d6', { '2...g6': 'A note.' }), B = line('b', 'e4 c5 c3 d5');
const at = (l, k) => ({ lesson, line: l, k });
const index = new Map([['c5', [at(A, 2), at(B, 2)]], ['a3', [at(A, 3)]], ['a4', [at(A, 4)]]]);
const match = (keys, sans) => C.matchLesson(keys, sans, index);
const ids = r => r.lines.map(l => l.id).join();
// Left while two lines were still possible, then left one line, with its note.
let r = match(['s', 'e4', 'c5', 'x'], ['e4', 'c5', 'Bc4']);
assert.deepStrictEqual([r.status, r.ply, ids(r), r.next, r.note], ['left', 2, 'a,b', ['Nf3', 'c3'], '']);
r = match(['s', 'e4', 'c5', 'a3', 'x', 'y'], ['e4', 'c5', 'Nf3', 'g6', 'd4']);
assert.deepStrictEqual([r.status, r.ply, ids(r), r.next, r.note], ['left', 3, 'a', ['d6'], 'A note.']);
// Played a whole line; game over inside a line; reached by another move order; never reached.
r = match(['s', 'e4', 'c5', 'a3', 'a4', 'x'], ['e4', 'c5', 'Nf3', 'd6', 'd4']);
assert.deepStrictEqual([r.status, r.ply, ids(r)], ['done', 3, 'a']);
assert.strictEqual(match(['s', 'e4', 'c5', 'a3'], ['e4', 'c5', 'Nf3']).status, 'inside');
assert.strictEqual(match(['s', 'Nf3', 'q', 'a3', 'x'], ['Nf3', 'c5', 'e4', 'g6']).ply, 3);
assert.strictEqual(match(['s', 'x', 'y'], ['d4', 'd5']), null);


// ---- your games: phases, records, trends ----
const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
assert.strictEqual(C.phaseOf(START_FEN, 0), 'opening');
assert.strictEqual(C.phaseOf(START_FEN, 25), 'middlegame');
assert.strictEqual(C.phaseOf('4k3/8/8/8/8/8/4P3/4K2R w - - 0 40', 3), 'endgame', 'few pieces is an endgame, even early');
assert.strictEqual(C.phaseOf('r3k2r/8/8/8/8/8/8/R2QK2R w - - 0 30', 60), 'endgame', 'six pieces or fewer');
assert.strictEqual(C.phaseOf('r2qk1nr/8/8/8/8/8/8/R2QK2R w - - 0 30', 60), 'middlegame', 'seven pieces is still a middlegame');

const mv = (phase, label, accuracy) => ({ phase, label, accuracy });
const rec = C.gameRecord({ id: 'a', at: 1, side: 'w', result: 'loss', opening: { name: 'Italian Game', lesson: 'opening-italian', status: 'left', ply: 8 },
  moves: [mv('opening', 'book', 100), mv('opening', 'best', 100), mv('middlegame', 'blunder', 20), mv('middlegame', 'mistake', 60),
    mv('endgame', 'good', 90), mv('endgame', 'inaccuracy', 80), mv('opening', 'best', null)] });
assert.strictEqual(rec.phases.opening.n, 2, 'moves without an accuracy are left out');
assert.strictEqual(rec.phases.middlegame.blunder, 1);
assert.strictEqual(rec.phases.middlegame.mistake, 1);
assert.strictEqual(rec.phases.endgame.inaccuracy, 1);
assert.ok(rec.accuracy > 0 && rec.accuracy < 100);

const empty = C.insights([]);
assert.strictEqual(empty.games, 0); assert.strictEqual(empty.weakest, null);

// Twelve-plus moves per phase, with the middlegame clearly the costliest.
const many = (phase, n, label, acc) => Array.from({ length: n }, () => mv(phase, label, acc));
const g = (id, result, extra) => C.gameRecord({ id, at: 1, side: 'w', result, opening: { name: 'Italian Game', lesson: 'opening-italian', status: extra, ply: 9 },
  moves: [].concat(many('opening', 8, 'best', 95), many('middlegame', 6, 'good', 85), many('middlegame', 2, 'blunder', 10), many('endgame', 7, 'best', 92)) });
const I = C.insights([g('1', 'win', 'left'), g('2', 'loss', null)]);
assert.strictEqual(I.games, 2);
assert.strictEqual(I.results.win, 1); assert.strictEqual(I.results.loss, 1);
assert.strictEqual(I.phases.middlegame.moves, 16);
assert.strictEqual(I.phases.middlegame.blundersPer10, 2.5);
assert.strictEqual(I.weakest, 'middlegame');
assert.strictEqual(I.recent.length, 2);
assert.strictEqual(I.openings.length, 1);
assert.strictEqual(I.openings[0].games, 2);
assert.strictEqual(I.openings[0].left, 1);
assert.strictEqual(I.openings[0].leftAtMove, 5, 'ply 9 is move 5');
// Not enough moves in any two phases: no verdict yet.
const short = C.insights([C.gameRecord({ id: 's', at: 1, side: 'b', result: null, opening: null, moves: many('opening', 5, 'blunder', 10) })]);
assert.strictEqual(short.weakest, null);
// No errors at all: nothing to call weak.
const spotless = C.insights([C.gameRecord({ id: 'c', at: 1, side: 'w', result: 'win', opening: null,
  moves: [].concat(many('opening', 13, 'best', 99), many('middlegame', 13, 'best', 99)) })]);
assert.strictEqual(spotless.weakest, null);

// Your opponent leaving the lesson's line is not counted against you.
const opp = C.insights([C.gameRecord({ id: 'o', at: 1, side: 'w', result: 'draw', opening: { name: 'Ruy Lopez', lesson: 'opening-ruy', status: 'opponent-left', ply: 7 }, moves: many('opening', 4, 'best', 99) })]);
assert.strictEqual(opp.openings[0].left, 0);
assert.strictEqual(opp.openings[0].leftAtMove, null);

console.log('review core: all tests passed');
