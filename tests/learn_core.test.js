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

// ---- the opening tree ----
const lessons = [
  { id: 'italian', title: 'Italian', side: 'w', lines: [
    { id: 'main', name: 'Main', moves: [['e4', 'center'], ['e5', 'mirror'], ['Nf3', 'attack e5'], ['Nc6', ''], ['Bc4', 'the Italian']] },
    { id: 'two', name: 'Two Knights', moves: [['e4', ''], ['e5', ''], ['Nf3', ''], ['Nc6', 'defends'], ['Bc4', ''], ['Nf6', 'counterattack']] }] },
  { id: 'sicilian', title: 'Sicilian', side: 'b', lines: [
    { id: 'open', name: 'Open', moves: [['e4', 'king pawn'], ['c5', 'the Sicilian']] }] },
  { id: 'forks', title: 'Forks', exercises: [] },
];
const tree = C.openingTree(lessons);
assert.strictEqual(tree.lines.length, 3);
assert.deepStrictEqual(Object.keys(tree.children), ['e4']);
assert.strictEqual(tree.children.e4.lines.length, 3);
assert.strictEqual(tree.children.e4.note, 'center', 'the first note given for a position is kept');
assert.deepStrictEqual(Object.keys(tree.children.e4.children).sort(), ['c5', 'e5']);
assert.strictEqual(C.treeWalk(tree, ['e4', 'e5', 'Nf3', 'Nc6']).note, 'defends', 'an empty note is filled from a later line');
assert.strictEqual(C.treeWalk(tree, ['e4', 'e5', 'Nf3', 'Nc6', 'Bc4']).lines.length, 2);
assert.strictEqual(C.treeWalk(tree, ['e4', 'e5', 'Nf3', 'Nc6', 'Bc4', 'Nf6']).lines[0].name, 'Two Knights');
assert.strictEqual(C.treeWalk(tree, ['d4']), null);
assert.strictEqual(C.treeWalk(tree, []), tree);

// ---- practice: records and weights ----
const day = 864e5, now = 100 * day;
let r = C.practiced(null, 2, now);
assert.deepStrictEqual(r, { tries: 1, last: now, lastMisses: 2, misses: 2, clean: 0 });
r = C.practiced(r, 0, now + day);
assert.deepStrictEqual(r, { tries: 2, last: now + day, lastMisses: 0, misses: 2, clean: 1 });
const w = (rec, t) => C.practiceWeight(rec, t == null ? now : t);
const fresh = C.practiced(null, 0, now), slipped = C.practiced(null, 2, now);
assert.ok(w(null) > w(fresh), 'never tried beats known');
assert.ok(w(slipped) > w(null), 'a line slipped on last time comes first');
assert.ok(w(fresh, now + 10 * day) > w(fresh), 'lines not seen for a while come back');
const solid = [0, 0, 0, 0].reduce(x => C.practiced(x, 0, now), null);
assert.ok(w(solid) < w(fresh), 'lines played cleanly many times fade');

// ---- weighted picks ----
let seed = 1;
const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const picked = C.pickWeighted(['a', 'b', 'c', 'd'], () => 1, 3, rnd);
assert.strictEqual(picked.length, 3);
assert.strictEqual(new Set(picked).size, 3, 'no line twice in a session');
assert.deepStrictEqual(C.pickWeighted(['a', 'b'], () => 1, 5, rnd).sort(), ['a', 'b']);
assert.deepStrictEqual(C.pickWeighted([], () => 1, 3, rnd), []);
let heavy = 0;
for (let i = 0; i < 400; i++) if (C.pickWeighted(['x', 'y'], k => (k === 'x' ? 9 : 1), 1, rnd)[0] === 'x') heavy++;
assert.ok(heavy > 320 && heavy < 395, `weights steer the draw (${heavy}/400)`);
assert.strictEqual(C.pickWeighted(['x', 'y'], () => 0, 2, rnd).length, 2, 'zero weights still draw');

console.log('learn_core: opening tree and practice tests passed');

// ---- the path: what to do next ----
const LV = { levels: [{ id: 'basics' }, { id: 'beginner' }, { id: 'openings' }], lessons: [
  { id: 'c', level: 'beginner' }, { id: 'a', level: 'basics' }, { id: 'b', level: 'basics' }, { id: 'o', level: 'openings', lines: [] }] };
const route = C.pathOf(LV), nx = (done, start) => (C.nextUp(route, id => done.includes(id), start) || {}).id;
assert.deepStrictEqual(route.map(l => l.id), ['a', 'b', 'c'], 'levels in order, openings left out');
assert.strictEqual(nx([]), 'a');
assert.strictEqual(nx(['a']), 'b');
assert.strictEqual(nx([], 'beginner'), 'c', 'a chosen start is respected');
assert.strictEqual(nx(['c'], 'beginner'), 'a', 'then what was skipped');
const later = C.pathOf({ levels: LV.levels, lessons: LV.lessons.concat({ id: 'd', level: 'beginner' }) });
assert.strictEqual(C.nextUp(later, id => id === 'c').id, 'd', 'progress from before the first steps existed keeps its place');
assert.strictEqual(nx(['a', 'b', 'c']), undefined);

// ---- one piece on its own ----
const reach = (fen, sq) => new C.SoloGame(fen + ' w - - 0 1', sq).moves().map(m => m.to).sort().join(' ');
assert.strictEqual(reach('8/8/8/8/8/8/PPPP4/1N6', 'b1'), 'a3 c3', 'a knight jumps, but not onto its own pieces');
assert.strictEqual(reach('8/8/8/2nrn3/3P4/8/8/8', 'd4'), 'c5 e5', 'a blocked pawn still captures');
assert.strictEqual(reach('8/8/8/8/8/8/4P3/8', 'e2'), 'e3 e4');
assert.strictEqual(reach('8/8/8/8/8/8/2r5/K7', 'a1'), 'b1', 'a king stays off attacked squares');
const g = new C.SoloGame('8/2P5/8/8/8/8/8/8 w - - 0 1', 'c7'), k0 = g.key();
assert.strictEqual(g.move({ from: 'c7', to: 'c8', promotion: 'q' }).flags, 'np');
assert.strictEqual(g.get('c8').type, 'q');
g.undo(); assert.strictEqual(g.key(), k0);

// ---- every lesson on the page ----
const real = JSON.parse(require('fs').readFileSync(path.join(__dirname, '..', 'web', 'static', 'learn', 'lessons.json'), 'utf8'));
real.lessons.filter(l => l.steps || l.exercises).forEach(l => C.stepsOf(l).forEach((st, i) => {
  assert.ok(st.fen && (st.text || st.objective), `${l.id} step ${i + 1}`);
  if (st.type !== 'collect') return;
  const way = C.solveSolo(new C.SoloGame(st.fen, st.piece), st.targets, st.guard);
  assert.strictEqual(way && way.length, st.par, `${l.id} step ${i + 1}: the page's hint must agree with par`);
}));
assert.strictEqual(C.nextUp(C.pathOf(real), () => false).id, 'first-board');

console.log('learn_core: path and lesson step tests passed');
