// Tests for the Review tab's Stockfish (web/static/sf.js and the bundled engine).
// Run with:  node tests/sf.test.js   (pytest runs it too: test_review_core.py)
'use strict';
const assert = require('assert');
const path = require('path');
const { spawn } = require('child_process');
const STATIC = path.join(__dirname, '..', 'web', 'static');
const { parseInfo, rank } = require(path.join(STATIC, 'sf.js'));

assert.deepStrictEqual(parseInfo('info depth 12 seldepth 18 multipv 2 score cp -35 nodes 9 nps 9 time 1 pv g8f6 c2c4'),
  { index: 2, uci: 'g8f6', cp: -35, mate: null });
assert.deepStrictEqual(parseInfo('info depth 9 score mate -3 pv a7a8q'), { index: 1, uci: 'a7a8q', cp: -10000, mate: -3 });
assert.strictEqual(parseInfo('info depth 12 multipv 1 score cp 20 lowerbound nodes 9 pv e2e4'), null);   // not exact
assert.strictEqual(parseInfo('info string NNUE evaluation using pv'), null);
assert.strictEqual(parseInfo('bestmove e2e4'), null);
// Short mates first, long losses last to be punished.
const s = (cp, mate) => ({ cp, mate });
assert.deepStrictEqual([s(50, null), s(-10000, -1), s(10000, 4), s(-10000, -6), s(10000, 1)].sort((a, b) => rank(b) - rank(a)).map(x => x.mate),
  [1, 4, null, -6, -1]);

// The bundled engine itself: it loads, and finds a mate in one.
const p = spawn(process.execPath, [path.join(STATIC, 'stockfish', 'stockfish-19-lite-single.js')]);
let out = '';
p.stdout.on('data', d => {
  out += d;
  if (!/bestmove/.test(out)) return;
  const rows = out.split(/\r?\n/).map(parseInfo).filter(Boolean);
  assert.deepStrictEqual(rows[rows.length - 1], { index: 1, uci: 'a1a8', cp: 10000, mate: 1 });
  p.kill();
  console.log('sf: all tests passed');
});
p.on('exit', () => assert.ok(/bestmove/.test(out), 'the engine stopped without an answer'));
p.stdin.write('uci\nposition fen 6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1\ngo depth 8\n');
