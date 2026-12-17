// =============================================================================
// static/review.js: Game Review
//
// Paste a game (a PGN, or just the moves: "1. e4 e5 2. Nf3", "e4 e5 Nf3", or
// UCI "e2e4 e7e5"), or send the game you just played from the Play tab, and
// every move is graded the way chess.com's Game Review grades it.
//
// How a move is graded
//   Stockfish 19 (the lite build, run in this browser by static/sf.js) scores
//   the top moves of each position and the move played. Centipawns become a win
//   probability with the same curve the server uses, taken from the mover's
//   side. The "loss" of a move is the best move's win probability minus the
//   played move's. Thresholds on that loss give the familiar labels:
//
//     best        the engine's top move (or tied with it)
//     excellent   loss < 0.02        inaccuracy  loss < 0.12
//     good        loss < 0.05        mistake     loss < 0.25
//                                    blunder     loss >= 0.25
//
//   The 0.05/0.12/0.25 cut-offs are the ones "Rate my moves" on the Play tab
//   already uses, so the two features agree. On top of those:
//
//     book        follows a known opening line (the openings the site names
//                 and the opening lines taught on the Learn tab)
//     forced      the only legal move
//     great       the top move, and every other move is at least 0.15 worse:
//                 the only move that holds (recaptures, mates in one and
//                 punishing an opponent's error don't count)
//     brilliant   a top (or near-top) move that gives up material the
//                 opponent can take, unless other moves won easily too
//     miss        the opponent had just made a mistake or blunder, and this
//                 inaccuracy or mistake let the chance go
//
//   Key moments (every error, every move that might be a Great or Brilliant,
//   and moves just short of an inaccuracy) are then searched again, deeper,
//   and graded on those scores.
//
//   Accuracy per player uses the Lichess formula on the same win
//   probabilities, averaged half arithmetic, half harmonic (so one blunder
//   costs more than several small slips).
//
// After the review you can retry any error on the board ("Retry this move",
// or "Practice mistakes" for one side), and save a player's mistakes as
// puzzles: they appear on the Puzzles tab under "From your games", stored in
// this browser only.
//
// When a game follows an opening taught on the Learn tab, the review shows
// where it left the lesson's lines and links to the line (matchLesson).
//
// If Stockfish can't run here, the site's own alpha-beta engine on the server
// (/analyze) grades the game instead, with every legal move scored at depth 3,
// and if that can't be reached either, the Play tab's material search does it
// in the browser. The page says which engine was used.
//
// The pure core (labels, accuracy, eval text) needs neither the DOM nor
// chess.js, so tests/review_core.test.js runs it under Node.
// =============================================================================
(function (root) {
  'use strict';

  // ---------------------------------------------------------------------------
  // Pure core
  // ---------------------------------------------------------------------------
  const LABELS = {
    brilliant:  { name: 'Brilliant',  nag: '!!', icon: '!!' },
    great:      { name: 'Great move', nag: '!',  icon: '!' },
    best:       { name: 'Best move',  nag: '',   icon: '\u2605' },
    excellent:  { name: 'Excellent',  nag: '',   icon: '\u2713' },
    good:       { name: 'Good',       nag: '',   icon: '\u2713' },
    book:       { name: 'Book',       nag: '',   icon: 'B' },
    forced:     { name: 'Forced',     nag: '',   icon: '\u2192' },
    inaccuracy: { name: 'Inaccuracy', nag: '?!', icon: '?!' },
    mistake:    { name: 'Mistake',    nag: '?',  icon: '?' },
    miss:       { name: 'Miss',       nag: '?',  icon: '\u2715' },
    blunder:    { name: 'Blunder',    nag: '??', icon: '??' },
  };
  // Order of the rows in the summary table (forced moves aren't counted, as on chess.com).
  const SUMMARY_ORDER = ['brilliant', 'great', 'best', 'excellent', 'good', 'book', 'inaccuracy', 'mistake', 'miss', 'blunder'];
  const T = { excellent: 0.02, good: 0.05, inaccuracy: 0.12, mistake: 0.25, onlyMove: 0.15 };
  const ERRORS = ['inaccuracy', 'mistake', 'miss', 'blunder'];

  // m: { legal, bestWp, playedWp, secondWp, isBest, book, isRecapture,
  //      givesMate, sacrifice, prevLabel }   (win probabilities 0..1, mover's side)
  function classify(m) {
    if (m.book) return 'book';
    if (m.legal === 1) return 'forced';
    const loss = Math.max(0, m.bestWp - m.playedWp);
    const isBest = m.isBest || loss <= 1e-9;
    const punishing = m.prevLabel === 'mistake' || m.prevLabel === 'blunder';
    // A sacrifice is brilliant unless the mover had easy wins elsewhere anyway.
    if (m.sacrifice && loss < T.excellent && m.playedWp >= 0.5 && !(m.secondWp != null && m.secondWp >= 0.97) && !m.isRecapture) return 'brilliant';
    if (isBest && m.secondWp != null && m.bestWp - m.secondWp >= T.onlyMove && m.bestWp >= 0.3 &&
        !m.isRecapture && !m.givesMate && !punishing) return 'great';
    if (isBest) return 'best';
    let label;
    if (loss < T.excellent) label = 'excellent';
    else if (loss < T.good) label = 'good';
    else if (loss < T.inaccuracy) label = 'inaccuracy';
    else if (loss < T.mistake) label = 'mistake';
    else label = 'blunder';
    if (punishing && (label === 'inaccuracy' || label === 'mistake') && m.bestWp >= 0.6) label = 'miss';
    return label;
  }

  // Lichess's per-move accuracy from win% (0..100, mover's side) before and after.
  function moveAccuracy(before, after) {
    const d = Math.max(0, before - after);
    const a = 103.1668100711649 * Math.exp(-0.04354415386753951 * d) - 3.166924740191411;
    return Math.max(0, Math.min(100, a));
  }
  // Half arithmetic, half harmonic mean, so a single blunder weighs more.
  function gameAccuracy(list) {
    if (!list.length) return null;
    const mean = list.reduce((s, x) => s + x, 0) / list.length;
    const harm = list.length / list.reduce((s, x) => s + 1 / Math.max(x, 1), 0);
    return (mean + harm) / 2;
  }

  // An evaluation as text from White's side: "+1.3", "-0.4", "M3", "-M2".
  function fmtEval(cp, mate) {
    if (mate != null && mate !== 0) return (mate > 0 ? 'M' : '\u2212M') + Math.abs(mate);
    if (cp == null) return '';
    if (Math.abs(cp) >= 9000) return cp > 0 ? 'M' : '\u2212M';
    const p = Math.round(cp / 10) / 10;                    // rounded first, so -3 reads 0.0, not -0.0
    return (p > 0 ? '+' : p < 0 ? '\u2212' : '') + Math.abs(p).toFixed(1);
  }
  const cpToWp = cp => (Math.tanh(cp / 400) + 1) / 2;   // the server's own mapping (search.cp_to_win_probability)

  // Where a game leaves the opening lines taught on the Learn tab.
  //   keys   position key after 0, 1, 2... plies of the game
  //   index  Map: position key -> [{ lesson, line, k }], the line's position
  //          after k plies (only from the ply where the opening is recognisable)
  // Positions are compared, not move orders, so transpositions count. Returns
  // null, or { status, ply, lesson, lines, next, note } for the deepest match:
  //   left   the move at index `ply` isn't one the lesson plays from there
  //   done   the move at index `ply` was the last one of a whole line
  //   inside the game ended, at move index `ply`, still in a line
  function matchLesson(keys, sans, index) {
    let i = keys.length - 1;
    while (i > 0 && !index.has(keys[i])) i--;
    if (i <= 0) return null;
    const all = index.get(keys[i]), lesson = all[0].lesson, refs = all.filter(r => r.lesson === lesson);
    const open = refs.filter(r => r.k < r.line.moves.length);
    const out = (status, ply, from) => ({ status, ply, lesson, lines: [...new Set(from.map(r => r.line))],
      next: [...new Set(open.map(r => r.line.moves[r.k][0]))], note: '' });
    if (!open.length) return out('done', i - 1, refs);
    if (i === keys.length - 1) return out('inside', i - 1, open);
    const res = out('left', i, open);
    for (const r of refs) {                          // the lesson's own words on this wrong move, if it has any
      const label = Math.floor(r.k / 2) + 1 + (r.k % 2 ? '...' : '.') + sans[i];
      if (r.line.wrong && r.line.wrong[label]) { res.note = r.line.wrong[label]; break; }
    }
    return res;
  }

  // ---------------------------------------------------------------------------
  // Your games: what reviews say about you across games (kept in this browser).
  // ---------------------------------------------------------------------------
  // The phase of the game a move was played in: the endgame once six or fewer
  // queens, rooks, bishops and knights are left, the opening for the first ten
  // moves of each side before that, the middlegame in between.
  const PHASES = ['opening', 'middlegame', 'endgame'];
  function phaseOf(fen, ply) {
    const pieces = (fen.split(' ')[0].match(/[nbrqNBRQ]/g) || []).length;
    if (pieces <= 6) return 'endgame';
    return ply < 20 ? 'opening' : 'middlegame';
  }
  // One reviewed game, reduced to what the trends need. `moves` are the side's own
  // graded moves: { label, accuracy, phase }.
  function gameRecord({ id, at, side, result, moves, opening }) {
    const phases = {};
    PHASES.forEach(ph => { phases[ph] = { n: 0, acc: 0, inaccuracy: 0, mistake: 0, miss: 0, blunder: 0 }; });
    moves.forEach(m => {
      const P = phases[m.phase];
      if (!P || m.accuracy == null) return;
      P.n += 1; P.acc += m.accuracy;
      if (ERRORS.includes(m.label)) P[m.label] += 1;
    });
    return { id, at, side, result: result || null, accuracy: gameAccuracy(moves.map(m => m.accuracy).filter(a => a != null)), phases, opening: opening || null };
  }
  // Errors weigh by how much they usually cost.
  const COST = { inaccuracy: 1, mistake: 2, miss: 2, blunder: 3 };
  const per10 = (x, n) => (n ? Math.round(100 * x / n) / 10 : null);
  function insights(records) {
    const out = { games: records.length, results: { win: 0, loss: 0, draw: 0 }, accuracy: null, recent: [], phases: {}, weakest: null, openings: [] };
    if (!records.length) return out;
    records.forEach(r => { if (r.result) out.results[r.result] += 1; });
    const accs = records.map(r => r.accuracy).filter(a => a != null);
    out.accuracy = accs.length ? accs.reduce((a, b) => a + b, 0) / accs.length : null;
    out.recent = records.slice(0, 10).map(r => r.accuracy).reverse();       // oldest first, for a sparkline
    PHASES.forEach(ph => {
      const T2 = { n: 0, acc: 0, inaccuracy: 0, mistake: 0, miss: 0, blunder: 0 };
      records.forEach(r => Object.keys(T2).forEach(k => { T2[k] += r.phases[ph][k]; }));
      const cost = ERRORS.reduce((a, k) => a + COST[k] * T2[k], 0);
      out.phases[ph] = { moves: T2.n, accuracy: T2.n ? T2.acc / T2.n : null, errorsPer10: per10(ERRORS.reduce((a, k) => a + T2[k], 0), T2.n),
        blundersPer10: per10(T2.blunder, T2.n), costPer10: per10(cost, T2.n), counts: { inaccuracy: T2.inaccuracy, mistake: T2.mistake, miss: T2.miss, blunder: T2.blunder } };
    });
    // The weakest phase: the costliest errors per move, among phases with enough moves to judge.
    const judged = PHASES.filter(ph => out.phases[ph].moves >= 12);
    if (judged.length >= 2) {
      const worst = judged.reduce((a, b) => (out.phases[b].costPer10 > out.phases[a].costPer10 ? b : a));
      if (out.phases[worst].costPer10 > 0) out.weakest = worst;
    }
    const byName = new Map();
    records.forEach(r => {
      if (!r.opening || !r.opening.name) return;
      const o = byName.get(r.opening.name) || { name: r.opening.name, lesson: null, games: 0, acc: 0, accN: 0, left: 0, leftAt: 0 };
      o.games += 1;
      const P = r.phases.opening;
      if (P.n) { o.acc += P.acc / P.n; o.accN += 1; }
      if (r.opening.lesson) o.lesson = r.opening.lesson;
      if (r.opening.status === 'left') { o.left += 1; o.leftAt += r.opening.ply; }
      byName.set(r.opening.name, o);
    });
    out.openings = [...byName.values()].map(o => ({ name: o.name, lesson: o.lesson, games: o.games, accuracy: o.accN ? o.acc / o.accN : null,
      left: o.left, leftAtMove: o.left ? Math.floor(o.leftAt / o.left / 2) + 1 : null }))
      .sort((a, b) => b.games - a.games || (a.accuracy ?? 100) - (b.accuracy ?? 100));
    return out;
  }

  const Core = { LABELS, SUMMARY_ORDER, T, classify, moveAccuracy, gameAccuracy, fmtEval, cpToWp, matchLesson, phaseOf, gameRecord, insights };
  root.ReviewCore = Core;
  if (typeof module !== 'undefined' && module.exports) module.exports = Core;
  if (typeof document === 'undefined') return;

  // ---------------------------------------------------------------------------
  // Everything below runs in the page.
  // ---------------------------------------------------------------------------
  const $ = id => document.getElementById(id);
  const section = $('review');
  if (!section) return;

  const FILES = 'abcdefgh';
  const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
  const PIECE_NAME = { p: 'pawn', n: 'knight', b: 'bishop', r: 'rook', q: 'queen', k: 'king' };
  const PIECE_VAL = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 100 };
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const apiBase = () => (typeof API_BASE !== 'undefined' ? API_BASE : '');   // set by index.html
  // Morphy's "Opera Game" (Paris, 1858): a short game with a famous finish.
  const SAMPLE = `[Event "Paris"]
[Date "1858.??.??"]
[White "Paul Morphy"]
[Black "Duke Karl / Count Isouard"]
[Result "1-0"]

1. e4 e5 2. Nf3 d6 3. d4 Bg4 4. dxe5 Bxf3 5. Qxf3 dxe5 6. Bc4 Nf6 7. Qb3 Qe7
8. Nc3 c6 9. Bg5 b5 10. Nxb5 cxb5 11. Bxb5+ Nbd7 12. O-O-O Rd8 13. Rxd7 Rxd7
14. Rd1 Qe6 15. Bxd7+ Nxd7 16. Qb8+ Nxb8 17. Rd8# 1-0`;

  // ------------------------------- parsing -------------------------------
  class ParseError extends Error {}
  const FEN_RE = /^\s*((?:[pnbrqkPNBRQK1-8]+\/){7}[pnbrqkPNBRQK1-8]+\s+[wb]\s+(?:-|[KQkq]{1,4})\s+(?:-|[a-h][36])(?:\s+\d+\s+\d+)?)/;

  function parseGame(text) {
    const headers = {};
    text = String(text || '').replace(/\r/g, '');
    text.replace(/\[\s*(\w+)\s+"((?:[^"\\]|\\.)*)"\s*\]/g, (_, k, v) => { headers[k] = v.replace(/\\(.)/g, '$1'); return ''; });
    let body = text.replace(/\[[^\]]*\]/g, ' ');
    let startFen = headers.FEN || null;
    if (!startFen) {                                   // a FEN pasted in front of the moves
      const m = body.match(FEN_RE);
      if (m) { startFen = m[1].trim(); body = body.slice(m[0].length); }
    }
    if (startFen && startFen.split(/\s+/).length === 4) startFen += ' 0 1';
    body = body.replace(/\{[^}]*\}/g, ' ').replace(/;[^\n]*/g, ' ');
    let prev;
    do { prev = body; body = body.replace(/\([^()]*\)/g, ' '); } while (body !== prev);   // variations, nested
    body = body.replace(/\$\d+/g, ' ').replace(/(\d+)\.(\.\.)?/g, ' ').replace(/\u2026/g, ' ');

    const g = new Chess();
    if (startFen) {
      const v = g.validate_fen(startFen);
      if (!v.valid) throw new ParseError('The starting position (FEN) isn\'t valid: ' + v.error);
      g.load(startFen);
    }
    const plies = [];
    for (let tok of body.split(/\s+/)) {
      if (!tok || /^(1-0|0-1|1\/2-1\/2|\u00bd-\u00bd|\*)$/.test(tok)) continue;
      tok = tok.replace(/[!?]+$/, '').replace(/^0-0-0/, 'O-O-O').replace(/^0-0/, 'O-O')
               .replace(/\u00d7/g, 'x').replace(/[\u2013\u2014]/g, '-');
      if (!tok || tok === '..' || tok === '.') continue;
      const fenBefore = g.fen();
      const mv = g.move(tok, { sloppy: true });
      if (!mv) {
        const moveNo = Number(fenBefore.split(' ')[5]) || 1;
        throw new ParseError(`Couldn't play "${tok}" as ${g.turn() === 'w' ? 'White' : 'Black'}'s move ${moveNo}` +
          (plies.length ? ` (after ${plies[plies.length - 1].san}).` : '.') + ' Check the spelling, or that the moves before it are right.');
      }
      plies.push({ san: mv.san, uci: mv.from + mv.to + (mv.promotion || ''), from: mv.from, to: mv.to,
        piece: mv.piece, captured: mv.captured || null, promotion: mv.promotion || null, color: mv.color,
        flags: mv.flags, fenBefore, fenAfter: g.fen() });
      if (plies.length > 600) throw new ParseError('That game is over 300 moves long; review a shorter one.');
    }
    if (!plies.length) throw new ParseError('No moves found. Paste a PGN, or moves like: 1. e4 e5 2. Nf3 Nc6');
    let ending = null;
    if (g.in_checkmate()) ending = { result: g.turn() === 'w' ? '0-1' : '1-0', text: (g.turn() === 'w' ? 'Black' : 'White') + ' wins by checkmate' };
    else if (g.in_stalemate()) ending = { result: '1/2-1/2', text: 'Draw by stalemate' };
    else if (g.insufficient_material()) ending = { result: '1/2-1/2', text: 'Draw by insufficient material' };
    return { headers, startFen: startFen || START, standardStart: !startFen || startFen.split(' ')[0] === START.split(' ')[0], plies, ending };
  }

  // ------------------------------- opening book -------------------------------
  const posKey = fen => fen.split(' ').slice(0, 3).join(' ');   // pieces, side to move, castling
  function indexLine(index, lesson, line) {
    const g = new Chess();
    line.moves.forEach(([san], i) => {
      g.move(san);
      if (i + 1 < lesson.starts) return;
      const key = posKey(g.fen());
      if (!index.has(key)) index.set(key, []);
      index.get(key).push({ lesson, line, k: i + 1 });
    });
  }
  // -> { set: known move sequences, index: lesson positions for matchLesson }
  let bookPromise = null;
  function loadBook() {
    if (bookPromise) return bookPromise;
    const set = new Set(), index = new Map();
    const addLine = sans => { for (let i = 1; i <= sans.length; i++) set.add(sans.slice(0, i).join(' ')); };
    if (typeof OPENINGS !== 'undefined') Object.keys(OPENINGS).forEach(k => addLine(k.split(' ')));
    bookPromise = fetch('static/learn/lessons.json').then(r => r.ok ? r.json() : null).then(d => {
      ((d && d.lessons) || []).forEach(l => (l.lines || []).forEach(line => {
        addLine(line.moves.map(m => m[0]));
        indexLine(index, l, line);
      }));
      return { set, index };
    }).catch(() => { bookPromise = null; return { set, index }; });
    return bookPromise;
  }

  // ------------------------------- engine -------------------------------
  // mode: 'sf' Stockfish in this browser; 'server' the site's engine; 'local'
  // the Play tab's material search. Each is the fallback for the one before.
  let mode = 'sf';
  const cache = new Map();          // engine, depth and position -> analysis
  // `top` moves are scored at depth `first`; key moments again at depth `key`.
  const SF = { 2: { first: 12, key: 15 }, 3: { first: 14, key: 18 } }, SF_TOP = 3, SF_KEY_TOP = 4, SF_ALL_DEPTH = 10;
  let pool = null;
  const getPool = () => pool || (pool = new StockfishPool());
  function closePool() { if (pool) pool.close(); pool = null; }

  // The best `top` moves and, if it isn't among them, `played`.
  async function sfAnalyse(fen, depth, top, played) {
    const g = new Chess(fen), legal = g.moves().length;
    if (g.game_over()) return { gameOver: true, ranked: [] };
    const key = ['F', depth, top, played, fen].join('|');
    if (cache.has(key)) return cache.get(key);
    const p = getPool();
    const rows = await p.search(fen, { depth, multipv: Math.min(top, legal) });
    if (played && !rows.some(r => r.uci === played)) rows.push(...await p.search(fen, { depth, moves: [played] }));
    if (!rows.length) throw new Error('Stockfish returned no moves');
    const ranked = rows.map(r => ({ uci: r.uci, san: playUci(fen, r.uci).san, cp: r.cp, mate: r.mate,
      wp: r.mate == null ? cpToWp(r.cp) : r.mate > 0 ? 1 : 0 }));
    ranked.sort((a, b) => b.wp - a.wp || (a.mate || 0) - (b.mate || 0));
    const out = { gameOver: false, legal, ranked };
    cache.set(key, out);
    return out;
  }

  async function serverAnalyse(fen, depth, signal, moves) {
    const body = { fen, top_n: 256, depth };
    if (moves) body.moves = moves;
    const r = await fetch(apiBase() + '/analyze', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, signal,
      body: JSON.stringify(body),
    });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const d = await r.json();
    if (d.game_over) return { gameOver: true, ranked: [] };
    return { gameOver: false, ranked: (d.suggestions || []).map(s => ({
      uci: s.uci, san: s.san, wp: s.win_probability,
      cp: s.cp != null ? s.cp : Math.round(400 * Math.atanh(Math.max(-0.999, Math.min(0.999, s.value)))),
      mate: s.mate != null ? s.mate : null })) };
  }

  // The Play tab's material search (hbSearch and friends, defined in index.html).
  function localAnalyse(fen, depth) {
    if (typeof hbSearch !== 'function') throw new Error('in-browser search unavailable');
    const g = new Chess(fen), ranked = [];
    if (g.game_over()) return { gameOver: true, ranked };
    for (const m of g.moves({ verbose: true })) {
      g.move({ from: m.from, to: m.to, promotion: m.promotion });
      let sc, mate = null;
      if (g.in_checkmate()) { sc = HB_MATE; mate = 1; }
      else { const t = hbTerminal(g); sc = t !== null ? -t : -hbSearch(g, depth - 1, -HB_INF, HB_INF); }
      g.undo();
      const cp = Math.max(-10000, Math.min(10000, sc));
      ranked.push({ uci: m.from + m.to + (m.promotion || ''), san: m.san, cp, mate, wp: Math.abs(sc) >= HB_MATE / 2 ? (sc > 0 ? 1 : 0) : cpToWp(sc) });
    }
    ranked.sort((a, b) => b.cp - a.cp);
    return { gameOver: false, ranked };
  }

  async function analyse(p, depth, signal) {
    const fen = p.fenBefore;
    if (mode === 'sf') return sfAnalyse(fen, SF[depth].first, SF_TOP, p.uci);
    const key = () => (mode === 'local' ? 'L' : 'S') + depth + '|' + fen;
    if (cache.has(key())) return cache.get(key());
    let out;
    if (mode === 'server') {
      try { out = await serverAnalyse(fen, depth, signal); }
      catch (e) {
        if (signal.aborted) throw e;
        try { out = await serverAnalyse(fen, depth, signal); }        // one retry: a cold start can time out
        catch (e2) { if (signal.aborted) throw e2; mode = 'local'; }
      }
    }
    if (!out) {
      await new Promise(r => setTimeout(r, 0));                        // let the progress bar paint
      out = localAnalyse(fen, Math.min(depth, 2));
    }
    cache.set(key(), out);
    return out;
  }

  // A deeper look at a key moment. Null if it fails: the first-pass grade then
  // simply stands.
  async function deepAnalyse(m, A, depth, signal) {
    const fen = m.p.fenBefore;
    if (mode === 'sf') return sfAnalyse(fen, SF[depth].key, SF_KEY_TOP, m.p.uci).catch(() => null);
    const moves = [...new Set(A.ranked.slice(0, 3).map(r => r.uci).concat(m.p.uci))];
    depth += 1;
    const key = 'D' + depth + '|' + fen + '|' + moves.join(',');
    if (cache.has(key)) return cache.get(key);
    try {
      const out = await serverAnalyse(fen, depth, signal, moves);
      cache.set(key, out);
      return out;
    } catch (e) {
      if (signal.aborted) throw e;
      return null;
    }
  }

  // ------------------------------- grading -------------------------------
  // Does the move leave the piece it moved where the opponent can win material?
  function isSacrifice(p) {
    if (p.piece === 'p' || p.piece === 'k') return false;
    const g = new Chess(p.fenBefore);
    const mv = g.move({ from: p.from, to: p.to, promotion: p.promotion || undefined });
    if (!mv) return false;
    const val = PIECE_VAL[mv.promotion || mv.piece], gained = mv.captured ? PIECE_VAL[mv.captured] : 0;
    if (val - gained < 2) return false;
    const takers = g.moves({ verbose: true }).filter(m => m.to === mv.to && m.captured);
    if (!takers.length) return false;
    takers.sort((a, b) => PIECE_VAL[a.piece] - PIECE_VAL[b.piece]);
    const t = takers[0];
    g.move({ from: t.from, to: t.to, promotion: t.promotion });
    const recapture = t.piece !== 'k' && g.moves({ verbose: true }).some(m => m.to === mv.to && m.captured);
    return gained - val + (recapture ? PIECE_VAL[t.piece] : 0) <= -2;
  }

  // A move as played from a FEN, for its SAN and what it captures.
  function playUci(fen, uci) {
    const g = new Chess(fen);
    return g.move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] || undefined });
  }

  // Hindsight on forced mates. A depth-3 search can miss a mate four or five
  // plies away that the game itself then shows. Walking backwards from the end:
  //   - a move after which the opponent has a forced mate is scored as lost;
  //   - a move answered by the opponent's best (or only) reply, after which the
  //     mover has a forced mate, is scored as winning, with that mate distance.
  // Only mates are carried back: they are exact, so this can't mix the odd/even
  // swing of ordinary scores at different depths into the grades.
  const legalCount = A => A.legal || A.ranked.length;   // Stockfish lists only some of the moves
  function mateHindsight(game, analyses) {
    const n = game.plies.length, adj = new Array(n).fill(null);
    const top = k => { const A = analyses[k]; return A && !A.gameOver && A.ranked.length ? A.ranked[0] : null; };
    const playedAt = k => { const A = analyses[k]; return A && A.ranked ? A.ranked.find(r => r.uci === game.plies[k].uci) : null; };
    const mateFor = k => {                       // fastest known mate for the side to move at position k
      const c = [], t = top(k);
      if (t && t.mate > 0) c.push(t.mate);
      if (k < n && adj[k] && adj[k].mate > 0) c.push(adj[k].mate);
      return c.length ? Math.min(...c) : null;
    };
    for (let i = n - 1; i >= 0; i--) {
      const played = playedAt(i);
      if (!played || played.mate > 0) continue;
      const theirs = top(i + 1);
      if (theirs && theirs.mate > 0) { adj[i] = { wp: 0, cp: -10000, mate: -theirs.mate }; continue; }
      if (i + 1 >= n) continue;
      const reply = playedAt(i + 1), replyBest = top(i + 1);
      const replyOk = reply && replyBest && (legalCount(analyses[i + 1]) === 1 || reply.wp >= replyBest.wp - T.excellent);
      const ours = replyOk ? mateFor(i + 2) : null;
      if (ours) adj[i] = { wp: 1, cp: 10000, mate: ours + 1 };
    }
    return adj;
  }

  function buildReview(game, analyses, book, names) {
    const moves = [];
    const adj = mateHindsight(game, analyses);
    let inBook = game.standardStart;
    game.plies.forEach((p, i) => {
      const A = analyses[i];
      const mover = p.color === 'w' ? names.w : names.b, opp = p.color === 'w' ? names.b : names.w;
      const key = game.plies.slice(0, i + 1).map(x => x.san).join(' ');
      inBook = inBook && book.set.has(key);
      const out = { ply: i, p, mover, opp, label: null, best: null, played: null, accuracy: null };
      moves.push(out);
      if (!A || A.gameOver || !A.ranked.length) return;
      // Scores to grade on: the deeper re-check where there is one, else the first pass.
      const R = A.deep && A.deep.find(r => r.uci === p.uci) ? A.deep : A.ranked;
      const best = R[0], alt = R.find(r => r.uci !== p.uci) || null;   // best move other than the one played
      const raw = R.find(r => r.uci === p.uci);
      if (!raw) return;
      // For retries: the list graded on, and every legal move (with Stockfish, see ensureFull).
      out.full = A.legal ? null : A.ranked; out.deepList = A.legal || R === A.deep ? R : null;
      const played = adj[i] ? Object.assign({}, raw, adj[i]) : raw;
      out.hindsight = !!adj[i];
      const prev = moves[i - 1];
      const isRecapture = !!(i > 0 && game.plies[i - 1].captured && p.to === game.plies[i - 1].to && p.captured);
      out.best = best; out.played = played;
      const bestWp = Math.max(best.wp, played.wp);
      out.label = classify({
        legal: legalCount(A), bestWp, playedWp: played.wp, secondWp: alt ? alt.wp : null,
        isBest: played.uci === best.uci, book: inBook, isRecapture, givesMate: /#$/.test(p.san),
        sacrifice: isSacrifice(p), prevLabel: prev ? prev.label : null,
      });
      out.accuracy = out.label === 'book' || out.label === 'forced' ? 100 : moveAccuracy(bestWp * 100, played.wp * 100);
    });
    // The opponent's best reply to each move, read from the next position's analysis.
    moves.forEach((m, i) => {
      const A = analyses[i + 1];
      if (!A || A.gameOver || !A.ranked.length) return;
      const r = A.ranked[0], mv = playUci(m.p.fenAfter, r.uci);
      m.reply = { san: r.san, mate: r.mate, wp: r.wp, captured: mv ? mv.captured : null };
    });
    moves.forEach(m => { m.text = explain(m, game); });

    // Evaluations after each ply, from White's side (index 0 = the start).
    const evals = [];
    const first = analyses[0] && analyses[0].ranked && analyses[0].ranked[0];
    const flip = (x, color) => color === 'w' ? x : (x == null ? null : -x);
    evals.push(first ? { wp: game.plies[0].color === 'w' ? first.wp : 1 - first.wp,
      cp: flip(first.cp, game.plies[0].color), mate: flip(first.mate, game.plies[0].color) } : { wp: 0.5, cp: 0, mate: null });
    moves.forEach(m => {
      const prev = evals[evals.length - 1];
      if (!m.played) { evals.push(prev); return; }
      const c = m.p.color;
      evals.push({ wp: c === 'w' ? m.played.wp : 1 - m.played.wp, cp: flip(m.played.cp, c), mate: flip(m.played.mate, c) });
    });
    if (game.ending) {
      const last = evals[evals.length - 1];
      last.final = game.ending.result;
      if (game.ending.result === '1/2-1/2') { last.wp = 0.5; last.cp = 0; last.mate = null; }
      else last.wp = game.ending.result === '1-0' ? 1 : 0;
    }

    const summary = {};
    ['w', 'b'].forEach(c => {
      const mine = moves.filter(m => m.p.color === c && m.label);
      const counts = {};
      SUMMARY_ORDER.forEach(k => { counts[k] = mine.filter(m => m.label === k).length; });
      summary[c] = { counts, accuracy: gameAccuracy(mine.map(m => m.accuracy)) };
    });
    const lesson = game.standardStart
      ? matchLesson([game.startFen].concat(game.plies.map(p => p.fenAfter)).map(posKey), game.plies.map(p => p.san), book.index) : null;
    return { moves, evals, summary, lesson };
  }

  // One or two plain sentences on why the move got its label.
  function explain(m) {
    const L = m.label, san = `<strong>${esc(m.p.san)}</strong>`;
    if (!L) return 'This position wasn\u2019t graded.';
    const bestSan = m.best ? `<strong>${esc(m.best.san)}</strong>` : '';
    const bestWins = () => {
      if (!m.best) return '';
      if (m.best.mate > 0) return ` ${bestSan} forced mate in ${m.best.mate}.`;
      const mv = playUci(m.p.fenBefore, m.best.uci);
      if (mv && mv.captured) return ` ${bestSan} was stronger: it takes the ${PIECE_NAME[mv.captured]}.`;
      return ` Best was ${bestSan}.`;
    };
    const whatItAllows = () => {
      const r = m.reply;
      if (!r) return '';
      if (r.mate > 0) return ` It lets ${esc(m.opp)} force mate in ${r.mate}, starting with <strong>${esc(r.san)}</strong>.`;
      if (r.captured && PIECE_VAL[r.captured] >= 3) return ` It lets ${esc(m.opp)} win the ${PIECE_NAME[r.captured]} with <strong>${esc(r.san)}</strong>.`;
      if (r.wp >= 0.85) return ` After <strong>${esc(r.san)}</strong>, ${esc(m.opp)} is winning.`;
      if (r.captured) return ` ${esc(m.opp)} can answer <strong>${esc(r.san)}</strong>, picking up a pawn.`;
      return ` ${esc(m.opp)}\u2019s best answer is <strong>${esc(r.san)}</strong>.`;
    };
    switch (L) {
      case 'book': return `${san} is a known opening move.`;
      case 'forced': return `${san} was the only legal move.`;
      case 'brilliant': return `${san} gives up material on purpose, and it works` +
        (m.played && m.played.mate > 0 ? `: it forces mate in ${m.played.mate}.` : ': the engine still rates it the best move.');
      case 'great': return m.played && m.played.mate > 0
        ? `${san} is the only move that forces mate (in ${m.played.mate}).`
        : `${san} is the only move that holds the position. Every other move gives a lot away.`;
      case 'best':
        if (/#$/.test(m.p.san)) return `${san} is checkmate.`;
        if (m.played && m.played.mate > 0) return `${san} starts a forced mate in ${m.played.mate}.`;
        return `${san} is the engine\u2019s top choice.`;
      case 'excellent': return `${san} is nearly as good as the best move.${bestWins()}`;
      case 'good': return `${san} is a reasonable move, a little behind the best.${bestWins()}`;
      case 'inaccuracy': return `${san} is an inaccuracy.${whatItAllows()}${bestWins()}`;
      case 'mistake': return `${san} is a mistake.${whatItAllows()}${bestWins()}`;
      case 'miss': return `${esc(m.opp)}\u2019s last move was an error, and ${san} lets the chance go.${bestWins()}`;
      case 'blunder': return `${san} is a blunder.${whatItAllows()}${bestWins()}`;
    }
    return '';
  }

  // ------------------------------- state -------------------------------
  let game = null, review = null, ply = 0, orientation = 'white', names = { w: 'White', b: 'Black' };
  let run = 0, controller = null;

  function setError(msg) { $('rvError').textContent = msg || ''; }
  function showStage(stage) {
    if (stage === 'input') renderInsights();
    $('rvInput').hidden = stage !== 'input';
    $('rvResult').hidden = stage !== 'result';
    section.querySelector('.learn').classList.toggle('compact', stage === 'result');   // short header, room for the board
  }

  async function start(text, opts = {}) {
    if (typeof Chess === 'undefined') { setError('The chess rules library didn\u2019t load. Reload the page and try again.'); return; }
    setError('');
    $('rvText').value = text;
    let g;
    try { g = parseGame(text); }
    catch (e) { showStage('input'); setError(e instanceof ParseError ? e.message : 'Couldn\u2019t read that game.'); return; }
    const myRun = ++run;
    if (controller) controller.abort();
    controller = new AbortController();
    const signal = controller.signal;
    const depth = +$('rvDepth').value || 3;
    closePool();                                           // stops a review still running
    mode = 'sf';                                           // try Stockfish again on every new review
    names = {
      w: opts.names ? opts.names.w : (g.headers.White && g.headers.White !== '?' ? g.headers.White : 'White'),
      b: opts.names ? opts.names.b : (g.headers.Black && g.headers.Black !== '?' ? g.headers.Black : 'Black'),
    };
    orientation = opts.orientation || 'white';
    showStage('input');
    const prog = $('rvProgress');
    prog.hidden = false; $('rvGo').disabled = true;
    const total = g.plies.length;
    const say = (done, of, text) => {
      if (myRun !== run) return;
      $('rvBar').style.width = Math.round(100 * done / of) + '%';
      $('rvProgText').textContent = text;
    };
    say(0, 1, 'Loading Stockfish\u2026');
    const book = await loadBook();
    try { await getPool().ready(); } catch (e) { if (myRun === run) { closePool(); mode = 'server'; } }
    if (myRun !== run) return;                             // cancelled or superseded

    // Run `job` over the list, a few at a time. Resolves to the error, if one stopped it.
    const each = async (list, job) => {
      let next = 0, failed = null;
      await Promise.all(Array.from({ length: 4 }, async () => {
        while (next < list.length && !failed && myRun === run) {
          try { await job(list[next++]); } catch (e) { failed = failed || e; }
        }
      }));
      return failed;
    };
    let analyses, failed;
    const firstPass = () => {
      let done = 0;
      analyses = new Array(total);
      const tick = () => say(done, total, `Analysing ${done} of ${total} positions` + (mode === 'local' ? ' in your browser\u2026' : '\u2026'));
      tick();
      return each([...g.plies.keys()], async i => { analyses[i] = await analyse(g.plies[i], depth, signal); done++; tick(); });
    };
    failed = await firstPass();
    if (failed && mode === 'sf' && myRun === run) {        // never mix two engines' scores in one game
      closePool(); mode = 'server';
      failed = await firstPass();
    }
    if (myRun !== run) return;
    prog.hidden = true; $('rvGo').disabled = false;
    if (failed) { setError('The engine couldn\u2019t analyse this game: ' + failed.message); return; }

    // Second pass: re-check the key moments deeper. Errors, possible Great or
    // Brilliant moves and, with Stockfish, moves just short of an inaccuracy.
    let rechecked = 0;
    const deepDepth = mode === 'sf' ? SF[depth].key : depth + 1;
    if (mode !== 'local') {
      const close = m => mode === 'sf' && m.label === 'good' && m.best.wp - m.played.wp >= 0.03;
      const keys = buildReview(g, analyses, book, names).moves
        .filter(m => m.label && (ERRORS.includes(m.label) || m.label === 'great' || m.label === 'brilliant' || close(m)));
      if (keys.length) {
        let kd = 0;
        prog.hidden = false; $('rvGo').disabled = true;
        const tick2 = () => say(kd, keys.length, `Double-checking ${keys.length} key moment${keys.length > 1 ? 's' : ''} at depth ${deepDepth}: ${kd} done\u2026`);
        tick2();
        await each(keys, async m => {
          const A = analyses[m.ply], d = await deepAnalyse(m, A, depth, signal);
          if (d && !d.gameOver && d.ranked.length) { A.deep = d.ranked; rechecked++; }
          kd++; tick2();
        });
        if (myRun !== run) return;
        prog.hidden = true; $('rvGo').disabled = false;
      }
    }

    game = g;
    exitRetry(false);
    review = buildReview(g, analyses, book, names);
    const again = rechecked ? `; ${rechecked} key moment${rechecked > 1 ? 's' : ''} re-checked at depth ${deepDepth}.` : '.';
    $('rvEngineNote').textContent = mode === 'sf'
      ? `Analysed by Stockfish 19 (lite) in your browser at depth ${SF[depth].first}${again}`
      : mode === 'server'
        ? `Stockfish couldn\u2019t run in this browser, so this was analysed by the site\u2019s own engine at depth ${depth}${again} It misses more than Stockfish does.`
        : 'Neither Stockfish nor the engine server was available, so this was analysed by a simple search at depth 2. Labels are rougher than usual.';
    $('rvSaved').textContent = '';
    showStage('result');
    trackGame();
    renderSummary();
    renderMoveList();
    updateTools();
    goTo(0);
    section.scrollIntoView({ block: 'start', behavior: 'smooth' });
  }

  function cancel() {
    run++;
    if (controller) controller.abort();
    closePool();
    $('rvProgress').hidden = true; $('rvGo').disabled = false;
  }

  // ------------------------------- rendering -------------------------------
  function squareXY(sq) {
    const f = FILES.indexOf(sq[0]), r = +sq[1] - 1;
    return { x: (orientation === 'white' ? f : 7 - f) + 0.5, y: (orientation === 'white' ? 7 - r : r) + 0.5 };
  }
  function arrow(from, to, color) {
    const a = squareXY(from), b = squareXY(to);
    const dx = b.x - a.x, dy = b.y - a.y, len = Math.hypot(dx, dy) || 1, ux = dx / len, uy = dy / len;
    const tip = { x: b.x - ux * 0.12, y: b.y - uy * 0.12 }, base = { x: tip.x - ux * 0.42, y: tip.y - uy * 0.42 };
    const px = -uy, py = ux, w = 0.22;
    return `<line x1="${a.x}" y1="${a.y}" x2="${base.x}" y2="${base.y}" stroke="${color}" stroke-width="0.17" stroke-linecap="round"/>` +
      `<polygon points="${tip.x},${tip.y} ${base.x + px * w},${base.y + py * w} ${base.x - px * w},${base.y - py * w}" fill="${color}"/>`;
  }

  function renderBoard() {
    const fen = ply === 0 ? game.startFen : game.plies[ply - 1].fenAfter;
    const g = new Chess(fen), b = g.board();
    const m = ply > 0 ? review.moves[ply - 1] : null;
    const ranks = orientation === 'white' ? [7, 6, 5, 4, 3, 2, 1, 0] : [0, 1, 2, 3, 4, 5, 6, 7];
    const files = orientation === 'white' ? [0, 1, 2, 3, 4, 5, 6, 7] : [7, 6, 5, 4, 3, 2, 1, 0];
    const checked = g.in_check() ? g.turn() : null;
    let html = '';
    ranks.forEach(rk => files.forEach(f => {
      const sq = FILES[f] + (rk + 1), pc = b[7 - rk][f];
      const cls = ['sq', (f + rk) % 2 === 1 ? 'light' : 'dark'];
      if (m && (m.p.from === sq || m.p.to === sq)) cls.push('last', m.label ? 'rv-' + m.label : '');
      if (pc && checked && pc.type === 'k' && pc.color === checked) cls.push('check');
      let inner = pc ? `<img class="piece" src="static/pieces/${pc.color}${pc.type}.svg" alt="">` : '';
      if (m && m.label && m.p.to === sq) inner += `<span class="rv-badge rv-${m.label}" title="${esc(LABELS[m.label].name)}">${LABELS[m.label].icon}</span>`;
      html += `<div class="${cls.join(' ')}" data-sq="${sq}">${inner}</div>`;
    }));
    $('rvBoard').innerHTML = html;
    $('rvFiles').innerHTML = files.map(f => `<span>${FILES[f]}</span>`).join('');
    $('rvRanks').innerHTML = ranks.map(r => `<span>${r + 1}</span>`).join('');
    // The engine's preferred move, when the played one wasn't it.
    const showBest = m && m.best && m.label && !['best', 'great', 'brilliant', 'book', 'forced'].includes(m.label) && m.best.uci !== m.p.uci;
    $('rvArrows').innerHTML = showBest ? arrow(m.best.uci.slice(0, 2), m.best.uci.slice(2, 4), 'rgba(143,176,122,.85)') : '';

    const e = review.evals[ply];
    $('rvEvalW').style.height = (100 * e.wp).toFixed(1) + '%';
    $('rvEvalText').textContent = e.final ? e.final.replace(/1\/2/g, '\u00bd') : (fmtEval(e.cp, e.mate) || '0.0');
    $('rvEvalBar').classList.toggle('flipped', orientation === 'black');

    // Player strips: the colour at the bottom of the board goes at the bottom.
    const bottom = orientation === 'white' ? 'w' : 'b', top = bottom === 'w' ? 'b' : 'w';
    const strip = c => {
      const acc = review.summary[c].accuracy;
      return `<span class="rv-dot ${c === 'w' ? 'white' : 'black'}"></span><span class="rv-name">${esc(names[c])}</span>` +
        `<span class="rv-acc">${acc == null ? '' : acc.toFixed(1)}</span>`;
    };
    $('rvTop').innerHTML = strip(top);
    $('rvBottom').innerHTML = strip(bottom);
    renderCoach(m);
    renderGraphCursor();
    $('rvPly').textContent = ply === 0 ? 'Start' : `${Math.ceil(ply / 2)}${ply % 2 ? '.' : '\u2026'} ${game.plies[ply - 1].san}`;
    $('rvPrev').disabled = $('rvFirst').disabled = ply === 0;
    $('rvNext').disabled = $('rvLast').disabled = ply === game.plies.length;
  }

  // The lesson line the game followed, on the start card and on the move that
  // left it (or finished it).
  function lessonHtml(m) {
    const L = review.lesson;
    if (!L || (m && m.ply !== L.ply)) return '';
    const one = L.lines.length === 1 ? L.lines[0] : null;
    const title = `<strong>${esc(L.lesson.title)}</strong>`;
    const what = one ? `<strong>${esc(one.name)}</strong>, from the lesson ${title}` : `the lines in the lesson ${title}`;
    const next = L.next.slice(0, 4).map(x => `<strong>${esc(x)}</strong>`).join(', ').replace(/, ([^,]*)$/, ' or $1');
    const at = review.moves[L.ply], href = `#learn/lessons/${esc(L.lesson.id)}${one ? '/' + esc(one.id) : ''}`;
    let text;
    if (!m) {
      text = `This game followed ${what}` + (L.status === 'left' ? `, until <strong>${esc(moveLabel(at))}</strong>.` : L.status === 'done' ? ', to the end.' : '.');
    } else if (L.status === 'left') text = `Here the game leaves ${what}. The lesson plays ${next}.${L.note ? ' ' + esc(L.note) : ''}`;
    else if (L.status === 'done') text = `That completes ${what}.`;
    else text = `The game was still following ${what}.`;
    return `<div class="rv-lesson"><p class="rv-coach-text">${text}</p><div class="rv-retry-actions">` +
      `<a class="btn ghost" href="${href}">${one ? 'Study this line' : 'Open the lesson'}</a>` +
      (!m && L.status === 'left' ? '<button class="btn ghost" data-act="leftbook">Show that move</button>' : '') + '</div></div>';
  }

  function renderCoach(m) {
    const box = $('rvCoach');
    if (!m) {
      const opening = typeof findOpening === 'function' && game.standardStart ? findOpening(game.plies.map(p => p.san)) : '';
      box.className = 'rv-coach';
      box.innerHTML = `<p class="rv-coach-head">Starting position</p><p class="rv-coach-text">${
        opening ? `Opening: <strong>${esc(opening)}</strong>. ` : ''}Step through the game with the arrows or the \u2190 \u2192 keys, or jump to a move below.</p>` + lessonHtml(null);
      return;
    }
    const L = m.label ? LABELS[m.label] : null;
    const e = review.evals[m.ply + 1];
    box.className = 'rv-coach' + (m.label ? ' rv-' + m.label : '');
    box.innerHTML = `<p class="rv-coach-head">${L ? `<span class="rv-badge inline rv-${m.label}">${L.icon}</span>${esc(L.name)}` : 'Not graded'}` +
      `<span class="rv-coach-eval">${e.final ? esc(e.final) : esc(fmtEval(e.cp, e.mate) || '0.0')}</span></p>` +
      `<p class="rv-coach-text">${m.text}</p>` +
      (ERRORS.includes(m.label) && m.best ? '<div class="rv-retry-actions"><button class="btn ghost" data-act="retry">Retry this move</button></div>' : '') + lessonHtml(m);
  }

  function renderSummary() {
    const s = review.summary;
    const acc = c => s[c].accuracy == null ? '\u2013' : s[c].accuracy.toFixed(1);
    let rows = '';
    SUMMARY_ORDER.forEach(k => {
      rows += `<tr><td><span class="rv-badge inline rv-${k}">${LABELS[k].icon}</span>${esc(LABELS[k].name)}</td>` +
        `<td class="num">${s.w.counts[k] || ''}</td><td class="num">${s.b.counts[k] || ''}</td></tr>`;
    });
    $('rvSummary').innerHTML =
      `<thead><tr><th></th><th class="num" title="${esc(names.w)}">White</th><th class="num" title="${esc(names.b)}">Black</th></tr></thead>` +
      `<tbody><tr class="rv-accrow"><td>Accuracy</td><td class="num">${acc('w')}</td><td class="num">${acc('b')}</td></tr>${rows}</tbody>`;
    const ending = game.ending ? game.ending.text + '.' : (game.headers.Result && game.headers.Result !== '*' ? 'Result: ' + game.headers.Result + '.' : '');
    const opening = typeof findOpening === 'function' && game.standardStart ? findOpening(game.plies.map(p => p.san)) : '';
    $('rvMeta').textContent = [opening, `${Math.ceil(game.plies.length / 2)} moves`, ending].filter(Boolean).join(' \u00b7 ');
    renderGraph();
  }

  // Win-probability graph: maple fills from the bottom with White's chances.
  const GW = 600, GH = 120;
  function renderGraph() {
    const ev = review.evals, n = ev.length - 1 || 1;
    const x = i => (i / n) * GW, y = wp => (1 - wp) * GH;
    let line = '';
    ev.forEach((e, i) => { line += (i ? ' L' : 'M') + x(i).toFixed(1) + ' ' + y(e.wp).toFixed(1); });
    const area = line + ` L${GW} ${GH} L0 ${GH} Z`;
    let dots = '';
    review.moves.forEach((m, i) => {
      if (!m.label || !['blunder', 'mistake', 'miss', 'brilliant', 'great'].includes(m.label)) return;
      dots += `<circle class="rv-gdot rv-${m.label}" cx="${x(i + 1).toFixed(1)}" cy="${y(ev[i + 1].wp).toFixed(1)}" r="4.5"/>`;
    });
    $('rvGraph').innerHTML =
      `<rect width="${GW}" height="${GH}" class="rv-gbg"/><path d="${area}" class="rv-garea"/>` +
      `<line x1="0" y1="${GH / 2}" x2="${GW}" y2="${GH / 2}" class="rv-gmid"/>` +
      `<line id="rvCursor" x1="0" y1="0" x2="0" y2="${GH}" class="rv-gcursor"/>${dots}`;
  }
  function renderGraphCursor() {
    const c = $('rvCursor'); if (!c) return;
    const n = review.evals.length - 1 || 1, xx = (ply / n) * GW;
    c.setAttribute('x1', xx); c.setAttribute('x2', xx);
  }

  function renderMoveList() {
    const ms = review.moves;
    const cell = (m) => {
      if (!m) return '<span></span>';
      const L = m.label;
      const tag = L && LABELS[L].nag ? `<span class="rv-nag rv-${L}">${LABELS[L].nag}</span>` : '';
      const dot = L ? `<span class="rv-mini rv-${L}" title="${esc(LABELS[L].name)}"></span>` : '';
      return `<button type="button" class="rv-mv" data-ply="${m.ply + 1}">${dot}${esc(m.p.san)}${tag}</button>`;
    };
    let html = '';
    const blackFirst = ms.length && ms[0].p.color === 'b';
    const firstNo = Number(game.startFen.split(' ')[5]) || 1;
    let i = 0, no = firstNo;
    if (blackFirst) { html += `<div class="row"><span class="num">${no}.</span><span class="rv-dots">\u2026</span>${cell(ms[0])}</div>`; i = 1; no++; }
    for (; i < ms.length; i += 2, no++) html += `<div class="row"><span class="num">${no}.</span>${cell(ms[i])}${cell(ms[i + 1])}</div>`;
    $('rvMoves').innerHTML = html;
  }
  function highlightMoveList() {
    document.querySelectorAll('#rvMoves .rv-mv').forEach(b => {
      const on = +b.dataset.ply === ply;
      b.classList.toggle('current', on);
      if (on) {
        const list = $('rvMoves'), top = b.offsetTop - list.offsetTop;
        if (top < list.scrollTop || top > list.scrollTop + list.clientHeight - 30) list.scrollTop = top - list.clientHeight / 2;
      }
    });
  }

  function goTo(n) {
    if (!review) return;
    if (retry) exitRetry(false);
    ply = Math.max(0, Math.min(game.plies.length, n));
    renderBoard();
    highlightMoveList();
  }

  // An annotated PGN: the labels as NAGs and the engine's move as a comment.
  function annotatedPgn() {
    const h = Object.assign({}, game.headers);
    h.White = h.White || names.w; h.Black = h.Black || names.b;
    h.Result = game.ending ? game.ending.result : (h.Result || '*');
    h.Annotator = 'rlchess.xyz Game Review';
    if (!game.standardStart) { h.SetUp = '1'; h.FEN = game.startFen; }
    const roster = ['Event', 'Site', 'Date', 'Round', 'White', 'Black', 'Result'];   // PGN's Seven Tag Roster first
    const keys = roster.filter(k => k in h).concat(Object.keys(h).filter(k => !roster.includes(k)));
    const head = keys.map(k => `[${k} "${String(h[k]).replace(/(["\\])/g, '\\$1')}"]`).join('\n');
    const parts = [];
    review.moves.forEach((m, i) => {
      const no = Number(m.p.fenBefore.split(' ')[5]);
      const prefix = m.p.color === 'w' ? no + '.\u0001' : i === 0 ? no + '...\u0001' : '';   // keeps "15. Bxd7+" on one line
      parts.push(prefix + m.p.san + (m.label ? LABELS[m.label].nag : ''));
      if (m.label && ERRORS.includes(m.label) && m.best) parts.push(`{${LABELS[m.label].name}. Best was ${m.best.san}.}`);
    });
    parts.push(h.Result);
    const body = parts.join(' ').replace(/(.{1,78})(\s|$)/g, '$1\n').trim().replace(/\u0001/g, ' ');
    return head + '\n\n' + body + '\n';
  }

  // ------------------------------- retry -------------------------------
  // Grade any move in a reviewed position the way the review graded the game
  // move: against the deeper re-check if this position had one, else the
  // first pass. Good or better counts as finding it.
  const OK = ['best', 'excellent', 'good'];
  function judge(m, uci) {
    const deep = m.deepList && m.deepList.find(r => r.uci === uci);
    const list = deep ? m.deepList : m.full;
    const r = deep || (m.full || []).find(x => x.uci === uci);
    if (!r) return null;
    const loss = Math.max(0, list[0].wp - r.wp);
    const label = loss <= 1e-9 ? 'best' : loss < T.excellent ? 'excellent' : loss < T.good ? 'good'
      : loss < T.inaccuracy ? 'inaccuracy' : loss < T.mistake ? 'mistake' : 'blunder';
    return { r, loss, label };
  }
  // Stockfish scores only the top moves and the one played. Before judging any
  // other, score every legal move once, less deeply. If that fails, judge()
  // just doesn't know the move.
  function ensureFull(m) {
    if (m.full) return Promise.resolve();
    return m.filling || (m.filling = sfAnalyse(m.p.fenBefore, SF_ALL_DEPTH, 256, null)
      .then(A => { m.full = A.ranked; }, () => { m.filling = null; }));
  }
  const isFound = (m, uci) => { const j = uci !== m.p.uci && judge(m, uci); return !!(j && OK.includes(j.label)); };
  const article = w => (/^[aeiou]/i.test(w) ? 'an ' : 'a ') + w;
  const moveLabel = m => `${Math.ceil((m.ply + 1) / 2)}${m.p.color === 'w' ? '.' : '…'} ${m.p.san}`;
  // Why the engine's move is good, in plain words (used by retry and puzzles).
  function bestReason(m) {
    if (!m.best) return '';
    if (m.best.mate > 0) return `It forces mate in ${m.best.mate}.`;
    const mv = playUci(m.p.fenBefore, m.best.uci);
    if (mv && mv.captured) return `It wins the ${PIECE_NAME[mv.captured]}.`;
    if (mv && /\+$/.test(mv.san)) return 'It gives check and keeps the initiative.';
    return '';
  }
  function allowsReason(m) {
    const r = m.reply;
    if (!r) return '';
    if (r.mate > 0) return `it let ${m.opp} force mate in ${r.mate}, starting with ${r.san}`;
    if (r.captured && PIECE_VAL[r.captured] >= 3) return `it let ${m.opp} win the ${PIECE_NAME[r.captured]} with ${r.san}`;
    if (r.wp >= 0.85) return `after ${r.san}, ${m.opp} was winning`;
    return '';
  }

  let retry = null, rb = null;
  const errorsOf = c => review.moves.filter(m => ERRORS.includes(m.label) && m.best && (!c || m.p.color === c));
  const bottomColor = () => (orientation === 'white' ? 'w' : 'b');
  function practiceColor() { const c = bottomColor(); return errorsOf(c).length ? c : null; }

  function enterRetry(m, practice) {
    if (!window.Learn || !Learn.Board) return;
    if (!rb) rb = new Learn.Board($('rvRetryHost'), { onMove: mv => onRetryMove(mv) });
    retry = { m, tries: 0, hint: 0, solved: false, practice: practice != null ? practice : !!(retry && retry.practice) };
    $('rvBoardRow').hidden = true; $('rvRetryHost').hidden = false;
    rb.load(m.p.fenBefore, m.p.color);
    if (m.ply > 0) { const pp = game.plies[m.ply - 1]; rb.last = { from: pp.from, to: pp.to }; }
    rb.setLocked(false); rb.render();
    ensureFull(m);                                         // ready by the time a move is tried
    ply = m.ply + 1;                                       // highlight the game move being retried
    highlightMoveList(); renderGraphCursor();
    const r = $('rvRetryHost').getBoundingClientRect();
    if (r.top < 0 || r.bottom > innerHeight) $('rvRetryHost').scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    $('rvPly').textContent = 'Retry: ' + moveLabel(m);
    renderRetryCoach('', '');
  }
  function exitRetry(show) {
    if (!retry) return;
    const m = retry.m;
    retry = null;
    $('rvRetryHost').hidden = true; $('rvBoardRow').hidden = false;
    if (show) goTo(m.ply + 1);
  }
  function renderRetryCoach(kind, msg) {
    const m = retry.m, L = LABELS[m.label];
    const others = errorsOf(retry.practice ? practiceColor() : null).length > 1;
    const box = $('rvCoach');
    box.className = 'rv-coach rv-retry rv-' + m.label + (kind ? ' ' + kind : '');
    box.innerHTML = `<p class="rv-coach-head"><span class="rv-badge inline rv-${m.label}">${L.icon}</span>Retry ${esc(moveLabel(m))}</p>` +
      `<p class="rv-coach-text">${msg || `In the game, ${esc(m.mover)} played <strong>${esc(m.p.san)}</strong>, ${article(L.name.toLowerCase())}. Find a better move for ${m.p.color === 'w' ? 'White' : 'Black'}.`}</p>` +
      `<div class="rv-retry-actions">` +
      (retry.solved ? '' : '<button class="btn ghost" data-act="hint">Hint</button><button class="btn ghost" data-act="answer">Show answer</button>') +
      (others ? `<button class="btn${retry.solved ? ' primary' : ' ghost'}" data-act="nextmistake">Next mistake</button>` : '') +
      '<button class="btn ghost" data-act="exit">Back to review</button></div>';
  }
  async function onRetryMove(mv) {
    if (!retry || retry.solved) return;
    const mine = retry, m = retry.m, uci = mv.from + mv.to + (mv.promotion || '');
    const bestSan = esc(m.best.san), san = esc(mv.san);
    if (!judge(m, uci)) {
      rb.setLocked(true);
      await ensureFull(m);
      if (retry !== mine || retry.solved) return;          // left, or asked for the answer, meanwhile
    }
    if (isFound(m, uci)) {
      retry.solved = true;
      rb.mark(mv.to, 'good'); rb.setLocked(true);
      if (uci !== m.best.uci) rb.showArrow(m.best.uci.slice(0, 2), m.best.uci.slice(2, 4)); else rb.render();
      const j = judge(m, uci);
      renderRetryCoach('good', uci === m.best.uci
        ? `<strong>${san}</strong> is the engine’s move. ${esc(bestReason(m))}`
        : `<strong>${san}</strong> works too (${LABELS[j.label].name.toLowerCase()}). The engine’s move was <strong>${bestSan}</strong>. ${esc(bestReason(m))}`);
      return;
    }
    retry.tries++;
    rb.mark(mv.to, 'bad'); rb.setLocked(true); rb.render();
    const j = judge(m, uci);
    const why = uci === m.p.uci ? `<strong>${san}</strong> is the move from the game.`
      : j ? `<strong>${san}</strong> would be ${article(LABELS[j.label].name.toLowerCase())} too.`
      : `<strong>${san}</strong> isn’t one of the engine’s top moves.`;
    renderRetryCoach('bad', why + (retry.tries >= 2 && !retry.hint ? ' Stuck? Try a hint.' : ' Try again.'));
    setTimeout(() => {
      if (!retry || retry.m !== m || retry.solved) return;
      rb.undo();
      if (m.ply > 0) { const pp = game.plies[m.ply - 1]; rb.last = { from: pp.from, to: pp.to }; }
      rb.clearMarks(); rb.setLocked(false); rb.render();
    }, 950);
  }
  function retryHint() {
    const m = retry.m;
    if (retry.hint >= 1) return retryAnswer();
    retry.hint = 1;
    const mv = playUci(m.p.fenBefore, m.best.uci);
    rb.clearMarks(); rb.mark(m.best.uci.slice(0, 2), 'hintsq'); rb.render();
    renderRetryCoach('', `Look at your ${PIECE_NAME[mv.piece]} on ${m.best.uci.slice(0, 2)}.` +
      (mv.captured ? ' The best move is a capture.' : /\+$/.test(mv.san) ? ' The best move gives check.' : ''));
  }
  function retryAnswer() {
    const m = retry.m;
    retry.solved = true;
    rb.load(m.p.fenBefore, m.p.color);
    rb.play(m.best.uci);
    rb.showArrow(m.best.uci.slice(0, 2), m.best.uci.slice(2, 4));
    rb.setLocked(true);
    const allows = allowsReason(m);
    renderRetryCoach('', `The engine’s move was <strong>${esc(m.best.san)}</strong>. ${esc(bestReason(m))}` +
      (allows ? ` In the game, ${esc(m.p.san)} went wrong because ${esc(allows)}.` : ''));
  }
  function nextMistake() {
    const list = errorsOf(retry && retry.practice ? practiceColor() : null);
    if (!list.length) return exitRetry(true);
    const i = retry ? list.indexOf(retry.m) : -1;
    enterRetry(list[(i + 1) % list.length]);
  }

  // ------------------------------- saving puzzles -------------------------------
  // One-move puzzles in the Puzzles tab's own format (static/learn/puzzles.json),
  // kept in this browser. learn.js lists them under "From your games".
  const MINE_KEY = 'rlchess.mypuzzles.v1';
  function loadMine() { try { return JSON.parse(localStorage.getItem(MINE_KEY) || '[]') || []; } catch (e) { return []; } }
  function hashId(str) { let h = 5381; for (let i = 0; i < str.length; i++) h = ((h << 5) + h + str.charCodeAt(i)) >>> 0; return 'my-' + h.toString(36); }
  function toPuzzle(m) {
    const best = m.best.uci;
    const good = (m.full || []).map(r => r.uci).filter(u => u !== best && isFound(m, u));
    const mv = playUci(m.p.fenBefore, best);
    const side = m.p.color === 'w' ? 'White' : 'Black', L = LABELS[m.label].name.toLowerCase();
    const allows = allowsReason(m);
    const prev = m.ply > 0 ? game.plies[m.ply - 1] : null;
    const date = (game.headers.Date || '').replace(/\?+/g, '').replace(/\.+$/, '');
    return {
      id: hashId(m.p.fenBefore + best), level: 'yours', mine: true, themes: [LABELS[m.label].name],
      fen: m.p.fenBefore, line: [best], accept: good.length ? { 0: good } : undefined,
      last: prev ? { from: prev.from, to: prev.to } : undefined,
      prompt: `${side} to move. In your game, ${m.p.san} was ${article(L)}. Find a better move.`,
      hints: [[`Look at the ${PIECE_NAME[mv.piece]} on ${best.slice(0, 2)}.` +
        (mv.captured ? ' The answer is a capture.' : /\+$/.test(mv.san) ? ' The answer gives check.' : '')]],
      wrong: { [m.p.uci]: `That's the move from your game, ${article(L)}.` },
      wrongDefault: 'That isn’t one of the good moves here. Try again.',
      explain: [`${m.best.san} was the engine's move.`, bestReason(m), allows ? `In the game, ${m.p.san} went wrong because ${allows}.` : '']
        .filter(Boolean).join(' '),
      source: `${names.w} vs ${names.b}${date ? ', ' + date : ''}, move ${moveLabel(m)}`,
      added: Date.now(),
    };
  }
  function puzzleCandidates() {
    const c = bottomColor();
    return review.moves.filter(m => ['mistake', 'miss', 'blunder'].includes(m.label) && m.best && m.p.color === c);
  }
  async function saveMistakes() {
    const list = puzzleCandidates(), from = review;
    if (!list.length) return;
    if (list.some(m => !m.full)) {                         // a puzzle accepts every good move, so score them all
      $('rvSave').disabled = true;
      $('rvSaved').textContent = 'Checking for other good answers…';
      await Promise.all(list.map(ensureFull));
      $('rvSave').disabled = false;
      if (review !== from) return;
    }
    const mine = loadMine(), have = new Set(mine.map(p => p.id));
    let added = 0;
    list.forEach(m => { const pz = toPuzzle(m); if (!have.has(pz.id)) { mine.push(pz); have.add(pz.id); added++; } });
    try { localStorage.setItem(MINE_KEY, JSON.stringify(mine)); }
    catch (e) { $('rvSaved').textContent = 'Your browser didn’t allow saving (private browsing?).'; return; }
    if (window.Learn && Learn.syncMine) Learn.syncMine();
    $('rvSaved').innerHTML = (added ? `Saved ${added} puzzle${added > 1 ? 's' : ''}. ` : 'These are already saved. ') +
      '<a class="text-link" href="#puzzles" id="rvOpenMine">Open your puzzles</a>';
    $('rvOpenMine').addEventListener('click', () => { if (window.Learn && Learn.syncMine) Learn.syncMine(true); });
  }
  function updateTools() {
    const pc = practiceColor(), n = errorsOf(pc).length;
    $('rvPractice').hidden = !n;
    $('rvPractice').textContent = pc ? `Practise ${names[pc]}'s mistakes (${n})` : `Practise mistakes (${n})`;
    const k = puzzleCandidates().length, c = bottomColor();
    $('rvSave').hidden = !k;
    $('rvSave').textContent = `Save ${names[c]}'s mistakes as puzzles (${k})`;
  }

  // ------------------------------- wiring -------------------------------
  $('rvGo').onclick = () => start($('rvText').value);
  $('rvSample').onclick = () => { $('rvText').value = SAMPLE; start(SAMPLE); };
  $('rvCancel').onclick = cancel;
  $('rvNew').onclick = () => { cancel(); showStage('input'); $('rvText').focus(); };
  $('rvFlip').onclick = () => {
    orientation = orientation === 'white' ? 'black' : 'white';
    if (retry) exitRetry(false);
    renderBoard(); updateTools();
  };
  $('rvPractice').onclick = () => { const l = errorsOf(practiceColor()); if (l.length) enterRetry(l[0], true); };
  $('rvSave').onclick = saveMistakes;
  $('rvCoach').addEventListener('click', e => {
    const b = e.target.closest('[data-act]'); if (!b) return;
    const act = b.dataset.act;
    if (act === 'retry') { const m = review.moves[ply - 1]; if (m) enterRetry(m, false); }
    else if (act === 'leftbook') goTo(review.lesson.ply + 1);
    else if (!retry) return;
    else if (act === 'hint') retryHint();
    else if (act === 'answer') retryAnswer();
    else if (act === 'nextmistake') nextMistake();
    else if (act === 'exit') exitRetry(true);
  });
  $('rvFirst').onclick = () => goTo(0);
  $('rvPrev').onclick = () => goTo(ply - 1);
  $('rvNext').onclick = () => goTo(ply + 1);
  $('rvLast').onclick = () => goTo(game.plies.length);
  $('rvMoves').onclick = e => { const b = e.target.closest('.rv-mv'); if (b) goTo(+b.dataset.ply); };
  $('rvGraph').onclick = e => {
    const r = $('rvGraph').getBoundingClientRect();
    goTo(Math.round(((e.clientX - r.left) / r.width) * (review.evals.length - 1)));
  };

  // ---------------------------- your games ----------------------------
  // Each reviewed game you played is kept in this browser (newest first, at most
  // 60) as a short record: your accuracy and errors by phase, the result and the
  // opening. The Review page shows the trends across them when it is empty.
  const GAMES_KEY = 'rlchess.games.v1', ME_KEY = 'rlchess.me.v1';
  const readGames = () => { try { const a = JSON.parse(localStorage.getItem(GAMES_KEY) || '[]'); return Array.isArray(a) ? a : []; } catch (e) { return []; } };
  const writeGames = (a) => { try { localStorage.setItem(GAMES_KEY, JSON.stringify(a.slice(0, 60))); } catch (e) { /* private mode */ } };
  const readMe = () => { try { return localStorage.getItem(ME_KEY) || ''; } catch (e) { return ''; } };
  const SIDE = { w: 'White', b: 'Black' };
  function gameKey(g) {
    let h = 0;
    for (const ch of g.startFen + g.plies.map(p => p.uci).join('')) h = (Math.imul(h, 31) + ch.charCodeAt(0)) | 0;
    return 'g' + (h >>> 0).toString(36) + g.plies.length;
  }
  function guessSide() {
    if (names.w === 'You') return 'w';
    if (names.b === 'You') return 'b';
    const me = readMe();
    return me && names.w === me ? 'w' : me && names.b === me ? 'b' : null;
  }
  function recordFor(side) {
    const res = (game.ending && game.ending.result) || game.headers.Result;
    const result = res === '1/2-1/2' ? 'draw' : res === '1-0' ? (side === 'w' ? 'win' : 'loss') : res === '0-1' ? (side === 'b' ? 'win' : 'loss') : null;
    const L = review.lesson;
    const name = L ? L.lesson.title : (game.standardStart && typeof findOpening === 'function' ? findOpening(game.plies.map(p => p.san)) : '');
    // "left" only counts when you were the one who left the lesson's line.
    const yours = L && L.status === 'left' && (game.plies[L.ply] || {}).color === side;
    const opening = name ? { name, lesson: L ? L.lesson.id : null, status: L ? (L.status === 'left' && !yours ? 'opponent-left' : L.status) : null, ply: L ? L.ply : null } : null;
    const moves = review.moves.filter(m => m.p.color === side && m.label && m.label !== 'forced')
      .map(m => ({ label: m.label, accuracy: m.accuracy, phase: Core.phaseOf(m.p.fenBefore, m.ply) }));
    return Core.gameRecord({ id: gameKey(game), at: Date.now(), side, result, moves, opening });
  }
  let rememberedNow = null;   // the name this game's save remembered, so undo can forget it
  function saveGame(side) {
    writeGames([recordFor(side)].concat(readGames().filter(r => r.id !== gameKey(game))));
    rememberedNow = null;
    const nm = names[side];
    if (nm && !/^(White|Black|You|Engine)$/.test(nm) && readMe() !== nm) { try { localStorage.setItem(ME_KEY, nm); rememberedNow = nm; } catch (e) { /* ok */ } }
  }
  function forgetGame() {
    writeGames(readGames().filter(r => r.id !== gameKey(game)));
    if (rememberedNow && readMe() === rememberedNow) { try { localStorage.removeItem(ME_KEY); } catch (e) { /* ok */ } }
    rememberedNow = null;
  }
  function trackGame() {
    const box = $('rvTrack');
    if (!box) return;
    const side = guessSide();
    const ask = () => {
      box.innerHTML = `<p>Was this your game? Add it to <strong>Your games</strong> to see your weak spots across games.</p>
        <div class="rv-mine-actions"><button class="btn ghost" data-side="w">I was White</button><button class="btn ghost" data-side="b">I was Black</button></div>`;
    };
    const saved = (sd) => {
      box.innerHTML = `<p>Added to <strong>Your games</strong> as ${SIDE[sd]}. <button type="button" class="text-link" data-undo>Not your game?</button></p>`;
    };
    box.onclick = e => {
      const b = e.target.closest('[data-side]');
      if (b) { saveGame(b.dataset.side); saved(b.dataset.side); return; }
      if (e.target.closest('[data-undo]')) { forgetGame(); ask(); }
    };
    if (side) { saveGame(side); saved(side); } else if (readGames().some(r => r.id === gameKey(game))) saved(readGames().find(r => r.id === gameKey(game)).side); else ask();
  }

  function renderInsights() {
    const box = $('rvInsights');
    if (!box) return;
    const recs = readGames();
    if (!recs.length) { box.hidden = true; return; }
    const I = Core.insights(recs);
    const pct = x => (x == null ? '\u2013' : x.toFixed(1));
    const num = x => (x == null ? '\u2013' : x.toFixed(1));
    const NAMES = { opening: 'Opening', middlegame: 'Middlegame', endgame: 'Endgame' };
    const spark = (() => {
      const v = I.recent.filter(x => x != null);
      if (v.length < 2) return '';
      const W = 120, H = 32, lo = Math.min(...v, 50), hi = Math.max(...v, 100);
      const pts = v.map((a, i) => `${(i * W / (v.length - 1)).toFixed(1)},${(H - (a - lo) / (hi - lo || 1) * H).toFixed(1)}`).join(' ');
      return `<svg class="rv-spark" viewBox="-2 -2 ${W + 4} ${H + 4}" aria-label="Accuracy in your last ${v.length} games, oldest first"><polyline points="${pts}"/></svg>`;
    })();
    const rows = ['opening', 'middlegame', 'endgame'].map(ph => {
      const P = I.phases[ph];
      return `<tr${ph === I.weakest ? ' class="rv-weak"' : ''}><td>${NAMES[ph]}${ph === I.weakest ? ' <span class="rv-weak-tag">weakest</span>' : ''}</td><td class="num">${P.moves}</td><td class="num">${pct(P.accuracy)}</td><td class="num">${num(P.errorsPer10)}</td><td class="num">${num(P.blundersPer10)}</td></tr>`;
    }).join('');
    const W = I.weakest ? I.phases[I.weakest] : null;
    const blunderHeavy = W && W.counts.blunder * 3 > (W.counts.inaccuracy + 2 * (W.counts.mistake + W.counts.miss) + 3 * W.counts.blunder) / 2;
    const worstOpening = I.openings.filter(o => o.lesson && o.accuracy != null).sort((a, b) => a.accuracy - b.accuracy)[0];
    const ADVICE = {
      opening: `You give away the most in the <strong>opening</strong>. Play your lines from memory in <a href="#learn/practice">opening practice</a>, and see where your games leave them in the <a href="#learn/explorer">opening explorer</a>${worstOpening ? `. Start with <a href="#learn/lessons/${worstOpening.lesson}">${esc(worstOpening.name)}</a>` : ''}.`,
      middlegame: 'You give away the most in the <strong>middlegame</strong>, where tactics decide most games. The <a href="#learn/lessons/forks">tactics lessons</a> and <a href="#puzzles">puzzles</a> train exactly that.',
      endgame: 'You give away the most in the <strong>endgame</strong>. The <a href="#learn/lessons/endgame-principles">endgame lessons</a> cover the positions that come up most, from king-and-pawn endings to rook endings.',
    };
    const advice = I.weakest ? `<p class="rv-advice">${ADVICE[I.weakest]}${blunderHeavy ? ' Most of it is outright blunders: before each move, check what your opponent\u2019s last move attacks, and whether the piece you move will be safe.' : ''}</p>`
      : `<p class="rv-advice">Review a few more of your games${I.games < 3 ? '' : ' with longer middlegames and endgames'} and this will point at your weakest phase.</p>`;
    const ops = I.openings.slice(0, 6).map(o => `<tr><td>${o.lesson ? `<a href="#learn/lessons/${o.lesson}">${esc(o.name)}</a>` : esc(o.name)}</td><td class="num">${o.games}</td><td class="num">${pct(o.accuracy)}</td><td>${o.left ? `move ${o.leftAtMove}${o.games > 1 ? ` (${o.left} of ${o.games})` : ''}` : o.lesson ? 'kept to it' : '\u2013'}</td></tr>`).join('');
    const R = I.results;
    box.hidden = false;
    box.innerHTML = `
      <h2 class="label">Your games</h2>
      <dl class="lv-stats rv-istats">
        <div><dt>Games reviewed</dt><dd>${I.games}<span>${R.win + R.loss + R.draw ? ` ${R.win}W ${R.draw}D ${R.loss}L` : ''}</span></dd></div>
        <div><dt>Average accuracy</dt><dd>${pct(I.accuracy)}</dd></div>
        <div><dt>Last ${Math.min(10, I.games)} games</dt><dd>${spark || '<span>review more games</span>'}</dd></div>
        <div><dt>Weakest phase</dt><dd>${I.weakest ? NAMES[I.weakest] : '\u2013'}</dd></div>
      </dl>
      ${advice}
      <table class="data-table rv-phases"><thead><tr><th>Phase</th><th class="num">Moves</th><th class="num">Accuracy</th><th class="num" title="Errors per 10 moves">Errors /10</th><th class="num" title="Blunders per 10 moves">Blunders /10</th></tr></thead><tbody>${rows}</tbody></table>
      ${ops ? `<table class="data-table rv-openings"><thead><tr><th>Opening</th><th class="num">Games</th><th class="num">Accuracy</th><th>Left the lesson</th></tr></thead><tbody>${ops}</tbody></table>` : ''}
      <p class="fine">Kept in this browser only. Errors are inaccuracies, mistakes, misses and blunders. <button type="button" class="text-link" id="rvForget">Clear your games</button></p>`;
    $('rvForget').onclick = () => { if (confirm('Clear all your reviewed games from this browser?')) { writeGames([]); renderInsights(); } };
  }
  renderInsights();

  // The whole game goes to the Analysis tab, at the move on the board now.
  $('rvAnalyse').onclick = () => {
    if (!game || !window.Analysis) return;
    window.Analysis.open(game.plies[0].fenBefore, game.plies.map(p => p.uci), ply);
  };
  $('rvCopy').onclick = async () => {
    try { await navigator.clipboard.writeText(annotatedPgn()); $('rvCopy').textContent = 'Copied'; }
    catch (e) { $('rvCopy').textContent = 'Copy blocked'; }
    setTimeout(() => { $('rvCopy').textContent = 'Copy annotated PGN'; }, 1600);
  };
  $('rvText').addEventListener('keydown', e => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); start($('rvText').value); }
  });
  document.addEventListener('keydown', e => {
    if (!section.classList.contains('active') || $('rvResult').hidden || retry) return;
    const tag = (e.target.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'select' || tag === 'textarea') return;
    if (e.key === 'ArrowLeft') goTo(ply - 1);
    else if (e.key === 'ArrowRight') goTo(ply + 1);
    else if (e.key === 'Home') goTo(0);
    else if (e.key === 'End') goTo(game.plies.length);
    else if (e.key.toLowerCase() === 'f') $('rvFlip').click();
    else return;
    e.preventDefault();
  });

  root.Review = { start, core: Core, _parse: parseGame, _annotated: () => (review ? annotatedPgn() : ''),
    _retry: i => enterRetry(review.moves[i], false), _save: saveMistakes, _found: (i, uci) => isFound(review.moves[i], uci) };
})(typeof window !== 'undefined' ? window : globalThis);
