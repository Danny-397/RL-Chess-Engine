// =============================================================================
// Analysis: a free board with Stockfish, and a position editor (#analysis).
//
// Play moves for both sides, step back and forth through them, and see what
// Stockfish (static/sf.js, running in this browser) thinks of the position:
// its three best lines, an evaluation bar and the best move as an arrow. Paste
// a FEN or a PGN to start from it, or set up any position in the editor.
//
// Built on the Learn tab's board (Learn.Board in static/learn.js), so moving
// pieces, promotion and sounds work exactly as there. Routes:
//   #analysis                 the starting position (or the last one you had)
//   #analysis/<fen>           a position, with spaces written as "_"
// AnalysisCore (pure, no DOM) is tested under Node in tests/analysis_core.test.js.
// =============================================================================
const AnalysisCore = (() => {
  const FILES = 'abcdefgh';
  const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

  // A FEN in the URL: spaces become "_" so it survives as one route segment.
  const toHash = (fen) => fen.trim().replace(/\s+/g, '_');
  const fromHash = (s) => decodeURIComponent(s || '').replace(/_/g, ' ').trim();

  // Board placement <-> {square: 'wP' | 'bK' | ...}
  function parsePlacement(placement) {
    const out = {}, rows = placement.split('/');
    if (rows.length !== 8) return null;
    for (let r = 0; r < 8; r++) {
      let f = 0;
      for (const ch of rows[r]) {
        if (/[1-8]/.test(ch)) { f += +ch; continue; }
        if (!/[pnbrqkPNBRQK]/.test(ch) || f > 7) return null;
        out[FILES[f] + (8 - r)] = (ch === ch.toUpperCase() ? 'w' : 'b') + ch.toUpperCase();
        f += 1;
      }
      if (f !== 8) return null;
    }
    return out;
  }
  function placementOf(pieces) {
    let rows = [];
    for (let r = 8; r >= 1; r--) {
      let row = '', empty = 0;
      for (const f of FILES) {
        const p = pieces[f + r];
        if (!p) { empty += 1; continue; }
        if (empty) { row += empty; empty = 0; }
        row += p[0] === 'w' ? p[1] : p[1].toLowerCase();
      }
      rows.push(row + (empty || ''));
    }
    return rows.join('/');
  }
  // Castling rights the pieces still allow: king and rook on their starting squares.
  function possibleCastling(pieces) {
    let s = '';
    if (pieces.e1 === 'wK' && pieces.h1 === 'wR') s += 'K';
    if (pieces.e1 === 'wK' && pieces.a1 === 'wR') s += 'Q';
    if (pieces.e8 === 'bK' && pieces.h8 === 'bR') s += 'k';
    if (pieces.e8 === 'bK' && pieces.a8 === 'bR') s += 'q';
    return s;
  }
  function buildFen(pieces, turn, castling) {
    const ok = possibleCastling(pieces);
    const c = [...(castling || '')].filter(x => ok.includes(x)).join('');
    return `${placementOf(pieces)} ${turn} ${c || '-'} - 0 1`;
  }
  // Problems that stop a set-up position from being played or analysed. `inCheck(fen)`
  // says whether the side to move in that FEN is in check (chess.js does it in the page).
  function problems(pieces, turn, inCheck) {
    const out = [];
    const count = (p) => Object.values(pieces).filter(x => x === p).length;
    if (count('wK') !== 1) out.push(count('wK') ? 'There can only be one white king.' : 'Place a white king.');
    if (count('bK') !== 1) out.push(count('bK') ? 'There can only be one black king.' : 'Place a black king.');
    if (Object.entries(pieces).some(([sq, p]) => p[1] === 'P' && /[18]$/.test(sq))) out.push('Pawns can’t stand on the first or last rank.');
    if (count('wP') > 8 || count('bP') > 8) out.push('A side can have at most eight pawns.');
    if (!out.length && inCheck) {
      const other = turn === 'w' ? 'b' : 'w';
      if (inCheck(`${placementOf(pieces)} ${other} - - 0 1`)) out.push(`${other === 'w' ? 'White' : 'Black'} is in check, but it’s ${turn === 'w' ? 'White' : 'Black'}’s move. Change the side to move.`);
    }
    return out;
  }
  // An engine score (from the side to move) as White sees it, for the bar and the labels.
  function whiteScore(row, turn) {
    const s = turn === 'w' ? 1 : -1;
    return row.mate != null ? { mate: row.mate * s, cp: null } : { mate: null, cp: row.cp * s };
  }
  function label(score) {
    if (score.mate != null) return (score.mate > 0 ? '+' : '−') + 'M' + Math.abs(score.mate);
    const p = score.cp / 100;
    return (p > 0 ? '+' : p < 0 ? '−' : '') + Math.abs(p).toFixed(2);
  }
  // White's share of the bar, 0..1: the same win-probability curve as Game Review.
  function barShare(score) {
    if (score.mate != null) return score.mate > 0 ? 1 : 0;
    return 1 / (1 + Math.exp(-0.00368208 * score.cp));
  }
  // The moves in a PGN or move list: headers, comments, variations, move numbers,
  // results and !/? marks are dropped, and castling written with zeros becomes O-O.
  function moveTokens(text) {
    let clean = text.replace(/\[[^\]]*\]/g, ' ').replace(/\{[^}]*\}/g, ' ').replace(/;[^\n]*/g, ' '), prev;
    do { prev = clean; clean = clean.replace(/\([^()]*\)/g, ' '); } while (clean !== prev);
    return clean.replace(/\$\d+/g, ' ').split(/\s+/).map(t => t.replace(/^\d+\.(\.\.)?/, '').replace(/[!?]+$/, ''))
      .filter(t => t && !/^(1-0|0-1|1\/2-1\/2|\*)$/.test(t) && !/^\d+\.*$/.test(t))
      .map(t => t.replace(/^0-0-0/, 'O-O-O').replace(/^0-0/, 'O-O'));
  }
  return { START, toHash, fromHash, parsePlacement, placementOf, possibleCastling, buildFen, problems, whiteScore, label, barShare, moveTokens };
})();
if (typeof module !== 'undefined' && module.exports) module.exports = AnalysisCore;

(() => {
  if (typeof document === 'undefined') return;
  const host = document.getElementById('analysisView');
  if (!host) return;
  const C = AnalysisCore;
  const esc = (s) => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const art = (c, t) => (typeof pieceSrc === 'function' ? pieceSrc(c, t) : `static/pieces/${c}${t}.svg`);
  const NAMES = { P: 'pawn', N: 'knight', B: 'bishop', R: 'rook', Q: 'queen', K: 'king' };
  const SAVE = 'rlchess.analysis.v1';

  // ---- state: a start position and a single line of moves from it ----
  const S = { start: C.START, moves: [], at: 0, orient: 'w', engine: true, editing: false };
  // moves[i] = { san, uci, from, to, fen } ; at = how many moves are on the board
  let board = null, built = false, pool = null, token = 0, sfFailed = false;
  const fenAt = (k) => (k ? S.moves[k - 1].fen : S.start);
  const current = () => fenAt(S.at);
  const save = () => { try { sessionStorage.setItem(SAVE, JSON.stringify({ start: S.start, moves: S.moves.map(m => m.uci), at: S.at, orient: S.orient })); } catch (e) { /* ok */ } };

  function setStart(fen, ucis) {
    const g = new Chess();
    if (!g.load(fen)) return false;
    S.start = g.fen(); S.moves = [];
    (ucis || []).every(u => {
      const mv = g.move({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] });
      if (mv) S.moves.push({ san: mv.san, uci: u, from: mv.from, to: mv.to, fen: g.fen() });
      return !!mv;
    });
    S.at = S.moves.length;
    return true;
  }

  // ---- layout ----
  function build() {
    built = true;
    host.innerHTML = `
      <div class="lesson an">
        <div class="lesson-board an-board">
          <div class="an-evalbar" aria-hidden="true"><div class="an-evalfill"></div></div>
          <div class="lb-host"></div>
        </div>
        <div class="lesson-work an-work">
          <div class="an-mode-analyse">
            <div class="an-engine">
              <div class="an-engine-head">
                <p class="an-score" aria-live="polite">–</p>
                <p class="an-depth"></p>
                <button type="button" class="btn ghost an-toggle" aria-pressed="true">Stockfish on</button>
              </div>
              <ol class="an-lines" aria-label="Engine lines"></ol>
            </div>
            <div class="an-nav ex-controls">
              <button class="btn ghost" data-act="first" aria-label="First move">⏮</button>
              <button class="btn ghost" data-act="prev" aria-label="Previous move">◀</button>
              <button class="btn ghost" data-act="next" aria-label="Next move">▶</button>
              <button class="btn ghost" data-act="last" aria-label="Last move">⏭</button>
            </div>
            <ol class="op-moves an-moves" aria-label="Moves"></ol>
            <div class="an-tools">
              <button class="btn ghost" data-act="flip">Flip board</button>
              <button class="btn ghost" data-act="edit">Set up a position</button>
              <button class="btn ghost" data-act="reset">Starting position</button>
              <button class="btn ghost" data-act="copy">Copy FEN</button>
            </div>
            <form class="an-load">
              <label class="label" for="anInput">Load a position or game</label>
              <textarea id="anInput" rows="3" spellcheck="false" placeholder="Paste a FEN, or a PGN or move list such as 1.e4 e5 2.Nf3"></textarea>
              <div class="an-load-row"><button class="btn" type="submit">Load</button><p class="an-msg" aria-live="polite"></p></div>
            </form>
            <p class="an-fen"><span class="label">FEN</span> <code></code></p>
          </div>
          <div class="an-mode-edit" hidden>
            <p class="lesson-body">Pick a piece, then click squares to place it. Right-click a square, or use the eraser, to clear it.</p>
            <div class="an-palette" role="radiogroup" aria-label="Piece to place"></div>
            <div class="an-edit-opts">
              <div class="pz-filter"><span class="label">Side to move</span>
                <div class="opp-switch an-turn" role="radiogroup" aria-label="Side to move">
                  <button type="button" role="radio" data-turn="w">White</button><button type="button" role="radio" data-turn="b">Black</button>
                </div>
              </div>
              <div class="pz-filter"><span class="label">Castling</span>
                <div class="an-castle">
                  ${[['K', 'White O-O'], ['Q', 'White O-O-O'], ['k', 'Black O-O'], ['q', 'Black O-O-O']].map(([c, t]) =>
                    `<label><input type="checkbox" data-castle="${c}"> ${t}</label>`).join('')}
                </div>
              </div>
            </div>
            <div class="an-tools">
              <button class="btn ghost" data-ed="start">Starting position</button>
              <button class="btn ghost" data-ed="clear">Clear board</button>
              <button class="btn ghost" data-ed="flip">Flip board</button>
            </div>
            <p class="an-msg an-edit-msg" aria-live="polite"></p>
            <div class="ex-next">
              <button class="btn primary" data-ed="done">Analyse this position</button>
              <button class="btn" data-ed="cancel">Cancel</button>
            </div>
          </div>
        </div>
      </div>`;
    const $ = (s) => host.querySelector(s);
    board = new Learn.Board($('.lb-host'), { onMove });
    // Analyse mode: buttons, the move list, the engine lines, loading.
    host.querySelector('.an-mode-analyse').addEventListener('click', e => {
      const a = e.target.closest('[data-act]'), m = e.target.closest('[data-ply]'), ln = e.target.closest('[data-line]');
      if (a) ({ first: () => go(0), prev: () => go(S.at - 1), next: () => go(S.at + 1), last: () => go(S.moves.length),
        flip, edit: startEdit, reset: () => { setStart(C.START); go(0, true); }, copy })[a.dataset.act]();
      else if (m) go(+m.dataset.ply);
      else if (ln) playUci(ln.dataset.line);
    });
    $('.an-toggle').addEventListener('click', () => {
      S.engine = !S.engine;
      $('.an-toggle').setAttribute('aria-pressed', String(S.engine));
      $('.an-toggle').textContent = S.engine ? 'Stockfish on' : 'Stockfish off';
      if (S.engine) analyse(); else { token += 1; if (pool) pool.stop(); showLines(null); }
    });
    $('.an-load').addEventListener('submit', e => { e.preventDefault(); load($('#anInput').value); });
    document.addEventListener('keydown', e => {
      if (!document.getElementById('analysis').classList.contains('active') || S.editing) return;
      if (e.altKey || e.ctrlKey || e.metaKey || /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName)) return;
      const k = { ArrowLeft: S.at - 1, ArrowRight: S.at + 1, Home: 0, End: S.moves.length }[e.key];
      if (k === undefined) return;
      e.preventDefault(); go(k);
    });
    buildEditor();
  }

  // ---- moving through the game ----
  function go(k, fresh) {
    k = Math.max(0, Math.min(S.moves.length, k));
    if (k === S.at && !fresh) return;
    S.at = k;
    board.load(current(), S.orient);
    const m = S.moves[k - 1];
    if (m) { board.last = { from: m.from, to: m.to }; board.render(); }
    board.setLocked(false);
    refresh();
  }
  function onMove(mv) {                     // a move made on the board: it replaces whatever came after
    S.moves = S.moves.slice(0, S.at);
    S.moves.push({ san: mv.san, uci: mv.from + mv.to + (mv.promotion || ''), from: mv.from, to: mv.to, fen: board.game.fen() });
    S.at = S.moves.length;
    refresh();
  }
  function playUci(uci) {
    if (S.editing) return;
    const mv = board.play(uci);
    if (mv) onMove(mv);
  }
  function flip() { S.orient = S.orient === 'w' ? 'b' : 'w'; board.orientation = S.orient === 'w' ? 'white' : 'black'; board.render(); save(); }
  function copy() {
    const fen = current(), msg = host.querySelector('.an-msg');
    const done = () => { msg.textContent = 'FEN copied.'; };
    if (navigator.clipboard) navigator.clipboard.writeText(fen).then(done, () => { msg.textContent = fen; });
    else msg.textContent = fen;
  }
  // A FEN, or a PGN / plain move list from the starting position.
  function load(text) {
    const msg = host.querySelector('.an-msg');
    text = (text || '').trim();
    if (!text) { msg.textContent = 'Paste a FEN or a list of moves first.'; return; }
    const g = new Chess();
    if (/^[pnbrqkPNBRQK1-8]+(\/[pnbrqkPNBRQK1-8]+){7}(\s|$)/.test(text)) {
      const parts = text.split(/\s+/);
      const fen = [parts[0], parts[1] || 'w', parts[2] || '-', parts[3] || '-', parts[4] || '0', parts[5] || '1'].join(' ');
      const pieces = C.parsePlacement(parts[0]);
      const bad = pieces ? C.problems(pieces, parts[1] === 'b' ? 'b' : 'w', f => { const t = new Chess(); return t.load(f) && t.in_check(); }) : ['That FEN isn’t valid.'];
      if (bad.length || !g.load(fen)) { msg.textContent = bad[0] || 'That FEN isn’t valid.'; return; }
      setStart(fen); go(0, true); msg.textContent = 'Position loaded.';
      return;
    }
    // Moves: play them in order from the starting position.
    const tokens = C.moveTokens(text);
    const ucis = [];
    for (const t of tokens) {
      const mv = g.move(t, { sloppy: true }) || (/^[a-h][1-8][a-h][1-8][qrbn]?$/.test(t) && g.move({ from: t.slice(0, 2), to: t.slice(2, 4), promotion: t[4] }));
      if (!mv) { msg.textContent = `Couldn’t read “${t}” after ${ucis.length} moves.${ucis.length ? ' Loaded the moves before it.' : ''}`; break; }
      ucis.push(mv.from + mv.to + (mv.promotion || ''));
    }
    if (!ucis.length) return;
    setStart(C.START, ucis); go(S.moves.length, true);
    if (ucis.length === tokens.length) msg.textContent = `Loaded ${ucis.length} moves.`;
  }

  // ---- what's on screen ----
  function refresh() {
    const $ = (s) => host.querySelector(s);
    let html = '';
    const startTurn = S.start.split(' ')[1], startNo = +S.start.split(' ')[5] || 1;
    S.moves.forEach((m, i) => {
      const ply = i + (startTurn === 'b' ? 1 : 0), no = startNo + (ply >> 1);
      if (ply % 2 === 0 || i === 0) html += `${i ? '</li>' : ''}<li><span class="op-n">${no}.${ply % 2 ? '..' : ''}</span>`;
      html += `<button type="button" data-ply="${i + 1}"${i + 1 === S.at ? ' class="cur" aria-current="true"' : ''}>${esc(m.san)}</button>`;
    });
    $('.an-moves').innerHTML = html ? html + '</li>' : '<li class="an-empty">Make a move on the board, or load a game below.</li>';
    $('[data-act=first]').disabled = $('[data-act=prev]').disabled = S.at === 0;
    $('[data-act=next]').disabled = $('[data-act=last]').disabled = S.at === S.moves.length;
    $('.an-fen code').textContent = current();
    const cur = $('.an-moves .cur'); if (cur && cur.scrollIntoView && cur.offsetParent) cur.scrollIntoView({ block: 'nearest' });
    save();
    analyse();
  }
  function setBar(score) {
    const fill = host.querySelector('.an-evalfill');
    fill.style.height = (score ? C.barShare(score) * 100 : 50) + '%';
    host.querySelector('.an-evalbar').classList.toggle('flipped', S.orient === 'b');
  }
  function showLines(rows, depth, turn) {
    const $ = (s) => host.querySelector(s);
    const g = new Chess(current());
    if (g.game_over()) {
      const txt = g.in_checkmate() ? `Checkmate. ${g.turn() === 'w' ? 'Black' : 'White'} wins.` : g.in_stalemate() ? 'Stalemate: a draw.' : 'Draw.';
      $('.an-score').textContent = g.in_checkmate() ? (g.turn() === 'w' ? '0–1' : '1–0') : '½–½';
      $('.an-depth').textContent = ''; $('.an-lines').innerHTML = `<li class="an-note">${txt}</li>`;
      setBar(g.in_checkmate() ? { mate: g.turn() === 'w' ? -1 : 1, cp: null } : { cp: 0, mate: null });
      board.clearMarks(); board.render(); return;
    }
    if (!rows) {
      $('.an-score').textContent = S.engine ? '…' : '–';
      $('.an-depth').textContent = !S.engine ? '' : sfFailed ? '' : 'Starting Stockfish…';
      $('.an-lines').innerHTML = sfFailed ? '<li class="an-note">Stockfish couldn’t start in this browser, so there is no evaluation. You can still play through moves and set up positions.</li>' : '';
      if (!S.engine) setBar(null);
      return;
    }
    const best = C.whiteScore(rows[0], turn);
    $('.an-score').textContent = C.label(best);
    $('.an-depth').textContent = `Depth ${depth}`;
    setBar(best);
    $('.an-lines').innerHTML = rows.map(r => {
      const sc = C.whiteScore(r, turn), t = new Chess(current()), words = [];
      let first = '';
      for (const u of (r.pv || [r.uci]).slice(0, 10)) {
        const no = +t.fen().split(' ')[5], white = t.turn() === 'w';
        const mv = t.move({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] });
        if (!mv) break;
        if (!first) first = mv.san;
        words.push((white ? `${no}. ` : words.length ? '' : `${no}... `) + mv.san);
      }
      return `<li><button type="button" data-line="${esc(r.uci)}" title="Play ${esc(first)}"><span class="an-ls">${C.label(sc)}</span><span class="an-lm">${words.map(esc).join(' ')}</span></button></li>`;
    }).join('');
    const u = rows[0].uci;
    board.arrowMove = { from: u.slice(0, 2), to: u.slice(2, 4) }; board.render();
  }

  // ---- Stockfish: one search per position, shown as it deepens; a new position stops the old one ----
  async function analyse() {
    const my = ++token;
    if (pool) pool.stop();
    board.arrowMove = null; board.render();
    showLines(null);
    if (!S.engine || sfFailed || S.editing || new Chess(current()).game_over()) { if (new Chess(current()).game_over()) showLines(null); return; }
    if (!pool) {
      if (typeof StockfishPool === 'undefined') { sfFailed = true; showLines(null); return; }
      pool = new StockfishPool(1);
    }
    try { await pool.ready(); } catch (e) { sfFailed = true; if (my === token) showLines(null); return; }
    await new Promise(r => setTimeout(r, 60));          // let quick key presses through before searching
    if (my !== token) return;
    const fen = current(), turn = fen.split(' ')[1];
    try {
      const rows = await pool.search(fen, { depth: 24, multipv: 3, ms: 12000, pv: true,
        onInfo: (r, d) => { if (my === token && d >= 6) showLines(r, d, turn); } });
      if (my === token && rows.length) host.querySelector('.an-depth').textContent += ' · done';
    } catch (e) { /* stopped or closed */ }
  }

  // ---- the position editor ----
  const ED = { pieces: {}, turn: 'w', castling: '', pick: 'wP' };
  function buildEditor() {
    const pal = host.querySelector('.an-palette');
    pal.innerHTML = ['w', 'b'].map(c => `<div class="an-pal-row">${'KQRBNP'.split('').map(t =>
      `<button type="button" role="radio" data-pick="${c}${t}" aria-label="${c === 'w' ? 'White' : 'Black'} ${NAMES[t]}"><img src="${art(c, t.toLowerCase())}" alt=""></button>`).join('')}</div>`).join('') +
      '<div class="an-pal-row"><button type="button" role="radio" data-pick="x" aria-label="Eraser" class="an-eraser">Eraser</button></div>';
    pal.addEventListener('click', e => { const b = e.target.closest('[data-pick]'); if (b) { ED.pick = b.dataset.pick; drawEditor(); } });
    host.querySelector('.an-turn').addEventListener('click', e => { const b = e.target.closest('[data-turn]'); if (b) { ED.turn = b.dataset.turn; drawEditor(); } });
    host.querySelector('.an-castle').addEventListener('change', e => {
      const c = e.target.dataset.castle; if (!c) return;
      ED.castling = e.target.checked ? ED.castling + c : ED.castling.replace(c, '');
      drawEditor();
    });
    host.querySelector('.an-mode-edit').addEventListener('click', e => {
      const b = e.target.closest('[data-ed]'); if (!b) return;
      ({ start: () => editFrom(C.START), clear: () => { ED.pieces = {}; ED.castling = ''; drawEditor(); },
        flip: () => { flip(); drawEditor(); }, done: finishEdit, cancel: () => stopEdit() })[b.dataset.ed]();
    });
    // Placing pieces: the board is locked for moves while editing, so these clicks are ours.
    board.boardEl.addEventListener('pointerdown', e => {
      if (!S.editing) return;
      const cell = e.target.closest('.sq'); if (!cell) return;
      e.preventDefault();
      const sq = cell.dataset.sq, erase = e.button === 2 || ED.pick === 'x';
      if (erase || ED.pieces[sq] === ED.pick) delete ED.pieces[sq];   // clicking the same piece again clears it
      else {
        if (ED.pick[1] === 'K') Object.keys(ED.pieces).forEach(k => { if (ED.pieces[k] === ED.pick) delete ED.pieces[k]; });  // one king each: it moves
        ED.pieces[sq] = ED.pick;
      }
      drawEditor();
    });
  }
  function editFrom(fen) {
    const parts = fen.split(' ');
    ED.pieces = C.parsePlacement(parts[0]) || {}; ED.turn = parts[1] || 'w'; ED.castling = parts[2] === '-' ? '' : parts[2];
    drawEditor();
  }
  function startEdit() {
    S.editing = true; token += 1; if (pool) pool.stop();
    host.querySelector('.an-mode-analyse').hidden = true; host.querySelector('.an-mode-edit').hidden = false;
    board.clearMarks(); board.last = null; board.setLocked(true);
    setBar(null);
    editFrom(current());
  }
  function stopEdit() {
    S.editing = false;
    host.querySelector('.an-mode-analyse').hidden = false; host.querySelector('.an-mode-edit').hidden = true;
    go(S.at, true);
  }
  function edFen() { return C.buildFen(ED.pieces, ED.turn, ED.castling); }
  function drawEditor() {
    const ok = C.possibleCastling(ED.pieces);
    host.querySelectorAll('[data-castle]').forEach(i => { i.disabled = !ok.includes(i.dataset.castle); i.checked = !i.disabled && ED.castling.includes(i.dataset.castle); });
    host.querySelectorAll('[data-turn]').forEach(b => b.setAttribute('aria-checked', String(b.dataset.turn === ED.turn)));
    host.querySelectorAll('[data-pick]').forEach(b => b.setAttribute('aria-checked', String(b.dataset.pick === ED.pick)));
    // Draw through the board's own renderer: chess.js accepts any well-formed placement.
    const g = new Chess();
    g.clear();
    Object.entries(ED.pieces).forEach(([sq, p]) => g.put({ type: p[1].toLowerCase(), color: p[0] }, sq));
    board.game = g; board.last = null; board.arrowMove = null; board.render();
    host.querySelector('.an-edit-msg').textContent = '';
  }
  function finishEdit() {
    const bad = C.problems(ED.pieces, ED.turn, f => { const t = new Chess(); return t.load(f) && t.in_check(); });
    if (bad.length) { host.querySelector('.an-edit-msg').textContent = bad.join(' '); return; }
    setStart(edFen());
    stopEdit();
  }

  // ---- routing ----
  function route(sub) {
    if (!built) {
      build();
      let saved = null;
      try { saved = JSON.parse(sessionStorage.getItem(SAVE) || 'null'); } catch (e) { saved = null; }
      if (saved && setStart(saved.start, saved.moves)) { S.at = Math.min(saved.at, S.moves.length); S.orient = saved.orient || 'w'; }
    }
    const fen = C.fromHash(sub);
    if (fen && fen !== current()) {
      const pieces = C.parsePlacement(fen.split(' ')[0]);
      if (pieces && setStart(fen)) S.orient = fen.split(' ')[1] === 'b' ? 'b' : 'w';
    }
    // The position now lives in this tab's state: a reload keeps the moves played from it.
    if (sub) history.replaceState(null, '', '#analysis');
    if (S.editing) return;
    go(S.at, true);
  }
  // Open a game in the Analysis tab at a given move (the Review tab uses this).
  function open(start, ucis, at) {
    if (!built) route('');
    if (S.editing) stopEdit();
    if (!setStart(start, ucis)) return;
    S.at = Math.max(0, Math.min(S.moves.length, at == null ? S.moves.length : at));
    save();
    if (typeof showTab === 'function') showTab('analysis'); else go(S.at, true);
  }
  window.Analysis = { route, open, core: C };
  if (document.getElementById('analysis').classList.contains('active')) route(location.hash.split('/').slice(1).join('/'));
})();
