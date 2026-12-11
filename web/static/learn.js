// =============================================================================
// Learn: lessons and puzzles (rlchess.xyz/#learn).
//
// Self-contained: its own chess.js games and its own board, so nothing here can
// disturb Play or the engine. It borrows only the page's shared helpers
// (pieceSrc for the piece art, playSound / ensureAudio for the move sounds) and
// the routing in index.html, which calls Learn.route(sub) for #learn/<sub>.
//
// Content lives in static/learn/lessons.json and static/learn/puzzles.json and
// is fetched the first time Learn opens. tools/check_learn_content.py (and
// tests/test_learn_content.py) check every FEN and every solution line.
//
// An exercise (a lesson step or a puzzle) is a FEN plus a line of moves in UCI.
// The side to move at the FEN is "you": even plies are yours, odd plies are the
// opponent's replies, played automatically. Optional fields:
//   accept  {"<your move index>": [uci, ...]}  other moves that also count
//           (only on your last move, so the line never has to branch)
//   mate    true: on your last move, any checkmate counts
//   hints   [[text, ...], ...]  per move of yours, revealed one at a time;
//           after the last text a further press shows the move as an arrow
//   notes   {"<your move index>": text}  shown after you play that move
//   wrong   {uci: text}  feedback for a specific wrong move
// =============================================================================
(() => {
  const learnView = document.getElementById('learnView');
  const puzzlesView = document.getElementById('puzzlesView');
  if (!learnView || !puzzlesView) return;
  let view = learnView;                       // the container the current route renders into

  // ---------------------------------------------------------------------------
  // Small helpers
  // ---------------------------------------------------------------------------
  const FILES = 'abcdefgh';
  const esc = (s) => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const sound = (kind) => { try { if (typeof playSound === 'function') playSound(kind); } catch (e) { /* sound is optional */ } };
  const unlockAudio = () => { try { if (typeof ensureAudio === 'function') ensureAudio(); } catch (e) { /* optional */ } };
  const art = (c, t) => (typeof pieceSrc === 'function' ? pieceSrc(c, t) : `static/pieces/${c}${t}.svg`);
  const uciOf = (m) => m.from + m.to + (m.promotion || '');
  const sleep = (ms) => new Promise(r => setTimeout(r, ms));
  const LEVEL_NAMES = { beginner: 'Beginner', intermediate: 'Intermediate', advanced: 'Advanced', openings: 'Openings' };

  // ---------------------------------------------------------------------------
  // The board. Same markup and classes as the Play board (frame, engraved
  // coordinates, maple and walnut squares, legal-move dots, last move, check,
  // promotion picker), driven by its own chess.js game.
  // ---------------------------------------------------------------------------
  class LearnBoard {
    constructor(host, { onMove, onIllegal } = {}) {
      this.onMove = onMove || (() => {});
      this.onIllegal = onIllegal || (() => {});
      this.game = new Chess();
      this.orientation = 'white';
      this.locked = false;
      this.selected = null;
      this.targets = [];        // [{to, capture}]
      this.last = null;         // {from, to}
      this.marks = {};          // square -> 'good' | 'bad' | 'hintsq'
      this.arrowMove = null;    // {from, to}
      this.drag = null;
      this.pendingPromo = null;
      host.innerHTML = `
        <div class="board-frame learn-frame">
          <div class="frame-coords ranks" aria-hidden="true"></div>
          <div class="frame-coords files" aria-hidden="true"></div>
          <div class="board-inner">
            <div class="board" role="grid" aria-label="Chessboard"></div>
            <svg class="arrows" viewBox="0 0 8 8" preserveAspectRatio="none" aria-hidden="true"></svg>
            <div class="promo-overlay"><div class="promo-box" role="dialog" aria-label="Choose a piece"></div></div>
          </div>
        </div>`;
      this.frame = host.querySelector('.board-frame');
      this.boardEl = host.querySelector('.board');
      this.svg = host.querySelector('.arrows');
      this.promo = host.querySelector('.promo-overlay');
      this.promoBox = host.querySelector('.promo-box');
      this.boardEl.addEventListener('pointerdown', e => this._down(e));
      this.boardEl.addEventListener('contextmenu', e => e.preventDefault());
      this._moveH = e => this._move(e);
      this._upH = e => this._up(e);
      document.addEventListener('pointermove', this._moveH);
      document.addEventListener('pointerup', this._upH);
      this.promoBox.addEventListener('click', e => {
        const img = e.target.closest('img[data-promo]');
        if (img) this._choosePromo(img.dataset.promo);
      });
    }
    destroy() {
      document.removeEventListener('pointermove', this._moveH);
      document.removeEventListener('pointerup', this._upH);
      if (this.drag && this.drag.ghost) this.drag.ghost.remove();
    }

    load(fen) {
      this.game = new Chess(fen);
      this.orientation = this.game.turn() === 'w' ? 'white' : 'black';
      this.selected = null; this.targets = []; this.last = null; this.marks = {}; this.arrowMove = null;
      this.pendingPromo = null; this.promo.classList.remove('show');
      this.render();
    }
    setLocked(on) { this.locked = on; if (on) { this.selected = null; this.targets = []; this.render(); } }
    mark(sq, kind) { this.marks[sq] = kind; }
    clearMarks() { this.marks = {}; this.arrowMove = null; }
    showArrow(from, to) { this.arrowMove = { from, to }; this.render(); }

    // Play a move programmatically (opponent replies, solutions). Returns the move.
    play(uci) {
      const mv = this.game.move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] });
      if (!mv) return null;
      this.last = { from: mv.from, to: mv.to };
      this.selected = null; this.targets = [];
      sound(this.soundFor(mv));
      this.render();
      return mv;
    }
    undo() {
      const mv = this.game.undo();
      const h = this.game.history({ verbose: true });
      this.last = h.length ? { from: h[h.length - 1].from, to: h[h.length - 1].to } : null;
      this.selected = null; this.targets = [];
      this.render();
      return mv;
    }
    soundFor(mv) {
      if (this.game.in_checkmate()) return 'end';
      if (this.game.in_check()) return 'check';
      if (mv.flags.includes('p')) return 'promote';
      if (/[kq]/.test(mv.flags)) return 'castle';
      if (/[ce]/.test(mv.flags)) return 'capture';
      return 'move';
    }
    cue() {                                   // the brief brass edge Play uses for "your turn"
      this.frame.classList.remove('yourturn'); void this.frame.offsetWidth;
      this.frame.classList.add('yourturn');
      setTimeout(() => this.frame.classList.remove('yourturn'), 950);
    }

    // ---- drawing ----
    xy(sq) {
      const f = FILES.indexOf(sq[0]), r = +sq[1] - 1;
      return this.orientation === 'white' ? { x: f + .5, y: 7 - r + .5 } : { x: 7 - f + .5, y: r + .5 };
    }
    render() {
      const b = this.game.board();
      const white = this.orientation === 'white';
      const ranks = white ? [7, 6, 5, 4, 3, 2, 1, 0] : [0, 1, 2, 3, 4, 5, 6, 7];
      const files = white ? [0, 1, 2, 3, 4, 5, 6, 7] : [7, 6, 5, 4, 3, 2, 1, 0];
      const checked = this.game.in_check() ? this.game.turn() : null;
      let html = '';
      for (const rk of ranks) for (const f of files) {
        const sq = FILES[f] + (rk + 1), p = b[7 - rk][f];
        const cls = ['sq', (f + rk) % 2 ? 'light' : 'dark'];
        if (this.selected === sq) cls.push('sel');
        if (this.last && (this.last.from === sq || this.last.to === sq)) cls.push('last');
        const t = this.targets.find(x => x.to === sq);
        if (t) { cls.push('hint'); if (t.capture) cls.push('capture'); }
        if (this.marks[sq]) cls.push(this.marks[sq]);
        if (p && checked && p.type === 'k' && p.color === checked) cls.push('check');
        const label = p ? `${sq}, ${p.color === 'w' ? 'white' : 'black'} ${({ p: 'pawn', n: 'knight', b: 'bishop', r: 'rook', q: 'queen', k: 'king' })[p.type]}` : sq;
        html += `<div class="${cls.join(' ')}" data-sq="${sq}" role="gridcell" aria-label="${label}">${p ? `<img class="piece" src="${art(p.color, p.type)}" alt="">` : ''}</div>`;
      }
      this.boardEl.innerHTML = html;
      this.frame.querySelector('.files').innerHTML = files.map(f => `<span>${FILES[f]}</span>`).join('');
      this.frame.querySelector('.ranks').innerHTML = ranks.map(r => `<span>${r + 1}</span>`).join('');
      let s = '';
      if (this.arrowMove) {
        const a = this.xy(this.arrowMove.from), c = this.xy(this.arrowMove.to);
        const dx = c.x - a.x, dy = c.y - a.y, len = Math.hypot(dx, dy) || 1, ux = dx / len, uy = dy / len;
        const tip = { x: c.x - ux * .12, y: c.y - uy * .12 }, base = { x: tip.x - ux * .42, y: tip.y - uy * .42 };
        const px = -uy * .22, py = ux * .22, col = 'rgba(86,170,80,.95)';
        s = `<line x1="${a.x}" y1="${a.y}" x2="${base.x}" y2="${base.y}" stroke="${col}" stroke-width=".16" stroke-linecap="round"/>` +
            `<polygon points="${base.x + px},${base.y + py} ${base.x - px},${base.y - py} ${tip.x},${tip.y}" fill="${col}"/>`;
      }
      this.svg.innerHTML = s;
    }

    // ---- interaction: click-to-move and drag-to-move, as on Play ----
    canMove(sq) { const p = this.game.get(sq); return !this.locked && p && p.color === this.game.turn(); }
    select(sq) {
      this.selected = sq;
      this.targets = this.game.moves({ square: sq, verbose: true })
        .map(m => ({ to: m.to, capture: /[ce]/.test(m.flags) }));
      this.render();
    }
    squareAt(x, y) { const el = document.elementFromPoint(x, y); const c = el && el.closest && el.closest('.sq'); return c && this.boardEl.contains(c) ? c.dataset.sq : null; }
    _down(e) {
      unlockAudio();
      if (e.button === 2) return;
      const cell = e.target.closest('.sq'); if (!cell || this.locked || this.pendingPromo) return;
      const sq = cell.dataset.sq;
      if (this.selected && this.selected !== sq && !this.canMove(sq)) { this._attempt(this.selected, sq); return; }
      if (this.canMove(sq)) {
        this.select(sq);
        const p = this.game.get(sq), img = document.createElement('img');
        img.className = 'drag-ghost'; img.src = art(p.color, p.type);
        const size = this.boardEl.clientWidth / 8; img.style.width = img.style.height = size + 'px';
        document.body.appendChild(img);
        this.drag = { from: sq, ghost: img, moved: false, x: e.clientX, y: e.clientY };
        this._place(img, e.clientX, e.clientY);
        const pe = this.boardEl.querySelector(`[data-sq="${sq}"] .piece`); if (pe) pe.style.visibility = 'hidden';
      } else { this.selected = null; this.targets = []; this.render(); }
    }
    _place(img, x, y) { const s = parseFloat(img.style.width); img.style.left = (x - s / 2) + 'px'; img.style.top = (y - s / 2) + 'px'; }
    _move(e) {
      if (!this.drag) return;
      if (Math.abs(e.clientX - this.drag.x) + Math.abs(e.clientY - this.drag.y) > 4) this.drag.moved = true;
      this._place(this.drag.ghost, e.clientX, e.clientY);
    }
    _up(e) {
      if (!this.drag) return;
      const d = this.drag; this.drag = null; d.ghost.remove();
      const to = this.squareAt(e.clientX, e.clientY);
      if (d.moved && to && to !== d.from) { this._attempt(d.from, to); return; }
      this.render();                          // a tap: keep the piece selected
    }
    _attempt(from, to) {
      const legal = this.game.moves({ square: from, verbose: true }).filter(m => m.to === to);
      if (!legal.length) {
        this.selected = null; this.targets = []; this.render();
        this.onIllegal(from, to, this.game.get(from));
        return;
      }
      if (legal.some(m => m.promotion)) { this._openPromo(from, to); return; }
      this._commit(from, to);
    }
    _openPromo(from, to) {
      this.pendingPromo = { from, to };
      const c = this.game.turn();
      this.promoBox.innerHTML = ['q', 'r', 'b', 'n'].map(t =>
        `<img data-promo="${t}" src="${art(c, t)}" alt="${({ q: 'Queen', r: 'Rook', b: 'Bishop', n: 'Knight' })[t]}">`).join('');
      this.promo.classList.add('show');
    }
    _choosePromo(t) {
      this.promo.classList.remove('show');
      const p = this.pendingPromo; this.pendingPromo = null;
      if (p) this._commit(p.from, p.to, t);
    }
    _commit(from, to, promotion) {
      const mv = this.game.move({ from, to, promotion: promotion || 'q' });
      if (!mv) { this.render(); return; }
      this.last = { from, to }; this.selected = null; this.targets = []; this.arrowMove = null;
      this.marks = {};
      sound(this.soundFor(mv));
      this.render();
      this.onMove(mv);
    }
  }

  // ---------------------------------------------------------------------------
  // Progress, kept in this browser only (no accounts): completed lessons,
  // solved puzzles (and whether on the first try), move accuracy, recent activity.
  // ---------------------------------------------------------------------------
  const STORE_KEY = 'rlchess.learn.v1';
  const Store = {
    data: null,
    load() {
      if (this.data) return this.data;
      let d = null;
      try { d = JSON.parse(localStorage.getItem(STORE_KEY) || 'null'); } catch (e) { d = null; }
      this.data = Object.assign({ lessons: {}, puzzles: {}, moves: { right: 0, wrong: 0 }, recent: [] }, d || {});
      return this.data;
    },
    save() { try { localStorage.setItem(STORE_KEY, JSON.stringify(this.data)); } catch (e) { /* private mode: progress lasts this visit */ } },
    move(right) { const d = this.load(); d.moves[right ? 'right' : 'wrong']++; this.save(); },
    activity(entry) {
      const d = this.load();
      d.recent = [Object.assign({ at: Date.now() }, entry), ...d.recent.filter(r => !(r.kind === entry.kind && r.id === entry.id))].slice(0, 12);
      this.save();
    },
    reset() { this.data = null; try { localStorage.removeItem(STORE_KEY); } catch (e) { /* ok */ } this.load(); },
    lessonDone(id) { return !!this.load().lessons[id]; },
    puzzle(id) { return this.load().puzzles[id] || null; },
    attemptPuzzle(id) {
      const d = this.load();
      const p = d.puzzles[id] || (d.puzzles[id] = { solved: false, firstTry: false, attempts: 0 });
      p.attempts += 1; this.save();
    },
    // clean: no hint or solution used; noErrors: no wrong move either (needed for "first try").
    finishPuzzle(pz, clean, title, noErrors) {
      const d = this.load();
      const p = d.puzzles[pz.id] || (d.puzzles[pz.id] = { solved: false, firstTry: false, attempts: 1 });
      const first = !p.solved && clean && noErrors && p.attempts <= 1;
      p.solved = true; p.firstTry = p.firstTry || first; p.at = Date.now();
      this.save();
      this.activity({ kind: 'puzzle', id: pz.id, title, result: clean ? 'Solved' : 'Solved with help' });
    },
    finishLesson(lesson, helped) {
      const d = this.load();
      const prev = d.lessons[lesson.id];
      d.lessons[lesson.id] = { at: Date.now(), clean: !helped || !!(prev && prev.clean) };
      this.save();
      this.activity({ kind: 'lesson', id: lesson.id, title: lesson.title, result: helped ? 'Completed with help' : 'Completed' });
    },
  };

  // ---------------------------------------------------------------------------
  // Content
  // ---------------------------------------------------------------------------
  let content = null;
  function loadContent() {
    if (!loadContent.p) {
      loadContent.p = Promise.all(['lessons', 'puzzles'].map(n =>
        fetch(`static/learn/${n}.json`).then(r => r.ok ? r.json() : Promise.reject(new Error(n)))
      )).then(([L, P]) => { content = { L, P }; return content; });
      loadContent.p.catch(() => { loadContent.p = null; });
    }
    return loadContent.p;
  }

  // ---------------------------------------------------------------------------
  // The exercise player: one engine for lesson steps and puzzles. It owns the
  // move validation, the opponent's replies, hints, Back, Restart and Solution.
  // ---------------------------------------------------------------------------
  class Exercise {
    constructor(board, ex, ui) {
      this.board = board; this.ex = ex; this.ui = ui;
      this.restart();
    }
    get you() { return new Chess(this.ex.fen).turn(); }
    get myIndex() { return this.ply / 2; }                    // which of your moves is next
    get myTotal() { return Math.ceil(this.ex.line.length / 2); }
    restart() {
      this.ply = 0; this.hintLevel = 0; this.busy = false; this.done = false;
      this.errors = 0; this.helped = false;
      this.board.load(this.ex.fen);
      this.board.setLocked(false);
      this.ui.update(this);
    }
    expected() { return this.ex.line[this.ply]; }
    isLastMine() { return this.ply >= this.ex.line.length - 1; }
    accepts(mv) {
      const uci = uciOf(mv);
      if (uci === this.expected()) return true;
      if (this.board.game.in_checkmate()) return true;  // a mate is never a wrong answer
      if (!this.isLastMine()) return false;
      const alt = (this.ex.accept || {})[this.myIndex];
      if (alt && alt.includes(uci)) return true;
      return !!this.ex.mate && this.board.game.in_checkmate();
    }
    async onMove(mv) {
      if (this.done || this.busy) return;
      if (this.accepts(mv)) {
        Store.move(true);
        this.board.mark(mv.to, 'good');
        const note = (this.ex.notes || {})[this.myIndex];
        this.ply += 1; this.hintLevel = 0;
        if (this.ply >= this.ex.line.length || this.board.game.in_checkmate()) return this.finish(note);
        this.busy = true; this.board.setLocked(true);
        this.ui.feedback('good', note || 'Correct.', 'Keep going: your opponent replies.');
        await sleep(520);
        if (this.dead) return;                  // the view was left meanwhile
        const reply = this.board.play(this.ex.line[this.ply]);
        this.ply += 1;
        this.busy = false; this.board.setLocked(false); this.board.cue();
        this.ui.feedback('good', note || 'Correct.', `${reply ? reply.san : ''} was the reply. Your move.`);
        this.ui.update(this);
      } else {
        Store.move(false);
        this.errors += 1;
        this.busy = true; this.board.setLocked(true);
        this.board.mark(mv.to, 'bad');
        this.board.render();
        this.ui.feedback('bad', this.whyWrong(mv), 'Try again.');
        await sleep(950);
        if (this.dead) return;
        this.board.undo(); this.board.clearMarks(); this.board.render();
        this.busy = false; this.board.setLocked(false);
        this.ui.update(this);
      }
    }
    whyWrong(mv) {
      const own = (this.ex.wrong || {})[uciOf(mv)];
      if (own) return own;
      // No note for this move: say what concretely goes wrong, without giving the answer away.
      const g = this.board.game;
      const takers = g.moves({ verbose: true }).filter(m => m.to === mv.to);
      const VAL = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };
      if (this.ex.mate && !g.in_check()) return `${mv.san} doesn't give check. When you're looking for mate, start with the checks.`;
      if (this.ex.mate && takers.length) return `${mv.san} is check, but ${takers[0].san} simply takes the piece.`;
      if (this.ex.mate) return `${mv.san} is check, but the king slips out of the net. Count its escape squares.`;
      if (this.ex.wrongDefault) return this.ex.wrongDefault;
      if (takers.length && VAL[mv.piece] >= 3 && !mv.captured) return `${mv.san} puts the ${({ n: 'knight', b: 'bishop', r: 'rook', q: 'queen' })[mv.piece]} where ${takers[0].san} can take it.`;
      return `${mv.san} is legal, but it lets your opponent off. Look for a more forcing move.`;
    }
    onIllegal(from, to, piece) {
      if (this.done || this.busy || !piece) return;
      if (piece.type === 'k' && from[0] === 'e' && Math.abs(FILES.indexOf(to[0]) - FILES.indexOf(from[0])) === 2) {
        this.ui.feedback('bad', 'You can’t castle that way here.', 'The king may not castle out of check, through an attacked square or into check, and the squares between king and rook must be empty.');
      } else if (piece.color === this.board.game.turn()) {
        this.ui.feedback('bad', 'That move isn’t legal.', 'Pick up a piece to see the squares it can reach.');
      }
    }
    finish(note) {
      this.done = true; this.board.setLocked(true);
      this.ui.feedback('good', note || 'Solved.', '');
      this.ui.solved(this);
    }
    hint() {
      if (this.done || this.busy) return;
      const texts = (this.ex.hints || [])[this.myIndex] || [];
      const uci = this.expected();
      if (this.hintLevel < texts.length) {
        const t = texts[this.hintLevel];
        this.hintLevel += 1;
        if (this.hintLevel === texts.length) { this.board.clearMarks(); this.board.mark(uci.slice(0, 2), 'hintsq'); this.board.render(); }
        this.ui.hint(t, this.hintLevel, texts.length + 1);
      } else {
        this.helped = true;
        this.hintLevel = texts.length + 1;
        this.board.showArrow(uci.slice(0, 2), uci.slice(2, 4));
        this.ui.hint('The move is shown on the board. Play it to continue.', texts.length + 1, texts.length + 1);
      }
      this.ui.update(this);
    }
    back() {
      if (this.busy || this.ply === 0) return;
      // Undo your last move and, if it was answered, the reply: back to your turn.
      this.board.undo(); this.ply -= 1;
      if (this.ply % 2 === 1) { this.board.undo(); this.ply -= 1; }
      this.done = false; this.hintLevel = 0; this.board.clearMarks();
      this.board.setLocked(false); this.board.render();
      this.ui.feedback('', '', '');
      this.ui.update(this);
    }
    async solution() {
      if (this.busy || this.done) return;
      this.helped = true; this.busy = true; this.board.setLocked(true); this.board.clearMarks();
      while (this.ply < this.ex.line.length) {
        this.board.play(this.ex.line[this.ply]); this.ply += 1;
        this.ui.update(this);
        if (this.ply < this.ex.line.length) await sleep(700);
        if (this.dead) return;
      }
      this.busy = false;
      this.finish('Here is the solution.');
    }
  }

  // ---------------------------------------------------------------------------
  // Views
  // ---------------------------------------------------------------------------
  let current = null;                         // the live board, torn down between views
  function teardown() {
    if (current) { if (current.ex) current.ex.dead = true; if (current.board) current.board.destroy(); }
    current = null;
  }

  // 'puzzles/<id>' belongs to the Puzzles tab; everything else lives under Learn.
  const go = (sub) => showTab(/^puzzles(\/|$)/.test(sub || '') ? sub : (sub ? 'learn/' + sub : 'learn'));
  [learnView, puzzlesView].forEach(v => v.addEventListener('click', e => {
    const a = e.target.closest('[data-go]');
    if (a) { e.preventDefault(); go(a.dataset.go); }
  }));

  // ---- the lesson catalog: every lesson, open in any order ----
  // Filter by group and search by name. The search forgives spelling: it
  // compares letters only, treats k and c alike and ignores doubled letters, so
  // "karro kan" finds the Caro-Kann and "sicilien" finds the Sicilian.
  const lessonFilter = { level: 'all', q: '' };
  try { Object.assign(lessonFilter, JSON.parse(sessionStorage.getItem('rlchess.learn.lessonFilter') || '{}')); } catch (e) { /* default */ }
  const saveLessonFilter = () => { try { sessionStorage.setItem('rlchess.learn.lessonFilter', JSON.stringify(lessonFilter)); } catch (e) { /* ok */ } };
  const fold = (s) => String(s).toLowerCase().normalize('NFD').replace(/[^a-z0-9]/g, '')
    .replace(/k/g, 'c').replace(/ph/g, 'f').replace(/(.)\1+/g, '$1');
  const foldWord = (w) => { const f = fold(w); return f.length >= 2 ? f : w.toLowerCase().replace(/[^a-z0-9]/g, ''); };
  function lev(a, b) {                        // edit distance, for one-letter typos
    const d = Array.from({ length: a.length + 1 }, (_, i) => [i]);
    for (let j = 1; j <= b.length; j++) d[0][j] = j;
    for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++)
      d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    return d[a.length][b.length];
  }
  function lessonText(l) {
    const side = l.side === 'w' ? 'white' : l.side === 'b' ? 'black' : '';
    const raw = [l.title, l.summary, LEVEL_NAMES[l.level], side, l.level === 'openings' ? 'opening' : ''].join(' ');
    return { hay: fold(raw), tokens: raw.split(/[\s\-\/(),.:]+/).map(fold).filter(Boolean) };
  }
  function matches(l, q) {
    const words = q.split(/\s+/).map(foldWord).filter(Boolean);
    if (!words.length) return true;
    const { hay, tokens } = lessonText(l);
    // A word matches if it appears anywhere, or starts some word of the lesson
    // with at most one wrong letter (two for long words): "sicilien", "castle".
    const hit = (w) => hay.includes(w) || (w.length >= 4 &&
      tokens.some(t => t.length >= w.length - 1 && t.slice(0, 2) === w.slice(0, 2) &&
      Math.min(lev(w, t.slice(0, w.length)), lev(w, t)) <= (w.length >= 8 ? 2 : 1)));
    // "caro kann" typed as two words also matches the joined name
    return words.every(hit) || hay.includes(words.join(''));
  }

  function progressStrip() {
    const { L, P } = content;
    const d = Store.load();
    const lessonsDone = L.lessons.filter(l => Store.lessonDone(l.id)).length;
    const solved = P.puzzles.filter(p => (Store.puzzle(p.id) || {}).solved).length;
    const tries = d.moves.right + d.moves.wrong;
    const acc = tries ? Math.round(100 * d.moves.right / tries) + '%' : '–';
    return `<dl class="lv-stats">
        <div><dt>Lessons completed</dt><dd>${lessonsDone}<span> / ${L.lessons.length}</span></dd></div>
        <div><dt>Puzzles solved</dt><dd>${solved}<span> / ${P.puzzles.length}</span></dd></div>
        <div><dt>Current level</dt><dd>${currentLevel()}</dd></div>
        <div><dt>Accuracy</dt><dd>${acc}${tries ? `<span> of ${tries} moves</span>` : ''}</dd></div>
      </dl>`;
  }

  function catalog() {
    const { L } = content;
    const d = Store.load();
    const groups = [['all', 'All lessons']].concat(L.levels.map(lv => [lv.id, lv.title]));
    const recent = d.recent.slice(0, 5).map(r => `
      <li><a class="lrow" href="#${r.kind === 'lesson' ? 'learn/lessons' : 'puzzles'}/${esc(r.id)}" data-go="${r.kind === 'lesson' ? 'lessons' : 'puzzles'}/${esc(r.id)}">
        <span class="lrow-n">${r.kind === 'lesson' ? 'Lesson' : 'Puzzle'}</span>
        <span class="lrow-main"><span class="lrow-title">${esc(r.title)}</span><span class="lrow-sum">${esc(r.result)}</span></span>
        <span class="lrow-state">${ago(r.at)}</span></a></li>`).join('');
    const tries = d.moves.right + d.moves.wrong;
    view.innerHTML = `
      <div class="catalog">
        ${progressStrip()}
        <div class="lc-tools">
          <div class="lc-groups" role="radiogroup" aria-label="Lesson group">
            ${groups.map(([id, t]) => `<button type="button" role="radio" data-level="${id}" aria-checked="${lessonFilter.level === id}">${esc(t)}</button>`).join('')}
          </div>
          <label class="lc-search"><span class="sr-only">Search lessons</span>
            <input type="search" placeholder="Search lessons, e.g. Caro-Kann or forks" value="${esc(lessonFilter.q)}" autocomplete="off" spellcheck="false">
          </label>
        </div>
        <div class="lc-results" aria-live="polite"></div>
        <section class="lv-recent">
          <h2 class="label">Recent activity</h2>
          ${recent ? `<ol class="lrows">${recent}</ol>` : '<p class="lv-empty">Nothing yet. Pick any lesson above, in any order, or try the puzzles.</p>'}
        </section>
        <p class="lv-note">Progress is saved in this browser only. There is no account and nothing is sent anywhere.${tries ? ' <button type="button" class="text-link lv-reset">Reset progress</button>' : ''}</p>
      </div>`;
    const results = view.querySelector('.lc-results');
    const draw = () => {
      const q = lessonFilter.q.trim();
      const shown = L.lessons.filter(l => (lessonFilter.level === 'all' || l.level === lessonFilter.level) && matches(l, q));
      if (!shown.length) {
        results.innerHTML = `<p class="lv-empty lc-none">No lesson matches “${esc(q)}”. Try a shorter word, or <button type="button" class="text-link lc-clear">show all lessons</button>.</p>`;
        return;
      }
      results.innerHTML = L.levels.map(lv => {
        const items = shown.filter(l => l.level === lv.id);
        if (!items.length) return '';
        const all = L.lessons.filter(l => l.level === lv.id);
        const done = all.filter(l => Store.lessonDone(l.id)).length;
        let rows = '', side = null;
        items.forEach(l => {
          if (l.side && l.side !== side) { side = l.side; rows += `<li class="lrow-sub">${side === 'w' ? 'As White' : 'As Black'}</li>`; }
          const ok = Store.lessonDone(l.id);
          rows += `<li><a class="lrow${ok ? ' done' : ''}" href="#learn/lessons/${l.id}" data-go="lessons/${l.id}">
            <span class="lrow-n">${String(L.lessons.indexOf(l) + 1).padStart(2, '0')}</span>
            <span class="lrow-main"><span class="lrow-title">${esc(l.title)}</span><span class="lrow-sum">${esc(l.summary)}</span></span>
            <span class="lrow-state">${ok ? 'Completed' : 'Open'}</span></a></li>`;
        });
        return `<section class="lgroup">
          <div class="lgroup-head"><h2>${esc(lv.title)}</h2><p>${esc(lv.blurb)}</p><p class="lgroup-count">${done} of ${all.length} completed</p></div>
          <ol class="lrows">${rows}</ol></section>`;
      }).join('');
    };
    draw();
    view.querySelectorAll('.lc-groups [data-level]').forEach(b => b.addEventListener('click', () => {
      lessonFilter.level = b.dataset.level; saveLessonFilter();
      view.querySelectorAll('.lc-groups [data-level]').forEach(x => x.setAttribute('aria-checked', String(x === b)));
      draw();
    }));
    const input = view.querySelector('.lc-search input');
    input.addEventListener('input', () => { lessonFilter.q = input.value; saveLessonFilter(); draw(); });
    results.addEventListener('click', e => {
      if (!e.target.closest('.lc-clear')) return;
      lessonFilter.q = ''; lessonFilter.level = 'all'; saveLessonFilter(); catalog();
    });
    const reset = view.querySelector('.lv-reset');
    if (reset) reset.addEventListener('click', () => {
      if (!confirm('Reset all lesson and puzzle progress in this browser?')) return;
      Store.reset(); catalog();
    });
  }

  // ---- one lesson ----
  function lessonView(id, exIndex) {
    const { L } = content;
    const i = L.lessons.findIndex(l => l.id === id);
    if (i < 0) { go('lessons'); return; }
    const lesson = L.lessons[i], next = L.lessons[i + 1];
    let k = Math.max(0, Math.min(lesson.exercises.length - 1, exIndex || 0));
    let helped = false;
    view.innerHTML = `
      <div class="lesson">
        <div class="lesson-board"><div class="lb-host"></div></div>
        <div class="lesson-intro">
          <p class="crumbs"><a href="#learn" data-go="">Lessons</a> <span aria-hidden="true">/</span> ${esc(LEVEL_NAMES[lesson.level])}${lesson.side ? (lesson.side === 'w' ? ', as White' : ', as Black') : ''} <span class="crumb-n">${i + 1} of ${L.lessons.length}</span></p>
          <h2 class="lesson-title">${esc(lesson.title)}</h2>
          <div class="lesson-body">${lesson.body.map(p => `<p>${esc(p)}</p>`).join('')}</div>
        </div>
        <div class="lesson-work">
          <div class="objective">
            <p class="label ex-count"></p>
            <p class="objective-text"></p>
            <p class="turn"></p>
          </div>
          <div class="feedback" aria-live="polite"><p class="fb-main"></p><p class="fb-sub"></p></div>
          <p class="hint-text" aria-live="polite"></p>
          <div class="ex-controls">
            <button class="btn ghost" data-act="hint">Hint</button>
            <button class="btn ghost" data-act="back">Back</button>
            <button class="btn ghost" data-act="restart">Restart</button>
            <button class="btn ghost" data-act="solution">Solution</button>
          </div>
          <div class="explain" hidden><p class="label">Why it works</p><p class="explain-text"></p></div>
          <div class="ex-next">
            <button class="btn primary" data-act="nextex" hidden>Next exercise</button>
            ${next ? `<button class="btn" data-act="nextlesson">Next lesson: ${esc(next.title)}</button>` : `<a class="btn" href="#learn" data-go="">All lessons</a>`}
          </div>
        </div>
      </div>`;
    const $ = (s) => view.querySelector(s);
    const ui = {
      update(x) {
        $('.ex-count').textContent = lesson.exercises.length > 1 ? `Exercise ${k + 1} of ${lesson.exercises.length}` : 'Exercise';
        $('.objective-text').textContent = x.ex.objective;
        $('.turn').textContent = x.done ? '' : `You play ${x.you === 'w' ? 'White' : 'Black'}` + (x.myTotal > 1 ? ` · move ${Math.min(x.myIndex + 1, x.myTotal)} of ${x.myTotal}` : '');
        $('[data-act=back]').disabled = x.ply === 0 || x.busy;
        $('[data-act=hint]').disabled = x.done;
        $('[data-act=solution]').disabled = x.done;
      },
      feedback(kind, main, sub) {
        const fb = $('.feedback'); fb.className = 'feedback' + (kind ? ' ' + kind : '');
        $('.fb-main').textContent = main; $('.fb-sub').textContent = sub;
        if (kind) $('.hint-text').textContent = '';
      },
      hint(text, n, of) { $('.hint-text').textContent = `Hint ${n} of ${of}: ${text}`; },
      solved(x) {
        helped = helped || x.helped;
        $('.explain').hidden = false;
        $('.explain-text').textContent = x.ex.explain;
        const more = k < lesson.exercises.length - 1;
        $('[data-act=nextex]').hidden = !more;
        if (!more) {
          Store.finishLesson(lesson, helped);
          const nl = $('[data-act=nextlesson]'); if (nl) nl.classList.add('primary');
          $('.fb-sub').textContent = 'Lesson complete.';
        }
      },
    };
    const board = new LearnBoard($('.lb-host'), {
      onMove: mv => ex && ex.onMove(mv),
      onIllegal: (f, t, p) => ex && ex.onIllegal(f, t, p),
    });
    let ex = null;
    const start = (keep) => {               // keep: Restart, so an earlier hint or wrong move still counts
      $('.explain').hidden = true; $('[data-act=nextex]').hidden = true;
      ui.feedback('', '', ''); $('.hint-text').textContent = '';
      const prev = ex;
      if (prev) prev.dead = true;
      ex = new Exercise(board, lesson.exercises[k], ui);
      if (keep && prev) ex.helped = prev.helped;
      current.ex = ex;
    };
    current = { board };
    start();
    view.querySelector('.ex-controls').addEventListener('click', e => {
      const act = e.target.closest('[data-act]'); if (!act || !ex) return;
      ({ hint: () => ex.hint(), back: () => ex.back(), restart: () => start(true), solution: () => ex.solution() })[act.dataset.act]();
    });
    view.querySelector('.ex-next').addEventListener('click', e => {
      const act = e.target.closest('[data-act]'); if (!act) return;
      if (act.dataset.act === 'nextex') { k += 1; start(); $('.objective').scrollIntoView({ block: 'nearest' }); }
      if (act.dataset.act === 'nextlesson') go('lessons/' + next.id);
    });
  }

  // ---- puzzles ----
  const THEME_ORDER = ['Mate in 1', 'Mate in 2', 'Mate in 3', 'Fork', 'Pin', 'Skewer', 'Hanging piece',
    'Discovered attack', 'Defence', 'Winning material', 'Combination'];
  const filter = { level: 'all', theme: 'all' };
  try { Object.assign(filter, JSON.parse(sessionStorage.getItem('rlchess.learn.filter') || '{}')); } catch (e) { /* default filter */ }
  const saveFilter = () => { try { sessionStorage.setItem('rlchess.learn.filter', JSON.stringify(filter)); } catch (e) { /* ok */ } };
  const puzzleTitle = (pz) => `Puzzle ${content.P.puzzles.indexOf(pz) + 1}`;
  const sideName = (fen) => (fen.split(' ')[1] === 'w' ? 'White' : 'Black');
  function promptFor(pz) {
    if (pz.prompt) return pz.prompt;
    const n = { 'Mate in 1': 1, 'Mate in 2': 2, 'Mate in 3': 3 }[pz.themes.find(t => t.startsWith('Mate in'))];
    return n ? `${sideName(pz.fen)} to move. Checkmate in ${n}.` : `${sideName(pz.fen)} to move. Find the best move.`;
  }
  function filtered() {
    return content.P.puzzles.filter(p => (filter.level === 'all' || p.level === filter.level) &&
      (filter.theme === 'all' || p.themes.includes(filter.theme)));
  }
  // The next puzzle in the current selection after `afterId`, preferring unsolved ones.
  function nextPuzzle(afterId) {
    const list = filtered();
    if (!list.length) return null;
    const start = afterId ? list.findIndex(p => p.id === afterId) + 1 : 0;
    const order = list.map((_, i) => list[(start + i) % list.length]).filter(p => p.id !== afterId);
    return order.find(p => !(Store.puzzle(p.id) || {}).solved) || order[0] || null;
  }

  function puzzlesList() {
    const { P } = content;
    const themes = THEME_ORDER.filter(t => P.puzzles.some(p => p.themes.includes(t)));
    const list = filtered();
    const solvedN = list.filter(p => (Store.puzzle(p.id) || {}).solved).length;
    const lv = ['all', 'beginner', 'intermediate', 'advanced'];
    const rows = list.map(p => {
      const st = Store.puzzle(p.id) || {};
      const state = st.solved ? (st.firstTry ? 'Solved first try' : 'Solved') : (st.attempts ? 'Tried' : 'Unsolved');
      return `<li><a class="lrow prow${st.solved ? ' done' : ''}" href="#puzzles/${p.id}" data-go="puzzles/${p.id}">
        <span class="lrow-n">${String(P.puzzles.indexOf(p) + 1).padStart(2, '0')}</span>
        <span class="lrow-main"><span class="lrow-title">${esc(p.themes.join(', '))}</span><span class="lrow-sum">${esc(LEVEL_NAMES[p.level])} · ${esc(sideName(p.fen))} to move</span></span>
        <span class="lrow-state">${state}</span></a></li>`;
    }).join('');
    const nxt = nextPuzzle(null);
    const narrowed = filter.level !== 'all' || filter.theme !== 'all';
    view.innerHTML = `
      <div class="puzzles-list">
        <div class="pz-filters">
          <div class="pz-filter"><span class="label">Difficulty</span>
            <div class="opp-switch pz-levels" role="radiogroup" aria-label="Difficulty">
              ${lv.map(l => `<button type="button" role="radio" data-level="${l}" aria-checked="${filter.level === l}">${l === 'all' ? 'All' : LEVEL_NAMES[l]}</button>`).join('')}
            </div>
          </div>
          <div class="pz-filter"><span class="label">Theme</span>
            <div class="optrow pz-theme"><select aria-label="Theme">
              <option value="all">All themes</option>
              ${themes.map(t => `<option value="${esc(t)}"${filter.theme === t ? ' selected' : ''}>${esc(t)}</option>`).join('')}
            </select></div>
          </div>
        </div>
        <div class="pz-start">
          <p class="pz-count">${solvedN} of ${list.length} solved${narrowed ? ' in this selection' : ''}</p>
          ${nxt ? `<a class="btn primary" href="#puzzles/${nxt.id}" data-go="puzzles/${nxt.id}">${solvedN ? 'Next unsolved puzzle' : 'Start solving'}</a>` : ''}
        </div>
        ${list.length ? `<ol class="lrows">${rows}</ol>` : '<p class="learn-loading">No puzzles match this selection.</p>'}
      </div>`;
    view.querySelectorAll('.pz-levels [data-level]').forEach(b => b.addEventListener('click', () => {
      filter.level = b.dataset.level; saveFilter(); puzzlesList();
    }));
    view.querySelector('.pz-theme select').addEventListener('change', e => { filter.theme = e.target.value; saveFilter(); puzzlesList(); });
  }

  function puzzleView(id) {
    const { P } = content;
    const pz = P.puzzles.find(p => p.id === id);
    if (!pz) { go('puzzles'); return; }
    const n = P.puzzles.indexOf(pz) + 1;
    view.innerHTML = `
      <div class="puzzle">
        <div class="puzzle-board"><div class="lb-host"></div></div>
        <div class="puzzle-intro">
          <p class="crumbs"><a href="#puzzles" data-go="puzzles">Puzzles</a> <span aria-hidden="true">/</span> Puzzle ${n} <span class="crumb-n">of ${P.puzzles.length}</span></p>
          <h2 class="lesson-title pz-prompt">${esc(promptFor(pz))}</h2>
          <dl class="pz-meta">
            <div><dt>Difficulty</dt><dd>${esc(LEVEL_NAMES[pz.level])}</dd></div>
            <div><dt>Themes</dt><dd>${esc(pz.themes.join(', '))}</dd></div>
            <div><dt>Progress</dt><dd class="pz-progress"></dd></div>
          </dl>
        </div>
        <div class="puzzle-work">
          <div class="feedback" aria-live="polite"><p class="fb-main"></p><p class="fb-sub"></p></div>
          <p class="hint-text" aria-live="polite"></p>
          <div class="ex-controls">
            <button class="btn ghost" data-act="hint">Hint</button>
            <button class="btn ghost" data-act="back">Back</button>
            <button class="btn ghost" data-act="restart">Restart</button>
            <button class="btn ghost" data-act="solution">Solution</button>
          </div>
          <div class="explain" hidden><p class="label">Solution</p><p class="explain-text"></p></div>
          <div class="ex-next">
            <button class="btn" data-act="nextpz">Next puzzle</button>
            <a class="text-link" href="#puzzles" data-go="puzzles">All puzzles</a>
          </div>
        </div>
      </div>`;
    const $ = (s) => view.querySelector(s);
    let attempted = false;
    const markAttempt = () => { if (!attempted) { attempted = true; Store.attemptPuzzle(pz.id); } };
    const ui = {
      update(x) {
        $('.pz-progress').textContent = x.done ? 'Solved' : `Move ${Math.min(x.myIndex + 1, x.myTotal)} of ${x.myTotal}`;
        $('[data-act=back]').disabled = x.ply === 0 || x.busy;
        $('[data-act=hint]').disabled = x.done;
        $('[data-act=solution]').disabled = x.done;
      },
      feedback(kind, main, sub) {
        const fb = $('.feedback'); fb.className = 'feedback' + (kind ? ' ' + kind : '');
        $('.fb-main').textContent = main; $('.fb-sub').textContent = sub;
        if (kind) { $('.hint-text').textContent = ''; markAttempt(); }
      },
      hint(text, k, of) { $('.hint-text').textContent = `Hint ${k} of ${of}: ${text}`; },
      solved(x) {
        markAttempt();
        $('.explain').hidden = false;
        $('.explain-text').textContent = pz.explain;
        const clean = !x.helped && x.errors === 0;
        Store.finishPuzzle(pz, !x.helped, puzzleTitle(pz), x.errors === 0);
        $('.fb-sub').textContent = clean ? 'Solved on the first try.' : (x.helped ? 'Solved with help. It stays on your list to try again.' : 'Solved.');
        $('[data-act=nextpz]').classList.add('primary');
        ui.update(x);
      },
    };
    const board = new LearnBoard($('.lb-host'), {
      onMove: mv => ex && ex.onMove(mv),
      onIllegal: (f, t, p) => ex && ex.onIllegal(f, t, p),
    });
    let ex = null;
    const start = (keep) => {               // keep: Restart, so an earlier hint or wrong move still counts
      $('.explain').hidden = true; $('[data-act=nextpz]').classList.remove('primary');
      ui.feedback('', '', ''); $('.hint-text').textContent = '';
      const prev = ex;
      if (prev) prev.dead = true;
      ex = new Exercise(board, pz, ui);
      if (keep && prev) { ex.helped = prev.helped; ex.errors = prev.errors; }
      current.ex = ex;
    };
    current = { board };
    start();
    $('.ex-controls').addEventListener('click', e => {
      const act = e.target.closest('[data-act]'); if (!act || !ex) return;
      ({ hint: () => ex.hint(), back: () => ex.back(), restart: () => start(true), solution: () => ex.solution() })[act.dataset.act]();
    });
    $('[data-act=nextpz]').addEventListener('click', () => {
      const nx = nextPuzzle(pz.id);
      go(nx ? 'puzzles/' + nx.id : 'puzzles');
    });
  }

  // ---- progress helpers (the strip above the catalog) ----
  // The level is read from what you've finished, not chosen: mostly lessons,
  // with puzzles at a level counting toward it too.
  function currentLevel() {
    const { L, P } = content;
    const done = (lv) => L.lessons.filter(l => l.level === lv && Store.lessonDone(l.id)).length;
    const total = (lv) => L.lessons.filter(l => l.level === lv).length;
    const solved = (lv) => P.puzzles.filter(p => p.level === lv && (Store.puzzle(p.id) || {}).solved).length;
    if (done('advanced') >= total('advanced') / 2 || (done('intermediate') >= total('intermediate') * .75 && solved('advanced') >= 3)) return 'Advanced';
    if (done('beginner') >= total('beginner') - 1 || done('intermediate') >= 3 || solved('intermediate') >= 4) return 'Intermediate';
    return 'Beginner';
  }
  function ago(t) {
    const s = Math.max(1, Math.round((Date.now() - t) / 1000));
    if (s < 60) return 'just now';
    const m = Math.round(s / 60); if (m < 60) return `${m} min ago`;
    const h = Math.round(m / 60); if (h < 24) return `${h} h ago`;
    const d = Math.round(h / 24); return d === 1 ? 'yesterday' : `${d} days ago`;
  }
  // ---------------------------------------------------------------------------
  // Routing: #learn[/lessons[/<id>]] and #puzzles[/<id>]
  // ---------------------------------------------------------------------------
  function prepare(target, sub, then) {
    view = target;
    teardown();
    if (!content) {
      view.innerHTML = '<p class="learn-loading">Loading\u2026</p>';
      loadContent().then(then, () => {
        view.innerHTML = '<p class="learn-loading">The lessons and puzzles could not be loaded. Check your connection and reload the page.</p>';
      });
      return false;
    }
    return true;
  }
  // #learn, #learn/lessons -> catalog; #learn/lessons/<id> -> a lesson;
  // old #learn/puzzles[/<id>] links -> the Puzzles tab.
  function route(sub) {
    const parts = (sub || '').split('/');
    if (parts[0] === 'puzzles') { showTab(parts.join('/'), { replace: true, noScroll: true }); return; }
    const id = parts[0] === 'lessons' ? parts[1] : '';
    document.querySelector('#learn .learn').classList.toggle('compact', !!id);
    if (!prepare(learnView, sub, () => route(sub))) return;
    if (id) lessonView(id); else catalog();
  }
  // #puzzles -> list; #puzzles/<id> -> a puzzle
  function routePuzzles(sub) {
    const id = (sub || '').split('/')[0];
    document.querySelector('#puzzles .learn').classList.toggle('compact', !!id);
    if (!prepare(puzzlesView, sub, () => routePuzzles(sub))) return;
    if (id) puzzleView(id); else puzzlesList();
  }

  window.Learn = { route, routePuzzles };
  // index.html ran its first showTab before this file loaded: catch up.
  const sub = location.hash.slice(1).split('/').slice(1).join('/');
  if (document.getElementById('learn').classList.contains('active')) route(sub);
  if (document.getElementById('puzzles').classList.contains('active')) routePuzzles(sub);
})();
