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
//
// An opening lesson has "lines" instead: named variations from the starting
// position, each a list of [san, note] for both sides. Every line is taught in
// three steps (watch it, play it along with arrows, play it from memory), and
// its "exercises", if any, come last as challenges. An empty note repeats the
// note of the same position in an earlier line.
// =============================================================================
// -----------------------------------------------------------------------------
// LearnCore: the pure parts (no DOM), shared with the Node tests in
// tests/learn_core.test.js. Dates are local calendar days written YYYY-MM-DD.
// -----------------------------------------------------------------------------
const LearnCore = (() => {
  const pad = (n) => String(n).padStart(2, '0');
  const dayKey = (d) => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  // Calendar arithmetic on keys, done in UTC so daylight-saving changes can't skip or repeat a day.
  function addDays(key, n) {
    const [y, m, d] = key.split('-').map(Number);
    const t = new Date(Date.UTC(y, m - 1, d + n));
    return `${t.getUTCFullYear()}-${pad(t.getUTCMonth() + 1)}-${pad(t.getUTCDate())}`;
  }
  // FNV-1a: the same day gives everyone the same puzzle, and neighbouring days look unrelated.
  function hash(str) {
    let h = 0x811c9dc5;
    for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; }
    return h >>> 0;
  }
  // The daily puzzle for a day: from the pool, never the same as the day before when the pool allows.
  function dailyPick(key, pool) {
    if (!pool.length) return null;
    const at = (k) => hash('rlchess-daily:' + k) % pool.length;
    let i = at(key);
    if (pool.length > 1 && i === at(addDays(key, -1))) i = (i + 1) % pool.length;
    return pool[i];
  }
  // Streaks over a set of solved days. The current streak still counts while today is
  // unsolved, as long as yesterday was solved: it only breaks once a whole day is missed.
  function streak(days, today) {
    const has = (k) => Object.prototype.hasOwnProperty.call(days, k);
    let cur = 0, k = has(today) ? today : addDays(today, -1);
    while (has(k)) { cur += 1; k = addDays(k, -1); }
    let best = 0, run = 0, prev = null;
    Object.keys(days).sort().forEach(d => {
      run = prev && addDays(prev, 1) === d ? run + 1 : 1;
      best = Math.max(best, run); prev = d;
    });
    return { current: cur, best, today: has(today) };
  }
  // Every line of every opening lesson as one tree of moves (by move order, in SAN).
  // A node: { san, ply, note, lines: [{ lesson, title, side, line, name }], children: { san: node } }.
  // A position's note is the first one any line gives for it.
  function openingTree(lessons) {
    const root = { san: null, ply: 0, note: '', lines: [], children: {} };
    lessons.filter(l => l.lines).forEach(l => l.lines.forEach(ln => {
      const ref = { lesson: l.id, title: l.title, side: l.side, line: ln.id, name: ln.name };
      let node = root;
      root.lines.push(ref);
      ln.moves.forEach(([san, note], i) => {
        node = node.children[san] || (node.children[san] = { san, ply: i + 1, note: '', lines: [], children: {} });
        node.lines.push(ref);
        if (note && !node.note) node.note = note;
      });
    }));
    return root;
  }
  function treeWalk(root, sans) {               // the node at the end of a path, or null if it leaves the tree
    let node = root;
    for (const san of sans) { node = node.children[san]; if (!node) return null; }
    return node;
  }
  // Practice: a record per line, { tries, last, lastMisses, misses, clean } (clean: lines in a row without a slip).
  function practiced(rec, misses, now) {
    const r = Object.assign({ tries: 0, last: 0, lastMisses: 0, misses: 0, clean: 0 }, rec || {});
    r.tries += 1; r.last = now; r.lastMisses = misses; r.misses += misses;
    r.clean = misses ? 0 : r.clean + 1;
    return r;
  }
  // How much a line needs practice: never tried > slipped last time > not seen for a while > known well.
  function practiceWeight(rec, now) {
    if (!rec || !rec.tries) return 4;
    const days = Math.min(14, Math.max(0, (now - rec.last) / 864e5));
    return 0.25 + 2.5 * Math.min(3, rec.lastMisses) + days / 7 + 1 / (1 + rec.clean);
  }
  // Up to n different keys, drawn at random in proportion to their weights.
  function pickWeighted(keys, weightOf, n, rnd) {
    const pool = keys.map(k => ({ k, w: Math.max(0, weightOf(k)) })), out = [];
    rnd = rnd || Math.random;
    while (out.length < n && pool.length) {
      const total = pool.reduce((a, x) => a + x.w, 0);
      let r = rnd() * total, i = 0;
      if (total <= 0) i = Math.floor(rnd() * pool.length);
      else while (i < pool.length - 1 && (r -= pool[i].w) >= 0) i += 1;
      out.push(pool.splice(i, 1)[0].k);
    }
    return out;
  }
  return { dayKey, addDays, hash, dailyPick, streak, openingTree, treeWalk, practiced, practiceWeight, pickWeighted };
})();
if (typeof module !== 'undefined' && module.exports) module.exports = LearnCore;

(() => {
  if (typeof document === 'undefined') return;   // under Node only LearnCore is used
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
  const LEVEL_NAMES = { beginner: 'Beginner', intermediate: 'Intermediate', advanced: 'Advanced', endgames: 'Endgames', openings: 'Openings', yours: 'From your games' };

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

    load(fen, side) {
      this.game = new Chess(fen);
      this.orientation = (side || this.game.turn()) === 'w' ? 'white' : 'black';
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
      this.slide(mv);
      return mv;
    }
    slide(mv) {                               // a move you didn't make yourself travels, so you can follow it
      const img = this.boardEl.querySelector(`[data-sq="${mv.to}"] .piece`);
      if (!img || !img.animate || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
      const a = this.xy(mv.from), b = this.xy(mv.to), sq = this.boardEl.clientWidth / 8;
      img.parentElement.style.zIndex = 5;
      img.animate([{ transform: `translate(${(a.x - b.x) * sq}px, ${(a.y - b.y) * sq}px)` }, { transform: 'none' }],
        { duration: 300, easing: 'cubic-bezier(.3,.1,.3,1)' }).onfinish = () => { if (img.parentElement) img.parentElement.style.zIndex = ''; };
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
      this.data = Object.assign({ lessons: {}, puzzles: {}, moves: { right: 0, wrong: 0 }, recent: [], lines: {}, daily: {} }, d || {});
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
    // Opening lines: which steps (watch, guided, memory) are done. The challenges count as one more entry.
    line(lid, id) { return this.load().lines[`${lid}/${id}`] || {}; },
    finishStep(lesson, id, step, title, result) {
      const d = this.load();
      (d.lines[`${lesson.id}/${id}`] = d.lines[`${lesson.id}/${id}`] || {})[step] = true;
      this.save();
      if (step !== 'memory') return;
      const open = lesson.lines.some(l => !this.line(lesson.id, l.id).memory) ||
        (lesson.exercises && !this.line(lesson.id, 'challenges').memory);
      if (!open) this.finishLesson(lesson, false);
      else this.activity({ kind: 'lesson', id: lesson.id, title: `${lesson.title}: ${title}`, result });
    },
    lessonDone(id) { return !!this.load().lessons[id]; },
    // The daily puzzle: which days it was solved (and whether without help), for the streak.
    solveDaily(day, id, clean) {
      const d = this.load();
      if (!d.daily[day]) { d.daily[day] = { id, clean }; this.save(); }
    },
    streak() { return LearnCore.streak(this.load().daily, LearnCore.dayKey(new Date())); },
    // Repertoire practice: how each opening line went, to choose what comes up next.
    practice(key) { return (this.load().practice || {})[key] || null; },
    practiced(key, misses) {
      const d = this.load();
      d.practice = d.practice || {};
      d.practice[key] = LearnCore.practiced(d.practice[key], misses, Date.now());
      this.save();
    },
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
      )).then(([L, P]) => { P.official = P.puzzles; content = { L, P }; syncMine(); return content; });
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
      if (this.ex.last) { this.board.last = this.ex.last; this.board.render(); }
      this.board.setLocked(false);
      this.point();
      this.ui.update(this);
    }
    // Playing along (ex.guided): the next move is always on the board as an arrow.
    point() { const u = this.expected(); if (this.ex.guided && u) this.board.showArrow(u.slice(0, 2), u.slice(2, 4)); }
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
        if (!this.ex.guided) Store.move(true);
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
        this.busy = false; this.board.setLocked(false); this.board.cue(); this.point();
        this.ui.feedback('good', note || 'Correct.', `${reply ? reply.san : ''} was the reply. Your move.`);
        this.ui.update(this);
      } else {
        if (!this.ex.guided) Store.move(false);
        this.errors += 1;
        this.busy = true; this.board.setLocked(true);
        this.board.mark(mv.to, 'bad');
        this.board.render();
        this.ui.feedback('bad', this.whyWrong(mv), 'Try again.');
        await sleep(950);
        if (this.dead) return;
        this.board.undo(); this.board.clearMarks(); this.board.render();
        this.busy = false; this.board.setLocked(false); this.point();
        this.ui.update(this);
      }
    }
    whyWrong(mv) {
      const own = (this.ex.wrong || {})[uciOf(mv)] || (this.ex.whyWrong && this.ex.whyWrong(this.ply, mv));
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
      this.board.setLocked(false); this.board.render(); this.point();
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
    if (current) { if (current.ex) current.ex.dead = true; if (current.board) current.board.destroy(); if (current.stop) current.stop(); }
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
    const raw = [l.title, l.summary, LEVEL_NAMES[l.level], side, l.level === 'openings' ? 'opening' : ''].concat((l.lines || []).map(x => x.name)).join(' ');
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
          const learned = (l.lines || []).filter(x => Store.line(l.id, x.id).memory).length;
          const state = ok ? 'Completed' : learned ? `${learned} of ${l.lines.length} lines` : l.lines ? `${l.lines.length} lines` : 'Open';
          rows += `<li><a class="lrow${ok ? ' done' : ''}" href="#learn/lessons/${l.id}" data-go="lessons/${l.id}">
            <span class="lrow-n">${String(L.lessons.indexOf(l) + 1).padStart(2, '0')}</span>
            <span class="lrow-main"><span class="lrow-title">${esc(l.title)}</span><span class="lrow-sum">${esc(l.summary)}</span></span>
            <span class="lrow-state">${state}</span></a></li>`;
        });
        return `<section class="lgroup">
          <div class="lgroup-head"><h2>${esc(lv.title)}</h2><p>${esc(lv.blurb)}</p><p class="lgroup-count">${done} of ${all.length} completed</p>${lv.id === 'openings' ? `
            <p class="lgroup-tools"><a class="btn" href="#learn/practice" data-go="practice">Practise your openings</a><a class="text-link" href="#learn/explorer" data-go="explorer">Opening explorer</a></p>` : ''}</div>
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

  // "Next" buttons sit below the board and the text: bring the top of the page
  // (or, when the layout is stacked, the board) back into view, clear of the header.
  function backUp() {
    if (innerWidth > 1100) scrollTo(0, 0); else view.querySelector('.lesson-board').scrollIntoView();
  }

  // ---- one lesson ----
  function lessonView(id, exIndex) {
    const { L } = content;
    const i = L.lessons.findIndex(l => l.id === id);
    if (i < 0) { go('lessons'); return; }
    const lesson = L.lessons[i], next = L.lessons[i + 1];
    const challenges = !!lesson.lines;        // an opening's challenges, opened from its line list
    const word = challenges ? 'Challenge' : 'Exercise';
    let k = Math.max(0, Math.min(lesson.exercises.length - 1, exIndex || 0));
    let helped = false;
    view.innerHTML = `
      <div class="lesson">
        <div class="lesson-board"><div class="lb-host"></div></div>
        <div class="lesson-intro">
          <p class="crumbs"><a href="#learn" data-go="">Lessons</a> <span aria-hidden="true">/</span> ${challenges
            ? `<a href="#learn/lessons/${lesson.id}" data-go="lessons/${lesson.id}">${esc(lesson.title)}</a>`
            : `${esc(LEVEL_NAMES[lesson.level])} <span class="crumb-n">${i + 1} of ${L.lessons.length}</span>`}</p>
          <h2 class="lesson-title">${challenges ? 'Challenges' : esc(lesson.title)}</h2>
          <div class="lesson-body">${(challenges ? lesson.challengeIntro : lesson.body).map(p => `<p>${esc(p)}</p>`).join('')}</div>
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
            <button class="btn primary" data-act="nextex" hidden>Next ${word.toLowerCase()}</button>
            ${challenges ? `<a class="btn" href="#learn/lessons/${lesson.id}" data-go="lessons/${lesson.id}">Back to the lines</a>` : next ? `<button class="btn" data-act="nextlesson">Next lesson: ${esc(next.title)}</button>` : `<a class="btn" href="#learn" data-go="">All lessons</a>`}
          </div>
        </div>
      </div>`;
    const $ = (s) => view.querySelector(s);
    const ui = {
      update(x) {
        $('.ex-count').textContent = lesson.exercises.length > 1 ? `${word} ${k + 1} of ${lesson.exercises.length}` : word;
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
        ui.update(x);
        $('.explain').hidden = false;
        $('.explain-text').textContent = x.ex.explain;
        const more = k < lesson.exercises.length - 1;
        $('[data-act=nextex]').hidden = !more;
        if (!more) {
          if (challenges) Store.finishStep(lesson, 'challenges', 'memory', 'challenges', helped ? 'Solved with help' : 'Solved');
          else Store.finishLesson(lesson, helped);
          const nl = $('[data-act=nextlesson]'); if (nl) nl.classList.add('primary');
          $('.fb-sub').textContent = challenges ? 'All challenges done.' : 'Lesson complete.';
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
      if (act.dataset.act === 'nextex') { k += 1; start(); backUp(); }
      if (act.dataset.act === 'nextlesson') go('lessons/' + next.id);
    });
  }

  // ---- an opening: its lines, each in three steps ----
  // Turn [san, note] rows into plies, filling an empty note from the same
  // position in an earlier line, and index what else the lesson knows about
  // each position: the other lines that branch there and the wrong-move notes.
  const moveNo = (i) => (i >> 1) + 1 + (i % 2 ? '...' : '.');
  function expand(lesson) {
    if (lesson.plies) return lesson.plies;
    const notes = {}, branches = {}, wrong = {};
    lesson.plies = {};
    lesson.lines.forEach(line => {
      const g = new Chess();
      let key = '';
      lesson.plies[line.id] = line.moves.map(([san, note], i) => {
        (branches[key + san] = branches[key + san] || []).push(line);
        Object.entries(line.wrong || {}).forEach(([m, text]) => {
          if (m.replace(/[^.]+$/, '') === moveNo(i)) wrong[key + m.replace(/^\d+\.+/, '')] = text;
        });
        const before = key, mv = g.move(san);
        key += san + ' ';
        notes[key] = note || notes[key] || '';
        return { san, uci: uciOf(mv), from: mv.from, to: mv.to, piece: mv.piece, flags: mv.flags, note: notes[key],
          name: moveNo(i) + san, side: i % 2 ? 'Black' : 'White', before, fen: g.fen() };
      });
    });
    lesson.branches = branches; lesson.wrongAt = wrong;
    return lesson.plies;
  }

  const STEPS = [['watch', 'Watch'], ['guided', 'Play along'], ['memory', 'From memory']];
  function openingView(id, lineId) {
    const { L } = content;
    const lesson = L.lessons.find(l => l.id === id);
    const at = Math.max(0, lesson.lines.findIndex(l => l.id === lineId));
    const line = lesson.lines[at], plies = expand(lesson)[line.id];
    const you = lesson.side === 'w' ? 'White' : 'Black';
    const lead = lesson.side === 'w' ? 0 : 1;           // White's first move is already played when you're Black
    const href = (sub) => `href="#learn/lessons/${lesson.id}/${sub}" data-go="lessons/${lesson.id}/${sub}"`;
    const after = lesson.lines[at + 1]
      ? { sub: lesson.lines[at + 1].id, text: `Next line: ${lesson.lines[at + 1].name}` }
      : lesson.exercises ? { sub: 'challenges', text: 'Try the challenges' } : null;

    view.innerHTML = `
      <div class="lesson op-lesson">
        <div class="lesson-board"><div class="lb-host"></div></div>
        <div class="lesson-intro">
          <p class="crumbs"><a href="#learn" data-go="">Lessons</a> <span aria-hidden="true">/</span> ${esc(lesson.title)} <span class="crumb-n">line ${at + 1} of ${lesson.lines.length}</span></p>
          <h2 class="lesson-title">${esc(line.name)}</h2>
          <div class="lesson-body"><p>${esc(line.summary)}</p></div>
        </div>
        <div class="lesson-work">
          <div class="opp-switch op-steps" role="radiogroup" aria-label="Step">
            ${STEPS.map(([s, t], i) => `<button type="button" role="radio" data-step="${s}">${i + 1}. ${t}</button>`).join('')}
          </div>
          <div class="objective coach" aria-live="polite"><p class="label coach-label"></p><p class="coach-text"></p><p class="coach-do"></p></div>
          <div class="feedback bad" aria-live="polite" hidden><p class="fb-main"></p></div>
          <p class="hint-text" aria-live="polite"></p>
          <div class="ex-controls"></div>
          <ol class="op-moves" aria-label="Moves"></ol>
          <div class="explain" hidden><p class="label">What comes next</p><p class="explain-text">${esc(line.explain)}</p></div>
          <div class="ex-next"></div>
        </div>
        <div class="op-more">
          <section><h3 class="label">Lines in this opening</h3><ol class="lrows op-lines"></ol></section>
          <section class="op-about"><h3 class="label">About ${esc(lesson.title)}</h3><div class="lesson-body">${lesson.body.map(p => `<p>${esc(p)}</p>`).join('')}</div></section>
        </div>
      </div>`;
    const $ = (s) => view.querySelector(s);
    const board = new LearnBoard($('.lb-host'), {
      onMove: mv => ex && ex.onMove(mv),
      onIllegal: (f, t, p) => ex && ex.onIllegal(f, t, p),
    });
    let step = 'watch', ex = null, n = 0, timer = null;     // n: how many moves are on the board while watching

    const coach = (label, text, todo) => {
      $('.coach-label').textContent = label; $('.coach-text').textContent = text; $('.coach-do').textContent = todo || '';
    };
    const buttons = (list) => {
      $('.ex-controls').innerHTML = list.map(([act, text, kind]) => `<button class="btn ${kind || 'ghost'}" data-act="${act}">${text}</button>`).join('');
    };
    const offer = (list) => {                 // what to do once a step is finished
      $('.ex-next').innerHTML = list.map(([act, text], i) => (act === 'go'
        ? `<a class="btn${i ? '' : ' primary'}" ${href(after.sub)}>${esc(text)}</a>`
        : `<button class="btn${i ? '' : ' primary'}" data-act="${act}">${text}</button>`)).join('');
    };
    function movesList(done, shown) {         // done: moves on the board; shown: how many may be read
      const cell = (p, i) => {
        const cls = i === done - 1 ? ' class="cur" aria-current="true"' : i >= done ? ' class="ahead"' : '';
        return step === 'watch' ? `<button type="button" data-ply="${i + 1}"${cls}>${p.san}</button>` : `<span${cls}>${p.san}</span>`;
      };
      let html = '';
      for (let i = 0; i < shown; i += 2) html += `<li><span class="op-n">${i / 2 + 1}.</span>${cell(plies[i], i)}${i + 1 < shown ? cell(plies[i + 1], i + 1) : ''}</li>`;
      $('.op-moves').innerHTML = html;
    }
    function linesList() {
      let group = null;
      $('.op-lines').innerHTML = lesson.lines.map(l => {
        const st = Store.line(lesson.id, l.id);
        const state = st.memory ? 'Learned' : st.guided ? 'Played along' : st.watch ? 'Watched' : 'New';
        const sub = l.group && l.group !== group ? `<li class="lrow-sub">${esc(group = l.group)}</li>` : '';
        return `${sub}<li><a class="lrow${st.memory ? ' done' : ''}${l === line ? ' here' : ''}"${l === line ? ' aria-current="page"' : ''} ${href(l.id)}>
          <span class="lrow-main"><span class="lrow-title">${esc(l.name)}</span><span class="lrow-sum">${esc(l.summary)}</span></span>
          <span class="lrow-state">${state}</span></a></li>`;
      }).join('') + (lesson.exercises ? `<li class="lrow-sub">When you know the lines</li>
        <li><a class="lrow${Store.line(lesson.id, 'challenges').memory ? ' done' : ''}" ${href('challenges')}>
          <span class="lrow-main"><span class="lrow-title">Challenges</span><span class="lrow-sum">${lesson.exercises.length} positions from these lines where one side went wrong. Best left until last.</span></span>
          <span class="lrow-state">${Store.line(lesson.id, 'challenges').memory ? 'Solved' : `${lesson.exercises.length} to solve`}</span></a></li>` : '');
    }

    // ---- step 1: watch ----
    function pause() { clearTimeout(timer); timer = null; const b = $('[data-act=play]'); if (b) b.textContent = n >= plies.length ? 'Replay' : 'Play'; }
    function show(k) {                        // put the first k moves on the board
      if (k && k === n + 1) board.play(plies[n].uci);
      else {
        board.load(k ? plies[k - 1].fen : undefined, lesson.side);
        board.last = k ? { from: plies[k - 1].from, to: plies[k - 1].to } : null;
        board.render();
      }
      n = k;
      const p = plies[n - 1];
      if (p) coach(`${p.name} · ${p.side}`, p.note, '');
      else coach('Starting position', `You'll play ${you} in this opening. Press Play to see every move with the reason behind it, or Next to go at your own pace.`, '');
      movesList(n, plies.length);
      $('[data-act=prev]').disabled = $('[data-act=start]').disabled = n === 0;
      $('[data-act=next]').disabled = n === plies.length;
      const end = n === plies.length;
      $('.explain').hidden = !end;
      if (end) { pause(); Store.finishStep(lesson, line.id, 'watch'); linesList(); }
      $('.ex-next').hidden = !end;
    }
    function tick() {                         // longer notes stay up longer
      show(n + 1);
      if (n < plies.length) timer = setTimeout(tick, 1400 + 48 * plies[n - 1].note.length);
    }
    function play() {
      if (timer) { pause(); return; }
      if (n === plies.length) show(0);
      $('[data-act=play]').textContent = 'Pause';
      tick();
    }

    // ---- steps 2 and 3: play your side, with arrows and then without ----
    function practise(guided) {
      $('.explain').hidden = true; $('.ex-next').hidden = true; $('.ex-next').innerHTML = '';
      const mine = plies.slice(lead);
      const names = { p: 'pawn', n: 'knight', b: 'bishop', r: 'rook', q: 'queen', k: 'king' };
      const ui = {
        update(x) {
          const i = lead + x.ply, prev = plies[i - 1], now = plies[i];
          $('[data-act=back]').disabled = x.ply === 0 || x.busy;
          if ($('[data-act=hint]')) $('[data-act=hint]').disabled = x.done;
          movesList(i, guided ? plies.length : i);
          if (x.done) return;
          if (guided) coach(prev ? `${prev.name} · ${prev.side}` : `You play ${you}`, prev ? prev.note : 'Follow the arrow on the board.', `Now play ${now.name}. ${now.note}`);
          else coach(`Move ${x.myIndex + 1} of ${x.myTotal}`, prev ? `${prev.side} played ${prev.name}.` : `You play ${you}.`, 'What do you play?');
        },
        feedback(kind, main) {                // right moves need no extra text: the coach moves on
          $('.feedback').hidden = kind !== 'bad'; $('.fb-main').textContent = kind === 'bad' ? main : '';
          if (kind) $('.hint-text').textContent = '';
        },
        hint(text) { $('.hint-text').textContent = text; },
        solved(x) {
          ui.update(x);
          $('.feedback').hidden = true;
          $('.explain').hidden = false; $('.ex-next').hidden = false;
          if (guided) {
            Store.finishStep(lesson, line.id, 'guided');
            coach('Line complete', 'You played the whole line. Now see how much of it stuck, without the arrows.', '');
            offer([['memory', 'Try it from memory'], ['guided', 'Play along again']]);
          } else if (x.helped) {
            coach('Almost', 'You reached the end, but needed a move shown. Once more without that and the line counts as learned.', '');
            offer([['memory', 'Try again'], ['watch', 'Watch it again']]);
          } else {
            Store.finishStep(lesson, line.id, 'memory', line.name, 'Line learned');
            coach('Line learned', 'You played the whole line from memory.', '');
            offer((after ? [['go', after.text]] : []).concat([['memory', 'Play it again']]));
          }
          linesList();
        },
      };
      ex = new Exercise(board, {
        fen: lead ? plies[lead - 1].fen : new Chess().fen(),
        last: lead ? { from: plies[lead - 1].from, to: plies[lead - 1].to } : null,
        line: mine.map(p => p.uci), guided,
        hints: mine.filter((_, i) => i % 2 === 0).map(p => [/[kq]/.test(p.flags) ? 'Get your king to safety.' : `It's a ${names[p.piece]} move, from ${p.from}.`]),
        // A move from another line of this opening is a fine move: say which line it belongs to.
        whyWrong(ply, mv) {
          const p = plies[lead + ply], key = p.before + mv.san, other = (lesson.branches[key] || [])[0];
          return lesson.wrongAt[key] || (other ? `${mv.san} is a good move here, but it belongs to another line: ${other.name}.`
            : guided ? `${mv.san} is legal, but this line plays something else. Follow the arrow.`
            : `${mv.san} is legal, but this line plays something else. Press Hint if you're stuck.`);
        },
      }, ui);
      current.ex = ex;
    }

    function setStep(s) {
      clearTimeout(timer); timer = null;
      if (ex) { ex.dead = true; ex = null; }
      current.ex = null;
      step = s;
      view.querySelectorAll('[data-step]').forEach(b => b.setAttribute('aria-checked', String(b.dataset.step === s)));
      $('.feedback').hidden = true; $('.hint-text').textContent = '';
      if (s === 'watch') {
        buttons([['start', 'Start'], ['prev', 'Back'], ['play', 'Play', 'primary'], ['next', 'Next']]);
        offer([['guided', 'Now play it yourself']].concat(after ? [['go', after.text]] : []));
        board.setLocked(true); show(0);
      } else {
        buttons((s === 'memory' ? [['hint', 'Hint']] : []).concat([['back', 'Back'], ['restart', 'Restart']]));
        practise(s === 'guided');
      }
    }
    const acts = {
      start: () => { show(0); pause(); }, prev: () => { if (n > 0) show(n - 1); pause(); },
      next: () => { if (n < plies.length) show(n + 1); pause(); }, play,
      hint: () => ex.hint(), back: () => ex.back(), restart: () => setStep(step),
      watch: () => setStep('watch'), guided: () => setStep('guided'), memory: () => setStep('memory'),
    };
    $('.lesson-work').addEventListener('click', e => {
      unlockAudio();
      const s = e.target.closest('[data-step]'), a = e.target.closest('[data-act]'), m = e.target.closest('[data-ply]');
      if (s) setStep(s.dataset.step);
      else if (a) {
        const onward = !!a.closest('.ex-next');    // asked first: the step change removes the button
        acts[a.dataset.act]();
        if (onward) backUp();
      }
      else if (m) { show(+m.dataset.ply); pause(); }
    });
    const keys = (e) => {                     // left and right arrows step through the moves
      if (step !== 'watch' || !learnView.contains(view.querySelector('.op-lesson')) || !learnView.offsetParent) return;
      if (e.altKey || e.ctrlKey || e.metaKey || /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName)) return;
      if (e.key === 'ArrowRight') acts.next(); else if (e.key === 'ArrowLeft') acts.prev(); else return;
      e.preventDefault();
    };
    document.addEventListener('keydown', keys);
    current = { board, stop: () => { clearTimeout(timer); document.removeEventListener('keydown', keys); } };
    linesList();
    setStep('watch');
  }


  // ---- the opening explorer: every lesson line as one tree ----
  // #learn/explorer/<san>/<san>/... : the position after those moves, the note
  // on the last one, the moves the lessons play next, and the lines that pass here.
  function explorerView(path) {
    const { L } = content;
    const tree = content.tree || (content.tree = LearnCore.openingTree(L.lessons));
    let sans = path.filter(Boolean);
    while (sans.length && !LearnCore.treeWalk(tree, sans)) sans = sans.slice(0, -1);   // a stale link: keep what's still known
    const node = LearnCore.treeWalk(tree, sans);
    const href = (list) => `#learn/explorer${list.map(x => '/' + encodeURIComponent(x)).join('')}`;
    const goTo = (list) => go('explorer' + list.map(x => '/' + encodeURIComponent(x)).join(''));
    const g = new Chess();
    sans.forEach(x => g.move(x));
    const openings = [...new Set(node.lines.map(r => r.title))];
    const title = !sans.length ? 'Opening explorer' : openings.length === 1
      ? (new Set(node.lines.map(r => r.name)).size === 1 ? `${openings[0]}: ${node.lines[0].name}` : openings[0])
      : `${openings.length} openings`;
    let moves = '';
    sans.forEach((x, i) => {
      if (i % 2 === 0) moves += `<li><span class="op-n">${i / 2 + 1}.</span>`;
      moves += `<a href="${href(sans.slice(0, i + 1))}" data-go="explorer${sans.slice(0, i + 1).map(y => '/' + encodeURIComponent(y)).join('')}"${i === sans.length - 1 ? ' class="cur" aria-current="true"' : ''}>${esc(x)}</a>`;
      if (i % 2 === 1 || i === sans.length - 1) moves += '</li>';
    });
    const kids = Object.values(node.children).sort((a, b) => b.lines.length - a.lines.length);
    const next = kids.map(k => {
      const ops = [...new Set(k.lines.map(r => r.title))];
      return `<li><a class="lrow" href="${href(sans.concat(k.san))}" data-go="explorer${sans.concat(k.san).map(y => '/' + encodeURIComponent(y)).join('')}">
        <span class="lrow-n ex-san">${moveNo(sans.length)}${esc(k.san)}</span>
        <span class="lrow-main"><span class="lrow-title">${esc(ops.join(', '))}</span><span class="lrow-sum">${k.lines.length === 1 ? esc(k.lines[0].name) : `${k.lines.length} lines`}</span></span></a></li>`;
    }).join('');
    const lines = node.lines.map(r => `<li><a class="lrow" href="#learn/lessons/${r.lesson}/${r.line}" data-go="lessons/${r.lesson}/${r.line}">
        <span class="lrow-main"><span class="lrow-title">${esc(r.name)}</span><span class="lrow-sum">${esc(r.title)} · as ${r.side === 'w' ? 'White' : 'Black'}</span></span>
        <span class="lrow-state">${Store.line(r.lesson, r.line).memory ? 'Learned' : 'Open'}</span></a></li>`).join('');
    view.innerHTML = `
      <div class="lesson op-lesson explorer">
        <div class="lesson-board"><div class="lb-host"></div></div>
        <div class="lesson-intro">
          <p class="crumbs"><a href="#learn" data-go="">Lessons</a> <span aria-hidden="true">/</span> Opening explorer</p>
          <h2 class="lesson-title">${esc(title)}</h2>
          <div class="lesson-body"><p>${sans.length ? esc(node.note) : 'Every line taught in the opening lessons, as one tree. Click a move, or play it on the board, to see why it is played and where it leads.'}</p></div>
        </div>
        <div class="lesson-work">
          <div class="ex-controls ex-nav">
            <a class="btn ghost" href="${href([])}" data-go="explorer"${sans.length ? '' : ' aria-disabled="true"'}>Start</a>
            <a class="btn ghost" href="${href(sans.slice(0, -1))}" data-go="explorer${sans.slice(0, -1).map(y => '/' + encodeURIComponent(y)).join('')}"${sans.length ? '' : ' aria-disabled="true"'}>Back</a>
            <a class="btn ghost" href="#analysis/${g.fen().replace(/ /g, '_')}">Analyse</a>
            <a class="btn ghost" href="#learn/practice" data-go="practice">Practise</a>
          </div>
          <ol class="op-moves ex-path" aria-label="Moves">${moves || '<li class="an-empty">Starting position</li>'}</ol>
          <p class="feedback bad ex-msg" aria-live="polite" hidden></p>
          <section><h3 class="label ex-h">${kids.length ? 'Moves the lessons play next' : 'The lines end here'}</h3>
            ${kids.length ? `<ol class="lrows ex-next-moves">${next}</ol>` : '<p class="lesson-body">Practise the lines that reach this position, or take the position to the Analysis board.</p>'}</section>
        </div>
        <div class="op-more">
          <section><h3 class="label">${node.lines.length === 1 ? 'The line through this position' : `${node.lines.length} lines through this position`}</h3><ol class="lrows op-lines">${lines}</ol></section>
        </div>
      </div>`;
    const board = new LearnBoard(view.querySelector('.lb-host'), {
      onMove: mv => {
        if (node.children[mv.san]) { goTo(sans.concat(mv.san)); return; }
        const msg = view.querySelector('.ex-msg');
        msg.hidden = false; msg.textContent = `${mv.san} isn't played in any of the lessons here.`;
        setTimeout(() => { board.undo(); board.render(); }, 500);
      },
    });
    const side = node.lines.every(r => r.side === 'b') && sans.length ? 'b' : 'w';
    board.load(g.fen(), side);
    const h = g.history({ verbose: true }), last = h[h.length - 1];
    if (last) { board.last = { from: last.from, to: last.to }; board.render(); }
    view.querySelectorAll('[aria-disabled=true]').forEach(a => a.addEventListener('click', e => { e.preventDefault(); e.stopPropagation(); }, true));
    current = { board };
  }

  // ---- repertoire practice: lines from memory, the shakiest ones first ----
  const practiceFilter = { side: 'all', lesson: 'all' };
  function practiceView() {
    const { L } = content;
    const ops = L.lessons.filter(l => l.lines);
    const pool = () => ops.filter(l => (practiceFilter.side === 'all' || l.side === practiceFilter.side) && (practiceFilter.lesson === 'all' || l.id === practiceFilter.lesson))
      .flatMap(l => l.lines.map(ln => l.id + '/' + ln.id));
    const N = 5;
    let queue = [], done = [], ex = null, at = 0;   // at: index in queue of the line on the board
    view.innerHTML = `
      <div class="lesson op-lesson practice">
        <div class="lesson-board"><div class="lb-host"></div></div>
        <div class="lesson-intro">
          <p class="crumbs"><a href="#learn" data-go="">Lessons</a> <span aria-hidden="true">/</span> Practise your openings</p>
          <h2 class="lesson-title pr-title">Practise your openings</h2>
          <div class="lesson-body"><p class="pr-sub">Lines from the opening lessons, played from memory: your side's moves are up to you, and the other side answers. Lines you slipped on, haven't tried, or haven't seen for a while come up more often.</p></div>
        </div>
        <div class="lesson-work">
          <div class="pr-opts">
            <div class="opp-switch pr-side" role="radiogroup" aria-label="Side">
              ${[['all', 'Both sides'], ['w', 'As White'], ['b', 'As Black']].map(([v, t]) => `<button type="button" role="radio" data-side="${v}">${t}</button>`).join('')}
            </div>
            <div class="optrow pz-theme"><select aria-label="Opening" class="pr-lesson"><option value="all">All openings</option>${ops.map(l => `<option value="${l.id}">${esc(l.title)} (${l.side === 'w' ? 'White' : 'Black'})</option>`).join('')}</select></div>
          </div>
          <div class="objective coach" aria-live="polite"><p class="label coach-label"></p><p class="coach-text"></p><p class="coach-do"></p></div>
          <div class="feedback bad" aria-live="polite" hidden><p class="fb-main"></p></div>
          <p class="hint-text" aria-live="polite"></p>
          <div class="ex-controls pr-controls"><button class="btn ghost" data-act="hint">Hint</button><button class="btn ghost" data-act="restart">Restart line</button><button class="btn ghost" data-act="skip">Skip line</button><button class="btn ghost" data-act="new">New session</button></div>
          <ol class="op-moves" aria-label="Moves"></ol>
          <div class="ex-next"></div>
        </div>
        <div class="op-more"><section><h3 class="label">This session</h3><ol class="lrows pr-list"></ol></section></div>
      </div>`;
    const $ = (q) => view.querySelector(q);
    const board = new LearnBoard($('.lb-host'), { onMove: mv => ex && ex.onMove(mv), onIllegal: (f, t, p) => ex && ex.onIllegal(f, t, p) });
    current = { board };
    const coach = (label, text, todo) => { $('.coach-label').textContent = label; $('.coach-text').textContent = text; $('.coach-do').textContent = todo || ''; };
    const find = (key) => { const [lid, id] = key.split('/'); const lesson = ops.find(l => l.id === lid); return { lesson, line: lesson.lines.find(x => x.id === id) }; };
    function list() {
      $('.pr-list').innerHTML = queue.map((key, i) => {
        const { lesson, line } = find(key), r = done[i], st = Store.practice(key);
        const slips = (n) => `${n} slip${n === 1 ? '' : 's'}`;
        const state = r ? (r.skipped ? 'Skipped' : r.errors ? `${r.errors} wrong${r.helped ? ', hint' : ''}` : r.helped ? 'With a hint' : 'Clean') : i === done.length ? 'Now' : st ? `Last time: ${st.lastMisses ? slips(st.lastMisses) : 'clean'}` : 'New';
        return `<li><span class="lrow${r && !r.errors && !r.helped ? ' done' : ''}${i === done.length ? ' here' : ''}"><span class="lrow-n">${i + 1}</span><span class="lrow-main"><span class="lrow-title">${esc(line.name)}</span><span class="lrow-sum">${esc(lesson.title)} · as ${lesson.side === 'w' ? 'White' : 'Black'}</span></span><span class="lrow-state">${state}</span></span></li>`;
      }).join('');
    }
    function session() {
      const keys = pool(), now = Date.now();
      queue = LearnCore.pickWeighted(keys, k => LearnCore.practiceWeight(Store.practice(k), now), N);
      done = [];
      view.querySelectorAll('[data-side]').forEach(b => b.setAttribute('aria-checked', String(b.dataset.side === practiceFilter.side)));
      $('.pr-lesson').value = practiceFilter.lesson;
      if (!queue.length) { coach('Nothing to practise', 'No opening lines match this choice.', ''); list(); return; }
      start();
    }
    function start() {
      if (ex) ex.dead = true;
      $('.ex-next').innerHTML = ''; $('.feedback').hidden = true; $('.hint-text').textContent = '';
      at = Math.min(done.length, queue.length - 1);
      const key = queue[at], { lesson, line } = find(key);
      const plies = expand(lesson)[line.id], lead = lesson.side === 'w' ? 0 : 1, mine = plies.slice(lead);
      const you = lesson.side === 'w' ? 'White' : 'Black';
      $('.pr-title').textContent = `${lesson.title}: ${line.name}`;
      $('.pr-sub').textContent = line.summary;
      list();
      const names = { p: 'pawn', n: 'knight', b: 'bishop', r: 'rook', q: 'queen', k: 'king' };
      const ui = {
        update(x) {
          const i = lead + x.ply, prev = plies[i - 1];
          $('[data-act=hint]').disabled = x.done;
          let html = '';
          for (let k = 0; k < i; k += 2) html += `<li><span class="op-n">${k / 2 + 1}.</span><span>${plies[k].san}</span>${k + 1 < i ? `<span>${plies[k + 1].san}</span>` : ''}</li>`;
          $('.op-moves').innerHTML = html;
          if (!x.done) coach(`Line ${at + 1} of ${queue.length} · move ${x.myIndex + 1} of ${x.myTotal}`, prev ? `${prev.side} played ${prev.name}.` : `You play ${you}.`, 'What do you play?');
        },
        feedback(kind, main) { $('.feedback').hidden = kind !== 'bad'; $('.fb-main').textContent = kind === 'bad' ? main : ''; if (kind) $('.hint-text').textContent = ''; },
        hint(text) { $('.hint-text').textContent = text; },
        solved(x) {
          ui.update(x);
          $('.feedback').hidden = true;
          const misses = x.errors + (x.helped ? 1 : 0);
          Store.practiced(key, misses);
          done.push({ errors: x.errors, helped: x.helped });
          coach(misses ? 'Line finished' : 'Line played cleanly', misses ? `${x.errors ? `${x.errors} wrong move${x.errors > 1 ? 's' : ''}` : 'You needed a hint'}. This line will come up again soon.` : line.explain, '');
          list();
          const more = done.length < queue.length;
          $('.ex-next').innerHTML = more ? '<button class="btn primary" data-act="next">Next line</button>'
            : `<button class="btn primary" data-act="new">Another session</button><a class="btn" href="#learn/lessons/${lesson.id}/${line.id}" data-go="lessons/${lesson.id}/${line.id}">Study this line</a>`;
          if (!more) {
            const clean = done.filter(r => !r.errors && !r.helped).length;
            coach('Session complete', `${clean} of ${done.length} lines played cleanly. The ones you slipped on are weighted to come up again next time.`, '');
          }
        },
      };
      ex = new Exercise(board, {
        fen: lead ? plies[lead - 1].fen : new Chess().fen(),
        last: lead ? { from: plies[lead - 1].from, to: plies[lead - 1].to } : null,
        line: mine.map(p => p.uci),
        hints: mine.filter((_, i) => i % 2 === 0).map(p => [/[kq]/.test(p.flags) ? 'Get your king to safety.' : `It's a ${names[p.piece]} move, from ${p.from}.`]),
        whyWrong(ply, mv) {
          const p = plies[lead + ply], k = p.before + mv.san, other = (lesson.branches[k] || [])[0];
          return lesson.wrongAt[k] || (other ? `${mv.san} is good too, but it's the ${other.name}. This time, play the ${line.name}.` : `${mv.san} isn't the move in this line. Press Hint if you're stuck.`);
        },
      }, ui);
      board.orientation = lesson.side === 'w' ? 'white' : 'black'; board.render();
      current.ex = ex;
    }
    $('.lesson-work').addEventListener('click', e => {
      unlockAudio();
      const s = e.target.closest('[data-side]'), a = e.target.closest('[data-act]');
      if (s) { practiceFilter.side = s.dataset.side; practiceFilter.lesson = 'all'; session(); return; }
      if (!a) return;
      if (!queue.length && a.dataset.act !== 'new') return;
      const finished = done.length > at;   // the line on the board is already played
      ({ hint: () => ex && ex.hint(),
        restart: () => { if (finished) done.length = at; start(); },
        skip: () => { if (!finished) done.push({ errors: 0, helped: true, skipped: true }); done.length < queue.length ? start() : session(); },
        next: () => { start(); backUp(); }, new: () => session() })[a.dataset.act]();
    });
    $('.pr-lesson').addEventListener('change', e => {
      practiceFilter.lesson = e.target.value;
      const l = ops.find(x => x.id === e.target.value);
      if (l) practiceFilter.side = l.side;
      session();
    });
    session();
  }

  // ---- puzzles ----
  // Puzzles saved from your own games on the Review tab (static/review.js
  // writes them to this key). They use the same format as puzzles.json, sit
  // after the built-in ones, and stay in this browser.
  const MINE_KEY = 'rlchess.mypuzzles.v1';
  function readMine() {
    try { const a = JSON.parse(localStorage.getItem(MINE_KEY) || '[]'); return Array.isArray(a) ? a.filter(p => p && p.fen && p.line) : []; }
    catch (e) { return []; }
  }
  function syncMine(focus) {
    if (focus) { filter.level = 'yours'; filter.theme = 'all'; saveFilter(); }
    if (!content) return;
    content.P.puzzles = content.P.official.concat(readMine());
  }
  function removeMine(id) {
    try { localStorage.setItem(MINE_KEY, JSON.stringify(readMine().filter(p => p.id !== id))); } catch (e) { /* ok */ }
    syncMine();
  }
  const THEME_ORDER = ['Mate in 1', 'Mate in 2', 'Mate in 3', 'Fork', 'Pin', 'Skewer', 'Hanging piece',
    'Discovered attack', 'In-between move', 'Defence', 'Winning material', 'Combination', 'Promotion', 'Endgame'];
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

  // ---- the daily puzzle: one of the built-in puzzles, the same for everyone on a given day ----
  const today = () => LearnCore.dayKey(new Date());
  const dailyPuzzle = () => LearnCore.dailyPick(today(), content.P.official);
  function dailyCard() {
    const pz = dailyPuzzle();
    if (!pz) return '';
    const st = Store.streak();
    const date = new Date().toLocaleDateString(undefined, { weekday: 'long', month: 'long', day: 'numeric' });
    const cta = st.today ? 'Solved: see it again' : st.current ? 'Keep your streak going' : 'Solve today\u2019s puzzle';
    return `<section class="pz-daily${st.today ? ' done' : ''}">
        <div class="pz-daily-main">
          <p class="label">Daily puzzle</p>
          <h2>${esc(date)}</h2>
          <p class="pz-daily-sum">${esc(LEVEL_NAMES[pz.level])} · ${esc(sideName(pz.fen))} to move · ${st.today ? 'solved today' : 'a new one every day'}</p>
        </div>
        <dl class="pz-streak">
          <div><dt>Streak</dt><dd>${st.current}<span> ${st.current === 1 ? 'day' : 'days'}</span></dd></div>
          <div><dt>Best</dt><dd>${st.best}</dd></div>
        </dl>
        <a class="btn${st.today ? '' : ' primary'}" href="#puzzles/daily" data-go="puzzles/daily">${cta}</a>
      </section>`;
  }

  function puzzlesList() {
    const { P } = content;
    const themes = THEME_ORDER.filter(t => P.puzzles.some(p => p.themes.includes(t)));
    const list = filtered();
    const solvedN = list.filter(p => (Store.puzzle(p.id) || {}).solved).length;
    const lv = ['all', 'beginner', 'intermediate', 'advanced'].concat(P.puzzles.some(p => p.level === 'yours') ? ['yours'] : []);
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
        ${dailyCard()}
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
    const daily = pz === dailyPuzzle();     // today's daily, however it was opened
    const themes = pz.themes.join(', ');
    view.innerHTML = `
      <div class="puzzle">
        <div class="puzzle-board"><div class="lb-host"></div></div>
        <div class="puzzle-intro">
          <p class="crumbs"><a href="#puzzles" data-go="puzzles">Puzzles</a> <span aria-hidden="true">/</span> ${daily ? `Daily puzzle <span class="crumb-n">${esc(new Date().toLocaleDateString(undefined, { month: 'long', day: 'numeric' }))}</span>` : `Puzzle ${n} <span class="crumb-n">of ${P.puzzles.length}</span>`}</p>
          <h2 class="lesson-title pz-prompt">${esc(promptFor(pz))}</h2>
          <dl class="pz-meta">
            <div><dt>Difficulty</dt><dd>${esc(LEVEL_NAMES[pz.level])}</dd></div>
            <div><dt>${pz.mine ? 'Label' : 'Themes'}</dt><dd class="pz-themes">${daily && !Store.load().daily[today()] ? 'Shown once solved' : esc(themes)}</dd></div>
            ${pz.source ? `<div><dt>Game</dt><dd>${esc(pz.source)}</dd></div>` : ''}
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
            <a class="text-link pz-analyse" href="#analysis/${pz.fen.replace(/ /g, '_')}" hidden>Analyse this position</a>
            ${pz.mine ? '<button type="button" class="text-link" data-act="removemine">Remove this puzzle</button>' : ''}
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
        if (daily) {
          Store.solveDaily(today(), pz.id, clean);
          const st = Store.streak();
          $('.pz-themes').textContent = themes;
          $('.fb-sub').textContent += ` Daily puzzle done: ${st.current === 1 ? 'a 1-day streak. Come back tomorrow to grow it.' : `a ${st.current}-day streak.`}`;
        }
        $('[data-act=nextpz]').classList.add('primary');
        $('.pz-analyse').hidden = false;          // only once solved: the engine would give it away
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
    if (pz.mine) $('[data-act=removemine]').addEventListener('click', () => { removeMine(pz.id); go('puzzles'); });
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
  // Routing: #learn[/lessons[/<id>[/<line>]]] and #puzzles[/<id>]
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
  // #learn/explorer[/<san>...] -> the opening tree; #learn/practice -> repertoire practice;
  // #learn/lessons/<opening>/<line or "challenges"> -> part of an opening;
  // old #learn/puzzles[/<id>] links -> the Puzzles tab.
  function route(sub) {
    const parts = (sub || '').split('/');
    if (parts[0] === 'puzzles') { showTab(parts.join('/'), { replace: true, noScroll: true }); return; }
    const id = parts[0] === 'lessons' ? parts[1] : '';
    const tool = parts[0] === 'explorer' || parts[0] === 'practice' ? parts[0] : '';
    document.querySelector('#learn .learn').classList.toggle('compact', !!id || !!tool);
    if (!prepare(learnView, sub, () => route(sub))) return;
    if (tool === 'explorer') { explorerView(parts.slice(1).map(x => { try { return decodeURIComponent(x); } catch (e) { return x; } })); return; }
    if (tool === 'practice') { practiceView(); return; }
    const lesson = content.L.lessons.find(l => l.id === id);
    if (lesson && lesson.lines && !(parts[2] === 'challenges' && lesson.exercises)) openingView(id, parts[2]);
    else if (id) lessonView(id); else catalog();
  }
  // #puzzles -> list; #puzzles/<id> -> a puzzle
  function routePuzzles(sub) {
    const id = (sub || '').split('/')[0];
    document.querySelector('#puzzles .learn').classList.toggle('compact', !!id);
    if (!prepare(puzzlesView, sub, () => routePuzzles(sub))) return;
    syncMine();                               // puzzles saved on the Review tab since the last visit
    const daily = id === 'daily' && dailyPuzzle();
    if (daily) puzzleView(daily.id); else if (id && id !== 'daily') puzzleView(id); else puzzlesList();
  }

  window.Learn = { route, routePuzzles, Board: LearnBoard, syncMine };
  // index.html ran its first showTab before this file loaded: catch up.
  const sub = location.hash.slice(1).split('/').slice(1).join('/');
  if (document.getElementById('learn').classList.contains('active')) route(sub);
  if (document.getElementById('puzzles').classList.contains('active')) routePuzzles(sub);
})();
