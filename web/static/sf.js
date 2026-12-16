// =============================================================================
// static/sf.js: Stockfish in the visitor's browser, for the Review tab
//
// Runs the unmodified single-threaded "lite" build of Stockfish 19 from
// static/stockfish/ (GPL-3.0, see the README there) in a few Web Workers and
// talks UCI to them. Nothing is downloaded until the first review.
//
//   const sf = new StockfishPool();
//   await sf.ready();                                  // rejects if it can't run here
//   await sf.search(fen, { depth, multipv, moves });   // [{ uci, cp, mate }], best first
//   sf.close();                                        // stops everything at once
//
// The Analysis tab also asks for whole lines and live updates:
//   sf.search(fen, { depth, multipv, pv: true, onInfo: (rows, depth) => ... })   // rows carry pv: [uci, ...]
//   sf.stop();                                         // ends the running searches early (they still resolve)
//
// parseInfo is pure, so tests/sf.test.js runs it (and the real engine) in Node.
// =============================================================================
(function (root) {
  'use strict';
  const DIR = 'static/stockfish/stockfish-19-lite-single';
  const LOAD_MS = 30000;         // per worker, once the file itself is downloaded

  // One UCI "info" line -> { index, uci, cp, mate }, or null if it carries no
  // exact score. Scores are from the side to move; a mate is +-10000 cp.
  function parseInfo(line) {
    if (!/^info .*\bpv /.test(line) || /\b(lower|upper)bound\b/.test(line)) return null;
    const score = line.match(/\bscore (cp|mate) (-?\d+)/), pv = line.match(/\bpv (\S+)/);
    if (!score || !pv) return null;
    const n = +score[2], index = line.match(/\bmultipv (\d+)/);
    return Object.assign({ index: index ? +index[1] : 1, uci: pv[1] },
      score[1] === 'mate' ? { cp: n > 0 ? 10000 : -10000, mate: n } : { cp: n, mate: null });
  }

  // One worker: a UCI session that runs one search at a time.
  class Engine {
    constructor() {
      this.w = new Worker(DIR + '.js');
      this.onLine = null;
      this.fail = null;
      this.w.onmessage = e => { if (this.onLine) this.onLine(String(e.data)); };
      this.w.onerror = e => { if (this.fail) this.fail(new Error(e.message || 'Stockfish stopped')); };
    }
    // Send commands and feed every line to `take` until it returns true.
    talk(cmds, take, ms) {
      return new Promise((resolve, reject) => {
        const end = (fn, x) => { clearTimeout(timer); this.onLine = this.fail = null; fn(x); };
        const timer = setTimeout(() => end(reject, new Error('Stockfish took too long')), ms);
        this.fail = e => end(reject, e);
        this.onLine = line => { if (take(line)) end(resolve); };
        cmds.forEach(c => this.w.postMessage(c));
      });
    }
    init() { return this.talk(['uci', 'isready'], l => l === 'readyok', LOAD_MS); }
    async search(fen, { depth, multipv = 1, moves = null, ms = 8000, pv = false, onInfo = null }) {
      const found = [];
      let shown = 0;
      await this.talk([
        'ucinewgame',            // a clean table, so a position scores the same whatever ran before it
        'setoption name MultiPV value ' + multipv,
        'position fen ' + fen,
        `go depth ${depth} movetime ${ms}` + (moves ? ' searchmoves ' + moves.join(' ') : ''),
      ], line => {
        const r = parseInfo(line);
        if (r) {
          if (pv) r.pv = line.match(/\bpv (.+)$/)[1].trim().split(/\s+/);
          found[r.index - 1] = r;
          // Report each depth once every line of it is in (the last multipv line closes a depth).
          const d = +(line.match(/\bdepth (\d+)/) || [0, 0])[1];
          if (onInfo && d > shown && r.index === Math.min(multipv, found.filter(Boolean).length)) { shown = d; onInfo(tidy(found, pv), d); }
        }
        return line.startsWith('bestmove');
      }, ms + 20000);
      return tidy(found, pv);
    }
  }
  const tidy = (found, pv) => found.filter(Boolean).map(({ uci, cp, mate, pv: line }) => (pv ? { uci, cp, mate, pv: line } : { uci, cp, mate }))
    .sort((a, b) => rank(b) - rank(a));
  // Order scores with shorter mates first (and the slowest loss best).
  const rank = r => (r.mate == null ? r.cp : r.mate > 0 ? 1e6 - r.mate : -1e6 - r.mate);

  class StockfishPool {
    constructor(size) {
      this.size = size || Math.max(1, Math.min(3, Math.floor((navigator.hardwareConcurrency || 2) / 2)));
      this.engines = []; this.idle = []; this.waiting = []; this.closed = false; this.loading = null;
    }
    ready() { return this.loading || (this.loading = this._load()); }
    async _load() {
      if (typeof Worker === 'undefined' || typeof WebAssembly === 'undefined') throw new Error('no WebAssembly here');
      const r = await fetch(DIR + '.wasm');   // fails fast if it's missing; the workers then load it from cache
      if (!r.ok) throw new Error('HTTP ' + r.status);
      await r.arrayBuffer();
      if (this.closed) throw new Error('closed');
      this.engines = Array.from({ length: this.size }, () => new Engine());
      await Promise.all(this.engines.map(e => e.init()));
      this.idle = this.engines.slice();
    }
    async search(fen, opts) {
      await this.ready();
      if (this.closed) throw new Error('closed');
      const e = this.idle.pop() || await new Promise((res, rej) => this.waiting.push({ res, rej }));
      try { return await e.search(fen, opts); }
      finally { const next = this.waiting.shift(); if (next) next.res(e); else this.idle.push(e); }
    }
    stop() { this.engines.forEach(e => { if (e.onLine) e.w.postMessage('stop'); }); }
    close() {
      this.closed = true;
      this.engines.forEach(e => { e.w.terminate(); if (e.fail) e.fail(new Error('closed')); });
      this.waiting.splice(0).forEach(x => x.rej(new Error('closed')));
    }
  }

  root.StockfishPool = StockfishPool;
  if (typeof module !== 'undefined' && module.exports) module.exports = { parseInfo, rank };
})(typeof window !== 'undefined' ? window : globalThis);
