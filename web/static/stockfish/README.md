# Stockfish 19 (lite, single-threaded)

The Review tab runs this engine in the visitor's browser (`web/static/sf.js` talks to it over UCI
in a Web Worker).

- `stockfish-19-lite-single.js` and `.wasm` are unmodified copies from the npm package
  [`stockfish` 19.0.2](https://www.npmjs.com/package/stockfish/v/19.0.2).
- Source code: <https://github.com/nmrugg/stockfish.js/tree/v19.0.2>, based on
  [Stockfish](https://github.com/official-stockfish/Stockfish). The network is by Chris Bao (sscg13).
- Licence: **GPL-3.0**, in `Copying.txt`. It covers the files in this folder. The rest of this
  repository is MIT licensed (see `LICENSE` at the root).
