// =============================================================================
// Learn: lessons and puzzles (rlchess.xyz/#learn).
//
// Self-contained: its own chess.js games and its own board, so nothing here can
// disturb Play or the engine. It borrows only the page's shared helpers
// (pieceSrc for the piece art, playSound / ensureAudio for the move sounds) and
// the routing in index.html, which calls Learn.route(sub) for #learn/<sub>.
//
// Content lives in static/learn/lessons.json and static/learn/puzzles.json and
// is fetched the first time Learn opens. tools/check_learn_content.py (and the
// test suite) check every FEN and every solution line.
// =============================================================================
(() => {
  const view = document.getElementById('learnView');
  if (!view) return;

  // ---------------------------------------------------------------------------
  // Routing: '' = overview, 'lessons', 'puzzles' (later: 'lessons/<id>', ...)
  // ---------------------------------------------------------------------------
  const go = (sub) => showTab(sub ? 'learn/' + sub : 'learn');

  function setTabs(section) {
    document.querySelectorAll('.learn-tabs [data-learn]').forEach(b =>
      b.setAttribute('aria-selected', String(b.dataset.learn === section)));
  }
  document.querySelectorAll('.learn-tabs [data-learn]').forEach(b =>
    b.addEventListener('click', () => go(b.dataset.learn)));

  function route(sub) {
    const [section] = (sub || '').split('/');
    const known = section === 'lessons' || section === 'puzzles' ? section : '';
    setTabs(known);
    if (known === 'lessons') view.innerHTML = '<p class="learn-loading">Lessons are on their way.</p>';
    else if (known === 'puzzles') view.innerHTML = '<p class="learn-loading">Puzzles are on their way.</p>';
    else view.innerHTML = '<p class="learn-loading">Overview.</p>';
  }

  window.Learn = { route };
  // index.html ran its first showTab before this file loaded: catch up.
  if (document.getElementById('learn').classList.contains('active')) {
    route(location.hash.slice(1).split('/').slice(1).join('/'));
  }
})();
