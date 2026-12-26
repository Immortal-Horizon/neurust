// Remember a manual choice; otherwise follow the operating system.
(() => {
  const node = document.documentElement;
  const key = 'neurust:theme';
  const scheme = matchMedia('(prefers-color-scheme: dark)');
  let choice;
  try { choice = localStorage.getItem(key); } catch { /* File or private window */ }
  function paint() {
    const dark = choice === 'dark' || (choice !== 'light' && scheme.matches);
    node.dataset.partowMode = dark ? 'dark' : 'light';
    document.querySelector('#theme')?.setAttribute('aria-pressed', String(dark));
  }
  paint();
  if (scheme.addEventListener) scheme.addEventListener('change', paint);
  document.addEventListener('DOMContentLoaded', () => {
    const button = document.querySelector('#theme');
    paint();
    button.hidden = false;
    button.addEventListener('click', () => {
      choice = node.dataset.partowMode === 'light' ? 'dark' : 'light';
      paint();
      try { localStorage.setItem(key, choice); } catch { /* Keep the in-page choice */ }
    });
  });
})();
