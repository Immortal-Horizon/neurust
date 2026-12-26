// Progressive enhancements only. The guides, examples and default manifest are HTML.
(() => {
  'use strict';
  const $ = (selector, root = document) => root.querySelector(selector);
  const all = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  function setupCopy(button) {
    const sample = button.closest('.sample');
    const code = $('code', sample);
    const label = $('span', button);
    const name = $('.filebar > span', sample)?.textContent || 'install command';
    const notice = $('#notice');
    let timer;
    button.hidden = false;
    button.setAttribute('aria-label', `Copy ${name}`);
    button.addEventListener('click', async () => {
      clearTimeout(timer);
      let copied = false;
      try {
        await navigator.clipboard.writeText(code.textContent);
        copied = true;
      } catch {
        // Some local previews and private windows only allow a selection-based copy.
        const range = document.createRange();
        range.selectNodeContents(code);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        try { copied = document.execCommand('copy'); } catch { /* Leave it selected. */ }
        if (copied) selection.removeAllRanges();
      }
      label.textContent = copied ? 'Copied' : 'Selected';
      button.toggleAttribute('data-done', true);
      notice.textContent = copied ? `Copied ${name}.` : 'Text selected. Use your device’s Copy command.';
      timer = setTimeout(() => {
        button.removeAttribute('data-done');
        label.textContent = 'Copy';
        notice.textContent = '';
      }, 2200);
    });
  }

  function setupExamples(list) {
    const tabs = all('.tab', list);
    const panels = tabs.map(tab => $(tab.hash));
    list.setAttribute('role', 'tablist');
    list.setAttribute('aria-labelledby', 'inside');
    const small = matchMedia('(max-width: 760px)');
    function orientation() {
      list.setAttribute('aria-orientation', small.matches ? 'horizontal' : 'vertical');
    }
    orientation();
    small.addEventListener?.('change', orientation);
    function select(index) {
      tabs.forEach((tab, i) => {
        tab.tabIndex = i === index ? 0 : -1;
        tab.setAttribute('aria-selected', String(i === index));
        panels[i].hidden = i !== index;
      });
    }
    tabs.forEach((tab, i) => {
      tab.setAttribute('role', 'tab');
      tab.setAttribute('aria-controls', panels[i].id);
      panels[i].setAttribute('role', 'tabpanel');
      panels[i].tabIndex = 0;
      tab.addEventListener('click', event => {
        event.preventDefault();
        select(i);
      });
      tab.addEventListener('keydown', event => {
        const keys = {
          ArrowDown: i + 1, ArrowRight: i + 1, ArrowUp: i - 1, ArrowLeft: i - 1,
          Home: 0, End: tabs.length - 1, ' ': i
        };
        if (!(event.key in keys) || event.altKey || event.metaKey || event.ctrlKey) return;
        event.preventDefault();
        const index = (keys[event.key] + tabs.length) % tabs.length;
        select(index);
        tabs[index].focus();
      });
    });
    const hashIndex = () => tabs.findIndex(tab => tab.hash === location.hash);
    select(Math.max(0, hashIndex()));
    addEventListener('hashchange', () => {
      const index = hashIndex();
      if (index < 0) return;
      select(index);
      panels[index].scrollIntoView();
    });
  }

  function setupBuilder(form) {
    const {git, rev} = form.dataset;
    const output = $('#manifest');
    function quoted(text) {
      const span = document.createElement('span');
      span.className = 'string';
      span.textContent = `"${text}"`;
      return span;
    }
    function build() {
      const fields = new FormData(form);
      const base = fields.get('base');
      const crates = base === 'split' ? ['neurust-core', 'neurust-providers'] : [base];
      crates.push(...fields.getAll('extra'));
      output.textContent = '[dependencies]';
      for (const name of crates) {
        output.append(`\n${name} = { git = `, quoted(git), ', rev = ', quoted(rev), ' }');
      }
      const count = crates.length;
      $('#direct').textContent = `${count} direct ${count === 1 ? 'dependency' : 'dependencies'} · dev ${rev.slice(0, 7)}`;
    }
    form.hidden = false;
    form.addEventListener('change', build);
    form.addEventListener('reset', () => requestAnimationFrame(build));
    addEventListener('pageshow', build);
    build();
  }

  function setupTrace(filter) {
    const rows = all('.trace [data-saved]');
    const logged = rows.filter(row => row.dataset.saved === 'true').length;
    function update() {
      rows.forEach(row => { row.hidden = filter.checked && row.dataset.saved === 'false'; });
      $('#trace-count').textContent = filter.checked
        ? `Showing ${logged} logged events. The text fragment is only available live.`
        : `Showing ${rows.length} live events. The log keeps ${logged} of them.`;
    }
    filter.closest('label').hidden = false;
    filter.addEventListener('change', update);
    addEventListener('pageshow', update);
    update();
  }

  function setupGuide(article) {
    const toggle = $('.guide-toggle');
    toggle.hidden = false;
    toggle.addEventListener('click', () => {
      const expanded = toggle.getAttribute('aria-expanded') === 'true';
      toggle.setAttribute('aria-expanded', String(!expanded));
    });

    // Keep the two layouts in sync with the article, without duplicating headings in HTML.
    const nav = document.createElement('nav');
    nav.className = 'toc';
    nav.setAttribute('aria-label', 'On this page');
    const title = document.createElement('p');
    title.className = 'eyebrow';
    title.textContent = 'On this page';
    nav.append(title);
    for (const heading of all('h2[id]', article)) {
      const link = document.createElement('a');
      link.href = '#' + heading.id;
      link.textContent = heading.textContent;
      nav.append(link);
    }
    if (!nav.querySelector('a')) return;
    article.after(nav);
    const local = document.createElement('details');
    local.className = 'local';
    const summary = document.createElement('summary');
    summary.textContent = title.textContent;
    const links = nav.cloneNode(true);
    links.removeAttribute('class');
    links.firstElementChild.remove();
    local.append(summary, links);
    $('.summary', article).after(local);
    setupContents(nav);
  }

  function setupContents(nav) {
    const links = all('a', nav);
    const headings = links.map(link => $(link.hash));
    let current;
    function update() {
      if (!nav.offsetWidth) return;
      const atEnd = Math.ceil(scrollY + innerHeight) >= document.documentElement.scrollHeight;
      let index = 0;
      headings.forEach((heading, i) => {
        if (atEnd || heading.getBoundingClientRect().top <= 72) index = i;
      });
      if (current === links[index]) return;
      current?.removeAttribute('aria-current');
      current = links[index];
      current.setAttribute('aria-current', 'location');
    }
    addEventListener('scroll', update, { passive: true });
    addEventListener('resize', update);
    addEventListener('pageshow', update);
    update();
  }

  function setupSearch(dialog, topics) {
    if (!dialog.showModal || !topics?.length) return;
    const open = $('#find');
    const input = $('#query');
    const hits = $('#hits');
    const count = $('#match-count');
    const root = document.documentElement.dataset.root;
    const normalize = text => text.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
    const index = topics.map(([title, group, path, keywords]) => ({
      title, group, path, name: normalize(title), words: normalize(`${title} ${group} ${keywords}`)
    }));
    function render() {
      const query = normalize(input.value);
      const terms = query.split(' ');
      function score(item) {
        if (item.name === query) return 4;
        if (item.name.startsWith(query)) return 3;
        if (item.name.includes(query)) return 2;
        return terms.every(term => item.name.includes(term)) ? 1 : 0;
      }
      const matches = index.filter(item => terms.every(term => item.words.includes(term)));
      if (query) matches.sort((a, b) => score(b) - score(a));
      hits.replaceChildren();
      for (const item of matches) {
        const link = document.createElement('a');
        const group = document.createElement('span');
        link.href = root + item.path;
        group.textContent = item.group;
        link.append(item.title, group);
        hits.append(link);
      }
      hits.scrollTop = 0;
      const total = matches.length;
      count.textContent = !total ? 'No results. Try “tools”, “SQLite” or “providers”.'
        : query ? `${total} ${total === 1 ? 'result' : 'results'}` : 'All topics';
    }
    function show() {
      input.value = '';
      render();
      dialog.showModal();
      input.focus();
    }
    open.hidden = false;
    open.addEventListener('click', show);
    $('#dismiss').addEventListener('click', () => dialog.close());
    input.addEventListener('input', render);
    dialog.addEventListener('click', event => {
      if (event.target === dialog || event.target.closest('a')) dialog.close();
    });
    dialog.addEventListener('keydown', event => {
      if (event.isComposing) return;
      if (event.key === 'Escape') {
        event.preventDefault();
        dialog.close();
        return;
      }
      if (!hits.childElementCount) return;
      if (event.key === 'Enter' && event.target === input) {
        event.preventDefault();
        hits.firstElementChild.click();
      } else if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
        event.preventDefault();
        const down = event.key === 'ArrowDown';
        const link = event.target.closest('a');
        const next = link ? (down ? link.nextElementSibling : link.previousElementSibling)
          : (down ? hits.firstElementChild : hits.lastElementChild);
        (next || input).focus();
      }
    });
    document.addEventListener('keydown', event => {
      if (dialog.open || event.defaultPrevented || event.isComposing || event.altKey || event.repeat) return;
      if (event.target.isContentEditable || event.target.closest('input, textarea, select')) return;
      const shortcut = event.ctrlKey || event.metaKey;
      if (shortcut ? event.key.toLowerCase() === 'k' : event.key === '/') {
        event.preventDefault();
        show();
      }
    });
  }

  all('button.copy').forEach(setupCopy);
  if ($('.tabs')) setupExamples($('.tabs'));
  if ($('#build')) setupBuilder($('#build'));
  if ($('#replay')) setupTrace($('#replay'));
  if ($('.docs .prose')) setupGuide($('.docs .prose'));
  setupSearch($('#search'), window.neurustTopics);
})();
