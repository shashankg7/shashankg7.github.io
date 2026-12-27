(() => {
  'use strict';
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  document.querySelectorAll('.research-preview').forEach((button) => {
    const video = button.querySelector('video');
    let pinned = false;
    let requested = false;
    const stop = () => {
      requested = false;
      video.pause();
      button.classList.remove('is-playing');
      button.setAttribute('aria-pressed', 'false');
    };
    const play = () => {
      requested = true;
      if (!video.src) video.src = video.dataset.src;
      video.play().then(() => {
        if (!requested) { video.pause(); return; }
        button.classList.add('is-playing');
        button.setAttribute('aria-pressed', 'true');
      }).catch(stop);
    };
    button.addEventListener('pointerenter', (event) => {
      if (event.pointerType === 'mouse' && !reducedMotion.matches) play();
    });
    button.addEventListener('pointerleave', () => { if (!pinned) stop(); });
    button.addEventListener('click', () => {
      pinned = !pinned;
      if (pinned) play(); else stop();
    });
    button.addEventListener('blur', () => { pinned = false; stop(); });
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) { pinned = false; stop(); }
    });
    reducedMotion.addEventListener('change', () => { pinned = false; stop(); });
  });

  const controls = document.querySelector('[data-publication-controls]');
  if (!controls) return;
  const yearNav = document.querySelector('.publication-years');
  if (!yearNav) return;
  const entries = [];
  const years = [];
  let currentYear = null;
  let sibling = yearNav.nextElementSibling;
  while (sibling && sibling.tagName !== 'H3') {
    if (sibling.matches('h4[id^="year-"]')) {
      currentYear = { element: sibling, entries: [] };
      sibling.classList.add('publication-year');
      years.push(currentYear);
    } else if (sibling.tagName === 'P' && currentYear) {
      sibling.classList.add('publication-entry');
      const text = sibling.textContent.toLowerCase();
      const entry = { element: sibling, text };
      entries.push(entry);
      currentYear.entries.push(entry);
    }
    sibling = sibling.nextElementSibling;
  }
  const search = controls.querySelector('input');
  const count = controls.querySelector('[role="status"]');
  let topic = 'all';
  const topics = {
    ranking: /rank|search|retrieval/,
    evaluation: /off-policy|control variate|counterfactual|baseline|a\/b testing/,
    generative: /diffusion|generative/,
    language: /text|tweet|social media|drug|hate speech|news|recommend/
  };
  const update = () => {
    const query = search.value.trim().toLowerCase();
    let visible = 0;
    entries.forEach((entry) => {
      const match = entry.text.includes(query) && (topic === 'all' || topics[topic].test(entry.text));
      entry.element.hidden = !match;
      if (match) visible++;
    });
    years.forEach((year) => {
      year.element.hidden = year.entries.every((entry) => entry.element.hidden);
      const link = yearNav.querySelector('a[href="#' + year.element.id + '"]');
      if (link) link.hidden = year.element.hidden;
    });
    count.textContent = `${visible} of ${entries.length} publications${visible === 0 ? ' — try another search.' : ''}`;
  };
  controls.querySelectorAll('[data-topic]').forEach((button) => {
    button.addEventListener('click', () => {
      topic = button.dataset.topic;
      controls.querySelectorAll('[data-topic]').forEach((item) => item.setAttribute('aria-pressed', String(item === button)));
      update();
    });
  });
  search.addEventListener('input', update);
  controls.hidden = false;
  update();
})();
