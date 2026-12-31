(() => {
  'use strict';
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const canPreload = window.matchMedia('(any-hover: hover)').matches &&
    !reducedMotion.matches && !navigator.connection?.saveData;
  const loadPreview = (video) => {
    if (video.hasAttribute('src')) return;
    video.preload = 'auto';
    video.src = video.dataset.preview;
  };
  const nearby = canPreload && 'IntersectionObserver' in window
    ? new IntersectionObserver((entries, observer) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          observer.unobserve(entry.target);
          if (!reducedMotion.matches) loadPreview(entry.target);
        }
      }, { rootMargin: '800px 0px' })
    : null;

  document.querySelectorAll('.research-preview').forEach((link) => {
    const video = link.querySelector('video');
    if (nearby) nearby.observe(video);
    else if (canPreload) loadPreview(video);
    const stop = () => {
      video.pause();
      link.classList.remove('is-playing');
    };
    link.addEventListener('pointerenter', (event) => {
      if (event.pointerType !== 'mouse' || reducedMotion.matches) return;
      loadPreview(video);
      video.play().then(() => {
        if (!video.paused) link.classList.add('is-playing');
      }).catch(() => { /* The illustration still links to the full video. */ });
    });
    link.addEventListener('pointerleave', stop);
    link.addEventListener('click', stop);
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) stop();
    });
    reducedMotion.addEventListener('change', stop);
  });

  const controls = document.querySelector('[data-publication-controls]');
  if (!controls) return;
  const yearNav = document.querySelector('.publication-years');
  if (!yearNav) return;
  const normalize = (value) => value.normalize('NFKD').replace(/[\u0300-\u036f]/g, '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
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
      const title = sibling.querySelector('.pub-title');
      const text = normalize(sibling.textContent + ' ' + currentYear.element.textContent);
      const entry = { element: sibling, text, topics: (title?.dataset.topics || '').split(' ') };
      sibling.querySelectorAll('a').forEach((link) => {
        if (!link.textContent.includes('voice by elevenlabs.io')) return;
        link.textContent = '1 min reel';
        const credit = document.createElement('span');
        credit.className = 'publication-credit';
        credit.textContent = ' · voice by elevenlabs.io';
        link.after(credit);
      });
      entries.push(entry);
      currentYear.entries.push(entry);
    }
    sibling = sibling.nextElementSibling;
  }
  const search = controls.querySelector('input');
  const count = controls.querySelector('[role="status"]');
  const featured = document.querySelector('.selected-research--compact');
  let topic = 'all';
  const update = () => {
    const words = normalize(search.value).split(' ').filter(Boolean);
    if (featured) featured.hidden = words.length > 0 || topic !== 'all';
    let visible = 0;
    entries.forEach((entry) => {
      const match = words.every((word) => entry.text.includes(word)) && (topic === 'all' || entry.topics.includes(topic));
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
