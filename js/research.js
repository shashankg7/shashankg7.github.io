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
