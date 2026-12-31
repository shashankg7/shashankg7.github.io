(function () {
  var hero = document.querySelector('.hero');
  var finePointer = window.matchMedia('(pointer: fine)').matches;

  var still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var feed = document.querySelector('.feed-items');
  if (feed) {
    const cards = Array.from(feed.children);
    const status = document.querySelector('.feed-status');
    let drag, feedbackTimer;
    function feedback(message) {
      clearTimeout(feedbackTimer);
      status.textContent = message;
      feedbackTimer = setTimeout(() => { status.textContent = ''; }, 6000);
    }
    function reorder(card, target) {
      const from = Array.from(feed.children).indexOf(card);
      const topic = card.querySelector('strong').textContent;
      if (from === target) {
        if (from === 0) feedback(topic + ' is already first. Try moving another topic up.');
        return;
      }
      const before = cards.map(item => item.offsetTop);
      const others = Array.from(feed.children).filter(item => item !== card);
      feed.insertBefore(card, others[target] || null);
      card.focus({preventScroll: true});
      feedback(topic + ': #' + (from + 1) + ' → #' + (target + 1) +
        (target < from ? '. Will more people see it now?' : '. Will fewer people see it now?'));
      if (!still) cards.forEach((item, i) => {
        const delta = before[i] - item.offsetTop;
        if (delta) item.animate([{translate:'0 ' + delta + 'px'}, {translate:'0 0'}], {duration:240, easing:'ease-out'});
      });
    }
    cards.forEach(card => {
      const index = () => Array.from(feed.children).indexOf(card);
      card.addEventListener('keydown', event => {
        if (!['ArrowUp','ArrowDown'].includes(event.key)) return;
        event.preventDefault();
        reorder(card, Math.max(0, Math.min(cards.length - 1, index() + (event.key === 'ArrowUp' ? -1 : 1))));
      });
      card.addEventListener('click', event => {
        if (!event.detail) reorder(card, Math.max(0, index() - 1));
      });
      card.addEventListener('pointerdown', event => {
        if (event.button !== 0 || drag) return;
        card.setPointerCapture(event.pointerId);
        // Hold both the position and tilt exactly where the item was grabbed.
        const demo = feed.closest('.feed-demo');
        const motion = [...demo.getAnimations(), ...feed.parentElement.getAnimations()];
        motion.forEach(animation => animation.pause());
        drag = {id:event.pointerId, y:event.clientY, motion};
      });
      card.addEventListener('pointermove', event => {
        if (!drag || drag.id !== event.pointerId) return;
        const lift = event.clientY - drag.y;
        if (Math.abs(lift) > 5) card.classList.add('dragging');
        card.style.setProperty('--lift', lift + 'px');
      });
      card.addEventListener('pointerup', event => {
        if (!drag || drag.id !== event.pointerId) return;
        const distance = event.clientY - drag.y;
        const target = Math.abs(distance) < 6 ? Math.max(0, index() - 1) :
          Array.from(feed.children).reduce((rank, item, i) => {
            if (item === card) return rank;
            const box = item.getBoundingClientRect();
            if (i > index() && event.clientY >= box.top) return i;
            if (i < index() && event.clientY <= box.bottom) return Math.min(rank, i);
            return rank;
          }, index());
        drag.motion.forEach(animation => animation.play());
        drag = null;
        card.classList.remove('dragging');
        reorder(card, target);
      });
      card.addEventListener('lostpointercapture', event => {
        if (drag && drag.id === event.pointerId) {
          drag.motion.forEach(animation => animation.play());
          drag = null;
        }
        card.classList.remove('dragging');
      });
    });
  }

  if (hero && finePointer && !still) {
    const demo = hero.querySelector('.feed-demo');
    hero.addEventListener('pointermove', function (event) {
      if (event.buttons) return;
      var bounds = hero.getBoundingClientRect();
      hero.style.setProperty('--pointer-x', (event.clientX - bounds.left) + 'px');
      hero.style.setProperty('--pointer-y', (event.clientY - bounds.top) + 'px');
      hero.style.setProperty('--dx', ((event.clientX - bounds.left) / bounds.width - .5) * 22 + 'px');
      hero.style.setProperty('--dy', ((event.clientY - bounds.top) / bounds.height - .5) * 22 + 'px');
      // Track the stationary hero, not the moving window, to avoid feedback.
      const stacked = window.innerWidth <= 928;
      const px = (event.clientX - bounds.left) / bounds.width;
      const py = (event.clientY - bounds.top) / bounds.height;
      const x = stacked ? px * 2 - 1 : Math.tanh((px - .7) * 3.5);
      const y = Math.tanh((py - (stacked ? .72 : .5)) * 3);
      const range = stacked ? Math.min(48, (bounds.width - demo.offsetWidth) / 2) : Math.min(105, bounds.width * .082);
      demo.style.setProperty('--feed-x', x * range + 'px');
      demo.style.setProperty('--feed-y', y * (stacked ? 32 : 82) + 'px');
      demo.style.setProperty('--feed-motion',
        'rotateX(' + -y * 9 + 'deg) rotateY(' + x * 11 + 'deg) rotateZ(' + x * 4 + 'deg)');
    });

    hero.addEventListener('pointerleave', function () {
      hero.style.removeProperty('--pointer-x');
      hero.style.removeProperty('--pointer-y');
      hero.style.removeProperty('--dx');
      hero.style.removeProperty('--dy');
      demo.style.removeProperty('--feed-motion');
      demo.style.removeProperty('--feed-x');
      demo.style.removeProperty('--feed-y');
    });
  }

  const copyEmail = document.getElementById('copy-email');
  if (copyEmail && navigator.clipboard) {
    const result = document.querySelector('.copy-result');
    let clearResult;
    copyEmail.hidden = false;
    copyEmail.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(document.getElementById('direct-email').textContent);
        result.textContent = 'Copied!';
      } catch {
        result.textContent = 'Select the address to copy it manually.';
      }
      clearTimeout(clearResult);
      clearResult = setTimeout(() => { result.textContent = ''; }, 3500);
    });
  }

  var navToggle = document.querySelector('.nav-toggle');
  var navigation = document.getElementById('site-navigation');

  if (navToggle && navigation) {
    navToggle.addEventListener('click', function () {
      var open = navToggle.getAttribute('aria-expanded') === 'true';
      navToggle.setAttribute('aria-expanded', String(!open));
      navToggle.setAttribute('aria-label', open ? 'Open navigation' : 'Close navigation');
      navigation.classList.toggle('is-open', !open);
      document.body.classList.toggle('nav-is-open', !open);
    });

    navigation.querySelectorAll('a').forEach(function (link) {
      link.addEventListener('click', function () {
        navToggle.setAttribute('aria-expanded', 'false');
        navToggle.setAttribute('aria-label', 'Open navigation');
        navigation.classList.remove('is-open');
        document.body.classList.remove('nav-is-open');
      });
    });

    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape' && navToggle.getAttribute('aria-expanded') === 'true') {
        navToggle.click();
        navToggle.focus();
      }
    });

    window.addEventListener('resize', function () {
      if (window.innerWidth > 672 && navToggle.getAttribute('aria-expanded') === 'true') {
        navToggle.setAttribute('aria-expanded', 'false');
        navToggle.setAttribute('aria-label', 'Open navigation');
        navigation.classList.remove('is-open');
        document.body.classList.remove('nav-is-open');
      }
    });
  }

  var trajectory = document.querySelector('.trajectory-map');
  var threadCanvas = document.querySelector('.trajectory-canvas');

  if (trajectory && threadCanvas) {
    var threadContext = threadCanvas.getContext('2d');
    var activeMilestone = '';
    var threadWidth = 0;
    var threadHeight = 0;
    var threadRatio = 1;
    var reduceThreadMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const interactiveRail = finePointer && !reduceThreadMotion;
    const narrowTimeline = window.matchMedia('(max-width: 44rem)');
    const workColor = 'rgba(98, 70, 234, 1)';
    const studyColor = 'rgba(255, 107, 74, 1)';
    var threadPointer = {
      x: 0,
      y: 0,
      targetX: 0,
      targetY: 0,
      strength: 0,
      targetStrength: 0
    };

    function clamp(value, minimum, maximum) {
      return Math.max(minimum, Math.min(maximum, value));
    }

    function resizeThread() {
      var bounds = trajectory.getBoundingClientRect();
      threadWidth = bounds.width;
      threadHeight = bounds.height;
      threadRatio = Math.min(window.devicePixelRatio || 1, 2);
      threadCanvas.width = Math.round(threadWidth * threadRatio);
      threadCanvas.height = Math.round(threadHeight * threadRatio);
      threadContext.setTransform(threadRatio, 0, 0, threadRatio, 0, 0);
      if (reduceThreadMotion) drawThreads(0);
    }

    function leftPull(baseX) {
      // Follow the mouse closely near the rail, then keep moving across the cards.
      const travel = narrowTimeline.matches ? 22 : 46;
      const distance = threadPointer.x - baseX;
      const near = clamp(distance * .55, 9 - baseX, travel * .4);
      return (near + travel * .6 * clamp(distance / threadWidth, 0, 1)) * threadPointer.strength;
    }

    function milestonePoints(selector, baseX, time, compact) {
      const right = selector === '.trajectory-study';
      var points = Array.prototype.map.call(trajectory.querySelectorAll(selector), function (card, index) {
        // Use layout coordinates so a card's sway cannot feed back into itself.
        var cardLeft = card.offsetLeft;
        var cardTop = card.offsetTop;
        var driftAmount = compact ? 2.5 : 8;
        var drift = reduceThreadMotion ? 0 : Math.sin(time / 1500 + index * 1.7) * driftAmount;
        var point = {
          card: card,
          key: card.getAttribute('data-milestone'),
          x: baseX + drift,
          y: cardTop + card.offsetHeight / 2,
          anchorX: right ? cardLeft + card.offsetWidth : cardLeft
        };

        if (threadPointer.strength > .001) {
          var distanceY = point.y - threadPointer.y;
          var influence = Math.exp(-(distanceY * distanceY) / 64800);
          var pull = right ? clamp((threadPointer.x - baseX) * .16, -56, 56) * threadPointer.strength : leftPull(baseX);
          point.x += pull * influence;
          if (!right) point.x = Math.max(8, point.x);
        }

        return point;
      });

      // The education cards share one offset while their thread bends independently.
      var studyOffset = right && points.length
        ? points.reduce(function (sum, point) { return sum + point.x - baseX; }, 0) / points.length
        : null;
      var limit = narrowTimeline.matches ? 4 : 8;
      points.forEach(function (point) {
        var offset = studyOffset === null ? point.x - baseX : studyOffset;
        var shift = interactiveRail ? clamp(offset * .3, -limit, limit) : 0;
        point.card.style.setProperty('--card-shift-x', shift.toFixed(2) + 'px');
        point.anchorX += shift;
      });
      return points;
    }

    function strokeThread(points, color) {
      if (!points.length) return;
      threadContext.beginPath();
      threadContext.moveTo(points[0].x, points[0].y);
      for (var index = 1; index < points.length; index += 1) {
        var previous = points[index - 1];
        var current = points[index];
        var middleY = (previous.y + current.y) / 2;
        threadContext.bezierCurveTo(previous.x, middleY, current.x, middleY, current.x, current.y);
      }
      threadContext.strokeStyle = color;
      threadContext.lineWidth = 3;
      threadContext.shadowColor = color;
      threadContext.shadowBlur = 10;
      threadContext.stroke();
      threadContext.shadowBlur = 0;
    }

    function drawTrack(points, trackColor, startX, endY) {
      var trackEnd = endY === undefined ? threadHeight : Math.min(endY, threadHeight);
      var pathPoints = [{ x: startX, y: 0 }].concat(points.map(function (point) {
        return { x: point.x, y: point.y };
      })).concat([{ x: startX, y: trackEnd }]);

      if (threadPointer.strength > .001 && threadPointer.y > 0 && threadPointer.y < trackEnd) {
        pathPoints.push({
          x: startX + (trackColor === workColor ? leftPull(startX) :
            clamp((threadPointer.x - startX) * .14, -68, 68) * threadPointer.strength),
          y: threadPointer.y
        });
        pathPoints.sort(function (first, second) { return first.y - second.y; });
      }

      strokeThread(pathPoints, trackColor);

      if (trackEnd < threadHeight) {
        threadContext.beginPath();
        threadContext.arc(startX, trackEnd, 3, 0, Math.PI * 2);
        threadContext.fillStyle = trackColor;
        threadContext.fill();
      }

      points.forEach(function (point) {
        const color = point.card.classList.contains('trajectory-study') ? studyColor : workColor;
        var active = point.key === activeMilestone;
        threadContext.beginPath();
        threadContext.moveTo(point.anchorX, point.y);
        threadContext.bezierCurveTo(
          (point.anchorX + point.x) / 2, point.y,
          (point.anchorX + point.x) / 2, point.y,
          point.x, point.y
        );
        threadContext.strokeStyle = active ? color : color.replace('1)', '.22)');
        threadContext.lineWidth = active ? 1.5 : 1;
        threadContext.setLineDash(active ? [] : [4, 5]);
        threadContext.stroke();
        threadContext.setLineDash([]);

        if (active) {
          threadContext.beginPath();
          threadContext.arc(point.x, point.y, 13, 0, Math.PI * 2);
          threadContext.fillStyle = color.replace('1)', '.1)');
          threadContext.fill();
        }

        threadContext.beginPath();
        threadContext.arc(point.x, point.y, active ? 6 : 4.5, 0, Math.PI * 2);
        threadContext.fillStyle = '#f7f3e8';
        threadContext.strokeStyle = color;
        threadContext.lineWidth = active ? 3 : 2;
        threadContext.shadowColor = active ? color : 'transparent';
        threadContext.shadowBlur = active ? 16 : 0;
        threadContext.fill();
        threadContext.stroke();
        threadContext.shadowBlur = 0;
      });
    }

    let velocity = 0, previousTime;
    let frameId;
    function drawThreads(time) {
      if (narrowTimeline.matches && !interactiveRail) return;
      const dt = Math.min((time - previousTime) / 1000 || 0, .032);
      previousTime = time;
      const follow = 1 - Math.exp(-10 * dt);
      threadPointer.x += (threadPointer.targetX - threadPointer.x) * follow;
      threadPointer.y += (threadPointer.targetY - threadPointer.y) * follow;
      velocity += (threadPointer.targetStrength - threadPointer.strength) * 150 * dt;
      velocity *= Math.exp(-12 * dt);
      threadPointer.strength += velocity * dt;
      threadContext.clearRect(0, 0, threadWidth, threadHeight);
      var compact = window.innerWidth <= 928;
      var workX = compact ? 12 : 18;
      var workPoints = milestonePoints(narrowTimeline.matches ? '.trajectory-card' : '.trajectory-work', workX, time, compact);
      drawTrack(workPoints, workColor, workX);
      if (!narrowTimeline.matches) {
        var studyX = threadWidth - workX;
        var studyPoints = milestonePoints('.trajectory-study', studyX, time + 700, compact);
        var studyEnd = studyPoints.length ?
          Math.max.apply(null, studyPoints.map(function (point) { return point.y; })) + 72 : undefined;
        drawTrack(studyPoints, studyColor, studyX, studyEnd);
      }
      if (!reduceThreadMotion) frameId = window.requestAnimationFrame(drawThreads);
    }

    document.documentElement.classList.add('has-trajectory');
    if (interactiveRail) {
      trajectory.classList.add('has-live-rail');
      trajectory.addEventListener('pointermove', function (event) {
        var bounds = trajectory.getBoundingClientRect();
        threadPointer.targetX = event.clientX - bounds.left;
        threadPointer.targetY = event.clientY - bounds.top;
        if (threadPointer.strength === 0) {
          threadPointer.x = threadPointer.targetX;
          threadPointer.y = threadPointer.targetY;
        }
        threadPointer.targetStrength = 1;
      });

      trajectory.addEventListener('pointerleave', function () {
        threadPointer.targetStrength = 0;
      });
    }

    trajectory.querySelectorAll('[data-milestone]').forEach(function (card) {
      function activate() { activeMilestone = card.getAttribute('data-milestone'); if (reduceThreadMotion) drawThreads(0); }
      function deactivate() { activeMilestone = ''; if (reduceThreadMotion) drawThreads(0); }
      card.addEventListener('pointerenter', activate);
      card.addEventListener('pointerleave', deactivate);
      card.addEventListener('focus', activate);
      card.addEventListener('blur', deactivate);
    });

    // Narrow touch and reduced-motion layouts use the static CSS rail.
    let visible = true;
    function refreshTimeline() {
      window.cancelAnimationFrame(frameId);
      if (!visible || (narrowTimeline.matches && !interactiveRail)) return;
      resizeThread();
      if (!reduceThreadMotion) frameId = window.requestAnimationFrame(drawThreads);
    }
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(([entry]) => {
        visible = entry.isIntersecting;
        refreshTimeline();
      }).observe(trajectory);
    }
    window.addEventListener('resize', refreshTimeline);
    document.fonts.ready.then(refreshTimeline);
    refreshTimeline();
  }

  var editorialPage = document.querySelector('.publications-page, .talks-page');
  var reducePageMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  if (editorialPage && finePointer && !reducePageMotion) {
    window.addEventListener('pointermove', function (event) {
      editorialPage.style.setProperty('--page-x', event.clientX + 'px');
      editorialPage.style.setProperty('--page-y', event.clientY + 'px');
    });

    editorialPage.querySelectorAll('.post-content > p:not(.page-deck)').forEach(function (item) {
      item.addEventListener('pointermove', function (event) {
        var bounds = item.getBoundingClientRect();
        var localX = event.clientX - bounds.left;
        var localY = event.clientY - bounds.top;
        item.style.setProperty('--item-x', localX + 'px');
        item.style.setProperty('--item-y', localY + 'px');

        if (editorialPage.classList.contains('talks-page')) {
          item.style.setProperty('--tilt-x', ((bounds.height / 2 - localY) / bounds.height * 2.2) + 'deg');
          item.style.setProperty('--tilt-y', ((localX - bounds.width / 2) / bounds.width * 2.2) + 'deg');
        }
      });

      item.addEventListener('pointerleave', function () {
        item.style.removeProperty('--tilt-x');
        item.style.removeProperty('--tilt-y');
      });
    });
  }

}());
