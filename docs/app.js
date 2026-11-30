(() => {
  'use strict';
  const players = [...document.querySelectorAll('video[data-hls]')];
  const streams = new Map();
  function showError(video) {
    const message = video.closest('.player').querySelector('.video-error');
    message.hidden = false;
    video.closest('.player').querySelector('.play-overlay').hidden = false;
  }
  function prepare(video) {
    if (streams.has(video)) return;
    const source = video.dataset.hls;
    if (video.canPlayType('application/vnd.apple.mpegurl')) {
      video.src = source;
      streams.set(video, null);
    } else if (window.Hls && Hls.isSupported()) {
      const stream = new Hls({ maxBufferLength: 30, backBufferLength: 20 });
      stream.loadSource(source);
      stream.attachMedia(video);
      stream.on(Hls.Events.ERROR, (_, data) => {
        if (!data.fatal) return;
        stream.destroy();
        streams.delete(video);
        showError(video);
      });
      streams.set(video, stream);
    } else {
      showError(video);
    }
  }
  players.forEach(video => {
    const wrapper = video.closest('.player');
    const overlay = wrapper.querySelector('.play-overlay');
    overlay.addEventListener('click', () => {
      wrapper.querySelector('.video-error').hidden = true;
      prepare(video);
      video.controls = true;
      overlay.hidden = true;
      const attempt = video.play();
      if (attempt) attempt.catch(() => { overlay.hidden = false; });
    });
    video.addEventListener('play', () => {
      overlay.hidden = true;
      for (const other of players) if (other !== video) other.pause();
    });
    video.addEventListener('error', () => showError(video));
  });
  document.querySelectorAll('[role="tablist"]').forEach(list => {
    const tabs = [...list.querySelectorAll('[role="tab"]')];
    function activate(tab, focus = false) {
      tabs.forEach(item => {
        const selected = item === tab;
        item.setAttribute('aria-selected', String(selected));
        item.tabIndex = selected ? 0 : -1;
        const panel = document.getElementById(item.getAttribute('aria-controls'));
        panel.hidden = !selected;
        if (!selected) panel.querySelector('video').pause();
      });
      if (focus) tab.focus();
    }
    tabs.forEach((tab, index) => {
      tab.addEventListener('click', () => activate(tab));
      tab.addEventListener('keydown', event => {
        let next;
        if (event.key === 'ArrowRight') next = (index + 1) % tabs.length;
        else if (event.key === 'ArrowLeft') next = (index - 1 + tabs.length) % tabs.length;
        else if (event.key === 'Home') next = 0;
        else if (event.key === 'End') next = tabs.length - 1;
        if (next !== undefined) { event.preventDefault(); activate(tabs[next], true); }
      });
    });
  });
  const navLinks = [...document.querySelectorAll('.nav-links a')];
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) if (entry.isIntersecting) {
        navLinks.forEach(link => {
          if (link.hash === '#' + entry.target.id) link.setAttribute('aria-current', 'true');
          else link.removeAttribute('aria-current');
        });
      }
    }, { rootMargin: '-15% 0px -65% 0px' });
    navLinks.forEach(link => observer.observe(document.querySelector(link.hash)));
  }
})();
