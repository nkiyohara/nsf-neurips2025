// Theme toggle, theme-matched video sources, play-in-view, maths rendering, BibTeX copy.

const root = document.documentElement;
const videos = [...document.querySelectorAll('video[data-clip]')];
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

function applyTheme(theme) {
  root.dataset.theme = theme;
  for (const video of videos) {
    const base = `media/${theme}/${video.dataset.clip}`;
    if (video.getAttribute('src') === `${base}.mp4`) {
      if (video.dataset.clip === 'overview') video.preload = 'metadata';
      continue;
    }
    const time = video.currentTime;
    const wasPlaying = !video.paused && !video.ended;
    video.poster = `${base}.webp`;
    video.src = `${base}.mp4`;
    video.preload = video.dataset.clip === 'overview' ? 'metadata' : 'none';
    if (time > 0) {
      video.addEventListener(
        'loadedmetadata',
        () => {
          video.currentTime = time;
          if (wasPlaying) video.play().catch(() => {});
        },
        { once: true },
      );
      video.load();
    }
  }
}

applyTheme(root.dataset.theme);

document.querySelector('.theme-toggle').addEventListener('click', () => {
  const theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
  try {
    localStorage.setItem('theme', theme);
  } catch {
    // Private browsing: the choice lasts for this page view only.
  }
  applyTheme(theme);
});

// Native controls cover the caption line at the bottom of each clip. With a mouse they
// appear only while the pointer or keyboard focus is on the video; on touch screens,
// where there is no hover, they stay on.
const finePointer = window.matchMedia('(hover: hover) and (pointer: fine)').matches;
for (const video of videos) {
  if (!finePointer) {
    video.controls = true;
    continue;
  }
  video.controls = false;
  video.tabIndex = 0;
  video.addEventListener('pointerenter', () => (video.controls = true));
  video.addEventListener('pointerleave', () => (video.controls = false));
  video.addEventListener('focus', () => (video.controls = true));
  video.addEventListener('blur', () => (video.controls = false));
  video.addEventListener('click', (event) => {
    if (video.ended) {
      event.preventDefault();
      video.currentTime = 0;
      video.play().catch(() => {});
    }
  });
}

// With a mouse, a clip plays once when most of it is on screen and pauses when it
// leaves. A clip the reader paused by hand stays paused. Phones show two clips at
// once, so there the reader starts each clip.
if (finePointer && !reducedMotion && 'IntersectionObserver' in window) {
  const pausedByReader = new WeakSet();
  const pausedByScroll = new WeakSet();
  const observer = new IntersectionObserver(
    (entries) => {
      for (const { target: video, isIntersecting } of entries) {
        if (isIntersecting) {
          if (!video.ended && !pausedByReader.has(video)) video.play().catch(() => {});
        } else if (!video.paused) {
          pausedByScroll.add(video);
          video.pause();
        }
      }
    },
    { threshold: 0.6 },
  );
  for (const video of videos) {
    video.addEventListener('pause', () => {
      if (pausedByScroll.delete(video) || video.ended) return;
      pausedByReader.add(video);
    });
    video.addEventListener('play', () => pausedByReader.delete(video));
    observer.observe(video);
  }
}

window.addEventListener('DOMContentLoaded', () => {
  if (window.renderMathInElement) {
    window.renderMathInElement(document.body, {
      delimiters: [
        { left: '\\[', right: '\\]', display: true },
        { left: '\\(', right: '\\)', display: false },
      ],
    });
  }
});

for (const button of document.querySelectorAll('[data-copy]')) {
  button.addEventListener('click', async () => {
    const entry = document.querySelector(button.dataset.copy);
    try {
      await navigator.clipboard.writeText(entry.textContent);
      button.textContent = 'Copied';
    } catch {
      // No clipboard permission: select the entry so that Ctrl+C works.
      const range = document.createRange();
      range.selectNodeContents(entry);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = 'Selected';
    }
    setTimeout(() => (button.textContent = 'Copy'), 1600);
  });
}
