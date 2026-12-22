// Theme toggle, theme-matched video sources, play-in-view, maths rendering, BibTeX copy,
// and, on pages that have them, the accordion and the picture lightbox.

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

// Accordion: "Expand all" and "Collapse all".
const entries = [...document.querySelectorAll('.accordion > details')];
for (const button of document.querySelectorAll('[data-toggle-details]')) {
  button.addEventListener('click', () => {
    const open = button.dataset.toggleDetails === 'open';
    for (const entry of entries) entry.open = open;
  });
}

// A link to an entry opens it. On the first load the scroll waits for the fonts and the
// maths, which change the height of everything above the entry.
function linkedEntry() {
  const target = location.hash.length > 1 && document.getElementById(location.hash.slice(1));
  return entries.includes(target) ? target : null;
}

const linked = linkedEntry();
if (linked) {
  linked.open = true;
  window.addEventListener(
    'load',
    async () => {
      await Promise.all([document.fonts.ready, window.MathJax?.startup?.promise]);
      requestAnimationFrame(() =>
        requestAnimationFrame(() => {
          if (linkedEntry() === linked) linked.scrollIntoView({ block: 'start', behavior: 'instant' });
        }),
      );
    },
    { once: true },
  );
}

window.addEventListener('hashchange', () => {
  const entry = linkedEntry();
  if (!entry) return;
  entry.open = true;
  entry.scrollIntoView({ block: 'start' });
});

// Lightbox: a click on a framed picture shows it at full width with its caption.
const lightbox = document.getElementById('figure-lightbox');
if (lightbox) {
  const image = lightbox.querySelector('img');
  const caption = lightbox.querySelector('figcaption');
  const frame = image.closest('figure');
  // How a picture is treated in the dark theme carries over from the page.
  const treatments = ['invert-dark', 'dark-media'];
  let opener = null;

  // While the lightbox is open it is the only part of the page that can be reached.
  const closeButton = lightbox.querySelector('.lightbox__close');
  const setModal = (active) => {
    for (const element of document.body.children) {
      if (element !== lightbox) element.inert = active;
    }
  };
  lightbox.setAttribute('aria-modal', 'true');
  // Tab moves between the close button and, when the picture pans, the picture.
  lightbox.addEventListener('keydown', (event) => {
    if (event.key !== 'Tab') return;
    event.preventDefault();
    const pans = frame.scrollWidth > frame.clientWidth;
    (pans && document.activeElement === closeButton ? frame : closeButton).focus({ preventScroll: true });
  });

  const close = () => {
    if (!lightbox.classList.contains('is-active')) return;
    lightbox.classList.remove('is-active');
    lightbox.setAttribute('aria-hidden', 'true');
    document.body.classList.remove('lightbox-open');
    image.removeAttribute('src');
    image.alt = '';
    image.setAttribute('aria-hidden', 'true');
    caption.replaceChildren();
    setModal(false);
    opener?.focus({ preventScroll: true });
    opener = null;
  };

  const open = (figure) => {
    const source = figure.querySelector('img');
    const sourceCaption = figure.querySelector('figcaption');
    image.src = source.currentSrc || source.src;
    image.alt = source.alt;
    image.removeAttribute('aria-hidden');
    for (const name of treatments) image.classList.toggle(name, source.classList.contains(name));
    // The caption's nodes are copied: its text content would repeat every rendered formula.
    caption.replaceChildren(...(sourceCaption ? sourceCaption.cloneNode(true).childNodes : []));
    caption.hidden = !sourceCaption;
    // A strip of panels pans sideways on a phone (see the stylesheet); it takes keyboard
    // focus so that the arrow keys pan it too.
    const wide = source.naturalWidth > 2.5 * source.naturalHeight;
    lightbox.classList.toggle('is-wide', wide);
    if (wide) frame.tabIndex = 0;
    else frame.removeAttribute('tabindex');
    opener = figure;
    lightbox.classList.add('is-active');
    lightbox.setAttribute('aria-hidden', 'false');
    document.body.classList.add('lightbox-open');
    frame.scrollLeft = 0;
    setModal(true);
    closeButton.focus({ preventScroll: true });
  };

  for (const figure of document.querySelectorAll('.image-grid figure, figure.framed')) {
    const name = figure.querySelector('img').alt || figure.querySelector('figcaption')?.textContent.trim();
    figure.tabIndex = 0;
    figure.setAttribute('role', 'button');
    figure.setAttribute('aria-label', name ? `Expand figure: ${name}` : 'Expand figure');
    figure.addEventListener('click', () => open(figure));
    figure.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        open(figure);
      }
    });
  }

  for (const control of lightbox.querySelectorAll('[data-lightbox-dismiss]')) {
    control.addEventListener('click', close);
  }

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') close();
  });
}
