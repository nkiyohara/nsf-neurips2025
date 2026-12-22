// What this page needs beyond js/main.js, which the project pages share unchanged:
// the results accordion and the figure lightbox.

// Expand / Collapse all
(function () {
  const controls = document.querySelectorAll('[data-toggle-details]');
  if (!controls.length) return;

  const setAll = open => {
    document.querySelectorAll('#results details').forEach(d => { d.open = open; });
  };

  controls.forEach(btn => {
    btn.addEventListener('click', () => {
      const shouldOpen = (btn.getAttribute('data-toggle-details') || '').toLowerCase() === 'open';
      setAll(shouldOpen);
    }, { passive: true });
  });
})();

// Deep-link support: open detail if hash matches
(function () {
  const id = location.hash.replace('#', '');
  if (!id) return;
  const d = document.getElementById(id);
  if (d && d.tagName.toLowerCase() === 'details') { d.open = true; d.scrollIntoView({ block: 'start' }); }
})();

// Image lightbox for figures
(function () {
  const figures = document.querySelectorAll('.image-grid figure, figure.figure-one');
  const lightbox = document.getElementById('figure-lightbox');
  if (!figures.length || !lightbox) return;

  const lightboxImg = lightbox.querySelector('img');
  const lightboxCaption = lightbox.querySelector('figcaption');
  const dismissControls = lightbox.querySelectorAll('[data-lightbox-dismiss]');

  let activeTrigger = null;

  const closeLightbox = () => {
    if (!lightbox.classList.contains('is-active')) return;
    lightbox.classList.remove('is-active');
    document.body.classList.remove('lightbox-open');
    lightbox.setAttribute('aria-hidden', 'true');
    if (lightboxImg) {
      lightboxImg.removeAttribute('src');
      lightboxImg.removeAttribute('alt');
      lightboxImg.setAttribute('aria-hidden', 'true');
      lightboxImg.setAttribute('role', 'presentation');
    }
    if (lightboxCaption) {
      lightboxCaption.textContent = '';
      lightboxCaption.style.display = '';
    }
    if (activeTrigger) {
      activeTrigger.focus({ preventScroll: true });
      activeTrigger = null;
    }
  };

  const openLightbox = fig => {
    const img = fig.querySelector('img');
    if (!img || !lightboxImg) return;
    const caption = fig.querySelector('figcaption');
    const captionText = caption ? caption.textContent.trim() : '';
    const src = img.currentSrc || img.src;
    if (src) lightboxImg.src = src;
    lightboxImg.alt = img.alt || captionText || 'Expanded figure';
    lightboxImg.removeAttribute('aria-hidden');
    lightboxImg.removeAttribute('role');

    if (lightboxCaption) {
      if (captionText) {
        lightboxCaption.textContent = captionText;
        lightboxCaption.style.display = '';
      } else {
        lightboxCaption.textContent = '';
        lightboxCaption.style.display = 'none';
      }
    }

    activeTrigger = fig;
    lightbox.classList.add('is-active');
    lightbox.setAttribute('aria-hidden', 'false');
    document.body.classList.add('lightbox-open');
    const closeButton = lightbox.querySelector('.lightbox__close');
    if (closeButton) closeButton.focus({ preventScroll: true });
  };

  figures.forEach(fig => {
    fig.classList.add('is-lightbox-trigger');
    if (!fig.hasAttribute('tabindex')) fig.setAttribute('tabindex', '0');
    if (!fig.hasAttribute('role')) fig.setAttribute('role', 'button');
    const labelSource = fig.querySelector('figcaption') || fig.querySelector('img');
    if (labelSource) {
      const labelText = labelSource.getAttribute('alt') || labelSource.textContent;
      if (labelText) fig.setAttribute('aria-label', `Expand figure: ${labelText}`);
    } else {
      fig.setAttribute('aria-label', 'Expand figure');
    }

    fig.addEventListener('click', event => {
      event.preventDefault();
      openLightbox(fig);
    });

    fig.addEventListener('keydown', event => {
      if (event.defaultPrevented) return;
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        openLightbox(fig);
      }
    });
  });

  dismissControls.forEach(control => {
    control.addEventListener('click', event => {
      event.preventDefault();
      closeLightbox();
    });
  });

  lightbox.addEventListener('click', event => {
    if (event.target === lightbox) {
      closeLightbox();
    }
  });

  document.addEventListener('keydown', event => {
    if (event.key === 'Escape') {
      closeLightbox();
    }
  });
})();
