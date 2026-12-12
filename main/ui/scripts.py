"""Custom JavaScript loaded into the page head of the Gradio app."""

from __future__ import annotations

# Zoom viewer for the Library preview.
#
# Gradio's own fullscreen button pins the gallery with `position: fixed;
# height: 100vh`. On Hugging Face Spaces the app runs in an iframe that grows
# to the page's full height, so 100vh is the whole page: the image blows up,
# gets cropped and can be neither scrolled nor zoomed. This viewer instead
# opens over the gallery, inside the preview card, at the gallery's own pixel
# height. The page inside it scrolls, and the zoom level can be changed with
# the buttons, Ctrl + mouse wheel or a trackpad pinch. Drag pans; Esc closes.
_ZOOM_VIEWER_JS = r"""
(() => {
  if (window.mtOpenZoom) return;

  const MIN_ZOOM = 0.25;
  const MAX_ZOOM = 6;
  const STEP = 1.25;
  let state = null;

  function gallery() {
    return document.querySelector(".mt-preview-gallery");
  }

  function currentImage(root) {
    return (
      root.querySelector(".media-button img") ||
      root.querySelector(".thumbnail-item.selected img") ||
      root.querySelector(".thumbnail-item img")
    );
  }

  function clampZoom(zoom) {
    return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, zoom));
  }

  // Zoom 1 = page width fits the viewer. Keeps the point under (cx, cy),
  // given relative to the scroll area, where it was.
  function setZoom(zoom, cx, cy) {
    if (!state) return;
    const { scroller, img, label } = state;
    zoom = clampZoom(zoom);
    const oldWidth = img.getBoundingClientRect().width || 1;
    if (cx === undefined) {
      cx = scroller.clientWidth / 2;
      cy = scroller.clientHeight / 2;
    }
    const anchorX = (scroller.scrollLeft + cx) / oldWidth;
    const anchorY = (scroller.scrollTop + cy) / oldWidth;
    const width = Math.max(1, Math.round(state.fitWidth() * zoom));
    img.style.width = width + "px";
    scroller.scrollLeft = anchorX * width - cx;
    scroller.scrollTop = anchorY * width - cy;
    state.zoom = zoom;
    label.textContent = Math.round(zoom * 100) + "%";
  }

  // Zoom that shows the whole page inside the viewer.
  function fitPageZoom() {
    const { scroller, img } = state;
    const ratio = img.naturalHeight / Math.max(1, img.naturalWidth);
    if (!ratio) return 1;
    const pageWidth = Math.min(scroller.clientWidth, scroller.clientHeight / ratio);
    return clampZoom(pageWidth / Math.max(1, state.fitWidth()));
  }

  function close() {
    if (!state) return;
    state.observer.disconnect();
    document.removeEventListener("keydown", state.onKey, true);
    state.overlay.remove();
    state = null;
  }

  function button(text, title, onClick) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "mt-zoom-btn";
    btn.textContent = text;
    btn.title = title;
    btn.setAttribute("aria-label", title);
    btn.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      onClick();
    });
    return btn;
  }

  function open() {
    const root = gallery();
    if (!root) return;
    const source = currentImage(root);
    if (!source || !source.src) return;
    close();

    const overlay = document.createElement("div");
    overlay.className = "mt-zoom";
    overlay.setAttribute("role", "dialog");
    overlay.setAttribute("aria-label", "Zoomed page");

    const bar = document.createElement("div");
    bar.className = "mt-zoom-bar";
    const label = document.createElement("span");
    label.className = "mt-zoom-level";

    const scroller = document.createElement("div");
    scroller.className = "mt-zoom-scroll";
    const img = document.createElement("img");
    img.alt = source.alt || "Page";
    img.draggable = false;
    scroller.appendChild(img);

    bar.append(
      button("−", "Zoom out", () => setZoom(state.zoom / STEP)),
      label,
      button("+", "Zoom in", () => setZoom(state.zoom * STEP)),
      button("Fit width", "Fit the page width", () => setZoom(1, 0, 0)),
      button("Fit page", "Show the whole page", () => setZoom(fitPageZoom())),
      button("✕", "Close (Esc)", close),
    );
    overlay.append(bar, scroller);
    root.appendChild(overlay);

    const onKey = (event) => {
      if (!state) return;
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        close();
      } else if (event.key === "+" || event.key === "=") {
        event.preventDefault();
        setZoom(state.zoom * STEP);
      } else if (event.key === "-") {
        event.preventDefault();
        setZoom(state.zoom / STEP);
      }
    };
    document.addEventListener("keydown", onKey, true);

    // Close when the gallery shows other pages (another archive, or none).
    const openedSrc = source.src;
    const observer = new MutationObserver(() => {
      const shown = currentImage(root);
      if (!overlay.isConnected || !root.isConnected || !shown || shown.src !== openedSrc) {
        close();
      }
    });
    observer.observe(root, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["src"],
    });

    state = {
      overlay,
      scroller,
      img,
      label,
      zoom: 1,
      onKey,
      observer,
      fitWidth: () => scroller.clientWidth,
    };

    img.addEventListener("load", () => setZoom(1, 0, 0), { once: true });
    img.src = source.src;
    setZoom(1, 0, 0);

    // Ctrl + wheel (and trackpad pinch, which arrives as ctrl + wheel) zooms.
    scroller.addEventListener(
      "wheel",
      (event) => {
        if (!event.ctrlKey && !event.metaKey) return;
        event.preventDefault();
        const rect = scroller.getBoundingClientRect();
        const factor = Math.exp(-event.deltaY * 0.0025);
        setZoom(state.zoom * factor, event.clientX - rect.left, event.clientY - rect.top);
      },
      { passive: false },
    );

    // Drag with the mouse to pan.
    let drag = null;
    scroller.addEventListener("pointerdown", (event) => {
      if (event.pointerType !== "mouse" || event.button !== 0) return;
      drag = {
        x: event.clientX,
        y: event.clientY,
        left: scroller.scrollLeft,
        top: scroller.scrollTop,
      };
      scroller.setPointerCapture(event.pointerId);
      scroller.classList.add("dragging");
    });
    scroller.addEventListener("pointermove", (event) => {
      if (!drag) return;
      scroller.scrollLeft = drag.left - (event.clientX - drag.x);
      scroller.scrollTop = drag.top - (event.clientY - drag.y);
    });
    const endDrag = () => {
      drag = null;
      scroller.classList.remove("dragging");
    };
    scroller.addEventListener("pointerup", endDrag);
    scroller.addEventListener("pointercancel", endDrag);

    // Double-click toggles between fit width and 200%.
    scroller.addEventListener("dblclick", (event) => {
      const rect = scroller.getBoundingClientRect();
      const next = state.zoom > 1.01 ? 1 : 2;
      setZoom(next, event.clientX - rect.left, event.clientY - rect.top);
    });
  }

  // The Zoom button is a custom button in the gallery's toolbar. Gradio runs
  // no `js` for those, so a delegated listener opens the viewer.
  document.addEventListener(
    "click",
    (event) => {
      const btn = event.target.closest(".mt-preview-gallery button");
      if (!btn || btn.closest(".mt-zoom")) return;
      if (!btn.textContent.includes("Zoom")) return;
      event.preventDefault();
      event.stopPropagation();
      open();
    },
    true,
  );

  window.mtOpenZoom = open;
  window.mtCloseZoom = close;
})();
"""

# Popup placement inside the Spaces iframe.
#
# Popups are a fixed overlay with the card in the middle. On Hugging Face the
# iframe is as tall as the whole page, so "the middle" can be far off screen
# on a long page (and a phone's bottom sheet ends up at the very bottom). The
# app cannot read the parent page's scroll position, but the click or drop
# that opened a popup happened where the user is looking. So inside an iframe
# the card opens next to that point.
_POPUP_PLACEMENT_JS = r"""
(() => {
  if (window.mtPopupPlacement || window.self === window.top) return;
  window.mtPopupPlacement = true;

  const MARGIN = 16;
  let lastY = null;
  const remember = (event) => {
    lastY = event.clientY;
  };
  document.addEventListener("pointerdown", remember, true);
  document.addEventListener("drop", remember, true);

  function place(overlay) {
    const card = overlay.querySelector(".auth-modal-card");
    if (!card || lastY === null) return;
    // Gradio Columns are column flexboxes: the vertical axis is justify.
    const column = getComputedStyle(overlay).flexDirection.startsWith("column");
    overlay.style.setProperty(column ? "justify-content" : "align-items", "flex-start", "important");
    card.style.setProperty("border-radius", "20px", "important");
    const room = overlay.clientHeight;
    const height = card.offsetHeight;
    const top = Math.max(MARGIN, Math.min(lastY - height / 2, room - height - MARGIN));
    card.style.marginTop = Math.round(top) + "px";
  }

  let pending = false;
  function check() {
    pending = false;
    for (const overlay of document.querySelectorAll(".auth-modal-overlay")) {
      // offsetParent is always null for fixed elements, so use the boxes.
      const open = !overlay.classList.contains("hide") && overlay.getClientRects().length > 0;
      if (open && overlay.dataset.mtPlaced !== "1") {
        overlay.dataset.mtPlaced = "1";
        place(overlay);
      } else if (!open) {
        delete overlay.dataset.mtPlaced;
      }
    }
  }
  new MutationObserver(() => {
    if (pending) return;
    pending = true;
    requestAnimationFrame(check);
  }).observe(document.documentElement, {
    subtree: true,
    childList: true,
    attributes: true,
    attributeFilter: ["class", "style"],
  });
})();
"""

CUSTOM_HEAD = f"<script>{_ZOOM_VIEWER_JS}</script><script>{_POPUP_PLACEMENT_JS}</script>"
