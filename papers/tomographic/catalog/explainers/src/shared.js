/* Shared lightweight canvas, SVG, tooltip, and math utilities for UNIONS explainers. */
(function () {
  "use strict";

  const tip = document.createElement("div");
  tip.className = "tooltip";
  document.body.appendChild(tip);

  window.U = {
    /** Bind HiDPI canvas size cleanly and return { ctx, w, h }. */
    setupCanvas(canvas, cssW, cssH) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      const w = Math.max(120, Math.round(cssW || rect.width || 400));
      const h = Math.max(80, Math.round(cssH || rect.height || 260));
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
        canvas.width = w * dpr;
        canvas.height = h * dpr;
      }
      canvas.style.height = h + "px";
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      return { ctx, w, h };
    },

    /** Show floating tooltip near pointer event. */
    showTip(ev, title, lines) {
      let html = `<div class="tt-h">${title}</div>`;
      for (const line of lines) {
        html += `<div class="tt-m">${line}</div>`;
      }
      tip.innerHTML = html;
      tip.classList.add("show");
      const pad = 14;
      let x = ev.clientX + pad;
      let y = ev.clientY + pad;
      const r = tip.getBoundingClientRect();
      if (x + r.width > window.innerWidth - 10) x = ev.clientX - r.width - pad;
      if (y + r.height > window.innerHeight - 10) y = ev.clientY - r.height - pad;
      tip.style.left = Math.max(8, x) + "px";
      tip.style.top = Math.max(8, y) + "px";
    },

    hideTip() {
      tip.classList.remove("show");
    },

    /** Create an SVG element with attributes. */
    svgEl(tag, attrs, text) {
      const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
      if (attrs) {
        for (const [k, v] of Object.entries(attrs)) {
          el.setAttribute(k, String(v));
        }
      }
      if (text !== undefined) el.textContent = text;
      return el;
    },

    /** Format signed number with explicit sign. */
    signed(v, digits) {
      const d = digits === undefined ? 2 : digits;
      return (v >= 0 ? "+" : "\u2212") + Math.abs(v).toFixed(d);
    },

    /** Linear interpolation helper. */
    lerp(a, b, t) {
      return a + (b - a) * t;
    },

    /** Clamp helper. */
    clamp(v, lo, hi) {
      return Math.max(lo, Math.min(hi, v));
    },

    /** Diverging blue-white-red color for signed residual maps (t in [-1, 1]). */
    divergingColor(t) {
      const x = Math.max(-1, Math.min(1, t));
      if (x < 0) {
        const u = -x;
        const r = Math.round(248 - u * (248 - 40));
        const g = Math.round(246 - u * (246 - 88));
        const b = Math.round(240 - u * (240 - 178));
        return `rgb(${r},${g},${b})`;
      } else {
        const u = x;
        const r = Math.round(248 - u * (248 - 185));
        const g = Math.round(246 - u * (246 - 61));
        const b = Math.round(240 - u * (240 - 50));
        return `rgb(${r},${g},${b})`;
      }
    },

    /** Dark-theme diverging blue-slate-crimson color for dark canvas pixel stamps (t in [-1, 1]). */
    darkDivergingRGB(t) {
      const x = Math.max(-1, Math.min(1, t));
      if (x < 0) {
        const u = -x;
        return [
          Math.round(18 + u * (56 - 18)),
          Math.round(25 + u * (152 - 25)),
          Math.round(41 + u * (248 - 41)),
        ];
      } else {
        const u = x;
        return [
          Math.round(18 + u * (245 - 18)),
          Math.round(25 + u * (84 - 25)),
          Math.round(41 + u * (66 - 41)),
        ];
      }
    },

    /** Wire a group of segmented buttons with a callback(value). */
    wireGroup(selector, onSelect) {
      const m = selector.match(/\[(data-[a-zA-Z0-9_-]+)\]/);
      const attrName = m ? m[1] : null;
      const btns = Array.from(document.querySelectorAll(selector));
      btns.forEach((b) => {
        b.addEventListener("click", () => {
          btns.forEach((o) => o.classList.remove("active"));
          b.classList.add("active");
          const val = attrName ? b.getAttribute(attrName) : (b.dataset.val ?? Object.values(b.dataset)[0]);
          onSelect(val, b);
        });
      });
    },
  };
})();
