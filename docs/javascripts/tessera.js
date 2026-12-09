(function () {
  "use strict";

  var KEY = "tessera-theme";
  var COLORS = { light: "#faf9f7", dark: "#181817" };
  var root = document.documentElement;
  var reduced = function () {
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  };

  function current() {
    return root.dataset.theme === "dark" ? "dark" : "light";
  }

  function label(theme) {
    document.querySelectorAll(".tx-theme").forEach(function (b) {
      b.setAttribute("aria-pressed", String(theme === "dark"));
      b.title = theme === "dark" ? "Switch to light" : "Switch to dark";
    });
  }

  function apply(theme) {
    root.dataset.theme = theme;
    root.style.colorScheme = theme;
    document.body.setAttribute("data-md-color-scheme", theme === "dark" ? "slate" : "default");
    document.querySelectorAll('meta[name="theme-color"]').forEach(function (m) {
      m.content = COLORS[theme];
    });
    label(theme);
  }

  function toggle(origin) {
    var next = current() === "dark" ? "light" : "dark";
    try {
      localStorage.setItem(KEY, next);
    } catch (e) {
    }
    if (!document.startViewTransition || reduced() || !origin) {
      apply(next);
      return;
    }
    var box = origin.getBoundingClientRect();
    var x = box.left + box.width / 2;
    var y = box.top + box.height / 2;
    var r = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
    root.classList.add("is-theming");
    var t = document.startViewTransition(function () {
      apply(next);
    });
    t.ready
      .then(function () {
        root.animate(
          { clipPath: ["circle(0px at " + x + "px " + y + "px)", "circle(" + r + "px at " + x + "px " + y + "px)"] },
          { duration: 420, easing: "cubic-bezier(.23, 1, .32, 1)", pseudoElement: "::view-transition-new(root)" },
        );
      })
      .catch(function () { });
    t.finished.finally(function () {
      root.classList.remove("is-theming");
    });
  }

  label(current());
  document.querySelectorAll(".tx-theme").forEach(function (b) {
    b.addEventListener("click", function () {
      toggle(b);
    });
  });

  window.addEventListener("storage", function (e) {
    if (e.key === KEY && (e.newValue === "light" || e.newValue === "dark") && e.newValue !== current()) {
      apply(e.newValue);
    }
  });


  var top = document.querySelector("[data-tx-top]");
  if (top) {
    var frame = 0;
    var update = function () {
      frame = 0;
      var max = root.scrollHeight - window.innerHeight;
      var y = window.scrollY;
      var p = max > 0 ? Math.min(1, Math.max(0, y / max)) : 0;
      top.style.setProperty("--p", p.toFixed(4));
      var show = y > window.innerHeight * 0.8;
      if (show !== top.hasAttribute("data-visible")) top.toggleAttribute("data-visible", show);
    };
    var schedule = function () {
      if (!frame) frame = requestAnimationFrame(update);
    };
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", schedule);
    update();
    top.addEventListener("click", function () {
      window.scrollTo({ top: 0, behavior: reduced() ? "auto" : "smooth" });
      var h = document.querySelector(".md-content h1");
      if (h) {
        h.setAttribute("tabindex", "-1");
        h.focus({ preventScroll: true });
      }
    });
  }

  // Material shows its toast only after a copy works, so the toast marks the pressed button
  var dialog = document.querySelector(".md-dialog");
  var pressed = null;
  document.addEventListener(
    "click",
    function (e) {
      pressed = e.target.closest ? e.target.closest('.md-code__button[data-md-type="copy"]') : null;
    },
    true,
  );
  if (dialog && "MutationObserver" in window) {
    new MutationObserver(function () {
      if (!pressed || !dialog.classList.contains("md-dialog--active")) return;
      var b = pressed;
      pressed = null;
      if (!b.hasAttribute("data-tx-title")) b.setAttribute("data-tx-title", b.title);
      b.setAttribute("data-tx-copied", "");
      b.title = "Copied";
      clearTimeout(b.txCopied);
      b.txCopied = setTimeout(function () {
        b.removeAttribute("data-tx-copied");
        b.title = b.getAttribute("data-tx-title");
      }, 1600);
    }).observe(dialog, { attributes: true, attributeFilter: ["class"], childList: true, subtree: true });
  }

  function edges(el) {
    var max = el.scrollWidth - el.clientWidth;
    var x = el.scrollLeft;
    if (max <= 1) el.removeAttribute("data-overflow");
    else el.setAttribute("data-overflow", x <= 1 ? "end" : x >= max - 1 ? "start" : "both");
  }

  var watch =
    "ResizeObserver" in window
      ? new ResizeObserver(function (entries) {
        entries.forEach(function (e) {
          edges(e.target);
        });
      })
      : null;

  function scrollers() {
    document.querySelectorAll(".md-typeset pre > code, .md-typeset__scrollwrap").forEach(function (el) {
      if (el.hasAttribute("data-tx-edges")) return;
      el.setAttribute("data-tx-edges", "");
      edges(el);
      el.addEventListener(
        "scroll",
        function () {
          edges(el);
        },
        { passive: true },
      );
      if (watch) watch.observe(el);
    });
  }

  if (window.document$ && typeof window.document$.subscribe === "function") window.document$.subscribe(scrollers);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", scrollers);
  else scrollers();
})();
