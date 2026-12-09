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
  function copied(b) {
    if (!b.hasAttribute("data-tx-title")) b.setAttribute("data-tx-title", b.title);
    b.setAttribute("data-tx-copied", "");
    b.title = "Copied";
    clearTimeout(b.txCopied);
    b.txCopied = setTimeout(function () {
      b.removeAttribute("data-tx-copied");
      b.title = b.getAttribute("data-tx-title");
    }, 1600);
  }

  if (dialog && "MutationObserver" in window) {
    new MutationObserver(function () {
      if (!pressed || !dialog.classList.contains("md-dialog--active")) return;
      var b = pressed;
      pressed = null;
      copied(b);
    }).observe(dialog, { attributes: true, attributeFilter: ["class"], childList: true, subtree: true });
  }

  // Material adds a copy button only where the deprecated document.queryCommandSupported says
  // copying works, and none if its script is blocked, so a block left without one gets ours.
  function write(text) {
    if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(text);
    return new Promise(function (resolve, reject) {
      var area = document.createElement("textarea");
      area.value = text;
      area.setAttribute("readonly", "");
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      var ok = false;
      try {
        ok = document.execCommand("copy");
      } catch (e) {
      }
      area.remove();
      if (ok) resolve();
      else reject(new Error("copy refused"));
    });
  }

  function copyButtons() {
    document.querySelectorAll(".md-typeset .highlight > pre").forEach(function (pre) {
      var code = pre.querySelector(":scope > code");
      if (!code || pre.querySelector('.md-code__button[data-md-type="copy"]')) return;
      var nav = pre.querySelector(":scope > .md-code__nav");
      if (!nav) {
        nav = document.createElement("nav");
        nav.className = "md-code__nav";
        pre.insertBefore(nav, code);
      }
      var b = document.createElement("button");
      b.type = "button";
      b.className = "md-code__button";
      b.title = "Copy to clipboard";
      b.setAttribute("aria-label", "Copy to clipboard");
      b.setAttribute("data-md-type", "copy");
      b.setAttribute("data-tx-copy", "");
      nav.appendChild(b);
    });
  }

  document.addEventListener("click", function (e) {
    var b = e.target.closest ? e.target.closest("[data-tx-copy]") : null;
    var code = b && b.closest("pre") ? b.closest("pre").querySelector(":scope > code") : null;
    if (!code) return;
    // what Material copies: the text as shown, annotations left out, trailing space trimmed
    code.setAttribute("data-md-copying", "");
    var text = code.innerText.replace(/\s+$/, "");
    code.removeAttribute("data-md-copying");
    write(text).then(
      function () {
        copied(b);
      },
      function () { },
    );
  });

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

  function tocRail() {
    var list = document.querySelector(".md-sidebar--secondary .md-nav--secondary > .md-nav__list");
    if (!list || list.hasAttribute("data-tx-rail")) return;
    list.setAttribute("data-tx-rail", "");
    var frame = 0;
    var place = function () {
      frame = 0;
      var active = list.querySelector(".md-nav__link--active");
      if (!active) {
        list.style.setProperty("--toc-on", "0");
        return;
      }
      var y = active.getBoundingClientRect().top - list.getBoundingClientRect().top;
      list.style.setProperty("--toc-y", y + "px");
      list.style.setProperty("--toc-h", active.offsetHeight + "px");
      list.style.setProperty("--toc-on", "1");
    };
    var schedule = function () {
      if (!frame) frame = requestAnimationFrame(place);
    };
    new MutationObserver(schedule).observe(list, { subtree: true, attributes: true, attributeFilter: ["class"] });
    if ("ResizeObserver" in window) new ResizeObserver(schedule).observe(list);
    place();
  }

  function ready() {
    scrollers();
    tocRail();
    // after Material has mounted the page's code blocks, so its own buttons are found first
    requestAnimationFrame(function () {
      setTimeout(copyButtons, 0);
    });
  }

  if (window.document$ && typeof window.document$.subscribe === "function") window.document$.subscribe(ready);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", ready);
  else ready();
})();
