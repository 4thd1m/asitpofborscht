// Comments: a giscus thread (GitHub Discussions on 4thd1m/asitpofborscht) at
// the end of every chapter and intermezzo of book.html.
//
// giscus's own client.js can't do this. It fills the first `.giscus` on the
// page and resizes its iframe on every giscus message, so a second widget on
// the same page takes over the first. This file does what client.js does (the
// same widget URL, the same `giscus-session` sign-in) once per chapter, and
// sends each message to the iframe it came from.
//
// It runs synchronously at the end of <body>, right after order.js, so the
// blocks are already in the reader's order: each section lands at the end of
// its own chapter, and custom.js's margin passes on DOMContentLoaded measure a
// page that already holds them. The iframes load only when the reader nears
// them.
//
// A thread is keyed on the chapter's *written* number, from its `order-unit`
// marker ("SITP Chapter 3"), not on its heading. Interleaved and Blocked readers
// share a thread, and retitling a chapter keeps it. Strict matching finds the
// discussion by a hash of that key in its body, so its title on GitHub can be
// renamed freely. Renumbering a chapter in src/book.md moves it to a new thread.
(function () {
  var GISCUS = "https://giscus.app";
  var CONFIG = {
    repo: "4thd1m/asitpofborscht",
    repoId: "R_kgDOP90Dbw",
    // giscus's recommendation: only maintainers and giscus can open threads
    // in Announcements, so readers can't start stray ones on GitHub.
    category: "Announcements",
    categoryId: "DIC_kwDOP90Db84Cw6C-",
  };
  var SESSION_KEY = "giscus-session";

  var main = document.querySelector(".content main");
  if (!main) return;
  var markers = Array.prototype.filter.call(main.children, isMarker);
  if (!markers.length) return;

  // Sign-in, as client.js does it: GitHub's OAuth round trip returns to the
  // page with ?giscus=<session>, which is kept for later visits and taken out
  // of the address bar. The hash stays, so the reader lands back on the
  // comments they signed in from.
  var url = new URL(location.href);
  var session = url.searchParams.get("giscus") || "";
  url.searchParams.delete("giscus");
  var hash = url.hash;
  url.hash = "";
  var page = url.toString();
  if (session) {
    try { localStorage.setItem(SESSION_KEY, JSON.stringify(session)); } catch (e) {}
    history.replaceState(history.state, document.title, page + hash);
  } else {
    try { session = JSON.parse(localStorage.getItem(SESSION_KEY) || '""'); } catch (e) { forget(); }
  }

  var threads = [];
  markers.forEach(function (marker) {
    var ch = marker.getAttribute("data-chapter");
    var inter = marker.getAttribute("data-intermezzo");
    var label = ch !== null ? "Chapter " + ch : inter ? "Intermezzo " + capitalize(inter) : null;
    if (!label) return;

    // The block runs to the next marker in the page as it stands now, after
    // order.js. One with no heading of its own (an intermezzo not yet written)
    // gets no thread.
    var heading = null;
    var n = marker.nextSibling;
    for (; n && !isMarker(n); n = n.nextSibling) {
      if (!heading && n.nodeType === 1 && n.tagName === "H2") heading = n;
    }
    if (!heading) return;

    var id = "discuss-" + (ch !== null ? "ch" + ch : "intermezzo-" + inter.toLowerCase());
    var section = document.createElement("section");
    section.className = "discuss";
    section.id = id;
    section.setAttribute("aria-label", "Discussion of " + label);
    var title = document.createElement("p");
    title.className = "discuss-label";
    title.textContent = "Discussion";
    var frame = document.createElement("iframe");
    frame.className = "discuss-frame is-loading";
    frame.title = "Comments on " + label;
    frame.setAttribute("scrolling", "no");
    frame.setAttribute("allow", "clipboard-write");
    // Faded in once giscus is there. Before load() sets src, the only load
    // event is the empty iframe's own about:blank.
    frame.addEventListener("load", function () {
      if (frame.getAttribute("src")) frame.classList.remove("is-loading");
    });
    section.appendChild(title);
    section.appendChild(frame);
    main.insertBefore(section, n); // n is the next marker, or null at the end

    threads.push({
      section: section,
      frame: frame,
      loaded: false,
      term: "SITP " + label,
      // Written into the discussion's body when its first comment or reaction
      // creates it. order.js may have renumbered the heading; the label hasn't.
      description: ch !== null ? label + ": " + headingText(heading).replace(/^\d+\.\s*/, "") : headingText(heading),
      backLink: page + "#" + heading.id,
    });
  });
  if (!threads.length) return;

  // Load a thread's iframe once it comes within a screen or so of the viewport.
  if (typeof IntersectionObserver === "function") {
    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        observer.unobserve(entry.target);
        threads.forEach(function (t) { if (t.section === entry.target) load(t); });
      });
    }, { rootMargin: "1000px 0px" });
    threads.forEach(function (t) { observer.observe(t.section); });
  } else {
    threads.forEach(load);
  }

  window.addEventListener("message", function (event) {
    if (event.origin !== GISCUS) return;
    var msg = event.data && typeof event.data === "object" && event.data.giscus;
    if (!msg) return;
    if (msg.resizeHeight) {
      threads.forEach(function (t) {
        if (t.frame.contentWindow === event.source) t.frame.style.height = msg.resizeHeight + "px";
      });
    }
    if (msg.signOut) {
      forget();
      reloadAll();
    } else if (msg.error) {
      var err = String(msg.error);
      // No thread yet: giscus opens one with the first comment or reaction.
      if (err.indexOf("Discussion not found") >= 0) return;
      if (/Bad credentials|Invalid state value|State has expired/.test(err) && session) {
        forget();
        reloadAll();
        return;
      }
      console.warn("[giscus] " + err);
    }
  });

  // Keep the widgets in step with the mdBook theme switcher.
  var shown = theme();
  new MutationObserver(function () {
    var now = theme();
    if (now === shown) return;
    shown = now;
    threads.forEach(function (t) {
      if (t.loaded) t.frame.contentWindow.postMessage({ giscus: { setConfig: { theme: now } } }, GISCUS);
    });
  }).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });

  // ---------------------------------------------------------------------------

  function load(t) {
    t.loaded = true;
    var params = {
      origin: page + "#" + t.section.id, // where sign-in returns to
      theme: theme(),
      reactionsEnabled: "1",
      emitMetadata: "0",
      inputPosition: "bottom",
      repo: CONFIG.repo,
      repoId: CONFIG.repoId,
      category: CONFIG.category,
      categoryId: CONFIG.categoryId,
      strict: "1",
      description: t.description,
      backLink: t.backLink,
      term: t.term,
    };
    if (session) params.session = session;
    t.frame.src = GISCUS + "/en/widget?" + new URLSearchParams(params);
  }

  function reloadAll() {
    threads.forEach(function (t) { if (t.loaded) load(t); });
  }

  function forget() {
    session = "";
    try { localStorage.removeItem(SESSION_KEY); } catch (e) {}
  }

  // giscus's `light` for mdBook's light and rust, and `transparent_dark` for
  // the dark themes, so the page's own background shows through.
  function theme() {
    var cl = document.documentElement.classList;
    return cl.contains("coal") || cl.contains("navy") || cl.contains("ayu") || cl.contains("tibet") ? "transparent_dark" : "light";
  }

  // A heading's words without any sidenote hung off it.
  function headingText(h) {
    var c = h.cloneNode(true);
    Array.prototype.forEach.call(c.querySelectorAll(".sidenote, .sidenote-number"), function (s) { s.remove(); });
    return c.textContent.replace(/\s+/g, " ").trim();
  }

  function isMarker(n) {
    return n.nodeType === 1 && n.classList.contains("order-unit");
  }

  function capitalize(s) {
    return s.charAt(0).toUpperCase() + s.slice(1);
  }
})();
