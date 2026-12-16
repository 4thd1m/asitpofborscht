// Chapter order: Interleaved or Blocked, chosen with the two boxes under the
// Table of Contents. The book is written interleaved: each architecture
// chapter (1, 3, 5) is followed by the systems chapter (2, 4, 6) that runs it.
// Blocked reads every architecture chapter first and every systems chapter
// after, numbered in that reading order: 1, 3, 5, 2, 4, 6 become 1–6.
//
// The `.order-unit` markers in src/1.md cut the page into blocks, each running
// to the next marker. Blocked keeps every block in its written order except the
// `data-track="systems"` chapters, which move behind the rest. So each
// intermezzo stays after the chapter it follows.
//
// This runs synchronously at the end of <body>, not on DOMContentLoaded, because
// nearly everything else reads the page in document order on that event:
// mdBook's toc.js lists the headings in the sidebar, and custom.js numbers
// sidenotes and boxes, lays out the margin, and fills the TOC panels. Moving
// the blocks before any of them run means none of them needs to know about
// chapter order. It is also why choosing an order saves it and reloads the page
// rather than moving blocks live: every one of those passes would have to be
// undone and run again.
//
// Heading ids are never changed, so links and bookmarks to
// #21-from-logical-shapes-to-physical-storages work in either order. Only the
// numbers a reader sees are rewritten: in headings, in the tables of contents, and
// in "Chapter N" links that point somewhere on this page. Prose outside a link
// and a chapter's own words ("in the previous chapter") are left as written.
(function () {
  var KEY = "sitp-order";
  var SCROLL_KEY = "sitp-order-scroll";

  var main = document.querySelector(".content main");
  if (!main) return;

  var order = "interleaved";
  try {
    if (localStorage.getItem(KEY) === "blocked") order = "blocked";
  } catch (e) {}

  if (order === "blocked") {
    try {
      if (!block(main)) order = "interleaved";
    } catch (e) {
      console.error("sitp: could not reorder chapters", e);
      order = "interleaved";
    }
  }
  wireToggle(main, order);

  // ---------------------------------------------------------------------------

  function block(main) {
    var markers = Array.prototype.filter.call(main.children, function (el) {
      return el.classList.contains("order-unit");
    });
    // Every marker has to be a direct child of <main>. One that the Markdown
    // nested somewhere (an unclosed <div> above it) would cut a block in two,
    // so the page stays as written instead.
    if (!markers.length) return false;
    if (main.querySelectorAll(".order-unit").length !== markers.length) return false;

    var units = markers.map(function (m) {
      var nodes = [m];
      for (var n = m.nextSibling; n && !isMarker(n); n = n.nextSibling) nodes.push(n);
      var ch = m.getAttribute("data-chapter");
      var inter = m.getAttribute("data-intermezzo");
      return {
        nodes: nodes,
        chapter: ch === null ? null : Number(ch),
        systems: m.getAttribute("data-track") === "systems",
        key: ch !== null ? "ch" + ch : inter ? "intermezzo " + inter.toLowerCase() : null,
      };
    });
    if (!units.some(function (u) { return u.systems; })) return false;

    var reading = units
      .filter(function (u) { return !u.systems; })
      .concat(units.filter(function (u) { return u.systems; }));

    // Chapters keep the set of numbers they were written with (0–6) and take
    // them in reading order.
    var slots = units
      .filter(function (u) { return u.chapter !== null; })
      .map(function (u) { return u.chapter; })
      .sort(function (a, b) { return a - b; });
    var renumber = {};
    reading
      .filter(function (u) { return u.chapter !== null; })
      .forEach(function (u, i) { renumber[u.chapter] = slots[i]; });

    var byKey = {};
    units.forEach(function (u) { if (u.key) byKey[u.key] = u; });

    // The book's contents (the one before the first marker): the same entries,
    // in reading order. An entry for nothing that moves (a stub with no block of
    // its own) keeps its place.
    var root = Array.prototype.filter.call(main.querySelectorAll(".toc-root"), function (toc) {
      return toc.parentElement === main && !units.some(function (u) { return u.nodes.indexOf(toc) !== -1; });
    })[0];
    var rootList = root && root.querySelector(":scope > ul");
    if (rootList) {
      reorderInPlace(rootList, function (li) {
        var u = byKey[itemKey(li)];
        return u ? reading.indexOf(u) : -1;
      });
    }

    reading.forEach(function (u) {
      u.nodes.forEach(function (n) { main.appendChild(n); });
    });

    // Headings: a chapter's own number leads each of its headings ("2.1.4
    // Updating Tensors"). A heading led by some other number is left alone.
    units.forEach(function (u) {
      if (u.chapter === null || renumber[u.chapter] === u.chapter) return;
      u.nodes.forEach(function (n) {
        if (n.nodeType !== 1) return;
        var hs = /^H[1-6]$/.test(n.tagName) ? [n] : n.querySelectorAll("h1, h2, h3, h4, h5, h6");
        Array.prototype.forEach.call(hs, function (h) {
          replaceLeading(h, function (num) { return num === u.chapter ? renumber[num] : num; });
        });
      });
    });

    // Every entry of every table of contents begins with its number ("2.1 From
    // Logical Shapes ..."), or with a letter ("I1.2") that is not a chapter's.
    main.querySelectorAll(".toc a").forEach(function (a) {
      replaceLeading(a, function (num) { return num in renumber ? renumber[num] : num; });
    });

    // "Chapter 2.1" in a link to a place on this page. A link that leaves the
    // page ("SICP Chapter 4") names someone else's chapter.
    main.querySelectorAll("a").forEach(function (a) {
      if (a.closest(".toc")) return;
      var href = a.getAttribute("href");
      if (href === null || (href !== "" && href.charAt(0) !== "#")) return;
      textNodes(a).forEach(function (t) {
        var s = t.nodeValue.replace(/\b(Chapter\s+)(\d+)\b/g, function (m, word, num) {
          num = Number(num);
          return num in renumber ? word + renumber[num] : m;
        });
        if (s !== t.nodeValue) t.nodeValue = s;
      });
    });

    return true;
  }

  function isMarker(n) {
    return n.nodeType === 1 && n.classList.contains("order-unit");
  }

  // What a contents entry lists: "ch2" for "2. The Parallelized ...",
  // "intermezzo two" for "Intermezzo Two: ...", null for anything else.
  function itemKey(li) {
    var a = li.querySelector(":scope > a");
    var text = (a || li).textContent;
    var m = /^\s*(\d+)\./.exec(text);
    if (m) return "ch" + Number(m[1]);
    m = /^\s*Intermezzo\s+(\w+)/i.exec(text);
    return m ? "intermezzo " + m[1].toLowerCase() : null;
  }

  // Sort the ranked children of `list` among themselves, in the slots they
  // already occupy; unranked children (rank -1) stay where they are.
  function reorderInPlace(list, rank) {
    var items = Array.prototype.slice.call(list.children);
    var ranked = items
      .filter(function (li) { return rank(li) !== -1; })
      .sort(function (a, b) { return rank(a) - rank(b); });
    var k = 0;
    items
      .map(function (li) { return rank(li) === -1 ? li : ranked[k++]; })
      .forEach(function (li) { list.appendChild(li); });
  }

  // Rewrite the number at the very start of an element's text ("2" in
  // "2.1.4 Updating Tensors", "2. The Parallelized ...").
  function replaceLeading(el, map) {
    var first = textNodes(el).filter(function (t) { return /\S/.test(t.nodeValue); })[0];
    if (!first) return;
    first.nodeValue = first.nodeValue.replace(/^(\s*)(\d+)(?=[.\s]|$)/, function (m, ws, num) {
      return ws + map(Number(num));
    });
  }

  function textNodes(el) {
    var out = [];
    var walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    for (var t = walker.nextNode(); t; t = walker.nextNode()) out.push(t);
    return out;
  }

  // ---------------------------------------------------------------------------

  function wireToggle(main, order) {
    var toggle = main.querySelector(".order-toggle");
    if (!toggle) return;
    var buttons = toggle.querySelectorAll("button[data-order]");

    buttons.forEach(function (b) {
      b.setAttribute("aria-pressed", String(b.dataset.order === order));
      b.addEventListener("click", function () {
        if (b.dataset.order === order) return;
        try {
          localStorage.setItem(KEY, b.dataset.order);
          // Come back with the toggle where the reader left it on screen.
          sessionStorage.setItem(SCROLL_KEY, String(toggle.getBoundingClientRect().top));
        } catch (e) {}
        history.scrollRestoration = "manual";
        location.reload();
      });
    });

    var offset = null;
    try {
      offset = sessionStorage.getItem(SCROLL_KEY);
      sessionStorage.removeItem(SCROLL_KEY);
    } catch (e) {}
    if (offset === null) return;

    // Everything above the toggle is the same in both orders, but the page goes
    // on settling (fonts, images, the margin notes), so place it now and again
    // once the page has loaded.
    function place() {
      window.scrollTo(0, toggle.getBoundingClientRect().top + window.scrollY - Number(offset));
    }
    document.addEventListener("DOMContentLoaded", place);
    window.addEventListener("load", function () {
      place();
      history.scrollRestoration = "auto";
    });
  }
})();
