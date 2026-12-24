// Chapter order: Interleaved or Blocked, chosen with the two boxes under the
// Table of Contents. The book is written interleaved: each architecture
// chapter (1, 3, 5) is followed by the systems chapter (2, 4, 6) that runs it.
// Blocked reads every architecture chapter first and every systems chapter
// after, numbered in that reading order: 1, 3, 5, 2, 4, 6 become 1–6.
//
// The `.order-unit` markers in src/book.md cut the page into blocks, each running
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
// undone and run again. Hovering a box only previews the order, and only in the
// Table of Contents under it, which nothing else reads after load.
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

  var book = null;
  try {
    book = read(main);
    if (order === "blocked" && !(book && block(main, book))) order = "interleaved";
  } catch (e) {
    console.error("sitp: could not reorder chapters", e);
    order = "interleaved";
  }
  wireToggle(main, order, book);

  // ---------------------------------------------------------------------------

  // The page as written, and what each order makes of it: which blocks come in
  // which order, and which number each chapter shows. Null if the markers can't
  // be trusted, in which case the page stays as written and the boxes do nothing.
  function read(main) {
    var markers = Array.prototype.filter.call(main.children, isMarker);
    // Every marker has to be a direct child of <main>. One that the Markdown
    // nested somewhere (an unclosed <div> above it) would cut a block in two.
    if (!markers.length) return null;
    if (main.querySelectorAll(".order-unit").length !== markers.length) return null;

    var units = markers.map(function (m) {
      var nodes = [m];
      for (var n = m.nextSibling; n && !isMarker(n); n = n.nextSibling) nodes.push(n);
      var ch = m.getAttribute("data-chapter");
      var inter = m.getAttribute("data-intermezzo");
      return {
        nodes: nodes,
        chapter: ch === null ? null : Number(ch),
        track: m.getAttribute("data-track"),
        systems: m.getAttribute("data-track") === "systems",
        key: ch !== null ? "ch" + ch : inter ? "intermezzo " + inter.toLowerCase() : null,
      };
    });
    if (!units.some(function (u) { return u.systems; })) return null;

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

    // The book's contents: the one in <main> before the first marker.
    var root = Array.prototype.filter.call(main.querySelectorAll(".toc-root"), function (toc) {
      return toc.parentElement === main && !units.some(function (u) { return u.nodes.indexOf(toc) !== -1; });
    })[0];
    var list = (root && root.querySelector(":scope > ul")) || null;

    // An entry's text changes with the order shown, so what it lists is read
    // once, from the text as written, and kept on the entry. Its leading
    // number goes into a span that remembers the number as written, so either
    // order can be shown from it ("3" in "3.1 Learning Static ...").
    if (list) {
      Array.prototype.forEach.call(list.children, function (li) {
        var k = itemKey(li);
        if (k) li.dataset.orderKey = k;
      });
      list.querySelectorAll("a").forEach(wrapNumber);
    }

    return {
      units: units,
      order: { interleaved: units, blocked: reading },
      renumber: { interleaved: {}, blocked: renumber },
      byKey: byKey,
      list: list,
    };
  }

  // Show the given order in the book's contents: its entries in that order,
  // each with the number it has there.
  function arrange(book, mode) {
    if (!book.list) return;
    var blocks = book.order[mode];
    var renumber = book.renumber[mode];
    reorderInPlace(book.list, function (li) {
      var u = book.byKey[li.dataset.orderKey];
      return u ? blocks.indexOf(u) : -1;
    });
    book.list.querySelectorAll(".order-num").forEach(function (span) {
      var n = Number(span.dataset.written);
      var shown = String(n in renumber ? renumber[n] : n);
      if (span.textContent !== shown) span.textContent = shown;
    });
  }

  function block(main, book) {
    var renumber = book.renumber.blocked;
    arrange(book, "blocked");

    book.order.blocked.forEach(function (u) {
      u.nodes.forEach(function (n) { main.appendChild(n); });
    });

    // Headings: a chapter's own number leads each of its headings ("2.1.4
    // Updating Tensors"). A heading led by some other number is left alone.
    book.units.forEach(function (u) {
      if (u.chapter === null || renumber[u.chapter] === u.chapter) return;
      u.nodes.forEach(function (n) {
        if (n.nodeType !== 1) return;
        var hs = /^H[1-6]$/.test(n.tagName) ? [n] : n.querySelectorAll("h1, h2, h3, h4, h5, h6");
        Array.prototype.forEach.call(hs, function (h) {
          replaceLeading(h, function (num) { return num === u.chapter ? renumber[num] : num; });
        });
      });
    });

    // Every entry of a chapter's own contents begins with its number ("2.1
    // From Logical Shapes ..."), or with a letter ("I1.2") that is not a
    // chapter's. The book's contents were numbered by `arrange` above.
    main.querySelectorAll(".toc a").forEach(function (a) {
      if (book.list && book.list.contains(a)) return;
      replaceLeading(a, function (num) { return num in renumber ? renumber[num] : num; });
    });

    // "Chapter 2" or "§2.1" in a link to a place on this page. A link that
    // leaves the page ("SICP Chapter 4") names someone else's chapter.
    main.querySelectorAll("a").forEach(function (a) {
      if (a.closest(".toc")) return;
      var href = a.getAttribute("href");
      if (href === null || (href !== "" && href.charAt(0) !== "#")) return;
      textNodes(a).forEach(function (t) {
        var s = t.nodeValue.replace(/(\bChapter\s+|§)(\d+)\b/g, function (m, word, num) {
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

  // "3.1 Learning Static ..." -> <span class="order-num" data-written="3">3</span>.1 Learning Static ...
  function wrapNumber(a) {
    var t = firstText(a);
    var m = t && /^(\s*)(\d+)(?=[.\s]|$)/.exec(t.nodeValue);
    if (!m) return;
    var num = t.splitText(m[1].length);
    num.splitText(m[2].length);
    var span = document.createElement("span");
    span.className = "order-num";
    span.dataset.written = m[2];
    num.parentNode.replaceChild(span, num);
    span.appendChild(num);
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
    var first = firstText(el);
    if (!first) return;
    first.nodeValue = first.nodeValue.replace(/^(\s*)(\d+)(?=[.\s]|$)/, function (m, ws, num) {
      return ws + map(Number(num));
    });
  }

  function firstText(el) {
    return textNodes(el).filter(function (t) { return /\S/.test(t.nodeValue); })[0] || null;
  }

  function textNodes(el) {
    var out = [];
    var walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    for (var t = walker.nextNode(); t; t = walker.nextNode()) out.push(t);
    return out;
  }

  // A hand-drawn arrow from `from` to `to`: the curve an arrow would take,
  // sampled and nudged sideways by a slow wobble that dies out at both ends,
  // then smoothed back into a path, with an open arrowhead at `to`. `seed`
  // fixes the wobble, so an arrow looks the same each time it is drawn.
  function sketch(from, to, seed) {
    var dx = from.x - to.x;
    var c1 = { x: from.x - dx * 0.45, y: from.y + (to.y - from.y) * 0.08 };
    var c2 = { x: to.x + dx * 0.3, y: to.y };
    var phase = noise(seed, 1) * Math.PI;
    var amp = 1.2 + Math.abs(noise(seed, 2)) * 1.4;
    var pts = [];
    var N = 14;
    for (var k = 0; k <= N; k++) {
      var t = k / N;
      var p = bez(from.x, c1.x, c2.x, to.x, t);
      var q = bez(from.y, c1.y, c2.y, to.y, t);
      var tx = bezD(from.x, c1.x, c2.x, to.x, t);
      var ty = bezD(from.y, c1.y, c2.y, to.y, t);
      var len = Math.hypot(tx, ty) || 1;
      var wob = amp * Math.sin(t * Math.PI * 2.2 + phase) * Math.sin(t * Math.PI);
      pts.push({ x: p - (ty / len) * wob, y: q + (tx / len) * wob });
    }
    var d = "M" + fmt(pts[0]);
    for (var i = 0; i < pts.length - 1; i++) {
      var p0 = pts[i - 1] || pts[i];
      var p1 = pts[i];
      var p2 = pts[i + 1];
      var p3 = pts[i + 2] || p2;
      d += " C" + fmt({ x: p1.x + (p2.x - p0.x) / 6, y: p1.y + (p2.y - p0.y) / 6 }) +
           " " + fmt({ x: p2.x - (p3.x - p1.x) / 6, y: p2.y - (p3.y - p1.y) / 6 }) +
           " " + fmt(p2);
    }
    // Arrowhead: two strokes swept back from the tip along the last stretch.
    var end = pts[pts.length - 1];
    var back = pts[pts.length - 3];
    var ang = Math.atan2(back.y - end.y, back.x - end.x);
    var spread = 0.5 + noise(seed, 3) * 0.08;
    var size = 8.5;
    var h1 = { x: end.x + Math.cos(ang + spread) * size, y: end.y + Math.sin(ang + spread) * size };
    var h2 = { x: end.x + Math.cos(ang - spread) * size, y: end.y + Math.sin(ang - spread) * size };
    return { d: d, head: "M" + fmt(h1) + " L" + fmt(end) + " L" + fmt(h2) };
  }

  function bez(a, b, c, d, t) {
    var u = 1 - t;
    return u * u * u * a + 3 * u * u * t * b + 3 * u * t * t * c + t * t * t * d;
  }

  function bezD(a, b, c, d, t) {
    var u = 1 - t;
    return 3 * u * u * (b - a) + 6 * u * t * (c - b) + 3 * t * t * (d - c);
  }

  // A repeatable number in [-1, 1] for a seed and a channel.
  function noise(seed, k) {
    var x = Math.sin(seed * 12.9898 + k * 78.233) * 43758.5453;
    return (x - Math.floor(x)) * 2 - 1;
  }

  function fmt(p) {
    return p.x.toFixed(1) + " " + p.y.toFixed(1);
  }

  // ---------------------------------------------------------------------------

  function wireToggle(main, order, book) {
    var toggle = main.querySelector(".order-toggle");
    if (!toggle) return;
    var buttons = toggle.querySelectorAll("button[data-order]");
    var shown = order; // the order the book's contents are showing right now
    var still = window.matchMedia("(prefers-reduced-motion: reduce)");

    // The pace of a hover, in ms: the arrows draw themselves in first, then the
    // list slides into the hovered order with them.
    var DRAW = 650;   // one arrow drawing in
    var DRAWN = 900;  // from hover to the list starting to move
    var SLIDE = 1000; // the list sliding into an order (and back)

    // Preview an order in the book's contents: every entry slides from where it
    // is to where that order puts it, and a number that changes fades in anew.
    // FLIP: measure each entry, rearrange the list, measure again, then play
    // each entry from its old place back to its new one. An entry caught
    // mid-slide by a quick back-and-forth is measured where it is drawn, so it
    // turns around from there instead of jumping.
    //
    // Entries crossing would print their text over each other, so while the
    // list moves each entry is a card (`.order-sliding`, in custom.css): the
    // ones moving up pass over, and the ones moving down dim as they pass under.
    var run = 0;
    function preview(mode) {
      if (!book || !book.list || mode === shown) return;
      shown = mode;
      var list = book.list;
      var items = Array.prototype.slice.call(list.children);
      var nums = Array.prototype.slice.call(list.querySelectorAll(".order-num"));
      var before = items.map(function (li) { return li.getBoundingClientRect().top; });
      var was = nums.map(function (s) { return s.textContent; });
      items.concat(nums).forEach(function (el) {
        el.getAnimations().forEach(function (a) { a.cancel(); });
      });
      items.forEach(function (li) { li.style.zIndex = ""; });

      arrange(book, mode);
      if (still.matches) {
        list.classList.remove("order-sliding");
        return;
      }

      var mine = ++run;
      var playing = [];
      var timing = { duration: SLIDE, easing: "cubic-bezier(0.2, 0.7, 0.2, 1)" };
      list.classList.add("order-sliding");
      items.forEach(function (li, i) {
        var dy = before[i] - li.getBoundingClientRect().top;
        if (Math.abs(dy) < 0.5) return;
        var from = "translateY(" + dy + "px)";
        if (dy > 0) {
          li.style.zIndex = "1";
          playing.push(li.animate([{ transform: from }, { transform: "none" }], timing));
        } else {
          playing.push(li.animate(
            [{ transform: from, opacity: 1 }, { opacity: 0.3, offset: 0.45 }, { transform: "none", opacity: 1 }],
            timing
          ));
        }
      });
      nums.forEach(function (s, i) {
        if (s.textContent === was[i]) return;
        s.animate([{ opacity: 0 }, { opacity: 1 }], { duration: SLIDE * 0.6, delay: SLIDE * 0.25, easing: "ease-out", fill: "backwards" });
      });

      // Back to plain entries once this slide is over, unless a newer one has
      // taken over the list in the meantime.
      Promise.all(playing.map(function (a) { return a.finished.catch(function () {}); })).then(function () {
        if (mine !== run) return;
        list.classList.remove("order-sliding");
        items.forEach(function (li) { li.style.zIndex = ""; });
      });
    }

    // Hovering a box first draws the margin note on the list as it stands, the
    // order being read now; once the arrows are down, the list slides into the
    // hovered order and the arrows ride along with their chapters. Leaving
    // slides the list back, and the note fades out as it follows.
    var pending = 0;

    function show(mode) {
      clearTimeout(pending);
      annotate();
      if (!note || still.matches) {
        preview(mode);
        return;
      }
      pending = setTimeout(function () { preview(mode); }, DRAWN);
    }

    function hide() {
      clearTimeout(pending);
      preview(order);
      unannotate();
    }

    // The margin note: "architecture" and "systems" written in the right-hand
    // margin, each with one arrow that forks to every chapter of its track.
    // Each arrow belongs to a chapter's link rather than to a place, and every
    // frame the note is up it is re-aimed at where that link is drawn, slide
    // and all, while a label sits level with the middle of its chapters. So
    // the arrows travel with the list, and the labels glide with them:
    // Interleaved gives two fans that cross, Blocked two that keep apart.
    var SVG = "http://www.w3.org/2000/svg";
    var note = null; // the note for the box hovered now
    var live = [];   // every note on screen, one still fading out included
    var ticking = false;

    function annotate() {
      unannotate(true);
      if (!book || !book.list || window.innerWidth <= 740) return;
      var toc = book.list.parentElement; // .toc-root, positioned by custom.css
      var svg = document.createElementNS(SVG, "svg");
      svg.setAttribute("class", "order-note");
      svg.setAttribute("aria-hidden", "true");
      toc.appendChild(svg);

      var tracks = [];
      ["architecture", "systems"].forEach(function (name, g) {
        var links = [];
        Array.prototype.forEach.call(book.list.children, function (li) {
          var u = book.byKey[li.dataset.orderKey];
          var a = li.querySelector(":scope > a");
          if (u && u.track === name && a) links.push(a);
        });
        if (!links.length) return;
        var group = document.createElementNS(SVG, "g");
        group.setAttribute("class", "order-note-" + name);
        svg.appendChild(group);
        var label = document.createElementNS(SVG, "text");
        label.textContent = name;
        group.appendChild(label);
        var arrows = links.map(function (a, i) {
          var shaft = document.createElementNS(SVG, "path");
          shaft.setAttribute("pathLength", "1");
          var head = document.createElementNS(SVG, "path");
          group.appendChild(shaft);
          group.appendChild(head);
          return { link: a, shaft: shaft, head: head, seed: g * 7 + i };
        });
        tracks.push({ label: label, arrows: arrows, x: null });
      });
      if (!tracks.length) {
        svg.remove();
        return;
      }

      var gutter = document.documentElement.clientWidth - toc.getBoundingClientRect().right;
      note = { svg: svg, toc: toc, tracks: tracks, gutter: gutter, seen: "" };
      layout(note);
      live.push(note);
      tick();

      if (still.matches) return;
      tracks.forEach(function (track, g) {
        track.label.animate(
          [{ opacity: 0, transform: "translateX(6px)" }, { opacity: 1, transform: "none" }],
          { duration: DRAW * 0.75, delay: g * 100, easing: "ease-out", fill: "backwards" }
        );
        track.arrows.forEach(function (arrow, i) {
          var delay = 60 + g * 100 + i * 80;
          arrow.shaft.animate(
            [{ strokeDasharray: "1 1", strokeDashoffset: 1 }, { strokeDasharray: "1 1", strokeDashoffset: 0 }],
            { duration: DRAW, delay: delay, easing: "cubic-bezier(0.3, 0.6, 0.3, 1)", fill: "backwards" }
          );
          arrow.head.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 200, delay: delay + DRAW * 0.8, fill: "backwards" });
        });
      });
    }

    // Aim a note's arrows at where its chapters are drawn this frame.
    function layout(n) {
      var box = n.toc.getBoundingClientRect();
      var width = n.toc.offsetWidth;
      n.tracks.forEach(function (track) {
        track.targets = track.arrows.map(function (arrow) {
          var r = arrow.link.getBoundingClientRect();
          return { x: r.right - box.left, y: (r.top + r.bottom) / 2 - box.top };
        });
        track.y = track.targets.reduce(function (sum, t) { return sum + t.y; }, 0) / track.targets.length;
      });
      // Nothing has moved since the last frame: leave the drawing alone.
      var seen = width + ":" + n.tracks.map(function (track) {
        return track.targets.map(function (t) { return t.x.toFixed(1) + "," + t.y.toFixed(1); }).join(" ");
      }).join("|");
      if (seen === n.seen) return;
      n.seen = seen;

      n.svg.setAttribute("width", String(width));
      n.svg.setAttribute("height", String(n.toc.offsetHeight));
      // Keep the two labels a line apart when their chapters average out close.
      if (n.tracks.length === 2 && n.tracks[1].y - n.tracks[0].y < 44) {
        var mid = (n.tracks[0].y + n.tracks[1].y) / 2;
        n.tracks[0].y = mid - 22;
        n.tracks[1].y = mid + 22;
      }
      n.tracks.forEach(function (track) {
        // The label goes in the margin when there is one; otherwise just past
        // the longest title its arrows point at, kept inside the column.
        if (track.x === null) {
          var w = track.label.getComputedTextLength();
          var reach = Math.max.apply(null, track.targets.map(function (t) { return t.x; }));
          track.x = n.gutter >= w + 48 ? width + 28 : Math.min(reach + 56, width - w);
          track.label.setAttribute("x", String(track.x));
        }
        track.label.setAttribute("y", (track.y + 5).toFixed(1));
        track.arrows.forEach(function (arrow, i) {
          var t = track.targets[i];
          var drawn = sketch({ x: track.x - 10, y: track.y }, { x: t.x + 12, y: t.y }, arrow.seed);
          arrow.shaft.setAttribute("d", drawn.d);
          arrow.head.setAttribute("d", drawn.head);
        });
      });
    }

    function tick() {
      if (ticking) return;
      ticking = true;
      requestAnimationFrame(function step() {
        live.forEach(layout);
        if (live.length) requestAnimationFrame(step);
        else ticking = false;
      });
    }

    function unannotate(now) {
      var old = note;
      note = null;
      if (!old) return;
      function drop() {
        old.svg.remove();
        var i = live.indexOf(old);
        if (i !== -1) live.splice(i, 1);
      }
      if (now || still.matches) {
        drop();
        return;
      }
      old.svg.animate([{ opacity: 1 }, { opacity: 0 }], { duration: SLIDE * 0.45, easing: "ease-in", fill: "forwards" })
        .finished.then(drop, drop);
    }

    buttons.forEach(function (b) {
      b.setAttribute("aria-pressed", String(b.dataset.order === order));

      // A hover preview is for a pointer. A tap goes straight on to the click,
      // and a touch's late pointerleave would only slide the list back under it.
      b.addEventListener("pointerenter", function (e) {
        if (e.pointerType !== "touch") show(b.dataset.order);
      });
      b.addEventListener("pointerleave", function (e) {
        if (e.pointerType !== "touch") hide();
      });
      b.addEventListener("focus", function () { show(b.dataset.order); });
      b.addEventListener("blur", hide);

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
