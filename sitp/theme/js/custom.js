document.addEventListener("DOMContentLoaded", function () {
  document.querySelectorAll("code.language-lean").forEach(function (block) {
    if (typeof hljs !== "undefined") hljs.highlightBlock(block);
  });
});

// VS Code-style semantic coloring for notebook In[] cells (mdbook-nb). book.js
// has already run highlight.js 10 synchronously, but its Python grammar leaves
// identifiers and brackets as bare text and lumps `print` with `int` under
// `built_in`. This pass refines those spans and wraps the bare text in
// `.nb-fn` / `.nb-type` / `.nb-var` / `.nb-brN` classes, colored in custom.css.
// It works from regexes, not a real type checker: a name is a module if it was
// imported in the same cell, a type if it is a builtin class or CamelCase, a
// function if `(` follows it, and otherwise a variable.
document.addEventListener("DOMContentLoaded", function () {
  var TYPES = new Set(["int", "float", "complex", "bool", "str", "bytes",
    "bytearray", "list", "tuple", "dict", "set", "frozenset", "object", "type",
    "range", "enumerate", "zip", "map", "filter", "reversed", "slice",
    "property", "staticmethod", "classmethod", "super", "memoryview"]);
  var CTRL = new Set(["import", "from", "as", "for", "while", "in", "if",
    "elif", "else", "return", "break", "continue", "try", "except", "finally",
    "raise", "with", "yield", "await", "pass", "assert", "del", "match", "case"]);
  // Spans whose text is already fully classified; their contents are skipped.
  var DONE = /\bhljs-(string|comment|number|keyword|literal|built_in|meta|title)\b/;
  var OPEN = "([{", CLOSE = ")]}";

  document.querySelectorAll(".nb-in-code code.language-python").forEach(function (code) {
    var full = code.textContent;
    var modules = new Set();
    full.replace(/^[ \t]*import[ \t]+([\w.]+)(?:[ \t]+as[ \t]+(\w+))?/gm, function (_, mod, alias) {
      modules.add(alias || mod.split(".")[0]);
    });
    full.replace(/^[ \t]*from[ \t]+[\w.]+[ \t]+import[ \t]+[\w.]+[ \t]+as[ \t]+(\w+)/gm, function (_, alias) {
      modules.add(alias);
    });

    code.querySelectorAll(".hljs-keyword").forEach(function (s) {
      if (CTRL.has(s.textContent)) s.classList.add("nb-ctrl");
    });
    code.querySelectorAll(".hljs-built_in").forEach(function (s) {
      if (TYPES.has(s.textContent)) s.classList.add("nb-type");
    });

    // Collect text nodes first (with their offset into `full`), then rewrite.
    var nodes = [], offset = 0;
    var walker = document.createTreeWalker(code, NodeFilter.SHOW_TEXT);
    for (var n = walker.nextNode(); n; n = walker.nextNode()) {
      var skip = false, inSubst = false;
      for (var p = n.parentElement; p && p !== code; p = p.parentElement) {
        if (p.classList.contains("hljs-subst")) { inSubst = true; break; }
        if (DONE.test(p.className)) { skip = true; break; }
      }
      if (!skip) nodes.push({ node: n, at: offset, subst: inSubst });
      offset += n.nodeValue.length;
    }

    var depth = 0;
    nodes.forEach(function (e) {
      var text = e.node.nodeValue, frag = document.createDocumentFragment();
      var re = /[A-Za-z_]\w*|[()[\]{}]/g, last = 0, m;
      function wrap(s, cls) {
        var span = document.createElement("span");
        span.className = cls;
        span.textContent = s;
        frag.appendChild(span);
      }
      while ((m = re.exec(text))) {
        var tok = m[0], at = e.at + m.index, cls;
        frag.appendChild(document.createTextNode(text.slice(last, m.index)));
        last = m.index + tok.length;
        if (OPEN.indexOf(tok) >= 0 || CLOSE.indexOf(tok) >= 0) {
          // An f-string's own `{`/`}` delimit the substitution, not a pair.
          var edge = e.subst && (at === e.at && tok === "{" ||
            at === e.at + text.length - 1 && tok === "}");
          if (edge) { wrap(tok, "nb-fbrace"); continue; }
          if (CLOSE.indexOf(tok) >= 0) depth = Math.max(depth - 1, 0);
          wrap(tok, "nb-br" + (depth % 3 + 1));
          if (OPEN.indexOf(tok) >= 0) depth++;
          continue;
        }
        if (/^\d/.test(tok)) { frag.appendChild(document.createTextNode(tok)); continue; }
        var call = /^\s*\(/.test(full.slice(at + tok.length));
        var attr = full[at - 1] === ".";
        if (!attr && modules.has(tok)) cls = "nb-type";
        else if (TYPES.has(tok) && !attr) cls = "nb-type";
        else if (/^[A-Z][a-z]+(?:[A-Z][a-z0-9]*)*$/.test(tok)) cls = "nb-type";
        else if (call) cls = "nb-fn";
        else cls = "nb-var";
        wrap(tok, cls);
      }
      if (last === 0) return;
      frag.appendChild(document.createTextNode(text.slice(last)));
      e.node.parentNode.replaceChild(frag, e.node);
    });
  });
});

// Pyrefly inlay hints for notebook In[] cells (`probs: Tensor`, `randn(size=d)`).
// Pyrefly can't run at build time, so preprocessors/inlay-hints.py asks it ahead
// of time and stores the hints in the notebook; mdbook-nb hands them over as
// data-inlay='[[line, col, label], ...]' on the .nb-in-code box. They're placed
// here rather than baked into the HTML because hljs rebuilds <code> from its
// text (see the `hl=` notes in custom.css), and after the coloring pass above,
// which also replaces text nodes. `col` counts UTF-16 code units (LSP's default),
// as JS string offsets do. Each hint is an empty span whose text is drawn by
// `.nb-inlay::before`, so, as in an editor, it is never selected or copied.
document.addEventListener("DOMContentLoaded", function () {
  document.querySelectorAll(".nb-in-code[data-inlay]").forEach(function (box) {
    var code = box.querySelector("code"), hints;
    try { hints = JSON.parse(box.dataset.inlay); } catch (e) { return; }
    if (!code || !hints.length) return;

    var full = code.textContent, starts = [0];
    for (var i = 0; i < full.length; i++) if (full[i] === "\n") starts.push(i + 1);
    var nodes = [], offset = 0;
    var walker = document.createTreeWalker(code, NodeFilter.SHOW_TEXT);
    for (var n = walker.nextNode(); n; n = walker.nextNode()) {
      // Empty nodes (the coloring pass leaves some) would claim a hint at their
      // offset without holding the character it goes before.
      if (n.nodeValue) nodes.push({ node: n, at: offset });
      offset += n.nodeValue.length;
    }
    if (!nodes.length) return;

    // Last hint first: splitting a text node then never moves the offsets of
    // the hints still to come, which all lie before it.
    hints.map(function (h) {
      var at = starts[h[0]] === undefined ? full.length : Math.min(starts[h[0]] + h[1], full.length);
      return { at: at, label: h[2] };
    }).sort(function (a, b) { return b.at - a.at; }).forEach(function (h) {
      var span = document.createElement("span");
      span.className = "nb-inlay";
      span.dataset.hint = h.label;
      span.setAttribute("aria-hidden", "true");
      var k = nodes.length - 1;
      while (k > 0 && nodes[k].at > h.at) k--;
      var e = nodes[k], local = h.at - e.at;
      if (local >= e.node.nodeValue.length) { code.appendChild(span); return; }
      if (local > 0) { e.node.parentNode.insertBefore(span, e.node.splitText(local)); return; }
      // At the start of a token: go before the token's own span(s), not inside.
      var ref = e.node;
      while (ref.parentNode !== code && !ref.previousSibling) ref = ref.parentNode;
      ref.parentNode.insertBefore(span, ref);
    });
  });
});

// Custom "> [!QUESTION]" admonition. mdBook's built-in GFM-style alerts only
// recognize NOTE/TIP/IMPORTANT/WARNING/CAUTION (hardcoded in the mdBook
// binary, not configurable from book.toml), so an unrecognized tag like
// [!QUESTION] is left as a plain blockquote with the literal "[!QUESTION]"
// marker as text. This finds that marker, strips it, and rebuilds the same
// `blockquote-tag`/`blockquote-tag-title` markup mdBook emits for its native
// alert types (styled in custom.css), so "pause and think" prompts get their
// own title bar and accent color instead of inheriting [!WARNING]'s.
document.addEventListener("DOMContentLoaded", function () {
  var QUESTION_ICON =
    '<svg viewbox="0 0 16 16" width="18" height="18">' +
    '<path fill-rule="evenodd" d="M8 15A7 7 0 1 0 8 1a7 7 0 0 0 0 14zm0 1A8 8 0 1 1 8 0a8 8 0 0 1 0 16z"></path>' +
    '<path d="M5.255 5.786a.237.237 0 0 0 .241.247h.825c.138 0 .248-.113.266-.25.09-.656.54-1.134 1.342-1.134.686 0 1.314.343 1.314 1.168 0 .635-.374.927-.965 1.371-.673.489-1.206 1.06-1.168 1.987l.003.217a.25.25 0 0 0 .25.246h.811a.25.25 0 0 0 .25-.25v-.105c0-.718.273-.927 1.01-1.486.609-.463 1.244-.977 1.244-2.056 0-1.511-1.276-2.241-2.673-2.241-1.267 0-2.655.59-2.75 2.286zm1.557 5.763c0 .533.425.927 1.01.927.609 0 1.028-.394 1.028-.927 0-.552-.42-.94-1.029-.94-.584 0-1.009.388-1.009.94z"></path>' +
    "</svg>";

  document.querySelectorAll("blockquote").forEach(function (bq) {
    var p = bq.firstElementChild;
    if (!p || p.tagName !== "P") return;
    var node = p.firstChild;
    if (!node || node.nodeType !== Node.TEXT_NODE) return;
    var m = /^\s*\[!QUESTION\]\s*/.exec(node.textContent);
    if (!m) return;

    node.textContent = node.textContent.slice(m[0].length);
    bq.classList.add("blockquote-tag", "blockquote-tag-question");
    var title = document.createElement("p");
    title.className = "blockquote-tag-title";
    title.innerHTML = QUESTION_ICON + "Question";
    bq.insertBefore(title, p);
  });
});

// Tag links whose visible text IS a bare URL (e.g. wikipedia / SEP / nlab
// references written as [`https://...`](...) or bare autolinks) so CSS can set
// them in New Computer Modern Mono. Prose links like [probabilistic logic](...) and code
// identifiers like `numpy` are untouched — their link text isn't a URL.
document.addEventListener("DOMContentLoaded", function () {
  document.querySelectorAll("a[href]").forEach(function (a) {
    if (/^https?:\/\/\S+$/.test(a.textContent.trim())) {
      a.classList.add("url-mono");
    }
  });
});

// Auto-number the definition/theorem/lemma "snackbars" like LaTeX amsthm.
// Terms are only ever defined inside the prelude or an intermezzo, so numbering
// is scoped to each: the prelude is section 0, and the Nth intermezzo (in
// document order) is section N. A single counter — shared across all box types —
// runs through each section. So the Prelude yields "Definition 0.1", "0.2", ...,
// Intermezzo One yields "Definition 1.1", "Theorem 1.2", ..., and Intermezzo Two
// restarts at "Definition 2.1". Sections are detected by a heading whose text
// starts with "Prelude" or "Intermezzo"; non-section headings are ignored
// (numbering runs continuously through a section's subheadings).
// Authoring is unchanged — data-title="Definition: Name" -> "Definition 0.1: Name".
// To number each type separately instead, key `n` by `word` (a per-type map).
//
// Takes the document to number rather than assuming the page's own, and is
// exposed, because these numbers exist only at runtime: no build step writes
// them into the HTML. The cross-reference previews further down fetch *other*
// chapters as bare documents, and a box quoted out of one has to carry the
// number the reader will see when they arrive.
window.sitpNumberBoxes = function (doc) {
  var BOX = "div.definition, div.theorem, div.lemma";
  var root = doc.querySelector(".content") || doc.body || doc;
  var section = null; // section prefix: "0" for prelude, "1".. per intermezzo
  var inter = 0;      // intermezzo ordinal (1st intermezzo -> 1)
  var n = 0;          // running counter within the current section
  root.querySelectorAll("h1, h2, h3, h4, " + BOX).forEach(function (el) {
    if (/^H[1-4]$/.test(el.tagName)) {
      if (/^\s*Intermezzo\b/i.test(el.textContent)) { inter += 1; section = String(inter); n = 0; }
      else if (/^\s*Prelude\b/i.test(el.textContent)) { section = "0"; n = 0; }
      return;
    }
    if (el.dataset.numbered) return; // idempotent guard
    n += 1;
    var num = section !== null ? section + "." + n : String(n); // plain fallback outside sections
    var title = (el.getAttribute("data-title") || "").trim();
    var i = title.indexOf(":");
    var word = (i >= 0 ? title.slice(0, i) : title).trim();
    var name = (i >= 0 ? title.slice(i + 1) : "").trim();
    el.setAttribute("data-title", name ? word + " " + num + ": " + name
                                       : word + " " + num);
    el.dataset.numbered = "1";
  });
};

document.addEventListener("DOMContentLoaded", function () {
  window.sitpNumberBoxes(document);
});

// Tag paragraphs whose entire content IS an <em> (standalone italic lines like
// "*Forward Pass*") so CSS can tighten only those. A pure `p:has(> em:only-child)`
// rule over-matches: :only-child ignores text nodes, so inline *phrases* with
// surrounding text matched too and lost their margins.
document.addEventListener("DOMContentLoaded", function () {
  document.querySelectorAll("p > em:only-child").forEach(function (em) {
    const p = em.parentElement;
    if (p.textContent.trim() === em.textContent.trim()) {
      p.classList.add("em-only");
    }
  });
});

// Give each defnote a slug id and make it clickable like an mdbook header,
// so clicking it updates the URL hash to that id (and the id is linkable).
// A `.defnote-embed` sits this out: it repeats no term, so its slug would be a
// whole quotation, and the hijacked click would swallow taps on the links the
// embed's own fallback markup carries before the widget swaps itself in.
//
// The id-assigning half takes a document and is exposed, for the same reason
// `sitpNumberBoxes` above is: nothing in the build writes these ids, so a
// chapter fetched for a cross-reference preview has none until this is run over
// it, and a link like `#vector` cannot be resolved inside it.
window.sitpDefnoteIds = function (doc) {
  function slugify(text) {
    return text
      .trim()
      .toLowerCase()
      .replace(/[^\w\s-]/g, "")
      .replace(/\s+/g, "-");
  }

  const seen = Object.create(null);
  doc.querySelectorAll(".defnote:not(.defnote-embed)").forEach(function (note) {
    let slug = slugify(note.textContent);
    if (!slug) return;
    if (seen[slug] !== undefined) {
      seen[slug] += 1;
      slug = slug + "-" + seen[slug];
    } else {
      seen[slug] = 0;
    }

    note.id = slug;
    note.classList.add("defnote-link");
  });
};

document.addEventListener("DOMContentLoaded", function () {
  window.sitpDefnoteIds(document);
  document.querySelectorAll(".defnote-link").forEach(function (note) {
    note.addEventListener("click", function (e) {
      // A refinement ladder (see preprocessors/mdbook-refine) lives inside the
      // note and carries its own links; let those navigate instead of being
      // overwritten by this note's own hash.
      if (e.target.closest(".refine-ladder")) return;
      // Update the URL hash and snap the page to the defnote, like mdbook
      // headers. Clearing the hash first guarantees navigation fires even when
      // the hash already equals this slug.
      history.replaceState(null, "", location.pathname + location.search);
      location.hash = note.id;
    });
  });
});

// Keep left-margin notes from overlapping. Each .defnote and .lecnote is
// absolutely positioned at the static top of its term's line, so terms that sit
// on the same line — or on close lines with multi-line labels — collide. We
// sweep the notes top-to-bottom and push any note that would overlap the
// previous one down to clear its bottom (plus a gap), using each label's real
// measured height so tall multi-line labels reserve the space they need. Runs
// on load and resize since wrapping changes which terms collide.
//
// This sweep is also what attaches a lecture to its term. A .lecnote authored
// right after a term's .defnote takes its static position from the same line,
// so the two tie on `top`; the sort below is stable, so document order breaks
// the tie and the lecture lands directly under the label it belongs to. Write
// the lecnote after the defnote and the pairing needs no other machinery.
//
// A .cppnote is absolutely positioned in this same gutter, so it joins the
// sweep for the same reason a .lecnote does — and gains the same pairing for
// free: one written right after a term's defnote ties with it on `top` and the
// stable sort drops it directly under that label.
//
// A formula hung out into this gutter beside its code is in the way too: notes
// step down past it (see `blocks` below).
document.addEventListener("DOMContentLoaded", function () {
  const defnotes = Array.prototype.slice.call(
    document.querySelectorAll(".defnote, .lecnote, .cppnote")
  );
  if (defnotes.length === 0) return;

  const GAP = 8; // px of breathing room between stacked notes

  function restack() {
    // Reset to CSS base (0.3rem) so measurements reflect natural positions.
    defnotes.forEach(function (n) {
      n.style.marginTop = "";
    });

    // Skip hidden notes (mobile collapses .defnote to display:none).
    const visible = defnotes.filter(function (n) {
      return n.offsetParent !== null;
    });

    // Snapshot each note's natural geometry before mutating any margins, so
    // heights reflect the label's own size and tops reflect flow position.
    const items = visible.map(function (n) {
      const rect = n.getBoundingClientRect();
      return { note: n, top: rect.top, height: rect.height };
    });
    items.sort(function (a, b) {
      return a.top - b.top;
    });

    // Formulas that start out in this gutter (a math | code `.dual-gutter`,
    // see custom.css) are fixed obstacles: a note that would land on one drops
    // below it instead. Only cells that actually overhang the text column
    // count, so a stacked or in-measure formula is ignored.
    const main = document.querySelector(".content main");
    const columnLeft = main ? main.getBoundingClientRect().left : 0;
    const blocks = Array.prototype.slice
      .call(document.querySelectorAll(".dual-gutter > :has(> .katex-display)"))
      .map(function (el) {
        return el.getBoundingClientRect();
      })
      .filter(function (r) {
        return r.height > 0 && r.left < columnLeft - 1;
      });

    // Greedy sweep: each note starts at its natural top unless that would
    // overlap the note above, in which case it drops to that note's bottom.
    let prevBottom = -Infinity;
    items.forEach(function (item) {
      let placedTop = Math.max(item.top, prevBottom + GAP);
      blocks.forEach(function (b) {
        if (placedTop < b.bottom + GAP && placedTop + item.height + GAP > b.top) {
          placedTop = b.bottom + GAP;
        }
      });
      const delta = placedTop - item.top;
      if (delta > 0.5) {
        item.note.style.marginTop =
          "calc(0.3rem - var(--margin-note-raise, 0px) + " + delta + "px)";
      }
      prevBottom = placedTop + item.height;
    });
  }

  restack();
  window.addEventListener("load", restack);
  window.addEventListener("resize", restack);

  // Embedded content — tweet iframes above all, but also images and KaTeX —
  // finishes rendering after both of those events, and a note that measured
  // ~100px as a placeholder ends up ~900px tall once the widget swaps in. The
  // sweep above has already committed its margins by then, so the stack
  // overlaps. Re-sweep whenever a note's own box changes size. No feedback
  // loop: restack only writes margin-top, which is outside the border box
  // ResizeObserver reports on.
  if (typeof ResizeObserver === "function") {
    let pending = false;
    const observer = new ResizeObserver(function () {
      if (pending) return;
      pending = true;
      requestAnimationFrame(function () {
        pending = false;
        restack();
      });
    });
    defnotes.forEach(function (n) {
      observer.observe(n);
    });
  }
});

// Inside a definition/theorem/lemma "snackbar", render sidenotes as footnotes at
// the bottom of the box instead of in the page margin. Each .sidenote is moved
// into a .box-notes footer, and its marker number is FROZEN into data-n — the
// live CSS counter would misnumber once the note leaves document order. Runs
// before the mobile-sidenotes block below so those notes are excluded there.
document.addEventListener("DOMContentLoaded", function () {
  // number every marker by document order, matching the CSS sidenote-counter
  var order = new Map();
  document.querySelectorAll(".content .sidenote-number").forEach(function (m, i) {
    order.set(m, i + 1);
  });
  document
    .querySelectorAll("div.definition, div.theorem, div.lemma")
    .forEach(function (box) {
      var notes = box.querySelectorAll(".sidenote");
      if (!notes.length) return;
      var footer = document.createElement("div");
      footer.className = "box-notes";
      notes.forEach(function (note) {
        var marker = note.previousElementSibling;
        note.setAttribute("data-n", order.has(marker) ? order.get(marker) : "");
        footer.appendChild(note); // moves the note out of the paragraph
      });
      box.appendChild(footer);
    });
});

// Keep right-margin notes clear of a code pair that bleeds across the gutters.
// A Python | Rust `.dual` widens out to the sidenotes' outer edge (see the
// bleed rule in theme/css/custom.css), so a note hung from the prose just above
// would land under the right-hand listing. Each pair moves the run of notes it
// hits rather than itself: up, as one block, until the run ends above the code
// if the gutter above is free that far; otherwise down, so the run starts under
// the code. A note stacked down past the pair still belongs to the run, or
// lifting the rest would let it jump back up beside the code.
//
// Notes are floats stacked by `clear: right`, so a margin-top moves a note and
// every later note follows it, unless a note's own line pins it lower. That is
// why the lift is applied note by note, each measured after the one above has
// moved, while the drop only has to move the first.
//
// Runs after the snackbar block so the notes it moved into a box's footer are
// already out of the float stack; the float check skips them either way.
document.addEventListener("DOMContentLoaded", function () {
  const main = document.querySelector(".content main");
  if (!main) return;
  const pairs = Array.prototype.slice.call(
    main.querySelectorAll(
      ".dual:not(.dual-margin, .full-bleed *):has(> pre:first-child + pre:last-child)"
    )
  );
  if (pairs.length === 0) return;
  // Everything else that spans the right gutter, which a lifted run must stay under.
  const wide = Array.prototype.slice.call(
    main.querySelectorAll(".full-bleed, .full-bleed-side, .video-row")
  );
  const notes = Array.prototype.slice.call(main.querySelectorAll(".sidenote"));

  const GAP = 12; // px kept between a moved note and its neighbours

  function sweep() {
    // Reset to CSS base (0.3rem) so measurements reflect natural positions.
    notes.forEach(function (n) {
      n.style.marginTop = "";
    });

    // Margin notes only: below the breakpoint they are hidden, and a
    // snackbar's notes sit in its footer, unfloated.
    const gutter = notes.filter(function (n) {
      return n.offsetParent !== null && getComputedStyle(n).float === "right";
    });
    if (gutter.length === 0) return;

    const moved = new Map(); // note -> px moved so far, by earlier pairs too
    function move(note, delta) {
      const total = (moved.get(note) || 0) + delta;
      moved.set(note, total);
      note.style.marginTop = "calc(0.3rem + " + total + "px)";
    }

    const column = main.getBoundingClientRect();
    pairs.forEach(function (pair) {
      const box = pair.getBoundingClientRect();
      if (box.right <= column.right + 1) return; // stacked, nothing in the gutter

      // Measured per pair: the pair above may already have moved some notes.
      const rects = gutter.map(function (n) {
        return n.getBoundingClientRect();
      });
      // A float never rises above its own line, so only notes anchored above
      // the pair can reach it. They come first in document order, and once
      // one reaches down to the pair every later one does too: a contiguous run.
      let first = -1;
      let last = -1;
      gutter.forEach(function (n, i) {
        const above = pair.compareDocumentPosition(n) & Node.DOCUMENT_POSITION_PRECEDING;
        if (above && rects[i].bottom + GAP > box.top) {
          if (first < 0) first = i;
          last = i;
        }
      });
      if (first < 0) return;

      // Lowest edge of anything in the gutter above the pair.
      let floor = column.top;
      if (first > 0) floor = Math.max(floor, rects[first - 1].bottom);
      pairs.concat(wide).forEach(function (el) {
        const r = el.getBoundingClientRect();
        if (el !== pair && r.bottom <= box.top) floor = Math.max(floor, r.bottom);
      });

      const lift = rects[last].bottom + GAP - box.top;
      if (rects[first].top - lift >= floor + GAP) {
        for (let i = first; i <= last; i++) {
          move(gutter[i], rects[i].top - lift - gutter[i].getBoundingClientRect().top);
        }
      } else {
        move(gutter[first], box.bottom + GAP - rects[first].top);
      }
    });
  }

  sweep();
  window.addEventListener("load", sweep);
  window.addEventListener("resize", sweep);
  if (document.fonts) document.fonts.ready.then(sweep);

  // A note's KaTeX or images can settle after load and change its height.
  // No feedback loop: the sweep only writes margin-top, which is outside the
  // border box ResizeObserver reports on.
  if (typeof ResizeObserver === "function") {
    let pending = false;
    const observer = new ResizeObserver(function () {
      if (pending) return;
      pending = true;
      requestAnimationFrame(function () {
        pending = false;
        sweep();
      });
    });
    notes.concat(pairs).forEach(function (n) {
      observer.observe(n);
    });
  }
});

// ===========================================================================
// Hover previews. Two kinds of link get a peek before the reader commits to
// the jump, and both are the same popup, the same hover-intent delay and the
// same touch model; they differ only in where the content comes from, which is
// all the two PROVIDERS below define.
//
//   docs — links into library documentation (numpy, matplotlib). Those sites
//          publish Sphinx-generated pages, so on hover we fetch the target
//          page, pull out just the object's signature + one-line summary, and
//          float them in the popup — no iframe, no build step.
//
//   xref — links into the book itself: "see §1.3.1", a chapter link, a
//          refinement dot. The target is one of our own pages, so rather than
//          summarize it we clone the very block the anchor lands on — math,
//          emphasis, inline icons and all — and show that. A cross-reference
//          then costs a glance instead of a jump, and the reader who does jump
//          knows what they are jumping to.
//
// Results are cached (per URL for docs, per parsed page for xrefs) and a
// hover-intent delay keeps incidental mouse passes from firing fetches.
//
// A finger has no hover, so on touch the popup is driven by taps instead: the
// first tap on a link peeks (its navigation is cancelled), a second tap on the
// link or on the popup follows through, and a tap anywhere else dismisses.
// Which mode is live is asked per event rather than once at load, so an iPad
// that acquires a trackpad — or a laptop whose reader is using the touchscreen
// — is never stuck with the wrong one.
//
// Styling for both lives in theme/css/custom.css (`.doc-preview*`).
// ===========================================================================
document.addEventListener("DOMContentLoaded", function () {
  var HOVER_DELAY = 250; // ms of hover intent before fetching
  var HIDE_DELAY = 160;  // ms grace so the cursor can travel link -> popup

  var pop = null;        // single shared popup element
  var anchor = null;     // link the popup currently belongs to
  var peeked = null;     // link whose peek a tap has already paid for (touch)
  var showTimer = null;
  var hideTimer = null;

  // True where there is no pointer to hover with. The mouse listeners below
  // stand down in that mode: iOS Safari synthesizes a mouseover/mouseout pair
  // around every tap, and letting both paths drive one popup makes the peek
  // open and close on the same tap.
  function touch() {
    return window.matchMedia("(hover: none)").matches;
  }

  // A link whose peek is worth a hover but not worth a tap, flagged as such by
  // the provider that claimed it. Asked per event, like `touch` and for the same
  // reason: which half of the behaviour is live is a property of the pointer the
  // reader has in hand right now, not of the device the page loaded on.
  function pointerOnly(a) {
    return a.dataset.peekPointerOnly != null;
  }

  function ensurePop() {
    if (pop) return pop;
    pop = document.createElement("div");
    pop.className = "doc-preview";
    pop.setAttribute("role", "tooltip");
    // Staying over the popup keeps it open; leaving it dismisses.
    pop.addEventListener("mouseenter", function () {
      if (touch()) return;
      clearTimeout(hideTimer);
    });
    pop.addEventListener("mouseleave", function () {
      if (touch()) return;
      scheduleHide();
    });
    // Under tap-to-peek the popup is the second half of the link: tapping it is
    // the same "yes, take me there" as tapping the link again. An xref preview
    // quotes real prose, so it can carry links of its own — those are the
    // reader's to follow, and are left alone.
    pop.addEventListener("click", function (e) {
      if (e.target.closest("a")) return;
      if (touch() && anchor) window.location.href = anchor.href;
    });
    document.body.appendChild(pop);
    return pop;
  }

  // Place the popup under the link, flipping above when it would overflow the
  // bottom, and clamp horizontally so it never leaves the viewport. Uses fixed
  // positioning off the link's viewport rect.
  function position() {
    if (!anchor || !pop) return;
    var r = anchor.getBoundingClientRect();
    pop.style.visibility = "hidden";
    pop.style.display = "block";
    var pr = pop.getBoundingClientRect();
    var m = 8;
    var left = Math.min(Math.max(m, r.left), window.innerWidth - pr.width - m);
    var top = r.bottom + 6;
    if (top + pr.height > window.innerHeight - m && r.top - pr.height - 6 > m) {
      top = r.top - pr.height - 6;
    }
    pop.style.left = Math.max(m, left) + "px";
    pop.style.top = top + "px";
    pop.style.visibility = "";
    pop.style.display = "";
  }

  // The popup's one-line states: "Loading…", "Preview unavailable", or a link's
  // own text when its target turned out to hold nothing worth quoting. Assigned
  // as text, never as HTML — some of it comes from a fetched page.
  function message(p, text) {
    p.replaceChildren();
    var d = document.createElement("div");
    d.className = "doc-preview-loading";
    d.textContent = text;
    p.appendChild(d);
  }

  function show(a) {
    anchor = a;
    var provider = a.__peek;
    var p = ensurePop();
    p.className = "doc-preview " + provider.cls;

    function done(data) {
      if (anchor !== a) return; // hovered elsewhere meanwhile
      if (!data) {
        message(p, "Preview unavailable");
      } else {
        provider.fill(p, a, data);
      }
      p.classList.add("visible");
      position();
    }
    function failed() {
      if (anchor !== a) return;
      message(p, "Preview unavailable");
      p.classList.add("visible");
      position();
    }

    var data;
    try {
      data = provider.load(a);
    } catch (e) {
      failed();
      return;
    }
    if (data && typeof data.then === "function") {
      // Only a fetch is slow enough to be worth a "Loading…" frame; a preview
      // taken from the page the reader is already on is in hand already.
      message(p, "Loading…");
      p.classList.add("visible");
      position();
      data.then(done, failed);
    } else {
      done(data);
    }
  }

  function scheduleHide() {
    clearTimeout(hideTimer);
    hideTimer = setTimeout(function () {
      if (pop) pop.classList.remove("visible");
      anchor = null;
      // Dismissed, so the next tap on that link is peeking again rather than
      // cashing in a peek the reader has already dismissed unread.
      peeked = null;
    }, HIDE_DELAY);
  }

  /* -- provider: library documentation links ------------------------------- */
  // SITES lists what to preview and how to reach it. numpy.org serves
  // `access-control-allow-origin: *`, so its pages are readable cross-origin and
  // are fetched directly. matplotlib.org sends no CORS header at all, so a direct
  // read is blocked by the browser; its fetches are rewritten onto this site's own
  // origin, where the /docs-proxy/ rule in netlify.toml forwards them upstream.
  // The links themselves are never rewritten — clicking still goes to the real
  // docs, and the proxy only ever carries these previews. (The proxy is a Netlify
  // rule, so under a local `mdbook serve` the matplotlib fetch 404s and the popup
  // falls back to "Preview unavailable"; numpy previews still work locally.)
  //
  // To add another pydata-Sphinx site (scipy, pandas), add a SITES entry — the
  // extraction below keys off the `dt[id]` / `dd` structure every such page shares
  // — and check whether it needs a proxy: `curl -sI <page> | grep -i access-control`.
  var docs = (function () {
    var SITES = [
      { match: 'a[href*="numpy.org/doc"]', proxy: null },
      {
        match: 'a[href*="matplotlib.org/"]',
        proxy: { from: /^https?:\/\/matplotlib\.org\//, to: "/docs-proxy/matplotlib/" },
      },
    ];

    var cache = new Map(); // href -> Promise<{sig, summary}>

    // Where to actually fetch a link's page from: itself, unless its site needs
    // the same-origin proxy to get past a missing CORS header.
    function fetchUrl(href) {
      for (var i = 0; i < SITES.length; i++) {
        var p = SITES[i].proxy;
        if (p && p.from.test(href)) return href.replace(p.from, p.to);
      }
      return href;
    }

    // The anchor a doc page hangs its content on: numpy.argsort.html documents
    // the id "numpy.argsort". Prefer an explicit #fragment when the link has one.
    function targetId(href) {
      try {
        var u = new URL(href, location.href);
        if (u.hash) return decodeURIComponent(u.hash.slice(1));
        var last = u.pathname.split("/").pop() || "";
        return last.replace(/\.html?$/, "");
      } catch (e) {
        return "";
      }
    }

    // Text of a node minus Sphinx's "¶" headerlink anchors, whitespace-collapsed.
    function cleanText(node) {
      var c = node.cloneNode(true);
      // Drop Sphinx chrome: the "¶" headerlink and the "[source]" viewcode link.
      c.querySelectorAll(".headerlink, .viewcode-link").forEach(function (x) {
        x.remove();
      });
      return c.textContent
        .replace(/¶/g, "")
        .replace(/\[source\]/g, "")
        .replace(/\s+/g, " ")
        .trim();
    }

    function extract(doc, href) {
      var id = targetId(href);
      var dt = id ? doc.getElementById(id) : null;
      var sig, summary;
      if (dt && dt.tagName === "DT") {
        // The signature <dt> and its description <dd> are siblings under one <dl>.
        sig = cleanText(dt);
        var dl = dt.closest("dl");
        var dd = dl ? dl.querySelector(":scope > dd") : null;
        var p = dd ? dd.querySelector(":scope > p") : null;
        if (p) summary = cleanText(p);
      }
      if (!sig) {
        // Fallback for pages without a single documented object (e.g. topic pages).
        var h1 = doc.querySelector("h1");
        if (h1) sig = cleanText(h1);
        var mp = doc.querySelector("main p, [role=main] p, .body p, article p");
        if (mp) summary = cleanText(mp);
      }
      return { sig: sig || "", summary: summary || "" };
    }

    return {
      cls: "doc-preview-docs",

      links: function () {
        return document.querySelectorAll(
          SITES.map(function (s) {
            return s.match;
          }).join(", ")
        );
      },

      load: function (a) {
        var href = a.href;
        if (cache.has(href)) return cache.get(href);
        var p = fetch(fetchUrl(href), { credentials: "omit" })
          .then(function (r) {
            if (!r.ok) throw new Error(r.status);
            return r.text();
          })
          .then(function (html) {
            return extract(new DOMParser().parseFromString(html, "text/html"), href);
          });
        cache.set(href, p);
        return p;
      },

      fill: function (p, a, data) {
        if (!data.sig && !data.summary) {
          message(p, a.textContent);
          return;
        }
        // Always the link's own host, never the proxy path the fetch went through.
        var host;
        try {
          host = new URL(a.href, location.href).host;
        } catch (e) {
          host = "";
        }
        p.replaceChildren();
        // Assigned as text (not HTML) so a fetched page can't inject markup.
        if (data.sig) {
          var sig = document.createElement("div");
          sig.className = "doc-preview-sig";
          sig.textContent = data.sig;
          p.appendChild(sig);
        }
        if (data.summary) {
          var sum = document.createElement("p");
          sum.className = "doc-preview-summary";
          sum.textContent = data.summary;
          p.appendChild(sum);
        }
        var src = document.createElement("div");
        src.className = "doc-preview-src";
        src.textContent = host;
        p.appendChild(src);
      },
    };
  })();

  /* -- provider: cross-references inside the book -------------------------- */
  // A link is a cross-reference when it resolves to a fragment of this page or
  // to another chapter of this book. Its anchor comes in one of three shapes,
  // and each wants a different slice of the target:
  //
  //   a heading (#13-parameter-estimation-with-...) — the section: the
  //        heading itself, then the blocks of prose under it.
  //   a box — the `.definition`/`.theorem` itself, quoted whole, since it
  //        already draws its own numbered title bar.
  //   anything else — a defnote slug (#vector), a refinement rung
  //        (#refine-vector-2) — the sentence the term sits in, titled by the
  //        section it belongs to, with the term marked so the reader can see
  //        what they were sent to look at.
  //
  // Whichever shape it is, the card is a window onto the chapter rather than a
  // fragment cut out of it: it takes the blocks either side of the quote as
  // well, through the heading above and the one below and the ones past those,
  // and it scrolls both ways. It opens scrolled to the quote, with the tail of
  // the block before it showing above and fading up into the card's edge — the
  // page the reader would be arriving out of — so that a peek lands somewhere
  // in a chapter instead of arriving out of nowhere, and a reader who wants the
  // sentence before the one they were sent to has it without leaving the page.
  // A peek is what the card opens on; how far it goes from there, and which
  // way, is the reader's to decide, and the ones who decide to keep going never
  // have to leave the page they are on to do it.
  //
  // A link into another chapter fetches it once and keeps the parsed document,
  // so it costs one round trip per chapter per session rather than one per
  // hover, and re-runs the two runtime passes (box numbers, defnote ids) over
  // it so that its anchors resolve and its boxes are numbered as they will be
  // on arrival.
  var xref = (function () {
    var HERE = location.pathname;
    var pages = Object.create(null); // pathname -> Document | Promise<Document>

    // Margin apparatus and heavy embeds. All of it is positioned against the
    // page — the gutter, the notebook column — so it has nowhere to go in a
    // card, and the note the reader is being shown often *is* one of them.
    var STRIP =
      ".defnote, .lecnote, .cppnote, .sidenote, .sidenote-number, .refine-ladder," +
      " .quiz, .nb-cell, .mobile-only, script, iframe, video, audio," +
      // mdBook hangs copy/run buttons off every code block at load. They act on
      // the page's own block, and a card is a quotation of one.
      " pre > .buttons";
    // What counts as prose worth quoting (see `quotable` for the rest).
    var PROSE = /^(P|UL|OL|BLOCKQUOTE|DL)$/;
    var HEADING = /^H[1-6]$/;
    var BOX = ".definition, .theorem, .lemma, .example";
    // A contents entry that already answers a hover: one whose subsections are
    // hung under it as a panel. custom.css writes that as
    // `.toc ul ul > li:has(> ul)`; here it is the same test in two halves,
    // because an unsupported `:has()` is a dead rule in a stylesheet but a
    // thrown SyntaxError in `matches()`, and one browser without it would cost
    // the whole page its previews rather than one list its " ▾".
    //
    // Both halves earn their place: the nesting because a two-level list's top
    // entry also has a `<ul>` under it but sits in `.toc > ul`, where no panel
    // is drawn, and the child `<ul>` because a panel needs something to hold.
    function panelled(li) {
      return li.matches(".toc ul ul > li") && !!li.querySelector(":scope > ul");
    }
    // How far a card will read out from the block it was opened for, in each
    // direction. Not a measure of the card, which is capped at 28em and scrolls: a
    // measure of how much of a chapter is worth carrying into one, past which
    // the reader who is still going wants the chapter itself and the link is
    // right there.
    var MAX_BLOCKS = 40;
    var MAX_CHARS = 8000;

    // {path, id, cross, url} for a link into the book, or null for anything else.
    function where(a) {
      // A placeholder link ([text]() — a forward reference not yet written) has
      // nothing to preview, and a heading's own "¶" link points at itself.
      if (!a.getAttribute("href")) return null;
      if (a.classList.contains("header")) return null;
      var u;
      try {
        u = new URL(a.href, location.href);
      } catch (e) {
        return null;
      }
      if (u.origin !== location.origin) return null;
      if (u.pathname !== HERE && !/\.html$/.test(u.pathname)) return null;
      var id = u.hash ? decodeURIComponent(u.hash.slice(1)) : "";
      if (u.pathname === HERE && !id) return null; // "back to the top of this page"
      return { path: u.pathname, id: id, cross: u.pathname !== HERE, url: u.href };
    }

    function page(path) {
      if (path === HERE) return document;
      if (pages[path]) return pages[path];
      var p = fetch(path, { credentials: "omit" })
        .then(function (r) {
          if (!r.ok) throw new Error(r.status);
          return r.text();
        })
        .then(function (html) {
          var d = new DOMParser().parseFromString(html, "text/html");
          window.sitpNumberBoxes(d);
          window.sitpDefnoteIds(d);
          pages[path] = d; // later hovers into this chapter resolve with no round trip
          return d;
        });
      pages[path] = p;
      return p;
    }

    function text(node) {
      return node ? (node.textContent || "").replace(/\s+/g, " ").trim() : "";
    }

    // Text of the nearest heading above `el`: from the top-level block it sits
    // in (see `outer`), walk back through the siblings.
    function section(el, root) {
      if (!root.contains(el)) return "";
      var node = outer(el, root);
      while (node) {
        if (HEADING.test(node.tagName)) return text(node);
        node = node.previousElementSibling;
      }
      return "";
    }

    // One top-level block as a card would take it, or null for one it won't.
    //
    // A section's opening paragraph is wrapped in a `.dropcap` div carrying its
    // initial; the paragraph inside is ordinary prose and sets as such once
    // quoted out of that wrapper, so that is what comes back for one.
    function quotable(n) {
      var q = n.classList.contains("dropcap") ? n.querySelector("p") : n;
      if (!q) return null;
      // Apparatus with nowhere to stand in a card. STRIP takes these out of a
      // block's insides (see `snippet`); a block that *is* one has nothing left
      // once they are out, so it is dropped whole. A contents list, and the
      // heading over it, say only what the card's own title already says.
      if (q.matches(STRIP) || q.matches(".toc") || isContents(q)) return null;
      // A heading is exempt from the isNav() test below: mdBook wraps every
      // heading's title in its own `.header` anchor, so one looks exactly like
      // a block that is nothing but a link — which is what that test throws
      // out. The test never saw a heading while the walk stopped at them.
      if (HEADING.test(q.tagName)) return q;
      if (PROSE.test(q.tagName) || q.matches(BOX)) return isNav(q) ? null : q;
      // A figure, a table, a code block: not prose, but stepping over one in
      // silence would run together two paragraphs that do not follow each
      // other — and in a book like this one a section can be mostly code, which
      // used to leave its card with nothing to show at all. Kept when a card
      // can show something of it, which an interactive embed cannot be.
      if (q.matches(".table-wrapper") || q.tagName === "PRE") return q;
      if (q.querySelector("img") && !q.querySelector(STRIP)) return q;
      return null;
    }

    // A card's worth of the chapter, taking `step` siblings from `from` until
    // the chapter runs out or the budget above does, whichever comes first.
    //
    // This used to stop at the next heading: a card held a section's opening
    // and no more, because a fixed card was all there was to hold it. A card
    // that scrolls can carry the reader past that boundary, so the walk goes
    // through the headings and takes them along — they are what tells a reader
    // who has scrolled out of the quote that the run has crossed into another
    // section.
    function run(from, step) {
      var out = [];
      var chars = 0;
      for (var n = from; n && out.length < MAX_BLOCKS && chars < MAX_CHARS; n = n[step]) {
        var q = quotable(n);
        if (!q) continue;
        // A prose block whose text is all apparatus has nothing left once that
        // is out (see `snippet`), and an empty paragraph in a card is a gap the
        // reader has to scroll over — a run-up made of one would open the card
        // on a blank strip. A paragraph carrying a figure shows the figure, and
        // the blocks that are not prose at all are not asked.
        if (PROSE.test(q.tagName) && !shown(q) && !q.querySelector("img")) continue;
        out.push(q);
        chars += text(q).length;
      }
      return out;
    }

    // The chapter from the quote onwards.
    function blocks(from) {
      var out = run(from, "nextElementSibling");
      // A run that happens to stop on a heading ends the card with a title and
      // nothing under it — an invitation to scroll that goes nowhere.
      while (out.length && HEADING.test(out[out.length - 1].tagName)) out.pop();
      return out;
    }

    // The chapter up to it, in reading order too: the walk goes back, the card
    // reads down, so the run is turned around before it is handed over. Nothing
    // is trimmed off its head the way `blocks` trims its tail — a heading is
    // exactly what a reader arriving at the top of the run wants to find, and it
    // has its whole section under it.
    function blocksBack(from) {
      return run(from, "previousElementSibling").reverse();
    }

    // The top-level block a quote sits in. mdBook flattens a chapter into a
    // single <main>, so the run either side of a quote is found among that
    // block's siblings — a quote taken from inside a list or a table resumes
    // after the whole list rather than after the row, and is preceded by what
    // came before the list rather than by the row above it. "And then" is a
    // relation between the blocks of a page, not between the cells of one.
    function outer(el, root) {
      var node = el;
      while (node.parentElement && node.parentElement !== root) node = node.parentElement;
      return node;
    }

    // The chapter continuing from just after the block a card is quoting, and
    // the chapter running up to just before it.
    function readOn(from, root) {
      if (!from || !root.contains(from)) return [];
      return blocks(outer(from, root).nextElementSibling);
    }
    function readBack(from, root) {
      if (!from || !root.contains(from)) return [];
      return blocksBack(outer(from, root).previousElementSibling);
    }

    // A heading that introduces a table of contents: the book writes each one
    // as a `<div class="toc">` directly under its heading, or under the
    // chapter-order toggle that sits between the book's own and its heading.
    function isContents(el) {
      var n = HEADING.test(el.tagName) ? el.nextElementSibling : null;
      if (n && n.classList.contains("order-toggle")) n = n.nextElementSibling;
      return !!(n && n.classList.contains("toc"));
    }

    // A paragraph that is nothing but one link is navigation, not prose: every
    // section heading in this book is followed by a "↩ Table of Contents" line,
    // and quoting that back at the reader says nothing about the section. The
    // same goes for a paragraph that is nothing but a `small.secnav` (the
    // "← prev ↑ Table of Contents next →" line), which carries three links.
    function isNav(n) {
      var only = n.children.length === 1 ? n.firstElementChild : null;
      if (only && only.matches("small.secnav") && text(n) === text(only)) return true;
      var links = n.querySelectorAll("a");
      return links.length === 1 && text(n) === text(links[0]);
    }

    // What a block would actually show if it were quoted: its text with the
    // margin apparatus taken out, since `snippet` takes that out of the copy. A
    // paragraph can be nothing but a figure's label and a sidenote hanging off
    // it, and on the card that is a label alone.
    function shown(n) {
      var c = n.cloneNode(true);
      c.querySelectorAll(STRIP).forEach(function (x) {
        x.remove();
      });
      return text(c);
    }

    // The word the reader was sent to look at. A rung's anchor lives inside the
    // margin note that trails the term, and the term is the bold run just
    // before that note.
    function term(el) {
      var note = el.classList.contains("defnote") ? el : el.closest(".defnote");
      if (!note) return null;
      var prev = note.previousElementSibling;
      return prev && /^(STRONG|EM|CODE)$/.test(prev.tagName) ? prev : null;
    }

    // `nodes` is the quote and the chapter after it, `back` the chapter before
    // it — one run, handed over in two pieces because the card is scrolled to
    // the seam between them on the way in (see `fill`). `back` is empty where
    // there is nothing above the quote to scroll to: a chapter's own opening.
    function card(title, where, nodes, mark, w, back) {
      if (!nodes.length) return null;
      return {
        title: title,
        where: where,
        nodes: nodes,
        back: back || [],
        mark: mark,
        // Relative URLs inside a block quoted out of another chapter are
        // resolved against that chapter, not against this page.
        base: w.cross ? w.url : null,
      };
    }

    function extract(d, w) {
      var root = d.querySelector(".content main") || d.querySelector("main");
      if (!root) return null;
      var h1 = root.querySelector("h1:not(.menu-title)");
      var chapter = text(h1);

      if (!w.id) {
        // A bare chapter link: the chapter's title and its opening prose. The
        // title is the top of the chapter, so nothing precedes the quote here.
        return card(chapter, "", blocks(h1 ? h1.nextElementSibling : root.firstElementChild), null, w);
      }

      var el = d.getElementById(w.id);
      if (!el) return null; // a stale or not-yet-written anchor

      if (HEADING.test(el.tagName)) {
        // The heading rides in the run rather than being lifted out of it into
        // the card's title, the way it did when a section's opening was all a
        // card could hold. It is the seam the card is pinned to, and the reader
        // who scrolls up off the top of the section has to be able to see where
        // the section began — so the card adds no title of its own, as with a
        // box below, and the heading rules itself off in the run instead.
        var under = blocks(el.nextElementSibling);
        if (!under.length) return null; // a heading with nothing quotable under it
        return card("", w.cross ? chapter : "", [el].concat(under), null, w,
                    readBack(el, root));
      }

      var box = el.closest(BOX);
      if (box) {
        // The box carries its own numbered title bar, so the card adds none.
        var place = [section(box, root), w.cross ? chapter : ""].filter(Boolean).join(" · ");
        return card("", place, [box].concat(readOn(box, root)), term(el), w,
                    readBack(box, root));
      }

      var blk = el.closest("p, li, blockquote, dd, figcaption, td") || el;
      return card(section(blk, root) || chapter, w.cross ? chapter : "",
                  [blk].concat(readOn(blk, root)), term(el), w,
                  readBack(blk, root));
    }

    function rebase(url, base) {
      try {
        return new URL(url, base).href;
      } catch (e) {
        return url;
      }
    }

    // One block, copied out of the book: margin apparatus taken out, ids dropped
    // (they would be duplicates of the real ones, and would capture
    // getElementById and :target), and relative URLs re-based when the block
    // came from another chapter.
    function snippet(node, mark, base) {
      // `mark` is a node in the source tree, so flag it before copying and
      // unflag it straight after — the flag rides along into the copy, which is
      // the only handle we have on it there.
      if (mark) mark.setAttribute("data-peek-term", "");
      var c = document.importNode(node, true);
      if (mark) mark.removeAttribute("data-peek-term");

      c.querySelectorAll(STRIP).forEach(function (x) {
        x.remove();
      });
      c.querySelectorAll("[id]").forEach(function (x) {
        x.removeAttribute("id");
      });
      if (base) {
        c.querySelectorAll("a[href]").forEach(function (x) {
          x.setAttribute("href", rebase(x.getAttribute("href"), base));
        });
        c.querySelectorAll("img[src]").forEach(function (x) {
          x.setAttribute("src", rebase(x.getAttribute("src"), base));
        });
      }
      var t = c.hasAttribute("data-peek-term") ? c : c.querySelector("[data-peek-term]");
      if (t) {
        t.removeAttribute("data-peek-term");
        t.classList.add("xref-term");
      }
      return c;
    }

    return {
      cls: "doc-preview-xref",

      links: function () {
        var out = [];
        document.querySelectorAll(".content main a[href]").forEach(function (a) {
          var w = where(a);
          if (!w) return;
          // The contents lists are read two different ways, and only one of them
          // wants cards.
          //
          // The book's root outline (`.toc-root`, the hundred-odd entries under
          // "Table of Contents") is read *as a list*: the reader runs an eye
          // down it to find where they are going, and a card opening under every
          // entry the pointer crosses on the way is in the way of that. It has
          // its own, quieter answer already — the hover-expanded panel, which
          // carries each subchapter's "In which ..." blurb (see the `.toc-blurb`
          // pass further down).
          //
          // A chapter's own contents list is the opposite: a handful of entries,
          // sitting under the heading of the thing the reader has just arrived
          // at, and what each one actually holds is exactly what they are trying
          // to find out. So those get cards.
          if (a.closest(".toc-root")) return;
          // Inside a panel, the blurb hoisted into it is itself the peek; its
          // prose links are a copy of prose the reader can reach by following
          // the entry, and a card hanging off one of those is a peek into a peek.
          if (a.closest(".toc-blurb")) return;
          // An entry that opens a panel has said its piece on hover already, and
          // two things opening under one pointer is one too many.
          var cli = a.closest(".toc li");
          if (cli && panelled(cli)) return;
          // The nav line under every heading ("← prev ↑ Table of Contents
          // next →", or an older lone "↩ Table of Contents") is a step the
          // reader is already taking — whether it goes to the contents list
          // itself (where the card would quote a list of links back at them) or
          // to a neighbouring section's heading. `isNav` recognizes both.
          var p = a.closest("p");
          if (p && isNav(p)) return;
          var t = w.id && !w.cross ? document.getElementById(w.id) : null;
          if (t && (t.closest(".toc") || isContents(t))) return;
          // A contents list is written ahead of the chapter, so a good many of
          // its entries point at sections that do not exist yet. An unwritten one
          // is usually written `[title]()` and `where` has already dropped it,
          // but an entry can also carry the anchor a heading is *going* to have,
          // and that resolves to nothing. Off a link in the prose such a miss is
          // rare enough to be worth reporting; down a contents list it would line
          // the outline with "Preview unavailable", so here a dead anchor is
          // simply an entry with nothing to show.
          if (!t && !w.cross && a.closest(".toc")) return;
          // Contents entries peek with a pointer and not with a finger. Each part
          // of this book is one very long page, so its chapter contents lists are
          // how a reader moves around inside it — and tap-to-peek would spend the
          // first tap on every one of those entries on a card they did not ask
          // for, which is the one thing a list of links cannot afford. A hover
          // costs the reader nothing and the click still goes where it says, so
          // with a pointer the card stays. (Read in `attach`.)
          if (a.closest(".toc")) a.dataset.peekPointerOnly = "";
          // A refinement dot already says which rung it leads to in a native
          // `title` tooltip. The popup says that and shows the rung itself, so
          // it takes the tooltip over — two tooltips for one dot is one too
          // many — and keeps the label for its own footer. The dot's
          // aria-label is untouched, so assistive tech loses nothing.
          if (a.classList.contains("refine-dot") && a.title) {
            a.dataset.peekLabel = a.title;
            a.removeAttribute("title");
          }
          out.push(a);
        });
        return out;
      },

      load: function (a) {
        var w = where(a);
        var d = page(w.path);
        if (d && typeof d.then === "function") {
          return d.then(function (doc) {
            return extract(doc, w);
          });
        }
        return extract(d, w);
      },

      fill: function (p, a, data) {
        p.replaceChildren();
        if (data.title) {
          var h = document.createElement("div");
          h.className = "xref-title";
          h.textContent = data.title;
          p.appendChild(h);
        }
        var body = document.createElement("div");
        body.className = "xref-body";
        function add(n) {
          var c = snippet(n, data.mark, data.base);
          // A section's opening paragraph is quoted out of the `.dropcap` div
          // that carries its initial on the page (see `quotable` above), so the
          // selector that draws the cap no longer reaches it. The class is the
          // handle the card's own, smaller cap hangs on.
          if (n.parentElement && n.parentElement.classList.contains("dropcap")) {
            c.classList.add("xref-dropcap");
          }
          body.appendChild(c);
          return c;
        }
        // The chapter before the quote, then the quote and the chapter after it,
        // all of it one scroller and all of it real prose. The run above used to
        // be a ghost of a single paragraph pinned outside the scroller, which is
        // why a card would only ever scroll down.
        data.back.forEach(add);
        var opening = null;
        data.nodes.forEach(function (n) {
          var c = add(n);
          opening = opening || c;
        });
        p.appendChild(body);

        var place = [data.where, a.dataset.peekLabel].filter(Boolean).join(" · ");
        if (place) {
          var src = document.createElement("div");
          src.className = "doc-preview-src";
          src.textContent = place;
          p.appendChild(src);
        }

        // A run too long for the card is capped, not cut off — it scrolls in
        // place (`.xref-body` in the stylesheet) — and the fade at each end is
        // only honest while there is something past it. So both are measured on
        // the way in and re-measured as the reader scrolls, and each comes off at
        // its own end of the run.
        function fade() {
          body.classList.toggle("xref-clipped-top", body.scrollTop > 4);
          body.classList.toggle(
            "xref-clipped",
            body.scrollHeight - body.scrollTop - body.clientHeight > 4
          );
        }

        // Where the card opens: on the quote, not at the top of the run, with
        // the tail of the block before it left showing above. That much is what
        // the head fade is drawn over (`--fade-top` in the stylesheet), so the
        // run-up still thins out into the card's edge the way the ghost it
        // replaces did, and the quote starts below the fade at full ink.
        //
        // LEAD is measured from the *bottom of that block's last line*, not from
        // the top of the quote, because what is between them is whitespace: a
        // paragraph's margin, and over a heading its rule and the 0.9em that
        // holds the rule off it. Measured from the quote, a heading's own
        // padding would push the whole run-up up into the fade and the card
        // would open on a blank strip.
        var LEAD = 2.4; // em of run-up left showing, over a 1.2em fade
        var placed = 0; // where we last put the scroll, to tell ours from theirs
        function pin() {
          if (!opening) return;
          var em = parseFloat(getComputedStyle(body).fontSize) || 16;
          var up = opening.previousElementSibling; // last block of the run-up
          var r = (up || opening).getBoundingClientRect();
          var edge = body.getBoundingClientRect().top - body.scrollTop;
          body.scrollTop = Math.max(0, (up ? r.bottom - LEAD * em : r.top) - edge);
          placed = body.scrollTop;
          fade();
        }
        // The reader's place, once they have one, is theirs: the pin is only
        // re-taken while the card is still sitting where it was put. Layout above
        // the quote settles after the card is up — an image arriving at its real
        // height would slide the quote out of view — and WebKit has no scroll
        // anchoring to catch that for us.
        var held = true;
        body.addEventListener("scroll", function () {
          if (Math.abs(body.scrollTop - placed) > 2) held = false;
          fade();
        });
        pin();
        body.querySelectorAll("img").forEach(function (img) {
          if (img.complete) return;
          img.addEventListener(
            "load",
            function () {
              if (held) pin();
            },
            { once: true }
          );
        });
      },
    };
  })();

  /* -- wiring -------------------------------------------------------------- */
  function attach(a) {
    a.addEventListener("mouseenter", function () {
      if (touch()) return;
      clearTimeout(hideTimer);
      clearTimeout(showTimer);
      showTimer = setTimeout(function () {
        show(a);
      }, HOVER_DELAY);
    });
    a.addEventListener("mouseleave", function () {
      if (touch()) return;
      clearTimeout(showTimer);
      scheduleHide();
    });
    // Keyboard/assistive parity: focusing the link previews immediately. A tap
    // focuses too, so a link that has asked to be pointer-only (see `links`)
    // opts out of this half as well while touch is live — otherwise its card
    // would flash up over the page on the way to the place the tap is going.
    a.addEventListener("focus", function () {
      if (touch() && pointerOnly(a)) return;
      clearTimeout(hideTimer);
      show(a);
    });
    a.addEventListener("blur", scheduleHide);
    // Tap to peek, tap again to go. The peek is only worth a stolen tap while
    // it is the thing the reader has not seen yet; once this link has spent one
    // the tap belongs to the link again.
    //
    // What is remembered is the tap, not whether the popup happens to be up: a
    // tap focuses the link before it clicks it, so the `focus` handler above has
    // already opened this very popup by the time the click arrives. Reading the
    // popup's state here would see the peek the tap itself caused and wave the
    // first tap straight through to the target.
    a.addEventListener("click", function (e) {
      if (!touch() || peeked === a) return;
      if (pointerOnly(a)) return; // a tap on this one is just a tap on a link
      e.preventDefault();
      peeked = a;
      clearTimeout(hideTimer);
      clearTimeout(showTimer);
      show(a);
    });
  }

  [docs, xref].forEach(function (provider) {
    Array.prototype.forEach.call(provider.links(), function (a) {
      if (a.__peek) return; // the first provider to claim a link owns it
      a.__peek = provider;
      attach(a);
    });
  });

  // Anything that moves the anchor out from under the popup dismisses it.
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape") scheduleHide();
  });
  // Keyboard parity for the wheel. A card opened by focusing its link has no
  // route into it — the popup is appended to the end of the body, so Tab leads
  // past it into the page, not in — and the scrolling keys would only slide the
  // link away and dismiss the card mid-sentence. So while such a card is up and
  // has more to show, those keys drive the quote instead. Anything else falls
  // through untouched: a card with nothing below the fold, a card the pointer
  // opened (the wheel is already over it), a shortcut carrying a modifier.
  var SCROLL_KEYS = { ArrowDown: 1, ArrowUp: -1, PageDown: 1, PageUp: -1 };
  document.addEventListener("keydown", function (e) {
    if (!(e.key in SCROLL_KEYS)) return;
    if (e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) return;
    if (!pop || !pop.classList.contains("visible")) return;
    if (!anchor || document.activeElement !== anchor) return;
    var body = pop.querySelector(".xref-body");
    if (!body || body.scrollHeight - body.clientHeight <= 4) return;
    // A page key moves a cardful less an overlapping line, so the reader keeps
    // their place across the jump; an arrow moves about a line.
    var step = /^Page/.test(e.key) ? Math.max(body.clientHeight - 24, 24) : 28;
    body.scrollTop += SCROLL_KEYS[e.key] * step;
    e.preventDefault();
  });
  // Touch's stand-in for "the pointer left": a tap that landed on neither the
  // popup nor the link it belongs to. Runs after the handlers above, so the
  // second tap on a link has already claimed its own event.
  document.addEventListener("click", function (e) {
    if (!touch() || !pop || !pop.classList.contains("visible")) return;
    if (pop.contains(e.target)) return;
    if (e.target.closest && e.target.closest("a") === anchor) return;
    scheduleHide();
  });
  // The page scrolling out from under a card dismisses it: the card is placed
  // against the link's viewport rect and has no way to follow it there. A scroll
  // *inside* the card is the reader reading it and must not, and it arrives here
  // all the same — a capturing listener on window sees scrolls that never bubble
  // out of the element they happened in.
  window.addEventListener(
    "scroll",
    function (e) {
      if (!pop || !pop.classList.contains("visible")) return;
      if (pop.contains(e.target)) return;
      scheduleHide();
    },
    true
  );
});

document.addEventListener("DOMContentLoaded", function () {
  const content = document.querySelector(".content main");
  if (!content) return;

  // Exclude notes already relocated into a box footer (rendered there instead).
  const sidenotes = Array.prototype.slice
    .call(document.querySelectorAll(".sidenote"))
    .filter(function (sn) { return !sn.closest(".box-notes"); });
  // Lectures hang in the left gutter, which mobile does not have. A .defnote
  // may simply disappear there — it only repeats a term that is already inline
  // in the sentence — but a lecture link is content with nowhere else to be, so
  // it lands here instead. Its own list, not the sidenotes' <ol>: a lecture
  // carries no marker in the text, and numbering it would walk that list out of
  // step with the .sidenote-number markers the reader is actually tapping.
  const lecnotes = Array.prototype.slice.call(
    document.querySelectorAll(".lecnote")
  );
  // C++ notes come down here for the same reason: an aside about the reference
  // implementation is a remark of its own, not a repetition of something
  // already in the sentence.
  const cppnotes = Array.prototype.slice.call(
    document.querySelectorAll(".cppnote")
  );
  if (sidenotes.length === 0 && lecnotes.length === 0 && cppnotes.length === 0)
    return;

  function buildList(tag, notes) {
    const list = document.createElement(tag);
    notes.forEach(function (n) {
      const li = document.createElement("li");
      // A lecture's icon is inline in its markup and rides along in the copied
      // innerHTML; a C++ note's is hung by CSS off the class, which the copy
      // leaves behind. Mark the list item so it can hang the same marker (see
      // `.cppnote-item` in custom.css).
      if (n.classList.contains("cppnote")) li.className = "cppnote-item";
      li.innerHTML = n.innerHTML;
      list.appendChild(li);
    });
    return list;
  }

  function buildSection() {
    const section = document.createElement("section");
    section.className = "mobile-sidenotes";

    function addBlock(title, tag, notes) {
      if (notes.length === 0) return;
      const heading = document.createElement("h6");
      heading.textContent = title;
      section.appendChild(heading);
      section.appendChild(buildList(tag, notes));
    }

    addBlock("Sidenotes", "ol", sidenotes);
    addBlock("Lectures", "ul", lecnotes);
    addBlock("C++ notes", "ul", cppnotes);
    return section;
  }

  function update() {
    const existing = content.querySelector(".mobile-sidenotes");
    if (window.innerWidth <= 740) {
      if (!existing) content.appendChild(buildSection());
    } else {
      if (existing) existing.remove();
    }
  }

  update();
  window.addEventListener("resize", update);
});

// Video gallery (`.video-row` in the Markdown, holding bare <iframe>s): one
// video on stage, the rest in a rail beside it, and clicking a rail video swaps
// it onto the stage. All of the layout is in custom.css and keys off
// `.is-active` on the chosen cell, so nothing here moves an iframe: re-parenting
// one reloads it, which would restart whatever the reader had playing — the
// video a reader steps away from keeps its place when it drops into the rail.
document.addEventListener("DOMContentLoaded", function () {
  document.querySelectorAll(".video-row").forEach(function (row) {
    // Authoring stays "some iframes in a div" — wrap each one here so the click
    // overlay has a box to share. This is the one re-parent we do, and it
    // happens before first paint on lazy iframes, so nothing is loaded yet to be
    // thrown away.
    row.querySelectorAll(":scope > iframe").forEach(function (frame) {
      var cell = document.createElement("div");
      cell.className = "video-cell";
      row.insertBefore(cell, frame);
      cell.appendChild(frame);
    });

    var cells = Array.prototype.slice.call(
      row.querySelectorAll(":scope > .video-cell")
    );
    if (cells.length === 0) return;

    // The rail holds every video except the one on stage, and CSS cannot count
    // children — hand it the row count.
    row.style.setProperty("--rail-rows", String(Math.max(1, cells.length - 1)));

    function select(index) {
      cells.forEach(function (cell, i) {
        var active = i === index;
        cell.classList.toggle("is-active", active);
        var toggle = cell.querySelector(":scope > .video-cell-toggle");
        toggle.setAttribute("aria-pressed", String(active));
        toggle.setAttribute(
          "aria-label",
          active ? "Playing on the main stage" : "Move this video to the main stage"
        );
      });
    }

    cells.forEach(function (cell, i) {
      var toggle = document.createElement("button");
      toggle.type = "button";
      toggle.className = "video-cell-toggle";
      cell.appendChild(toggle);
      toggle.addEventListener("click", function () {
        select(i);
      });
    });

    select(0); // the first video in source order opens on stage
  });
});

// Color-key toggle (the droplet in the menu bar). The `.okabe-*` classes in
// custom.css — used both by prose ("the orange output ...") and by the
// \cin/\cparam/\cfun/\cout macros inside KaTeX — all resolve their color
// through `--okabe-*` variables, so turning the key off is one CSS rule that
// remaps those variables to `inherit`. Nothing needs to know where the colored
// spans are. The preference is per-reader and sticky, mirroring mdBook's own
// theme/sidebar handling; `data-colorkey` is set in index.hbs before first
// paint, so this only wires up the click and keeps the button's state in sync.
document.addEventListener("DOMContentLoaded", function () {
  const button = document.getElementById("colorkey-toggle");
  if (!button) return;
  const html = document.documentElement;

  function sync() {
    const on = html.dataset.colorkey !== "off";
    button.setAttribute("aria-pressed", String(on));
    button.title = on ? "Turn off color coding" : "Turn on color coding";
  }

  button.addEventListener("click", function () {
    const off = html.dataset.colorkey === "off";
    html.dataset.colorkey = off ? "on" : "off";
    try {
      localStorage.setItem("sitp-colorkey", html.dataset.colorkey);
    } catch (e) {}
    sync();
  });

  sync();
});

// Carry each subchapter's "In which ..." blurb into its expanded contents panel
// (the third TOC level; see `.toc ul ul ul` in custom.css), so opening an entry
// — by hover with a pointer, by tap on touch — previews what the section is
// about and not just how it is cut up.
// The blurb is borrowed from the blockquote under the section's own heading
// rather than written a second time into the TOC: the two copies would drift
// apart the moment the prose is rewritten, and these blurbs are still being
// written. Every entry in this TOC points at a heading on this same page, so
// the source is one getElementById away; when it isn't there (a stub link, a
// section that has no blurb yet) the panel simply stays a list.
document.addEventListener("DOMContentLoaded", function () {
  const panels = document.querySelectorAll(".toc ul ul ul");
  if (panels.length === 0) return;

  panels.forEach(function (panel) {
    const link = panel.parentElement.querySelector(":scope > a");
    if (!link) return;

    const href = link.getAttribute("href") || "";
    if (href.charAt(0) !== "#" || href.length < 2) return;

    let heading;
    try {
      heading = document.getElementById(decodeURIComponent(href.slice(1)));
    } catch (e) {
      return; // malformed percent-encoding in the href
    }
    if (!heading) return;

    // Walk forward from the heading to its blurb: an mdbook `<small>` back-link
    // to the contents sits in between. Stop at the next heading so a section
    // written without a blurb doesn't borrow the following section's.
    let blurb = null;
    for (let el = heading.nextElementSibling; el; el = el.nextElementSibling) {
      if (/^H[1-6]$/.test(el.tagName)) break;
      if (el.tagName === "BLOCKQUOTE") {
        blurb = el;
        break;
      }
    }
    if (!blurb) return;

    // The preview keeps the blurb's markup rather than flattening it to text.
    // KaTeX builds a formula out of ordinary characters wearing font classes —
    // `\mathscr{L}` is a plain "L" under `.mathscr` — so reading the subtree as
    // text silently demotes every formula to bare letters in the body face.
    // (mdbook-katex here emits HTML-only KaTeX, no MathML twin, so there is no
    // second copy of a formula to strip on the way through.)
    //
    // Cloning does mean minding what the listeners above have already annotated:
    // defnotes have been slugged and sidenote markers numbered by document
    // order, and a second copy of either would duplicate an id or shift the
    // margin numbering. The margin apparatus is dropped outright — a floating
    // panel has no margin to hold it, and the .defnote span only ever repeats a
    // term that is already inline in the sentence — and any id that survives
    // that is stripped.
    const source = blurb.cloneNode(true);
    source
      .querySelectorAll(
        ".defnote, .lecnote, .cppnote, .sidenote, .sidenote-number"
      )
      .forEach(function (n) {
        n.remove();
      });
    source.querySelectorAll("[id]").forEach(function (n) {
      n.removeAttribute("id");
    });

    // An <li>, because a <ul> may not hold the blurb's bare <p>.
    const note = document.createElement("li");
    note.className = "toc-blurb";
    note.innerHTML = source.innerHTML.trim();
    panel.insertBefore(note, panel.firstChild);
  });
});

// The touch half of the TOC's third level. Hover opens those panels for a
// pointer; a finger has none, and the fallback used to be to give up and print
// every subsection at once — which turns a nine-line outline into a fifty-line
// one, i.e. exactly the thing the compact TOC exists to avoid. So each entry
// that has an expansion gets a real button beside it and the panels start
// closed, the reader opening the one they are actually deciding about.
//
// The button is a sibling of the link rather than something inside it, because
// the entry is still a link first: tapping the words navigates, and only the ▾
// toggles. It is built on every device and revealed by CSS under
// `@media (hover: none)` alone, so a pointer reader never sees a control they
// have no use for, and an iPad that acquires a trackpad crosses between the two
// behaviors without a reload (the panels' CSS answers the same media query).
document.addEventListener("DOMContentLoaded", function () {
  const items = document.querySelectorAll(".toc ul ul > li");
  let n = 0;

  items.forEach(function (li) {
    const panel = li.querySelector(":scope > ul");
    const link = li.querySelector(":scope > a");
    if (!panel || !link) return;

    if (!panel.id) panel.id = "toc-panel-" + ++n;

    const button = document.createElement("button");
    button.type = "button";
    button.className = "toc-toggle";
    button.setAttribute("aria-expanded", "false");
    button.setAttribute("aria-controls", panel.id);
    // The ▾ itself is CSS content, so it stays out of the accessible name.
    button.setAttribute(
      "aria-label",
      "Contents of " + link.textContent.trim()
    );

    button.addEventListener("click", function () {
      const open = li.hasAttribute("data-toc-open");
      if (open) li.removeAttribute("data-toc-open");
      else li.setAttribute("data-toc-open", "");
      button.setAttribute("aria-expanded", String(!open));
    });

    link.insertAdjacentElement("afterend", button);
  });
});

// Tall notebook outputs: clamp them and hand the reader a button, instead of
// capping them into little scroll boxes.
//
// The cap itself is wanted — a `print()` of a 400-row array should not run down
// the page — but paying for it with `overflow: auto` made every Out[] a nested
// vertical scroller, and a chapter like §1 carries twenty-odd of them. Scrolling
// with the pointer over one latches the gesture to that box: the page stops
// moving, and on macOS it stays stopped for the rest of the swipe even after the
// box has bottomed out, which reads as the page freezing at random. Worse, the
// cap was written in CSS, which cannot ask how tall anything is, so a two-line
// output was a scroll trap as surely as a two-hundred-line one — with no
// scrollbar visible to explain why the page had stopped.
//
// So the measuring happens here, and only outputs that actually exceed the cap
// are clamped. `overflow-y: hidden` in custom.css means even those are never
// vertically scrollable; the rest of the output arrives by button, expanded in
// place, and stays expanded. Sideways scrolling is untouched — a one-line array
// still scrolls horizontally, and a box that only scrolls horizontally does not
// latch a vertical gesture.
document.addEventListener("DOMContentLoaded", function () {
  const outs = Array.prototype.slice
    .call(document.querySelectorAll(".nb-out"))
    // `full-output` cells opt out of the cap entirely (see mdbook-nb). Skipping
    // them here is the whole of that opt-out now that no CSS rule caps them.
    .filter(function (out) { return !out.closest(".nb-cell.nb-full"); });
  if (outs.length === 0) return;

  function bodyOf(out) {
    return out.querySelector(
      ":scope > .nb-out-text, :scope > .nb-out-html, :scope > .nb-error"
    );
  }

  function label(out, expanded) {
    const button = out.querySelector(":scope > .nb-out-more");
    if (!button) return;
    button.textContent = expanded ? "show less" : "show all output";
    button.setAttribute("aria-expanded", String(expanded));
  }

  function measure(out) {
    const body = bodyOf(out);
    if (!body) return;
    // A reader who opened this one has said what they want; a re-measure on
    // resize or on late-loading fonts must not fold it back up.
    if (out.dataset.nbExpanded === "true") return;

    out.classList.add("nb-clamped");
    // The clamp is on, so clientHeight is the cap and scrollHeight the content.
    // A pixel of slack: subpixel line heights make these differ by a hair on
    // outputs that fit exactly.
    const overflows = body.scrollHeight > body.clientHeight + 1;
    if (!overflows) out.classList.remove("nb-clamped");

    let button = out.querySelector(":scope > .nb-out-more");
    if (overflows && !button) {
      button = document.createElement("button");
      button.type = "button";
      button.className = "nb-out-more";
      button.addEventListener("click", function () {
        const expanded = out.dataset.nbExpanded === "true";
        out.dataset.nbExpanded = String(!expanded);
        out.classList.toggle("nb-clamped", expanded);
        label(out, !expanded);
      });
      out.appendChild(button); // after the output; the prompt is the first child
    }
    if (button) button.hidden = !overflows;
    label(out, false);
  }

  function measureAll() {
    outs.forEach(measure);
  }

  measureAll();

  // The first pass runs in the body face and in whatever the browser has cached;
  // the mono face landing afterwards reflows every output by a line or two,
  // which is the difference between clamping and not for the ones sitting near
  // the cap. Measure again once the fonts are actually in.
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(measureAll).catch(function () {});
  }

  // Width changes rewrap .nb-out-html (a pandas table relaying out) and move the
  // Tufte breakpoint, so what overflowed at one width may not at another.
  let resizeTimer;
  window.addEventListener("resize", function () {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(measureAll, 150);
  });
});

// Title-page typewriter: each `<span class="retype" data-alt="...">` inside a
// <code> is backspaced and retyped as its data-alt text, one span after the
// other (as a link, if it has data-href), then the whole thing runs in reverse back to the originals, forever.
// The caret is drawn by `.retype-active::after` in custom.css. Readers who ask
// for reduced motion keep the static original text.
document.addEventListener("DOMContentLoaded", function () {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  var groups = new Map();
  document.querySelectorAll(".retype[data-alt]").forEach(function (el) {
    var key = el.parentElement;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push({ el: el, texts: [el.textContent, el.dataset.alt] });
  });

  var ERASE_MS = 45, TYPE_MS = 85, GAP_MS = 250, HOLD_MS = 2500;
  var sleep = function (ms) {
    return new Promise(function (r) { setTimeout(r, ms); });
  };

  async function retype(item, to) {
    var el = item.el;
    el.classList.add("retype-active");
    while (el.textContent.length) {
      el.textContent = el.textContent.slice(0, -1);
      await sleep(ERASE_MS);
    }
    // The alt text links to data-href (if given): type into an <a> so the
    // link is live as soon as it appears. Erasing via textContent drops it.
    var target = el;
    if (to === el.dataset.alt && el.dataset.href) {
      target = document.createElement("a");
      target.href = el.dataset.href;
      target.target = "_blank";
      target.rel = "noopener";
      el.appendChild(target);
    }
    for (var i = 1; i <= to.length; i++) {
      target.textContent = to.slice(0, i);
      await sleep(TYPE_MS);
    }
    el.classList.remove("retype-active");
  }

  groups.forEach(async function (items) {
    var which = 0;
    for (;;) {
      await sleep(HOLD_MS);
      which = 1 - which;
      for (var i = 0; i < items.length; i++) {
        await retype(items[i], items[i].texts[which]);
        await sleep(GAP_MS);
      }
    }
  });
});

// KaTeX for mdbook-quiz. mdbook-katex renders chapter math at build time, but
// a quiz is inlined after it (book.toml orders quiz `after = ["katex"]`) and
// drawn client-side by React, so its `$…$` arrives as raw text. This loads
// KaTeX + auto-render (same version as mdbook-katex's stylesheet) only on
// pages with a quiz, then re-typesets each quiz whenever React redraws it:
// next question, revealed answer, explanation. Write quiz math in TOML literal
// strings ('''…''') so backslashes survive, and avoid markdown escapes like
// `\{` (use \lbrace) since the quiz's markdown pass eats them.
document.addEventListener("DOMContentLoaded", function () {
  var quizzes = document.querySelectorAll(".quiz-placeholder");
  if (!quizzes.length) return;

  var CDN = "https://cdn.jsdelivr.net/npm/katex@0.16.4/dist/";
  // Mirror of katex_macros.txt, which only reaches the build-time renderer.
  var MACROS = {
    "\\cin": "\\htmlClass{okabe-blue}{#1}",
    "\\cparam": "\\htmlClass{okabe-purple}{#1}",
    "\\cfun": "\\htmlClass{okabe-green}{#1}",
    "\\cout": "\\htmlClass{okabe-orange}{#1}",
  };
  var OPTIONS = {
    delimiters: [
      { left: "$$", right: "$$", display: true },
      { left: "$", right: "$", display: false },
    ],
    macros: MACROS,
    trust: true,
    throwOnError: false,
  };

  function load(src) {
    return new Promise(function (resolve, reject) {
      var s = document.createElement("script");
      s.src = CDN + src;
      s.onload = resolve;
      s.onerror = reject;
      document.head.appendChild(s);
    });
  }

  load("katex.min.js")
    .then(function () { return load("contrib/auto-render.min.js"); })
    .then(function () {
      quizzes.forEach(function (quiz) {
        var pending = false;
        var observer = new MutationObserver(function () {
          if (pending) return;
          pending = true;
          requestAnimationFrame(function () {
            pending = false;
            // Our own edits would otherwise retrigger the observer.
            observer.disconnect();
            renderMathInElement(quiz, OPTIONS);
            observe();
          });
        });
        function observe() {
          observer.observe(quiz, { childList: true, subtree: true, characterData: true });
        }
        renderMathInElement(quiz, OPTIONS);
        observe();
      });
    })
    .catch(function (e) { console.warn("quiz KaTeX failed to load", e); });
});

// Holofoil plates (`.holo`, styled in custom.css) on the title page and the
// part openers, after poke-holo
// (https://poke-holo.simey.me). The pointer sets targets for seven values —
// tilt, glare position and opacity, foil offset — and a spring per value, ported
// from Svelte's `spring` store with poke-holo's constants, eases each one
// toward its target and writes it to a CSS var. Leaving the card sends the
// springs home loosely, so it wobbles back flat. Two seconds after load the card
// swirls once on its own (the site's "showcase"); a tap replays that on touch,
// where moving a finger over the card scrolls the page instead. Readers who ask
// for reduced motion skip the swirl; custom.css also drops their tilt.
document.addEventListener("DOMContentLoaded", function () {
  var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var INTERACT = { stiffness: 0.066, damping: 0.25 };
  var SNAP = { stiffness: 0.01, damping: 0.06 };
  var SHOWCASE = { stiffness: 0.02, damping: 0.5 };
  var REST = { rx: 0, ry: 0, gx: 50, gy: 50, go: 0, bx: 50, by: 50 };

  var clamp = function (v, lo, hi) { return Math.min(Math.max(v, lo), hi); };
  var adjust = function (v, fromLo, fromHi, toLo, toHi) {
    return toLo + (toHi - toLo) * (v - fromLo) / (fromHi - fromLo);
  };

  document.querySelectorAll(".holo").forEach(function (holo) {
    var card = holo.querySelector(".holo-card");
    if (!card) return;

    var cur = Object.assign({}, REST), last = Object.assign({}, REST);
    var target = Object.assign({}, REST);
    var opts = INTERACT;
    var invMass = 1, invMassRecovery = 1;
    var raf = null, lastTime = 0;
    var endTimer = null, showcaseTimer = null, showcaseRaf = null;

    function render() {
      var dx = cur.gx - 50, dy = cur.gy - 50;
      var s = holo.style;
      s.setProperty("--rotate-x", cur.rx + "deg");
      s.setProperty("--rotate-y", cur.ry + "deg");
      s.setProperty("--pointer-x", cur.gx + "%");
      s.setProperty("--pointer-y", cur.gy + "%");
      s.setProperty("--pointer-from-center", clamp(Math.sqrt(dx * dx + dy * dy) / 50, 0, 1));
      s.setProperty("--card-opacity", cur.go);
      s.setProperty("--background-x", cur.bx + "%");
      s.setProperty("--background-y", cur.by + "%");
    }

    // One step of Svelte's spring per value; dt is in 60 fps frames.
    function tick(now) {
      var dt = Math.min((now - lastTime) * 60 / 1000, 4) || 1;
      lastTime = now;
      invMass = Math.min(invMass + invMassRecovery, 1);
      var settled = true;
      for (var k in cur) {
        var delta = target[k] - cur[k];
        var velocity = (cur[k] - last[k]) / dt;
        var accel = (opts.stiffness * delta - opts.damping * velocity) * invMass;
        var d = (velocity + accel) * dt;
        last[k] = cur[k];
        if (Math.abs(d) < 0.01 && Math.abs(delta) < 0.01) {
          cur[k] = target[k];
          last[k] = target[k];
        } else {
          cur[k] += d;
          settled = false;
        }
      }
      render();
      raf = settled ? null : requestAnimationFrame(tick);
    }

    // `soft` (seconds) starts the spring massless and lets it gain mass over
    // that time, so a release eases off rather than snapping.
    function set(next, springOpts, soft) {
      Object.assign(target, next);
      opts = springOpts;
      if (soft) {
        invMass = 0;
        invMassRecovery = 1 / (soft * 60);
      }
      if (raf === null) {
        lastTime = performance.now();
        raf = requestAnimationFrame(tick);
      }
    }

    function jump(next) {
      if (raf !== null) cancelAnimationFrame(raf);
      raf = null;
      Object.assign(cur, next);
      Object.assign(last, next);
      Object.assign(target, next);
      render();
    }

    function release(delay) {
      clearTimeout(endTimer);
      endTimer = setTimeout(function () {
        holo.classList.remove("interacting");
        set(REST, SNAP, 1);
      }, delay);
    }

    function endShowcase() {
      clearTimeout(showcaseTimer);
      if (showcaseRaf !== null) cancelAnimationFrame(showcaseRaf);
      showcaseRaf = null;
    }

    // Walk the pointer targets once around a circle for four seconds.
    function showcase() {
      endShowcase();
      clearTimeout(endTimer);
      holo.classList.add("interacting");
      var start = performance.now();
      showcaseRaf = requestAnimationFrame(function step(now) {
        var t = now - start;
        if (t > 4000) {
          showcaseRaf = null;
          release(0);
          return;
        }
        var r = t * 0.0025;
        set({
          rx: Math.sin(r) * 25, ry: Math.cos(r) * 25,
          gx: 55 + Math.sin(r) * 55, gy: 55 + Math.cos(r) * 55, go: 0.8,
          bx: 20 + Math.sin(r) * 20, by: 20 + Math.cos(r) * 20,
        }, SHOWCASE);
        showcaseRaf = requestAnimationFrame(step);
      });
    }

    // Listen on the untilted wrapper so the hit area doesn't move with the card.
    holo.addEventListener("pointermove", function (e) {
      if (e.pointerType === "touch") return;
      endShowcase();
      clearTimeout(endTimer);
      holo.classList.add("interacting");
      var rect = holo.getBoundingClientRect();
      var px = clamp(100 * (e.clientX - rect.left) / rect.width, 0, 100);
      var py = clamp(100 * (e.clientY - rect.top) / rect.height, 0, 100);
      set({
        rx: -(px - 50) / 3.5, ry: (py - 50) / 3.5,
        gx: px, gy: py, go: 1,
        bx: adjust(px, 0, 100, 37, 63), by: adjust(py, 0, 100, 33, 67),
      }, INTERACT);
    });

    holo.addEventListener("pointerleave", function (e) {
      if (e.pointerType === "touch") return;
      release(500);
    });

    holo.addEventListener("pointerup", function (e) {
      if (e.pointerType === "touch" && !reduceMotion) showcase();
    });

    document.addEventListener("visibilitychange", function () {
      endShowcase();
      clearTimeout(endTimer);
      holo.classList.remove("interacting");
      jump(REST);
    });

    // Perspective twice the card's width, as poke-holo has for its cards.
    new ResizeObserver(function () {
      holo.style.setProperty("--holo-perspective", 2 * holo.offsetWidth + "px");
    }).observe(holo);

    // Only swirl a card the reader can see (not when landing on a deep anchor).
    if (!reduceMotion) showcaseTimer = setTimeout(function () {
      var r = holo.getBoundingClientRect();
      if (r.bottom > 0 && r.top < window.innerHeight) showcase();
    }, 2000);
  });
});

// Theme hand-off to embedded figures (src/assets/*.html in an <iframe>). They
// read the parent's theme class directly when same-origin, but that read throws
// where the iframe is treated as cross-origin (file:// builds, some hosts), so
// the current mdbook theme is also posted to them: on load, on every switch.
(function () {
  var THEMES = ["light", "rust", "coal", "navy", "ayu", "tibet"];
  var html = document.documentElement;
  function current() {
    for (var i = 0; i < THEMES.length; i++) if (html.classList.contains(THEMES[i])) return THEMES[i];
    return "light";
  }
  function post(frame) {
    try { frame.contentWindow.postMessage({ type: "sitp-theme", theme: current() }, "*"); } catch (e) {}
  }
  function frames() { return document.querySelectorAll('iframe[src*="assets/"]'); }
  function broadcast() { frames().forEach(post); }
  frames().forEach(function (f) { f.addEventListener("load", function () { post(f); }); });
  new MutationObserver(broadcast).observe(html, { attributes: true, attributeFilter: ["class"] });
  broadcast();
})();

// Playground cards (src/play.md): a card marked `data-soon` has no demo yet, so
// a click nudges it instead of navigating to a missing page.
document.addEventListener("click", function (e) {
  var card = e.target.closest && e.target.closest(".play-card[data-soon]");
  if (!card) return;
  e.preventDefault();
  card.classList.remove("is-nudged");
  void card.offsetWidth; // restart the animation on repeat clicks
  card.classList.add("is-nudged");
  clearTimeout(card._playTimer);
  card._playTimer = setTimeout(function () { card.classList.remove("is-nudged"); }, 1600);
});

// Playground REPL (src/play.md): a `data-soon` REPL has no runtime yet, so Run
// (or Ctrl/Cmd+Enter in the editor) only reports that. Tab inserts 4 spaces.
document.addEventListener("DOMContentLoaded", function () {
  document.querySelectorAll(".repl").forEach(function (repl) {
    var code = repl.querySelector(".repl-code");
    var out = repl.querySelector(".repl-out");
    function run() {
      if (!repl.hasAttribute("data-soon")) return;
      out.innerHTML = '<span class="repl-muted">&gt;&gt;&gt; running…</span>\n' +
        '<span class="repl-err">RuntimeError: the in-browser runtime (WebGPU / WASM) is not available yet.</span>';
    }
    repl.querySelector(".repl-run").addEventListener("click", run);
    code.addEventListener("keydown", function (e) {
      // Keep mdBook's arrow-key chapter navigation and search hotkeys out.
      e.stopPropagation();
      if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        run();
      } else if (e.key === "Tab" && !e.shiftKey) {
        e.preventDefault();
        code.setRangeText("    ", code.selectionStart, code.selectionEnd, "end");
      }
    });
  });
});

// Leader lines, drawn like the links of Interactive Figure 1.3.3.1
// (assets/gdot): dashed, with a dot at each end. Mark the piece a line starts
// from with \htmlClass{lead-src-NAME}{…} in display math, and the piece it ends
// at with \htmlClass{lead-dst-NAME}{…} in the same display, or with the class
// lead-dst-NAME on any element of the same .dual (a figure's controls, say).
// Add lead-blue, -orange, -green, -purple or -red to the source's classes to
// key the line with that .okabe-* color. An SVG laid over the .dual (or over
// the display, outside one) draws them, again whenever it changes size or the
// fonts finish loading. A line keeps clear of all else drawn there (glyphs,
// figures, controls), trying in turn: an S-curve, leaving its source and
// arriving at its target vertically (if steep enough); for a target off to one side, straight
// out of the source sideways and then an S-bend into the target, begun as
// soon as it clears; and a loop around the right (failing that, left) of both.
// A source that is not shown (display: none) gets no line, and its line goes
// to the first target of its name that is shown. A figure can ask for every
// line to be redrawn by dispatching "lead:redraw" on the document.
document.addEventListener("DOMContentLoaded", function () {
  var NS = "http://www.w3.org/2000/svg";
  var GAP = 4;  // px between a piece's ink and a line's end, as in the figure
  var PAD = 3;  // px a line keeps clear of other ink
  var SRC = '[class*="lead-src-"]';
  var SOLID = "svg, img, canvas, input, button, select, textarea";

  // What an element draws, as client rects with the nodes they came from: its
  // text, its SVGs, images and controls, and any box it gives a border. Not its
  // own box: a KaTeX span's follows its struts, far taller than its glyphs
  // (and its vlists end in a zero-width space as tall as the stack), and a
  // flex cell's can be far wider than what it holds.
  function inks(root) {
    var out = [];
    function take(n, r) { if (r.width && r.height) out.push({ n: n, r: r }); }
    var walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    var range = document.createRange();
    for (var t; (t = walk.nextNode()); ) {
      if (!t.data.replace(/[\s\u200b]/g, "") || t.parentNode.closest(".lead-svg")) continue;
      range.selectNodeContents(t);
      take(t, range.getBoundingClientRect());
    }
    [root].concat(Array.prototype.slice.call(root.querySelectorAll("*"))).forEach(function (n) {
      if (n.closest(".lead-svg")) return;
      if (n.matches(SOLID)) return take(n, n.getBoundingClientRect());
      if (n instanceof SVGElement) return;
      if (parseFloat(getComputedStyle(n).borderTopWidth)) take(n, n.getBoundingClientRect());
    });
    return out;
  }

  function box(el, o) {
    var b = { l: Infinity, t: Infinity, r: -Infinity, b: -Infinity };
    var rs = inks(el).map(function (q) { return q.r; });
    if (!rs.length) rs = [el.getBoundingClientRect()];
    rs.forEach(function (r) {
      b.l = Math.min(b.l, r.left - o.left); b.r = Math.max(b.r, r.right - o.left);
      b.t = Math.min(b.t, r.top - o.top); b.b = Math.max(b.b, r.bottom - o.top);
    });
    b.cx = (b.l + b.r) / 2; b.cy = (b.t + b.b) / 2;
    return b;
  }

  // A path is a list of cubics, each [from, control, control, to].
  function lerp(a, b, f) { return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]; }
  function line(a, b) { return [a, lerp(a, b, 1 / 3), lerp(a, b, 2 / 3), b]; }
  function at(p, t) {
    var u = 1 - t;
    return [0, 1].map(function (k) {
      return u * u * u * p[0][k] + 3 * u * u * t * p[1][k] + 3 * u * t * t * p[2][k] + t * t * t * p[3][k];
    });
  }
  // How many of a path's samples, taken every few px along its length so no
  // glyph slips between them, fall on other ink; counting stops at `stop`.
  function hits(path, walls, stop) {
    var count = 0;
    for (var s = 0; s < path.length; s++) {
      var p = path[s], len = 0, prev = p[0];
      for (var i = 1; i <= 16; i++) {
        var c = at(p, i / 16);
        len += Math.hypot(c[0] - prev[0], c[1] - prev[1]);
        prev = c;
      }
      var n = Math.max(8, Math.ceil(len / 3));
      for (var i = 0; i <= n; i++) {
        var q = at(p, i / n);
        for (var j = 0; j < walls.length; j++) {
          var w = walls[j];
          if (q[0] > w.l - PAD && q[0] < w.r + PAD && q[1] > w.t - PAD && q[1] < w.b + PAD) {
            if (++count >= stop) return count;
            break;
          }
        }
      }
    }
    return count;
  }

  // The first candidate that clears, else the one that crosses least.
  function route(S, T, walls) {
    var best = null, fewest = Infinity;
    function tryPath(p) {
      var n = hits(p, walls, fewest);
      if (n < fewest) { fewest = n; best = p; }
      return n === 0;
    }
    var up = T.cy < S.cy;
    var a = [S.cx, up ? S.t - GAP : S.b + GAP], b = [T.cx, up ? T.b + GAP : T.t - GAP];
    var bend = (b[1] - a[1]) / 2;
    // Only if it drops at least a quarter of its run: flatter, it reads as a
    // line run sideways into the top of the target, not out of one and into
    // the other, and the side route below does better.
    var drop = (b[1] - a[1]) * (up ? -1 : 1);
    if (drop > 0 && drop * 4 >= Math.abs(b[0] - a[0]) && tryPath([[a, [a[0], a[1] + bend], [b[0], b[1] - bend], b]])) return best;
    if (T.l > S.r || T.r < S.l) {
      // Out of the source's side (its middle, or higher or lower on it), into
      // the target's (its middle, or nearer the source's row).
      var dir = T.l > S.r ? 1 : -1;
      var x0 = dir > 0 ? S.r + GAP : S.l - GAP, x1 = dir > 0 ? T.l - GAP : T.r + GAP;
      var ys = [0, -0.2, 0.2, -0.35, 0.35].map(function (f) { return S.cy + f * (S.b - S.t); });
      var ye = [0, -0.25, 0.25].map(function (f) { return T.cy + f * (T.b - T.t); });
      for (var e = 0; e < ye.length; e++) {
        for (var k = 0; k < ys.length; k++) {
          var a1 = [x0, ys[k]], b1 = [x1, ye[e]];
          for (var x = x0; (x1 - x) * dir > 20; x += 6 * dir) {
            var m = [x, a1[1]], h = (x1 - x) / 2;
            var bendIn = [m, [x + h, a1[1]], [x1 - h, b1[1]], b1];
            if (tryPath(x === x0 ? [bendIn] : [line(a1, m), bendIn])) return best;
          }
        }
      }
    }
    for (var side = 1; side >= -1; side -= 2) {
      var a2 = [side > 0 ? S.r + GAP : S.l - GAP, S.cy], b2 = [side > 0 ? T.r + GAP : T.l - GAP, T.cy];
      var xa = side > 0 ? Math.max(a2[0], b2[0]) : Math.min(a2[0], b2[0]);
      for (var dx = 10; dx <= 400; dx += 6) {
        var xs = xa + side * dx;
        if (tryPath([[a2, [xs, a2[1]], [xs, b2[1]], b2]])) return best;
      }
    }
    return best;
  }

  function el(parent, tag, attrs) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    parent.appendChild(e);
    return e;
  }

  function draw(scope) {
    var old = scope.querySelector(":scope > .lead-svg");
    if (old) old.remove();
    var o = scope.getBoundingClientRect();
    if (!o.width) return;
    if (getComputedStyle(scope).position === "static") scope.style.position = "relative";
    var svg = document.createElementNS(NS, "svg");
    svg.setAttribute("class", "lead-svg");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("width", o.width);
    svg.setAttribute("height", o.height);
    var all = inks(scope);

    // Only what is shown: a figure may typeset its math more than once and
    // show one copy (the normal equations' figure, a copy per dataset).
    function shown(e) { return e.getClientRects().length > 0; }
    scope.querySelectorAll(SRC).forEach(function (src) {
      if (!shown(src)) return;
      var cls = src.getAttribute("class");
      var m = /(?:^|\s)lead-src-(\S+)/.exec(cls);
      var dst = m && Array.prototype.find.call(scope.querySelectorAll(".lead-dst-" + CSS.escape(m[1])), shown);
      if (!dst) return;
      var walls = all.filter(function (q) { return !src.contains(q.n) && !dst.contains(q.n); })
        .map(function (q) {
          return { l: q.r.left - o.left, r: q.r.right - o.left, t: q.r.top - o.top, b: q.r.bottom - o.top };
        });
      var path = route(box(src, o), box(dst, o), walls);
      var c = /(?:^|\s)lead-(blue|orange|green|purple|red)(?:\s|$)/.exec(cls);
      var key = c ? "okabe-" + c[1] : "";
      el(svg, "path", {
        class: key,
        d: "M" + path[0][0] + path.map(function (p) { return "C" + p[1] + " " + p[2] + " " + p[3]; }).join(""),
      });
      [path[0][0], path[path.length - 1][3]].forEach(function (q) {
        el(svg, "circle", { class: key, cx: q[0], cy: q[1], r: 2.4 });
      });
    });
    scope.appendChild(svg);
  }

  var scopes = [];
  document.querySelectorAll(".katex-display").forEach(function (d) {
    if (!d.querySelector(SRC)) return;
    var scope = d.closest(".dual") || d;
    if (scopes.indexOf(scope) < 0) scopes.push(scope);
  });
  if (!scopes.length) return;
  function drawAll() { scopes.forEach(draw); }
  if ("ResizeObserver" in window) {
    var ro = new ResizeObserver(function (entries) { entries.forEach(function (e) { draw(e.target); }); });
    scopes.forEach(function (d) { ro.observe(d); });
  }
  drawAll();
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(drawAll);
  window.addEventListener("load", drawAll);
  // A figure that swaps what it shows without resizing asks for this.
  document.addEventListener("lead:redraw", drawAll);
});
