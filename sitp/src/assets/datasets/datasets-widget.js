// Interactive Figure 1.2.2 (src/book.md): the pretraining data itself. Three open
// corpora — The Pile (EleutherAI, 2020), FineWeb (Hugging Face, 2024–25) and
// NVIDIA's Nemotron pretraining data (2025) — each drawn as the mix its
// publisher reports, beside a real document from whichever part the reader
// picks. Documents come row by row from the Hugging Face datasets server
// (datasets-server.huggingface.co: public, CORS-open, no key), so, like the
// GPT-2 widget, nothing is hosted by the book and it all runs in the browser.
//
// Pointing at a word cuts the document where self-supervised training does:
// the text before the word is an input x (blue), the word is its output y
// (orange), the prose's own color key. One document is thereby read as the
// dataset d = {(x⁽ⁱ⁾, y⁽ⁱ⁾)} the next paragraph writes down. Words stand in for
// tokens, split on whitespace as in the running example ("Hello world, nice
// to" -> "meet"), with punctuation riding on its word.
//
// Markup: a bare <div class="dsx"></div>; every one on the page is mounted.
// Styling: `.dsx-*` in theme/css/custom.css.

const API = "https://datasets-server.huggingface.co";
const HUB = "https://huggingface.co/datasets/";

// The server answers 429 after a few dozen requests a minute from one address,
// so documents are fetched a few consecutive rows at a time from a random
// offset and handed out from a pool. Rows near one another are as unrelated as
// any two: the Pile was shuffled before it was split, and a FineWeb shard is a
// crawl's pages in fetch order. The batch shrinks for long documents (a PG-19
// book is ~400 KiB) so a request stays around 160 KiB.
const BATCH_KIB = 160;
const MAX_BATCH = 6;
const batchFor = (meanKiB) => Math.max(1, Math.min(MAX_BATCH, Math.floor(BATCH_KIB / meanKiB)));

// ---------------------------------------------------------------------------
// The Pile (Gao et al. 2020, arXiv:2101.00027). Per component, Table 1's raw
// size (GiB), its epochs (times repeated per pass over the Pile), its weight
// (share of the training mix: raw × epochs over the 1,254.20 GiB effective
// total) and its mean document size, grouped as the paper's Figure 1 colors
// them. The 825 GiB come to ≈ 260B GPT-2 tokens at the paper's measured
// 0.29335 tokens per byte (§3), which puts it on FineWeb's scale.
//
// The original EleutherAI/pile is no longer served by the Hub. Rows come from
// ArmelR/the-pile-splitted, a mirror with one config per component; `rows` is
// what its server reports for `train`, a partial conversion of roughly each
// component's first 3 GB. Should that mirror go, the components it shares with
// monology/pile-uncopyrighted are found there with a filter on
// meta.pile_set_name (slower: the server scans for them).
//
// Books3 is listed, since it was an eighth of the mix, but never fetched.
const PILE_REPO = "ArmelR/the-pile-splitted";
const PILE_FALLBACK = "monology/pile-uncopyrighted";

// [name, config in PILE_REPO (null: not shown), weight %, raw GiB, epochs,
//  mean doc KiB, train rows, pile_set_name in PILE_FALLBACK (null: absent), about]
const PILE_GROUPS = [
  ["academic", [
    ["PubMed Central", "PubMed Central", 14.40, 90.27, 2.0, 30.55, 156090, "PubMed Central",
      "full-text biomedical papers from PubMed Central's open-access archive"],
    ["ArXiv", "ArXiv", 8.96, 56.21, 2.0, 46.61, 105110, "ArXiv",
      "preprints, mostly math, computer science and physics, as LaTeX source"],
    ["FreeLaw", "FreeLaw", 6.12, 51.15, 1.5, 15.06, 314820, "FreeLaw",
      "opinions of U.S. federal and state courts, from the Free Law Project's CourtListener"],
    ["USPTO Backgrounds", "UPSTO Backgrounds", 3.65, 22.90, 2.0, 4.08, 1168230, "USPTO Backgrounds",
      "background sections of patents granted by the U.S. Patent and Trademark Office"],
    ["PubMed Abstracts", "PubMed Abstracts", 3.07, 19.26, 2.0, 1.30, 3631414, "PubMed Abstracts",
      "abstracts of 30 million biomedical papers indexed by PubMed"],
    ["PhilPapers", "PhilPapers", 0.38, 2.38, 2.0, 73.37, 62086, "PhilPapers",
      "open-access philosophy papers from the PhilPapers archive"],
    ["NIH ExPorter", "NIH ExPorter", 0.30, 1.89, 2.0, 2.11, 1728185, "NIH ExPorter",
      "abstracts of grant applications funded by the U.S. National Institutes of Health"],
  ]],
  ["internet", [
    ["Pile-CC", "Pile-CC", 18.11, 227.12, 1.0, 4.33, 1123240, "Pile-CC",
      "Common Crawl pages, extracted with jusText and kept when a classifier judged them like OpenWebText2"],
    ["OpenWebText2", "OpenWebText2", 10.01, 62.77, 2.0, 3.85, 1258120, null,
      "web pages linked from upvoted Reddit posts, after GPT-2's WebText"],
    ["Stack Exchange", "StackExchange", 5.13, 32.20, 2.0, 2.16, 2230940, "StackExchange",
      "questions and answers from the Stack Exchange network"],
    ["Wikipedia (en)", "Wikipedia (en)", 1.53, 6.38, 3.0, 1.11, 1644230, "Wikipedia (en)",
      "English Wikipedia articles"],
  ]],
  ["prose", [
    ["Books3", null, 12.07, 100.96, 1.5, 538.36, 0, null,
      "books copied from the Bibliotik private tracker. They were taken down after a 2023 copyright complaint, so none are shown here"],
    ["Gutenberg (PG-19)", "Gutenberg (PG-19)", 2.17, 10.88, 2.5, 398.73, 12901, "Gutenberg (PG-19)",
      "Project Gutenberg books published before 1919"],
    ["BookCorpus2", "BookCorpus2", 0.75, 6.30, 1.5, 369.87, 13621, null,
      "novels by as-yet-unpublished authors, an expanded BookCorpus"],
  ]],
  ["dialogue", [
    ["OpenSubtitles", "OpenSubtitles", 1.55, 12.98, 1.5, 30.48, 160100, null,
      "English subtitles of movies and television shows"],
    ["Ubuntu IRC", "Ubuntu IRC", 0.88, 5.52, 2.0, 545.48, 8138, "Ubuntu IRC",
      "chat logs of the Ubuntu channels on the Freenode IRC network"],
    ["EuroParl", "EuroParl", 0.73, 4.59, 2.0, 68.87, 73036, "EuroParl",
      "proceedings of the European Parliament in 21 languages, 1996 to 2012"],
    ["HackerNews", "HackerNews", 0.62, 3.90, 2.0, 4.92, 989818, "HackerNews",
      "comment threads from Hacker News"],
    ["YouTube Subtitles", "YoutubeSubtitles", 0.60, 3.73, 2.0, 22.55, 214565, null,
      "human-written closed captions of YouTube videos, in many languages"],
  ]],
  ["misc", [
    ["GitHub", "Github", 7.59, 95.16, 1.0, 5.25, 924240, "Github",
      "source code from open-source GitHub repositories"],
    ["DM Mathematics", "DM Mathematics", 1.24, 7.75, 2.0, 8.00, 608175, "DM Mathematics",
      "DeepMind's generated math problems (algebra, arithmetic, calculus, probability) with answers"],
    ["Enron Emails", "Enron Emails", 0.14, 0.88, 2.0, 1.78, 900246, "Enron Emails",
      "emails of Enron employees, made public in the investigation of its collapse"],
  ]],
];

const pct = (v) => v.toFixed(1) + "%";
const times = (e) => (e === 1 ? "used once" : "repeated " + e + "×");

const PILE = {
  id: "pile",
  tab: "The Pile",
  year: "2020",
  big: "825 GiB",
  facts: "≈ 0.26T GPT-2 tokens · 22 sources · EleutherAI · Dec 2020",
  unit: "bars: each source's share of the training mix (its size × the times it was repeated)",
  credit: [
    "sizes: ", ["Gao et al. (2020), Table 1", "https://arxiv.org/abs/2101.00027"],
    " · documents: ", [PILE_REPO, HUB + PILE_REPO],
    ", a per-source mirror of the Pile",
  ],
  groups: PILE_GROUPS.map(([group, rows]) => ({
    name: group,
    label: pct(rows.reduce((s, r) => s + r[2], 0)),
    sources: rows.map(([name, config, weight, gib, epochs, kib, rows_, fallback, about]) => ({
      id: "pile:" + name,
      name,
      value: weight,
      label: pct(weight),
      about: `${name}: ${about}. ${gib.toFixed(1)} GiB, ${times(epochs)}: ${pct(weight)} of the training mix.`,
      repo: PILE_REPO,
      config,
      rows: rows_,
      batch: batchFor(kib),
      fallback,
      withheld: config === null,
      web: name === "Pile-CC" || name === "OpenWebText2",
      pile: true,
    })),
  })),
  meta: () => [],
  first: "pile:Pile-CC",
};

// ---------------------------------------------------------------------------
// FineWeb (HuggingFaceFW/fineweb, v1.4.0 of Jul 2025). One row per Common Crawl
// snapshot: [CC-MAIN-…, period, GPT-2 tokens (B) from the dataset card's
// breakdown table, documents as the server counts them]. The card's own total
// (18,527.0B) counts CC-MAIN-2021-43 twice; these 110 sum to 18,305.9B tokens
// in 25,886,364,489 documents, exactly the server's count for `default`.
const FW_REPO = "HuggingFaceFW/fineweb";
const FW_DUMPS = [
  ["2013-20", "Summer 2013", 144.5, 215280647], ["2013-48", "Winter 2013", 145.9, 220361877],
  ["2014-10", "March 2014", 146.2, 216533931], ["2014-15", "April 2014", 135.7, 200396707], ["2014-23", "July 2014", 156.5, 234422740], ["2014-35", "August 2014", 145.6, 216436591], ["2014-41", "September 2014", 150.2, 223672312], ["2014-42", "October 2014", 136.4, 200827578], ["2014-49", "November 2014", 117.7, 171461960], ["2014-52", "December 2014", 143.3, 211679967],
  ["2015-06", "January 2015", 131.3, 193273022], ["2015-11", "February 2015", 133.3, 194679566], ["2015-14", "March 2015", 124.5, 180805131], ["2015-18", "April 2015", 143.8, 209873331], ["2015-22", "May 2015", 140.4, 203789036], ["2015-27", "June 2015", 124.0, 179671553], ["2015-32", "July 2015", 130.1, 188733750], ["2015-35", "August 2015", 133.2, 190924853], ["2015-40", "September 2015", 105.5, 149851113], ["2015-48", "November 2015", 131.3, 186799732],
  ["2016-07", "February 2016", 127.2, 179687600], ["2016-18", "April 2016", 110.8, 156845706], ["2016-22", "May 2016", 115.4, 160222423], ["2016-26", "June 2016", 95.5, 131505027], ["2016-30", "July 2016", 128.4, 178003349], ["2016-36", "August 2016", 126.3, 172440051], ["2016-40", "September 2016", 142.8, 200345132], ["2016-44", "October 2016", 172.0, 266100581], ["2016-50", "December 2016", 165.4, 251950312],
  ["2017-04", "January 2017", 174.4, 266903515], ["2017-09", "February 2017", 180.2, 276555251], ["2017-13", "March 2017", 212.1, 320442855], ["2017-17", "April 2017", 218.6, 324898905], ["2017-22", "May 2017", 161.5, 243767872], ["2017-26", "June 2017", 179.8, 275436678], ["2017-30", "July 2017", 161.2, 240504450], ["2017-34", "August 2017", 183.4, 290269300], ["2017-39", "September 2017", 162.3, 247732082], ["2017-43", "October 2017", 194.9, 303417022], ["2017-47", "November 2017", 167.1, 252606829], ["2017-51", "December 2017", 161.5, 250266730],
  ["2018-05", "January 2018", 180.7, 266168534], ["2018-09", "February 2018", 178.0, 273221583], ["2018-13", "March 2018", 171.5, 263164994], ["2018-17", "April 2018", 158.1, 238359055], ["2018-22", "May 2018", 144.2, 220099078], ["2018-26", "June 2018", 170.0, 250284205], ["2018-30", "July 2018", 181.4, 276614606], ["2018-34", "August 2018", 148.0, 216655189], ["2018-39", "September 2018", 155.2, 232080373], ["2018-43", "October 2018", 169.9, 246971796], ["2018-47", "November 2018", 158.9, 221472820], ["2018-51", "December 2018", 180.8, 265141407],
  ["2019-04", "January 2019", 158.7, 233593100], ["2019-09", "February 2019", 169.9, 245567605], ["2019-13", "March 2019", 152.1, 219252559], ["2019-18", "April 2019", 155.3, 222552960], ["2019-22", "May 2019", 157.4, 226962735], ["2019-26", "June 2019", 150.1, 217469403], ["2019-30", "July 2019", 151.5, 219188268], ["2019-35", "August 2019", 165.4, 239395175], ["2019-39", "September 2019", 143.7, 205594663], ["2019-43", "October 2019", 153.9, 223220848], ["2019-47", "November 2019", 144.0, 207903257], ["2019-51", "December 2019", 130.9, 187815292],
  ["2020-05", "January 2020", 176.4, 252571341], ["2020-10", "February 2020", 134.7, 194471553], ["2020-16", "March/April 2020", 165.6, 238345962], ["2020-24", "May/June 2020", 145.1, 212536775], ["2020-29", "July 2020", 178.7, 256329506], ["2020-34", "August 2020", 138.7, 197190597], ["2020-40", "September 2020", 202.4, 293480118], ["2020-45", "October 2020", 155.8, 220772544], ["2020-50", "November/December 2020", 154.3, 220626387],
  ["2021-04", "January 2021", 205.4, 292701066], ["2021-10", "February/March 2021", 169.6, 235724334], ["2021-17", "April 2021", 204.1, 279529401], ["2021-21", "May 2021", 167.4, 227986947], ["2021-25", "June 2021", 155.7, 214287869], ["2021-31", "July/August 2021", 217.7, 304450867], ["2021-39", "September 2021", 190.6, 260145024], ["2021-43", "October 2021", 221.0, 301092995], ["2021-49", "November/December 2021", 155.5, 205878437],
  ["2022-05", "January 2022", 195.4, 260142986], ["2022-21", "May 2022", 242.7, 325837519], ["2022-27", "June/July 2022", 216.1, 286532470], ["2022-33", "August 2022", 163.5, 214889547], ["2022-40", "September/October 2022", 228.7, 295211995], ["2022-49", "November/December 2022", 237.5, 307923482],
  ["2023-06", "January/February 2023", 233.9, 306801677], ["2023-14", "March/April 2023", 236.5, 294543607], ["2023-23", "May/June 2023", 249.2, 306458022], ["2023-40", "September/October 2023", 252.0, 327462786], ["2023-50", "November/December 2023", 239.7, 318232487],
  ["2024-10", "February/March 2024", 212.6, 275924241], ["2024-18", "April 2024", 190.3, 246880456], ["2024-22", "May 2024", 182.5, 237488090], ["2024-26", "June 2024", 181.2, 236832282], ["2024-30", "July 2024", 164.6, 214751647], ["2024-33", "August 2024", 145.9, 191371695], ["2024-38", "September 2024", 184.6, 241873141], ["2024-42", "October 2024", 158.1, 206483894], ["2024-46", "November 2024", 172.9, 225363907], ["2024-51", "December 2024", 131.2, 178681525],
  ["2025-05", "January 2025", 203.5, 265662695], ["2025-08", "February 2025", 171.6, 224242232], ["2025-13", "March 2025", 178.5, 233426852], ["2025-18", "April 2025", 184.2, 240649754], ["2025-21", "May 2025", 168.1, 219181038], ["2025-26", "June 2025", 152.4, 197266167],
];

const years = new Map();
for (const d of FW_DUMPS) {
  const y = d[0].slice(0, 4);
  if (!years.has(y)) years.set(y, []);
  years.get(y).push(d);
}
const sum = (xs, f) => xs.reduce((s, x) => s + f(x), 0);

const FINEWEB = {
  id: "fineweb",
  tab: "FineWeb",
  year: "2024",
  big: "18.3T tokens",
  facts: "25.9B web pages · 110 crawls, 2013–2025 · Hugging Face · Apr 2024, updated Jul 2025",
  unit: "bars: GPT-2 tokens per year · each block is one crawl (click a block to pick it)",
  credit: [
    "sizes: ", ["the dataset card", HUB + FW_REPO], " · documents: ", [FW_REPO, HUB + FW_REPO],
    " · made by: URL blocklist → trafilatura text extraction → English only (fastText ≥ 0.65)",
    " → Gopher, C4 and FineWeb quality rules → MinHash dedup within each crawl → emails and IPs anonymized",
  ],
  groups: [{
    name: null,
    sources: [...years].map(([y, dumps]) => {
      const tokens = sum(dumps, (d) => d[2]);
      const docs = sum(dumps, (d) => d[3]);
      return {
        id: "fw:" + y,
        name: y,
        value: tokens,
        label: fmtTokens(tokens),
        about: `${y}: ${dumps.length} crawl${dumps.length > 1 ? "s" : ""} · ${fmtTokens(tokens)} tokens · ${fmtCount(docs)} pages.`,
        repo: FW_REPO,
        batch: MAX_BATCH,
        web: true,
        segments: dumps.map(([d, period, tok, rows]) => ({
          id: "fw:" + d,
          name: "CC-MAIN-" + d,
          value: tok,
          config: "CC-MAIN-" + d,
          rows,
          about: `CC-MAIN-${d}: crawled ${period} · ${fmtTokens(tok)} tokens · ${fmtCount(rows)} pages.`,
        })),
      };
    }),
  }],
  // The crawl itself is already named: a document's first label is its block.
  meta: (row) => (row.date ? ["crawled " + String(row.date).slice(0, 10)] : []),
  url: (row) => (row.url ? String(row.url).replace(/^https?:\/\//, "") : ""),
  first: "fw:2024",
};

// ---------------------------------------------------------------------------
// Nemotron pretraining data (NVIDIA, Aug 2025; the card of
// nvidia/Nemotron-Pretraining-Dataset-sample). Token counts are the card's
// "Data distribution" table, grouped by the four datasets it releases; only
// "English Common Crawl" was produced without an LLM ("Without using LLM":
// 3,359.8B of 6,585.8B), so the other 49% is hatched. The full datasets are
// gated behind a sign-up; this open sample has a few hundred to a few thousand
// documents per subset, one subset per category. (Its tenth config,
// Nemotron-Code-Metadata, holds file pointers rather than text.)
const NEM_REPO = "nvidia/Nemotron-Pretraining-Dataset-sample";
const NEM_TOTAL = 6585.8;

// [name, config, tokens (B), sample rows, written or rewritten by an LLM, web text, about]
const NEM_GROUPS = [
  ["Nemotron-CC-v2", [
    ["English Common Crawl", "Nemotron-CC-High-Quality", 3359.8, 785, false, true,
      "web pages as crawled, the one part no LLM wrote or rewrote. The open sample holds only its high-quality tier"],
    ["English Synthetic CC", "Nemotron-CC-High-Quality-Synthetic", 1257.3, 3461, true, true,
      "web pages rephrased by an LLM (Mistral NeMo 12B or Qwen3-30B-A3B). The sample shows rephrasings of high-quality pages"],
    ["Diverse QA", "Nemotron-CC-Diverse-QA", 692.9, 2065, true, true,
      "a web page followed by question–answer pairs an LLM wrote about it"],
    ["Translated Diverse QA", "Nemotron-CC-Translated-Diverse-QA", 558.2, 15441, true, true,
      "the Diverse QA data, translated into 15 languages"],
  ]],
  ["Nemotron-CC-Math-v1", [
    ["Math", "Nemotron-CC-MATH", 206.2, 954, true, true,
      "math pages from Common Crawl, re-extracted and cleaned up by phi-4, with equations standardized to LaTeX"],
  ]],
  ["Nemotron-Pretraining-Code-v1", [
    ["Synthetic Code", "Nemotron-Synthetic-Code", 174.9, 1000, true, false,
      "programming problems and solutions that Mixtral 8x22B wrote from real code snippets, kept if the solutions checked out"],
  ]],
  ["Nemotron-Pretraining-SFT-v1", [
    ["Math SFT", "Nemotron-SFT-MATH", 190.6, 1000, true, false,
      "math and science problems with worked solutions, generated by Qwen and DeepSeek models"],
    ["General SFT", "Nemotron-SFT-General", 87.5, 1000, true, false,
      "questions and answers written by LLMs: general knowledge, reasoning, reading comprehension"],
    ["Code SFT", "Nemotron-SFT-Code", 58.5, 1000, true, false,
      "coding requests answered by LLMs"],
  ]],
];

let languageNames = null;
try { languageNames = new Intl.DisplayNames(["en"], { type: "language" }); } catch (e) {}

const NEMOTRON = {
  id: "nemotron",
  tab: "Nemotron",
  year: "2025",
  big: "6.6T tokens",
  facts: "9 subsets · 49% written or rewritten by an LLM · NVIDIA · Aug 2025",
  unit: "bars: tokens per subset",
  key: true, // draws the as-crawled / LLM-written legend
  credit: [
    "sizes: ", ["NVIDIA's dataset card", HUB + NEM_REPO], " · documents: ", [NEM_REPO, HUB + NEM_REPO],
    ", the open sample (the full corpus is gated)",
  ],
  groups: NEM_GROUPS.map(([group, rows]) => ({
    name: group,
    label: fmtTokens(rows.reduce((s, r) => s + r[2], 0)),
    sources: rows.map(([name, config, tokens, rows_, llm, web, about]) => ({
      id: "nem:" + config,
      name,
      value: tokens,
      label: fmtTokens(tokens),
      about: `${name}: ${about}. ${fmtTokens(tokens)} tokens, ${pct((100 * tokens) / NEM_TOTAL)} of the mix; the open sample has ${fmtInt(rows_)} documents.`,
      repo: NEM_REPO,
      config,
      rows: rows_,
      batch: MAX_BATCH,
      llm,
      web,
    })),
  })),
  meta: (row) => {
    const out = [];
    if (row.language) {
      let name = row.language;
      try { name = languageNames ? languageNames.of(row.language) : name; } catch (e) {}
      out.push(name);
    }
    let m = row.metadata;
    if (typeof m === "string") { try { m = JSON.parse(m); } catch (e) { m = null; } }
    if (m && typeof m === "object") {
      const crawl = typeof m.warc_filename === "string" && /CC-MAIN-\d{4}-\d{2}/.exec(m.warc_filename);
      if (crawl) out.push("from " + crawl[0]);
      const by = Array.isArray(m.models_used) ? m.models_used.join(", ") : m.models_used;
      if (by) out.push((m.category === "math" ? "cleaned by " : "written by ") + by);
      if (m.programming_language) out.push(String(m.programming_language));
    }
    return out;
  },
  first: "nem:Nemotron-CC-High-Quality",
};

const CORPORA = [PILE, FINEWEB, NEMOTRON];

// ---------------------------------------------------------------------------
// A courtesy filter for the web-crawled sources only (Pile-CC, OpenWebText2,
// FineWeb, Nemotron's crawl-derived subsets). A random page is otherwise one
// click from porn spam or a slur page in a textbook, where C4 famously dropped
// any page with a word off a bad-words list. A matching page is skipped and
// the skip is reported, never hidden. Curated sources are left alone: movie
// subtitles, IRC logs, court records and old novels have their own vocabulary.
// The words are ROT13 so the list doesn't read as prose in the source; a
// trailing * matches any ending.
const SKIP = new RegExp(
  "\\b(?:" +
    "cbea* kkk afsj uragnv pnztvey* zvys* oybjwbo* phzfubg* ahqr* avttre* avttn* snttbg*"
      .replace(/[a-z]/g, (c) => String.fromCharCode(((c.charCodeAt(0) - 97 + 13) % 26) + 97))
      .split(" ")
      .map((w) => (w.endsWith("*") ? w.slice(0, -1) + "\\w*" : w))
      .join("|") +
    ")\\b",
  "i",
);

// Whitespace-separated words. Han and kana, written without spaces, count a
// character at a time so a Chinese or Japanese sentence isn't one "word".
const CJK = "\\p{sc=Han}\\p{sc=Hiragana}\\p{sc=Katakana}";
const WORDS = new RegExp(`[${CJK}]|(?:(?![${CJK}])\\S)+`, "gu");

function tokenize(text) {
  const starts = [];
  const ends = [];
  for (const m of text.matchAll(WORDS)) {
    starts.push(m.index);
    ends.push(m.index + m[0].length);
  }
  return { starts: Int32Array.from(starts), ends: Int32Array.from(ends) };
}

// How much of a document to set at once: a PG-19 book is 70,000 words, and
// every word is a span the reader can point at.
const FIRST = { words: 1500, chars: 9000 };
const MORE = { words: 4000, chars: 24000 };

// ---------------------------------------------------------------------------
// Formatting.
function fmtInt(n) { return n.toLocaleString("en-US"); }
// Billions in, "18.3T" / "2.16T" / "1.30T" / "693B" / "87.5B" out. Trailing
// zeros stay, so a column of values keeps one precision.
function fmtTokens(b) {
  if (b >= 1000) return (b / 1000).toFixed(b >= 10000 ? 1 : 2) + "T";
  return (b >= 100 ? String(Math.round(b)) : b.toFixed(1)) + "B";
}
function fmtCount(n) {
  if (n >= 1e9) return +(n / 1e9).toFixed(2) + "B";
  if (n >= 1e6) return Math.round(n / 1e6) + "M";
  return fmtInt(n);
}
const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" };
const esc = (s) => s.replace(/[&<>"]/g, (c) => ESC[c]);
const randInt = (n) => Math.floor(Math.random() * n);

function el(tag, cls, parent, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}

// Text with links, from ["plain", ["label", "href"], …].
function rich(parent, parts) {
  for (const p of parts) {
    if (typeof p === "string") parent.append(p);
    else {
      const a = el("a", null, parent, p[0]);
      a.href = p[1];
      a.target = "_blank";
      a.rel = "noopener";
    }
  }
}

function viewerURL(doc) {
  return `${HUB}${doc.repo}/viewer/${encodeURIComponent(doc.config)}/train?row=${doc.idx}`;
}

// ---------------------------------------------------------------------------
// The datasets server.
class FetchError extends Error {}

async function getJSON(url) {
  let res;
  try {
    res = await fetch(url, { credentials: "omit" });
  } catch (e) {
    throw Object.assign(new FetchError("network"), { network: true });
  }
  if (res.status === 429) {
    const s = parseInt(res.headers.get("Retry-After"), 10);
    throw Object.assign(new FetchError("rate"), { retry: s > 0 ? Math.min(s, 600) : 60 });
  }
  if (!res.ok) throw Object.assign(new FetchError("HTTP " + res.status), { status: res.status });
  return res.json();
}

let pileMirrorGone = false;

async function fetchBatch(src, seg) {
  // A year of FineWeb picks one of its crawls per batch, weighted by pages,
  // so every page of that year is equally likely.
  let pick = seg;
  if (!pick && src.segments) {
    let r = Math.random() * sum(src.segments, (s) => s.rows);
    pick = src.segments.find((s) => (r -= s.rows) < 0) || src.segments[src.segments.length - 1];
  }
  const config = (pick || src).config;
  const rows = (pick || src).rows;
  const length = Math.min(src.batch, rows);
  let data, repo = src.repo, cfg = config;

  if (src.pile && pileMirrorGone) ({ data, repo, cfg } = await pileFallback(src, length));
  else {
    try {
      const q = new URLSearchParams({ dataset: src.repo, config, split: "train", offset: randInt(rows - length + 1), length });
      data = await getJSON(`${API}/rows?${q}`);
    } catch (e) {
      if (!(src.pile && (e.status === 401 || e.status === 404))) throw e;
      pileMirrorGone = true;
      ({ data, repo, cfg } = await pileFallback(src, length));
    }
  }

  let skipped = 0;
  const docs = [];
  for (const r of data.rows || []) {
    const text = r.row && typeof r.row.text === "string" ? r.row.text : "";
    if (src.web && SKIP.test(text)) { skipped++; continue; }
    docs.push({
      src, seg: pick, text, row: r.row, idx: r.row_idx, repo, config: cfg,
      truncated: Array.isArray(r.truncated_cells) && r.truncated_cells.length > 0,
    });
  }
  return { docs, skipped };
}

async function pileFallback(src, length) {
  if (!src.fallback) throw Object.assign(new FetchError("gone"), { gone: true });
  const total = src.fallbackRows;
  const q = new URLSearchParams({
    dataset: PILE_FALLBACK, config: "default", split: "train",
    where: `"meta"."pile_set_name"='${src.fallback}'`,
    offset: total ? randInt(Math.max(1, total - length + 1)) : 0,
    length,
  });
  const data = await getJSON(`${API}/filter?${q}`);
  src.fallbackRows = data.num_rows_total || 0;
  return { data, repo: PILE_FALLBACK, cfg: "default" };
}

// ---------------------------------------------------------------------------
function mount(root) {
  if (root.dataset.dsx) return;
  root.dataset.dsx = "on";
  root.textContent = "";

  el("div", "dsx-cap", root, "pretraining data · three open corpora · real documents, fetched from Hugging Face as you click");
  const tabs = el("div", "dsx-tabs", root);
  tabs.setAttribute("role", "tablist");
  tabs.setAttribute("aria-label", "corpus");

  // The corpus's headline spans both columns above them and its sources span
  // them below, leaving the narrow column to the mix itself.
  const sumLine = el("div", "dsx-sum", root);
  const main = el("div", "dsx-main", root);
  const side = el("div", "dsx-side", main);
  const unit = el("div", "dsx-unit", side);
  const list = el("div", "dsx-list", side);
  const about = el("div", "dsx-about", side);

  const pane = el("div", "dsx-doc", main);
  const meta = el("div", "dsx-meta", pane);
  const metaL = el("span", "dsx-meta-l", meta);
  const metaR = el("a", "dsx-meta-r", meta);
  metaR.target = "_blank";
  metaR.rel = "noopener";
  metaR.title = "open this row in the Hugging Face dataset viewer";
  const scroll = el("div", "dsx-scroll", pane);
  const text = el("div", "dsx-text", scroll);
  text.tabIndex = 0;
  text.setAttribute("aria-label", "document text: point at a word, or use the arrow keys, to split it into an input x and an output y");
  const more = el("button", "dsx-more", scroll);
  more.type = "button";
  more.hidden = true;
  const xy = el("div", "dsx-xy", pane);
  const foot = el("div", "dsx-foot", pane);
  const next = el("button", "dsx-next", foot, "another document ↻");
  next.type = "button";
  const status = el("span", "dsx-status", foot);
  status.setAttribute("aria-live", "polite");
  const credit = el("div", "dsx-credit", root);

  const spans = text.getElementsByClassName("w"); // live, in document order: spans[i] is word i
  const state = new Map(CORPORA.map((c) => [c, { pick: null, doc: null }]));
  const pools = new Map(); // pick id -> documents fetched but not yet shown
  const skips = new Map(); // pick id -> pages the filter skipped, still to report
  const inflight = new Map(); // pick id -> pending fetch
  const byId = new Map();
  for (const c of CORPORA) for (const g of c.groups) for (const s of g.sources) byId.set(s.id, s);

  let corpus = null; // the tab on show
  let doc = null; // the document on show
  let cut = -1; // word the document is cut at, -1 for none
  let pinned = false; // a click (or a key) holds the cut where the pointer left it
  let seq = 0; // newest request wins; a slower, older one only fills its pool
  let cooldownUntil = 0;
  let cooldownTimer = 0;
  let started = false; // nothing is fetched before the figure first scrolls into view
  let rows = []; // the list's row buttons, for arrow keys

  // --- tabs ---------------------------------------------------------------
  const tabButtons = CORPORA.map((c, i) => {
    const b = el("button", "dsx-tab", tabs);
    b.type = "button";
    b.setAttribute("role", "tab");
    el("b", null, b, c.tab);
    el("span", null, b, c.year);
    b.addEventListener("click", () => selectCorpus(c));
    b.addEventListener("keydown", (e) => {
      const j = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: CORPORA.length - 1 }[e.key];
      if (j === undefined) return;
      e.preventDefault();
      const k = (j + CORPORA.length) % CORPORA.length;
      selectCorpus(CORPORA[k]);
      tabButtons[k].focus();
    });
    return b;
  });

  // Any navigation outdates a load still in flight: it may finish (and fill
  // its pool) but must not draw over what the reader moved to.
  function settle() {
    seq++;
    busy(false);
    setStatus("");
  }

  function selectCorpus(c) {
    if (c === corpus) return;
    settle();
    corpus = c;
    tabButtons.forEach((b, i) => {
      const on = CORPORA[i] === c;
      b.setAttribute("aria-selected", String(on));
      b.tabIndex = on ? 0 : -1;
    });
    drawSide(c);
    const st = state.get(c);
    if (!st.pick) st.pick = { src: byId.get(c.first), seg: null };
    markPick();
    showAbout();
    if (st.doc) showDoc(st.doc);
    else if (st.pick.src.withheld) showWithheld(st.pick.src);
    else if (started) loadNext();
    else waiting(st.pick);
  }

  // --- the mix ------------------------------------------------------------
  function drawSide(c) {
    sumLine.textContent = "";
    el("b", "dsx-big", sumLine, c.big);
    el("span", "dsx-facts", sumLine, c.facts);
    unit.textContent = c.unit;
    if (c.key) {
      unit.append(" · ");
      el("i", "dsx-key", unit).setAttribute("aria-hidden", "true");
      unit.append(" as crawled ");
      el("i", "dsx-key llm", unit).setAttribute("aria-hidden", "true");
      unit.append(" written or rewritten by an LLM");
    }
    credit.textContent = "";
    rich(credit, c.credit);

    list.textContent = "";
    rows = [];
    const all = c.groups.flatMap((g) => g.sources);
    const max = Math.max(...all.map((s) => s.value));
    // Names are set in the mono font, so the longest one in characters is the
    // column's width in ch: four for FineWeb's years, 21 for Nemotron's subsets.
    list.style.setProperty("--dsx-name-w", Math.max(...all.map((s) => s.name.length)) + "ch");
    for (const g of c.groups) {
      if (g.name) {
        const h = el("div", "dsx-group", list);
        el("span", null, h, g.name);
        el("span", null, h, g.label);
      }
      for (const s of g.sources) {
        const b = el("button", "dsx-row" + (s.llm ? " llm" : "") + (s.withheld ? " withheld" : ""), list);
        b.type = "button";
        b._src = s;
        el("span", "dsx-name", b, s.name);
        const bar = el("span", "dsx-bar", b);
        bar.setAttribute("aria-hidden", "true");
        const fill = el("span", "dsx-fill", bar);
        fill.style.width = Math.max(0.6, (100 * s.value) / max) + "%";
        for (const seg of s.segments || [s]) {
          const p = el("span", "dsx-seg", fill);
          p.style.flexGrow = String(seg.value);
          if (s.segments) p._seg = seg;
        }
        el("span", "dsx-val", b, s.label);
        b.setAttribute("aria-label", `${s.name}, ${s.label}${s.llm ? ", written or rewritten by an LLM" : ""}${s.withheld ? ", not shown" : ""}`);
        rows.push(b);
      }
    }
  }

  // On a segmented bar the block under the pointer is found by x alone, so a
  // crawl can be hit anywhere in its column of the row, not only on its bar.
  function segAt(row, x) {
    if (!row._src.segments) return null;
    for (const p of row.querySelectorAll(".dsx-seg")) {
      const r = p.getBoundingClientRect();
      if (x >= r.left - 1 && x <= r.right + 1) return p._seg;
    }
    return null;
  }

  let hover = null; // {src, seg} under the pointer or focus, for the about line
  list.addEventListener("pointermove", (e) => {
    const row = e.target.closest(".dsx-row");
    const h = row ? { src: row._src, seg: segAt(row, e.clientX) } : null;
    if (h?.src !== hover?.src || h?.seg !== hover?.seg) {
      hover = h;
      showAbout();
      for (const p of list.querySelectorAll(".dsx-seg.hover")) p.classList.remove("hover");
      if (h?.seg) [...row.querySelectorAll(".dsx-seg")].find((p) => p._seg === h.seg)?.classList.add("hover");
    }
  });
  list.addEventListener("pointerleave", () => {
    hover = null;
    for (const p of list.querySelectorAll(".dsx-seg.hover")) p.classList.remove("hover");
    showAbout();
  });
  list.addEventListener("focusin", (e) => {
    const row = e.target.closest(".dsx-row");
    if (row) { hover = { src: row._src, seg: null }; showAbout(); }
  });
  list.addEventListener("focusout", () => { hover = null; showAbout(); });
  list.addEventListener("click", (e) => {
    const row = e.target.closest(".dsx-row");
    if (!row) return;
    // A keyboard "click" has no position worth reading; it picks the year.
    pick(row._src, e.detail ? segAt(row, e.clientX) : null);
  });
  list.addEventListener("keydown", (e) => {
    const i = rows.indexOf(e.target);
    if (i < 0) return;
    const j = { ArrowDown: i + 1, ArrowUp: i - 1, Home: 0, End: rows.length - 1 }[e.key];
    if (j === undefined || j < 0 || j >= rows.length) return;
    e.preventDefault();
    rows[j].focus();
  });

  function showAbout() {
    const p = hover || state.get(corpus).pick;
    about.textContent = p ? (p.seg || p.src).about : "";
  }

  function markPick() {
    const { src, seg } = state.get(corpus).pick;
    for (const b of rows) {
      const on = b._src === src;
      b.setAttribute("aria-pressed", String(on));
      for (const p of b.querySelectorAll(".dsx-seg")) p.classList.toggle("on", on && !!seg && p._seg === seg);
    }
  }

  function pick(src, seg) {
    const st = state.get(corpus);
    const same = st.pick && st.pick.src === src && st.pick.seg === seg;
    if (same && st.doc) return;
    settle();
    st.pick = { src, seg };
    markPick();
    showAbout();
    if (src.withheld) { st.doc = null; showWithheld(src); return; }
    loadNext();
  }

  // --- fetching -----------------------------------------------------------
  function keyOf(p) { return (p.seg || p.src).id; }

  function fill(p) {
    const key = keyOf(p);
    if (inflight.has(key)) return inflight.get(key);
    const job = fetchBatch(p.src, p.seg)
      .then(({ docs, skipped }) => {
        for (const d of docs) d.key = key;
        if (!pools.has(key)) pools.set(key, []);
        pools.get(key).push(...docs);
        if (skipped) skips.set(key, (skips.get(key) || 0) + skipped);
      })
      .finally(() => inflight.delete(key));
    inflight.set(key, job);
    return job;
  }

  async function loadNext() {
    started = true;
    const st = state.get(corpus);
    const p = st.pick;
    if (p.src.withheld) return;
    const key = keyOf(p);
    const my = ++seq;
    // Two tries: a batch can come back empty if every page in it was skipped.
    for (let attempt = 0; !pools.get(key)?.length && attempt < 2; attempt++) {
      if (Date.now() < cooldownUntil) { if (!doc || doc.key !== key) waiting(p); rateLimited(); return; }
      busy(true);
      try {
        await fill(p);
      } catch (e) {
        if (my === seq) { busy(false); failed(e, p); }
        return;
      }
      if (my !== seq) return;
    }
    busy(false);
    const pool = pools.get(key);
    if (!pool?.length) { setStatus("every page fetched was skipped by the filter: try again"); return; }
    const d = pool.shift();
    st.doc = d;
    showDoc(d);
    const n = skips.get(key) || 0;
    skips.delete(key);
    setStatus(n ? `skipped ${n} page${n > 1 ? "s" : ""} caught by the explicit-word filter` : "");
    // Short documents come in batches, so refill in the background and the
    // next click is instant. Long ones aren't worth fetching unasked.
    if (!pool.length && p.src.batch > 1 && Date.now() >= cooldownUntil) fill(p).catch(() => {});
  }

  function busy(on) {
    pane.classList.toggle("loading", on);
    next.disabled = on;
    if (on) setStatus("loading…");
  }

  function setStatus(msg, link) {
    status.textContent = msg;
    if (link) {
      status.append(" ");
      rich(status, [link]);
    }
  }

  function rateLimited() {
    const s = Math.max(1, Math.ceil((cooldownUntil - Date.now()) / 1000));
    setStatus(`Hugging Face is rate-limiting this network: try again in ${s} s`);
    next.disabled = true;
    clearTimeout(cooldownTimer);
    cooldownTimer = setTimeout(() => { next.disabled = false; setStatus(""); }, s * 1000);
  }

  // A failed "another document" keeps the one on show; a failed first look at
  // a new source clears the stage rather than leave another source's page
  // under its name.
  function failed(e, p) {
    if (!doc || doc.key !== keyOf(p)) waiting(p, true);
    if (e.retry) {
      cooldownUntil = Date.now() + e.retry * 1000;
      rateLimited();
      return;
    }
    const where = p.seg ? p.seg.config : p.src.config;
    const link = where ? ["open it in the Hugging Face viewer ↗", `${HUB}${p.src.repo}/viewer/${encodeURIComponent(where)}/train`] : null;
    if (e.gone) setStatus("this source's mirror is no longer on Hugging Face");
    else if (e.network) setStatus("couldn't reach Hugging Face:", link);
    else setStatus(`Hugging Face answered ${e.message}:`, link);
  }

  // --- the document -------------------------------------------------------
  function clearDoc() {
    doc = null;
    cut = -1;
    pinned = false;
    text.classList.remove("cut");
    text.textContent = "";
    more.hidden = true;
    scroll.scrollTop = 0;
  }

  function waiting(p, failedToo) {
    clearDoc();
    metaL.textContent = (p.seg || p.src).name;
    metaR.hidden = true;
    el("span", "dsx-placeholder", text, failedToo ? "no document" : "a random document loads here");
    xy.textContent = "";
  }

  function showWithheld(src) {
    clearDoc();
    metaL.textContent = src.name;
    metaR.hidden = true;
    el("span", "dsx-placeholder", text, src.about);
    xy.textContent = "";
    next.disabled = true;
    setStatus("");
  }

  function showDoc(d) {
    clearDoc();
    doc = d;
    if (!d.tok) d.tok = tokenize(d.text);
    d.shown = 0;
    const n = d.tok.starts.length;
    const bits = [(d.seg || d.src).name, ...corpus.meta(d.row), fmtInt(n) + " words"];
    const url = corpus.url ? corpus.url(d.row) : "";
    if (url) bits.push(url);
    if (d.truncated) bits.push("cut short by the server");
    metaL.textContent = bits.join(" · ");
    metaL.title = metaL.textContent;
    metaR.hidden = false;
    metaR.href = viewerURL(d);
    metaR.textContent = `row ${fmtInt(d.idx)} ↗`;
    next.disabled = Date.now() < cooldownUntil;
    if (!n) el("span", "dsx-placeholder", text, "(an empty document)");
    else render(FIRST);
    idle();
  }

  function render(budget) {
    const { text: t, tok } = doc;
    const n = tok.starts.length;
    const from = doc.shown;
    const limit = (from ? tok.ends[from - 1] : 0) + budget.chars;
    let to = from + 1; // always at least one word, however long
    while (to < n && to - from < budget.words && tok.ends[to] <= limit) to++;
    let pos = from ? tok.ends[from - 1] : 0;
    let html = "";
    for (let i = from; i < to; i++) {
      const s = tok.starts[i];
      if (s > pos) html += esc(t.slice(pos, s));
      html += '<span class="w">' + esc(t.slice(s, tok.ends[i])) + "</span>";
      pos = tok.ends[i];
    }
    if (to === n) html += esc(t.slice(pos));
    text.insertAdjacentHTML("beforeend", html);
    doc.shown = to;
    more.hidden = to >= n;
    if (to < n) more.textContent = `show more · ${fmtInt(t.length - tok.ends[to - 1])} characters to go`;
  }
  more.addEventListener("click", () => render(MORE));

  // --- the cut: (x, y) ----------------------------------------------------
  function setCut(i) {
    if (i === cut) return;
    if (cut >= 0 && spans[cut]) spans[cut].classList.remove("on");
    cut = i;
    spans[i].classList.add("on");
    text.classList.add("cut");
    readout(i);
  }

  function uncut() {
    if (cut >= 0 && spans[cut]) spans[cut].classList.remove("on");
    cut = -1;
    pinned = false;
    text.classList.remove("cut");
    idle();
  }

  function sup(parent, k) { el("sup", null, parent, "(" + fmtInt(k) + ")"); }

  // (x⁽ⁱ⁾, y⁽ⁱ⁾) = ("…the words before", "word"), in the dataset's notation.
  function readout(i) {
    const { text: t, tok } = doc;
    const n = tok.starts.length;
    const from = Math.max(0, i - 12);
    let x = t.slice(tok.starts[from], tok.starts[i]).replace(/\s+/g, " ").trim();
    let clipped = from > 0;
    if (x.length > 60) { x = x.slice(x.length - 60).replace(/^\S*\s/, ""); clipped = true; }
    if (clipped) x = "…" + x;
    let y = t.slice(tok.starts[i], tok.ends[i]);
    if (y.length > 30) y = y.slice(0, 29) + "…";
    xy.textContent = "";
    const pair = el("span", "dsx-pair", xy);
    pair.append("(");
    el("i", null, pair, "x");
    sup(pair, i + 1);
    pair.append(", ");
    el("i", null, pair, "y");
    sup(pair, i + 1);
    pair.append(") = (");
    el("q", "dsx-qx", pair, x);
    pair.append(", ");
    el("q", "dsx-qy", pair, y);
    pair.append(")");
    el("span", "dsx-count", xy, `pair ${fmtInt(i + 1)} of ${fmtInt(n)}`);
  }

  function idle() {
    xy.textContent = "";
    if (!doc) return;
    const hint = el("span", "dsx-pair dsx-hint", xy);
    hint.append("point at a word: (");
    el("i", null, hint, "x");
    hint.append(", ");
    el("i", null, hint, "y");
    hint.append(") = (the text before it, the word)");
    const n = doc.tok.starts.length;
    el("span", "dsx-count", xy, `${fmtInt(n)} pair${n === 1 ? "" : "s"}`);
  }

  const wordAt = (e) => {
    const w = e.target.closest && e.target.closest(".w");
    return w && text.contains(w) ? Array.prototype.indexOf.call(spans, w) : -1;
  };
  // indexOf over the live collection is linear, but only runs when the
  // pointer crosses into another word, against at most a few thousand spans.
  text.addEventListener("pointerover", (e) => {
    if (pinned || !doc) return;
    const i = wordAt(e);
    if (i >= 0) setCut(i);
  });
  text.addEventListener("pointerleave", () => { if (!pinned && cut >= 0) uncut(); });
  text.addEventListener("click", (e) => {
    const i = wordAt(e);
    if (i < 0) return;
    if (pinned && i === cut) { uncut(); return; }
    pinned = true;
    setCut(i);
  });
  text.addEventListener("keydown", (e) => {
    if (!doc || !doc.shown) return;
    const last = doc.shown - 1;
    let i;
    switch (e.key) {
      case "ArrowRight": i = cut < 0 ? 0 : Math.min(last, cut + 1); break;
      case "ArrowLeft": i = cut < 0 ? 0 : Math.max(0, cut - 1); break;
      case "Home": i = 0; break;
      case "End": i = last; break;
      case "Escape": if (cut >= 0) { e.preventDefault(); uncut(); } return;
      default: return;
    }
    e.preventDefault();
    pinned = true;
    setCut(i);
    spans[i].scrollIntoView({ block: "nearest", inline: "nearest" });
  });

  next.addEventListener("click", loadNext);

  // mdBook turns the left and right arrows into "previous / next chapter"
  // anywhere on the page; inside the figure they belong to the figure.
  root.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") e.stopPropagation();
  });

  selectCorpus(PILE);

  // The first document is fetched when the figure comes near the screen, so a
  // reader who never scrolls this far costs Hugging Face nothing.
  const start = () => { if (!started && !doc && !state.get(corpus).pick.src.withheld) loadNext(); };
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) { io.disconnect(); start(); }
    }, { rootMargin: "300px 0px" });
    io.observe(root);
  } else start();
}

document.querySelectorAll(".dsx").forEach(mount);
