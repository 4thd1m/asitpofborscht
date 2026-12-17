#!/usr/bin/env python3
"""inlay-hints.py: bake Pyrefly's inlay hints into notebooks for mdbook-nb.

The editor shows `vocab: list[str]`, `probs: Tensor`, `torch.randn(size=d)`;
this puts the same hints on the book's In[] cells. Pyrefly can't run at book
build time (the Netlify image has no Python environment, let alone torch), so,
like a notebook's outputs, the hints are computed here, on a machine that has
the notebook's environment, and committed with the notebook.

    python3 preprocessors/inlay-hints.py ../models/foo.ipynb [more.ipynb ...]
    python3 preprocessors/inlay-hints.py --dry-run ../models/foo.ipynb
    python3 preprocessors/inlay-hints.py    # every notebook under ../models

The pre-commit hook (.githooks/pre-commit) runs it on each staged notebook,
after retheme-figures.py, so committed notebooks carry current hints; run it by
hand to preview hints for uncommitted edits.

For each notebook it starts `pyrefly lsp`, opens the notebook's code cells,
concatenated in order, as one in-memory document (so a cell sees the names the
cells above it defined, as it does when the notebook runs), and asks for
`textDocument/inlayHint`. The hints are split back out per cell and stored in
the cell's metadata:

    "metadata": {"inlay": {"src": "<hash of the cell's source>",
                           "hints": [[line, col, ": Tensor"], ...]}}

`line` is 0-based within the cell; `col` is in UTF-16 code units (LSP's default
position encoding), which is what the JS that places the hints indexes by.
mdbook-nb drops a cell's hints, with a warning, once its source no longer
matches `src`: rerun this after editing a notebook's code, as you re-execute it.

Pyrefly is found as --pyrefly, then $PYREFLY, then `pyrefly` on PATH, then the
binary bundled with the newest Pyrefly VS Code extension. The interpreter whose
site-packages resolve imports like `torch` is --python, else the nearest
`.venv/bin/python` above the notebook. The hints are those VS Code shows with
`python.analysis.inlayHints` set to variable types, function return types and
`callArgumentNames: "all"`; `--args partial` keeps argument names only where
the argument is a literal, `--args off` drops them.

Rendering: mdbook-nb emits the hints as `data-inlay` on the In[] box; the inlay
pass in theme/js/custom.js places them; `.nb-inlay` in custom.css styles them.
"""
import argparse
import glob
import hashlib
import json
import os
import pathlib
import queue
import shutil
import subprocess
import sys
import threading

TIMEOUT = 120  # seconds to wait on any one LSP response (first one indexes torch)


def src_hash(code):
    """Fingerprint of a cell's source. mdbook-nb computes the same thing (its
    `_src_hash`) to spot hints left stale by an edit: keep the two in step."""
    return hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]


def find_pyrefly(arg):
    for cand in (arg, os.environ.get("PYREFLY"), shutil.which("pyrefly")):
        if cand:
            # Absolute, since pyrefly is started in the notebook's directory: a
            # relative path with a slash would be looked up from there.
            return os.path.abspath(cand) if os.sep in cand else cand
    exts = glob.glob(os.path.expanduser("~/.vscode*/extensions/meta.pyrefly-*/bin/pyrefly"))
    if exts:
        return max(exts, key=os.path.getmtime)
    sys.exit("inlay-hints: no pyrefly found; pass --pyrefly or set $PYREFLY")


def find_notebooks(root):
    """Every notebook under `root`, as retheme-figures.py finds them."""
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d != ".venv" and "checkpoint" not in d]
        for fn in files:
            if fn.endswith(".ipynb"):
                yield os.path.join(dirpath, fn)


def find_venv_python(start):
    """Nearest `.venv/bin/python` at or above `start` -> (python, project dir)."""
    d = pathlib.Path(start).resolve()
    for p in (d, *d.parents):
        py = p / ".venv" / "bin" / "python"
        if py.exists():
            return str(py), p
    return None, d


class Lsp:
    """Just enough of an LSP client to ask one server for inlay hints."""

    def __init__(self, pyrefly, root, python, args_mode):
        env = dict(os.environ)
        # An activated venv would otherwise win over the interpreter we name.
        if python:
            env.pop("VIRTUAL_ENV", None)
        self.settings = {"analysis": {"inlayHints": {
            "variableTypes": True, "functionReturnTypes": True,
            "callArgumentNames": args_mode}}}
        if python:
            self.settings["pythonPath"] = python
        try:
            self.proc = subprocess.Popen([pyrefly, "lsp"], cwd=root, env=env,
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL)
        except OSError as e:
            sys.exit("inlay-hints: cannot start %s: %s" % (pyrefly, e.strerror))
        self.inbox = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self.next_id = 0
        self.request("initialize", {
            "processId": os.getpid(),
            "rootUri": pathlib.Path(root).as_uri(),
            "workspaceFolders": [{"uri": pathlib.Path(root).as_uri(), "name": "nb"}],
            "capabilities": {"workspace": {"configuration": True},
                             "textDocument": {"inlayHint": {}}},
        })
        self.notify("initialized", {})

    def _read(self):
        out = self.proc.stdout
        while True:
            length = None
            while True:
                line = out.readline()
                if not line:
                    self.inbox.put(None)
                    return
                line = line.strip()
                if not line:
                    break
                k, _, v = line.decode().partition(":")
                if k.lower() == "content-length":
                    length = int(v)
            self.inbox.put(json.loads(out.read(length)))

    def _send(self, msg):
        body = json.dumps(msg).encode()
        self.proc.stdin.write(b"Content-Length: %d\r\n\r\n%s" % (len(body), body))
        self.proc.stdin.flush()

    def notify(self, method, params):
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def request(self, method, params):
        self.next_id += 1
        rid = self.next_id
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        while True:
            try:
                msg = self.inbox.get(timeout=TIMEOUT)
            except queue.Empty:
                sys.exit("inlay-hints: pyrefly gave no answer to %s in %ds" % (method, TIMEOUT))
            if msg is None:
                sys.exit("inlay-hints: pyrefly exited during %s" % method)
            if "method" in msg and "id" in msg:  # the server asking us something
                result = None
                if msg["method"] == "workspace/configuration":
                    result = [self.settings for _ in msg["params"]["items"]]
                self._send({"jsonrpc": "2.0", "id": msg["id"], "result": result})
            elif msg.get("id") == rid:
                if "error" in msg:
                    sys.exit("inlay-hints: %s failed: %s" % (method, msg["error"]))
                return msg.get("result")

    def close(self):
        try:
            self.request("shutdown", None)
            self.notify("exit", None)
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


def as_python(code):
    """A cell's source with IPython-only syntax blanked out, line for line, so
    hint positions still line up with the source the book shows."""
    lines = code.split("\n")
    first = lines[0].lstrip()
    if first.startswith("%%") and first.split()[0] not in ("%%time", "%%timeit", "%%capture"):
        return "\n" * (len(lines) - 1)  # a cell magic whose body isn't Python
    return "\n".join("" if l.lstrip().startswith(("%", "!")) else l for l in lines)


def label_of(hint):
    lab = hint["label"]
    return lab if isinstance(lab, str) else "".join(part["value"] for part in lab)


def hints_for(lsp, path, cells):
    """One LSP round trip for a notebook -> per-cell [[line, col, label], ...]."""
    doc, starts = [], []
    line = 0
    for cell in cells:
        starts.append(line)
        text = as_python(cell["code"])
        if not text.endswith("\n"):
            text += "\n"
        doc.append(text)
        line += text.count("\n")
    # Never written to disk: the name only places the document beside the
    # notebook, so Pyrefly resolves its imports and config from there.
    uri = path.with_name("_%s.inlay.py" % path.stem).as_uri()
    lsp.notify("textDocument/didOpen", {"textDocument": {
        "uri": uri, "languageId": "python", "version": 1, "text": "".join(doc)}})
    result = lsp.request("textDocument/inlayHint", {
        "textDocument": {"uri": uri},
        "range": {"start": {"line": 0, "character": 0}, "end": {"line": line + 1, "character": 0}}}) or []
    lsp.notify("textDocument/didClose", {"textDocument": {"uri": uri}})

    per_cell = [[] for _ in cells]
    for h in result:
        ln, col = h["position"]["line"], h["position"]["character"]
        i = max(j for j, s in enumerate(starts) if s <= ln)
        per_cell[i].append([ln - starts[i], col, label_of(h)])
    for hs in per_cell:
        hs.sort(key=lambda h: (h[0], h[1]))
    return per_cell


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("notebooks", nargs="*", help="default: every notebook under ../models")
    ap.add_argument("--pyrefly", help="pyrefly binary")
    ap.add_argument("--python", help="interpreter whose packages resolve imports")
    ap.add_argument("--args", default="all", choices=("all", "partial", "off"),
                    help="argument-name hints at call sites (default: all)")
    ap.add_argument("--dry-run", action="store_true", help="print hints, write nothing")
    opts = ap.parse_args()
    pyrefly = find_pyrefly(opts.pyrefly)
    notebooks = opts.notebooks or sorted(find_notebooks(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "models")))

    # One server per (interpreter, project): notebooks beside the same .venv share it.
    groups = {}
    for nb in notebooks:
        path = pathlib.Path(nb).resolve()
        if opts.python:
            python, root = os.path.abspath(opts.python), path.parent
        else:
            python, root = find_venv_python(path.parent)
        groups.setdefault((python, str(root)), []).append(path)

    for (python, root), paths in groups.items():
        print("inlay-hints: %s lsp, python %s" % (pyrefly, python or "(pyrefly's default)"))
        lsp = Lsp(pyrefly, root, python, opts.args)
        try:
            for path in paths:
                try:
                    raw = path.read_text(encoding="utf-8")
                    nb = json.loads(raw, strict=False)
                except (OSError, ValueError) as e:  # keep going across notebooks
                    sys.stderr.write("  ! %s: %s\n" % (path, e))
                    continue
                cells = []
                for cell in nb.get("cells", []):
                    if cell.get("cell_type") == "code":
                        src = cell.get("source", "")
                        cells.append({"cell": cell, "code": "".join(src) if isinstance(src, list) else src})
                per_cell = hints_for(lsp, path, cells)

                for c, hs in zip(cells, per_cell):
                    meta = c["cell"].setdefault("metadata", {})
                    if hs:
                        meta["inlay"] = {"src": src_hash(c["code"]), "hints": hs}
                    else:
                        meta.pop("inlay", None)
                    if opts.dry_run:
                        for ln, col, lab in hs:
                            print("  %s cell %s %d:%d %s" % (path.name, c["cell"].get("id", "?"), ln + 1, col, lab))

                total = sum(map(len, per_cell))
                # nbformat's own layout, so an unchanged notebook stays byte-identical.
                out = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
                if opts.dry_run:
                    print("%s: %d hints (dry run, not written)" % (path, total))
                elif out != raw:
                    path.write_text(out, encoding="utf-8")
                    print("%s: %d hints written" % (path, total))
                else:
                    print("%s: %d hints, unchanged" % (path, total))
        finally:
            lsp.close()


if __name__ == "__main__":
    main()
