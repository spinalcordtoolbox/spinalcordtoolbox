#!/usr/bin/env python3
"""
Compare the SCT course commands in `batch_single_subject.sh` against its copies.

The script at `--sct-ref` is the source of truth. It is compared against:

    tutorial_data  `single_subject/batch_single_subject.sh` in sct_tutorial_data (byte check, then commands)
    tutorials      code blocks of the web tutorials at the same SCT ref
    slides         monospace text boxes of the course deck (`.pptx` export of a link-viewable Google Slides deck)

A command is a line starting with `sct_*` (with a flag and a file/folder argument), `cd`, or `fsleyes` (opening a
`.nii` file). `cd` commands are compared by their target folder. A line commented out with a single `#` holds an
optional command; `##` is a plain comment. On the slides, commands are optional on a red-dot slide, or on a slide or
box that says "try this at home".

Optional commands may differ in one direction only:
- The tutorials show alternatives as ordinary code blocks, so an optional script command may be required there.
- The script runs the "try this at home" commands it can, so a red-dot slide's command may be required in the
  script, but a command commented out in the script must be on a red-dot slide.

The slides show each step once, so a step that the script repeats matches a single slide.

Accepted differences are listed in `compare_commands_allowlist.yml`. The report has a summary per copy, then the
unreconciled differences as diffs (`-` script, `+` copy). It is coloured in a terminal, and markdown otherwise. The
exit code is 1 if anything is left to review, an accepted difference has expired, or the slides couldn't be read.

Example:

    python .github/workflows/scripts/compare_commands.py --sct-ref master --tutorial-data-ref master \\
        --tutorial-data-dir ~/repos/sct_tutorial_data
"""

import argparse
import dataclasses
import datetime
import difflib
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
DEFAULT_ALLOWLIST = HERE / "compare_commands_allowlist.yml"
DEFAULT_DECK_URL = "https://docs.google.com/presentation/d/1QOtSp75yDt19VFF4k3vksUA28yUMWqfkcBnsnMuNkek"
DECKS_URL, DEFAULT_DECK_ID = DEFAULT_DECK_URL.rsplit("/", 1)
TUTORIAL_DATA_REPO = "spinalcordtoolbox/sct_tutorial_data"
SCRIPT_PATH = "batch_single_subject.sh"
TUTORIAL_DATA_SCRIPT_PATH = "single_subject/batch_single_subject.sh"
TUTORIALS_DIR = "documentation/source/user_section/tutorials"


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Cmd:
    text: str           # normalized command (comment marker removed)
    optional: bool      # commented with a single `#`, or on a "try this at home" slide
    loc: str            # `path:line` or `slide N`
    pos: float = 0.0    # relative position in its source (0..1), used to break ties when pairing

    @property
    def key(self):
        """What is compared: the command itself, except `cd`, which is compared by its target folder."""
        if self.text.startswith("cd ") or self.text == "cd":
            target = self.text[3:].strip().strip("\"'").rstrip("/")
            return f"cd {target.rsplit('/', 1)[-1] if target not in ('', '..', '~') else target}"
        return self.text


_ASCII = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", " ": " ", "–": "-",
                        "—": "-", "‑": "-", "−": "-", "​": "", " ": " ", " ": " "})
_CMD_RE = re.compile(r"^(sct_[A-Za-z0-9_]+|cd|fsleyes)(?=\s|$)")
_PLACEHOLDER_RE = re.compile(r"<[A-Z][A-Z0-9_]*>")  # e.g. <IMAGE>
_NO_INPUT_FLAGS = {"-h", "-help", "--help", "-install", "-install-task", "-list-tasks", "-task-details", "-list"}
_TRY_AT_HOME_RE = re.compile(r"\btry (this )?at home\b", re.IGNORECASE)


def normalize(text):
    """Collapse whitespace and replace typographic characters (smart quotes, dashes) with ASCII."""
    return re.sub(r"\s+", " ", text.translate(_ASCII)).strip()


def is_command(text):
    """Whether a normalized line is a command, rather than prose, a slide title or a placeholder example."""
    m = _CMD_RE.match(text)
    if not m or _PLACEHOLDER_RE.search(text):
        return False
    head, args = m.group(1), text[m.end():].split()
    if head == "cd":
        return len(args) <= 1  # `cd ..`, but not prose such as "cd into the folder"
    if head == "fsleyes":
        return any(re.search(r"\.nii(\.gz)?$", a) for a in args)
    # A flag, plus a file/folder argument (or a no-input action like `-h`). This excludes prose and slide titles
    # such as `sct_deepseg spinalcord` or `sct_image -stitch`.
    return any(a.startswith("-") for a in args) and \
        (head == "sct_download_data" or any(re.search(r"[./~$]", a) or a in _NO_INPUT_FLAGS for a in args))


def parse_line(text):
    """Return `(command, optional)` for a joined line, or None. `# cmd` is optional; `## cmd` is a comment."""
    text = normalize(text)
    optional = text.startswith("#")
    if optional:
        if text.startswith("##"):
            return None
        text = text[1:].strip()
    return (text, optional) if is_command(text) else None


def join_continuations(numbered_lines):
    """Join backslash-continued lines. Yields `(first_line_number, joined_text)`.

    One leading `#` is stripped from continuation lines, so that a commented-out command spread over several lines
    is joined like an active one.
    """
    buf, start = None, 0
    for n, raw in numbered_lines:
        line = raw.rstrip()
        if buf is None:
            start, part = n, line
        else:
            part = re.sub(r"^\s*#\s?", "", line)
        if line.endswith("\\"):
            buf = (buf or "") + part[:-1] + " "
            continue
        yield start, (buf or "") + part
        buf = None
    if buf is not None:
        yield start, buf


def with_positions(cmds):
    for i, c in enumerate(cmds):
        c.pos = i / max(len(cmds) - 1, 1)
    return cmds


def read_bash(text, path):
    cmds = []
    for n, line in join_continuations(enumerate(text.splitlines(), 1)):
        parsed = parse_line(line)
        if parsed:
            cmds.append(Cmd(parsed[0], parsed[1], f"{path}:{n}"))
    return with_positions(cmds)


# Matches the opening of a code block directive (language is optional).
# Group 1 captures the leading whitespace (directive's own indentation level).
_CODE_BLOCK_RE = re.compile(r'^(\s*)\.\.\s+code(?:-block)?::(?:\s+\S+)?\s*$')


def extract_code_block_lines(content):
    """Yield the lines of each RST code block as `(line_number, line)` pairs, with the block indent removed."""
    lines = content.splitlines()
    i = 0
    while i < len(lines):
        m_code_block = _CODE_BLOCK_RE.match(lines[i])
        if not m_code_block:
            i += 1
            continue
        directive_indent = m_code_block.group(1)
        # Skip blank lines immediately after directive header
        i += 1
        while i < len(lines) and not lines[i].strip():
            i += 1
        if i >= len(lines):
            return
        # Determine indent string from first content line
        first = lines[i]
        block_indent = first[:len(first) - len(first.lstrip())]
        if not block_indent.startswith(directive_indent) or block_indent == directive_indent:
            raise ValueError(f"Malformed code block at line {i+1}: {first!r}")
        # Extract lines of code (removing the block indent)
        block_lines = []
        while i < len(lines):
            if lines[i].strip() and not lines[i].startswith(block_indent):
                break
            block_lines.append((i + 1, lines[i].removeprefix(block_indent)))
            i += 1
        yield block_lines


def read_rst_files(files):
    """`files` maps repo-relative path -> content. Returns the commands of all code blocks, in file order."""
    cmds = []
    for path, content in sorted(files.items()):
        for block in extract_code_block_lines(content):
            for n, line in join_continuations(block):
                parsed = parse_line(line)
                if parsed:
                    cmds.append(Cmd(parsed[0], parsed[1], f"{path}:{n}"))
    return with_positions(cmds)


# ---------------------------------------------------------------------------
# Slides
# ---------------------------------------------------------------------------

_MONO_RE = re.compile(r"courier|mono|consol|menlo|monaco|inconsolata|source code", re.IGNORECASE)


class SlidesUnavailable(Exception):
    pass


def deck_id_of(slides_arg):
    m = re.search(r"/presentation/d/([A-Za-z0-9_-]+)", slides_arg)
    if m:
        return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{20,}", slides_arg):
        return slides_arg
    raise SystemExit(f"--slides: not a Google Slides URL, deck ID, or .pptx file: {slides_arg}")


def fetch(url, timeout=600):
    req = urllib.request.Request(url, headers={"User-Agent": "sct-compare-commands"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.geturl(), resp.headers.get_content_type(), resp.read()
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404):
            raise SlidesUnavailable(f"`{url}` returned HTTP {e.code}: the export needs auth. Share the deck as "
                                    "\"Anyone with the link can view\", or pass a downloaded `.pptx` to --slides.")
        raise


def download_deck(deck_id, dest):
    url, ctype, data = fetch(f"{DECKS_URL}/{deck_id}/export/pptx")
    if "accounts.google.com" in url or not ctype.endswith("presentationml.presentation"):
        raise SlidesUnavailable(f"The `.pptx` export of deck `{deck_id}` needs auth (got `{ctype}` from "
                                f"{urllib.parse.urlsplit(url).netloc}). Share the deck as \"Anyone with the link can "
                                "view\", or pass a downloaded `.pptx` to --slides.")
    dest.write_bytes(data)
    return dest


def deck_metadata(deck_id):
    """Revision number (public `/htmlpresent` page) and last-edit time (Drive API, only with `GOOGLE_API_KEY`)."""
    meta = {"revision": "?", "modified": "unknown (not in the public export; set `GOOGLE_API_KEY` to read it)"}
    try:
        _, _, html = fetch(f"{DECKS_URL}/{deck_id}/htmlpresent", timeout=120)
        m = re.search(rb"[?&;]rev=(\d+)", html)
        meta["revision"] = m.group(1).decode() if m else "?"
    except (urllib.error.URLError, SlidesUnavailable):
        pass
    key = os.environ.get("GOOGLE_API_KEY")
    if key:
        q = urllib.parse.urlencode({"fields": "modifiedTime", "key": key, "supportsAllDrives": "true"})
        try:
            _, _, body = fetch(f"https://www.googleapis.com/drive/v3/files/{deck_id}?{q}", timeout=60)
            meta["modified"] = json.loads(body)["modifiedTime"]
        except (urllib.error.URLError, SlidesUnavailable, KeyError, ValueError) as e:
            meta["modified"] = f"unknown (Drive API: {e})"
    return meta


def iter_shapes(shapes):
    for shape in shapes:
        if shape.shape_type == 6:  # MSO_SHAPE_TYPE.GROUP
            yield from iter_shapes(shape.shapes)
        else:
            yield shape


def inherited_font(shape, slide):
    """The typeface inherited by a run without its own font (from the shape, or its layout/master placeholder)."""
    elems = [shape._element]
    if shape.is_placeholder:
        fmt = shape.placeholder_format
        layout_ph = next((p for p in slide.slide_layout.placeholders if p.placeholder_format.idx == fmt.idx), None)
        if layout_ph is not None:
            elems.append(layout_ph._element)
        master = slide.slide_layout.slide_master
        elems += [p._element for p in master.placeholders if p.placeholder_format.type == fmt.type]
    for elem in elems:
        for latin in elem.xpath(".//a:latin"):
            face = latin.get("typeface", "")
            if face and not face.startswith("+"):  # "+mn-lt" etc. are theme references
                return face
    return ""


def is_monospace(shape, slide):
    """Whether most of the text in a box is set in a monospace font."""
    inherited = None
    mono = total = 0
    for para in shape.text_frame.paragraphs:
        for run in para.runs:
            if not run.text.strip():
                continue
            face = run.font.name or para.font.name
            if not face:
                if inherited is None:
                    inherited = inherited_font(shape, slide)
                face = inherited
            total += len(run.text)
            mono += len(run.text) if _MONO_RE.search(face or "") else 0
    return total > 0 and mono * 2 > total


def has_red_corner_dot(slide, width, height):
    """The deck marks each slide with a dot in the top-right corner: green = mandatory, red = try this at home."""
    for shape in slide.shapes:
        geom = shape._element.xpath(".//a:prstGeom")
        if not geom or geom[0].get("prst") != "ellipse" or shape.left is None:
            continue
        if shape.left < 0.9 * width or shape.top > 0.05 * height:
            continue
        rgb = shape._element.xpath("./p:spPr/a:solidFill/a:srgbClr/@val")
        if rgb:
            r, g = int(rgb[0][0:2], 16), int(rgb[0][2:4], 16)
            if r >= 0xb0 and g <= 0x60:
                return True
    return False


def read_slides(pptx_path):
    from pptx import Presentation  # only needed for the slides, so that `--no-slides` works without python-pptx
    prs = Presentation(str(pptx_path))
    cmds = []
    for n, slide in enumerate(prs.slides, 1):
        shapes = [s for s in iter_shapes(slide.shapes) if s.has_text_frame]
        slide_optional = has_red_corner_dot(slide, prs.slide_width, prs.slide_height) or \
            any(_TRY_AT_HOME_RE.search(s.text_frame.text) for s in shapes)
        for shape in shapes:
            if not is_monospace(shape, slide):
                continue
            box_optional = slide_optional or bool(_TRY_AT_HOME_RE.search(shape.text_frame.text))
            lines = shape.text_frame.text.replace("\v", "\n").split("\n")
            for _, line in join_continuations(enumerate(lines, 1)):
                parsed = parse_line(line)
                if parsed:
                    cmds.append(Cmd(parsed[0], parsed[1] or box_optional, f"slide {n}"))
    return with_positions(cmds), len(prs.slides)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Diff:
    kind: str           # match | missing | extra | changed | optional | bytes
    script: Cmd = None
    copy: Cmd = None
    allowed_by: str = ""
    category: str = ""      # the allowlist category of `allowed_by`
    repeat: bool = False    # a match against a step that the copy shows once, but the script repeats

    @property
    def subject(self):
        """The text an allowlist `pattern` is matched against."""
        if self.kind == "changed":
            return f"{self.script.text} || {self.copy.text}"
        return (self.script or self.copy).text


def compare(script_cmds, copy_cmds, optional_ok=(), copy_shows_once=False):
    """Sort each command into match / optional / changed / missing / extra. Returns a list of `Diff`.

    `optional_ok`: the `(script optional, copy optional)` pairs that still count as a match.
    `copy_shows_once`: a command that the script repeats matches the copy's single instance.
    """
    out = []
    by_key = defaultdict(list)
    for c in copy_cmds:
        by_key[c.key].append(c)
    first_by_key = {k: v[0] for k, v in by_key.items()}
    left_script = []
    for s in script_cmds:
        cands = by_key[s.key]
        if not cands:
            if copy_shows_once and s.key in first_by_key:
                out.append(Diff("match", s, first_by_key[s.key], repeat=True))
            else:
                left_script.append(s)
            continue
        c = min(cands, key=lambda c: (c.optional != s.optional, abs(c.pos - s.pos)))
        cands.remove(c)
        same = c.optional == s.optional or (s.optional, c.optional) in optional_ok
        out.append(Diff("match" if same else "optional", s, c))
    unmatched = {id(c) for cands in by_key.values() for c in cands}
    left_copy = [c for c in copy_cmds if id(c) in unmatched]

    # Changed: pair the leftovers by similarity (same tool, and same task for `sct_deepseg`), ties broken by position
    pairs = []
    for i, s in enumerate(left_script):
        st = s.text.split()
        for j, c in enumerate(left_copy):
            ct = c.text.split()
            if st[0] != ct[0] or st[0] == "cd" or (st[0] == "sct_deepseg" and st[1:2] != ct[1:2]):
                continue
            ratio = difflib.SequenceMatcher(None, st, ct, autojunk=False).ratio()
            if ratio >= 0.7:
                pairs.append((-ratio, abs(s.pos - c.pos), i, j))
    used_s, used_c = set(), set()
    for _, _, i, j in sorted(pairs):
        if i in used_s or j in used_c:
            continue
        used_s.add(i)
        used_c.add(j)
        out.append(Diff("changed", left_script[i], left_copy[j]))
    out += [Diff("missing", script=s) for i, s in enumerate(left_script) if i not in used_s]
    out += [Diff("extra", copy=c) for j, c in enumerate(left_copy) if j not in used_c]
    return out


# ---------------------------------------------------------------------------
# Allowlist
# ---------------------------------------------------------------------------

def load_allowlist(path, today):
    """Return `(categories, entries)`: `{id: {label, about}}` in file order, and the entries of every category."""
    data = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}
    categories, entries = {}, []
    for cat_id, cat in data.items():
        if not isinstance(cat, dict) or not {"label", "about", "entries"} <= set(cat):
            raise SystemExit(f"{path}: category `{cat_id}` needs a `label`, an `about` and its `entries`")
        categories[cat_id] = {"label": cat["label"], "about": " ".join(cat["about"].split())}
        entries += [dict(e, _category=cat_id) for e in cat["entries"] or []]
    for idx, e in enumerate(entries):
        for key in ("id", "check", "pattern", "reason", "review_by"):
            if key not in e:
                raise SystemExit(f"{path}: entry `{e.get('id', idx + 1)}` is missing `{key}`")
        if e["check"] not in ("missing", "extra", "changed", "optional", "bytes"):
            raise SystemExit(f"{path}: entry `{e['id']}` has an unknown check `{e['check']}`")
        review_by = e["review_by"]
        if not isinstance(review_by, datetime.date):
            review_by = datetime.date.fromisoformat(str(review_by))
        e["review_by"], e["_expired"], e["_used"] = review_by, review_by < today, 0
    return categories, entries


def apply_allowlist(copy, diffs, entries):
    for d in diffs:
        if d.kind == "match":
            continue
        locs = [x.loc for x in (d.script, d.copy) if x] or [TUTORIAL_DATA_SCRIPT_PATH]
        for e in entries:
            if e["_expired"] or e["check"] != d.kind or not re.search(e["pattern"], d.subject):
                continue
            where = e.get("where")
            prefix = where if str(where).endswith("/") else f"{where}:"  # a folder, or a file (`path:line`)
            if where and where != copy and not any(loc == where or loc.startswith(prefix) for loc in locs):
                continue
            d.allowed_by, d.category = e["id"], e["_category"]
            e["_used"] += 1
            break


# ---------------------------------------------------------------------------
# Reading the refs
# ---------------------------------------------------------------------------

def run(cmd, text=True):
    res = subprocess.run(cmd, capture_output=True, text=text)
    if res.returncode != 0:
        err = res.stderr if text else res.stderr.decode(errors="replace")
        raise SystemExit(f"`{' '.join(cmd)}` failed:\n{err.strip()}")
    return res.stdout


class GitRepo:
    """Read files at a ref with `git show`. A branch that only exists as `origin/<ref>` (e.g. in CI) is found too."""

    def __init__(self, path, ref):
        self.path = str(path)
        for candidate in (ref, f"origin/{ref}"):
            res = subprocess.run(["git", "-C", self.path, "rev-parse", "--verify", "-q", f"{candidate}^{{commit}}"],
                                 capture_output=True, text=True)
            if res.returncode == 0:
                self.sha = res.stdout.strip()
                break
        else:
            raise SystemExit(f"{self.path}: can't resolve `{ref}` (nor `origin/{ref}`)")

    def read(self, path):
        return run(["git", "-C", self.path, "show", f"{self.sha}:{path}"], text=False)

    def list(self, prefix):
        return run(["git", "-C", self.path, "ls-tree", "-r", "--name-only", self.sha, prefix]).split()


class GitHubRepo:
    """Read files at a ref with `gh api` (for when there is no local clone)."""

    def __init__(self, repo, ref):
        self.repo = repo
        self.sha = run(["gh", "api", f"repos/{repo}/commits/{ref}", "--jq", ".sha"]).strip()

    def read(self, path):
        return run(["gh", "api", "-H", "Accept: application/vnd.github.raw",
                    f"repos/{self.repo}/contents/{path}?ref={self.sha}"], text=False)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def short(loc):
    return loc.removeprefix(f"{TUTORIALS_DIR}/")


NAMES = {"tutorial_data": "sct_tutorial_data", "tutorials": "tutorials", "slides": "slides"}


class Style:
    """ANSI colours for a terminal; plain text (with markdown fences) otherwise."""

    def __init__(self, color):
        self.color = color

    def _c(self, code, s):
        return f"\033[{code}m{s}\033[0m" if self.color else s

    def red(self, s):
        return self._c("31", s)

    def green(self, s):
        return self._c("32", s)

    def cyan(self, s):
        return self._c("36", s)

    def bold(self, s):
        return self._c("1", s)

    def fence(self, lang):
        return [] if self.color else [f"```{lang}"]

    def end_fence(self):
        return [] if self.color else ["```"]


def check_counts(script_cmds, r):
    """Self-check: the copy's commands = the script's, minus missing and repeats, plus extras."""
    k = [d.kind for d in r["diffs"]]
    repeats = sum(d.repeat for d in r["diffs"])
    assert len(script_cmds) - k.count("missing") - repeats + k.count("extra") == r["n"], (len(script_cmds), r["n"])


def accepted_breakdown(ds, labels):
    """e.g. `6 cd commands, 3 multi_subject commands`: accepted `cd` commands count as "cd", whatever their category
    (they're inconsequential); the rest count under their category's label, in allowlist order."""
    counts = {"cd": 0, **{label: 0 for label in labels.values()}}
    for d in ds:
        cmd = d.copy if d.kind == "extra" else d.script
        counts["cd" if cmd.key.startswith("cd ") else labels[d.category]] += 1
    return ", ".join(plural(n, f"{label} command") for label, n in counts.items() if n)


def summary_block(n_script, r, mark, categories):
    """The lines under one source, e.g.:

        ✅ 119 matched (of 142)
        ✅   0 missing (+19 accepted: 1 cd command, 6 superseded commands, 5 algo=dl commands, ...)
        ✅   0 changed (+2 accepted: 1 data setup command, 1 interactive command)
        ❌  +5 extra   (+11 accepted: 6 cd commands, 3 multi_subject commands, 2 deck-only commands)

    The first numbers are what's left to review, and add up to the diffs below. The accepted ones are broken down by
    allowlist category (see `accepted_breakdown`). A command commented out on one side only counts as changed.
    """
    diffs = r["diffs"]
    labels = {cat_id: cat["label"] for cat_id, cat in categories.items()}
    rows = []
    for kind in ("missing", "changed", "extra"):
        ds = [d for d in diffs if d.kind == kind or (kind == "changed" and d.kind == "optional")]
        acc = [d for d in ds if d.allowed_by]
        todo = len(ds) - len(acc)
        rows.append((todo, f"+{todo}" if kind == "extra" else str(todo), kind,
                     f"(+{len(acc)} accepted: {accepted_breakdown(acc, labels)})" if acc else ""))
    matched = str(sum(d.kind == "match" for d in diffs))
    w = max([len(matched)] + [len(count) for _, count, _, _ in rows])
    lines = [f"   {mark(True)} {matched:>{w}} {'matched':<7} (of {n_script})"]
    for todo, count, kind, acc in rows:
        lines.append(f"   {mark(not todo)} {count:>{w}} {kind:<7} {acc}".rstrip())
    if r.get("byte_identical") is not None:
        same = r["byte_identical"] or all(d.allowed_by for d in diffs if d.kind == "bytes")
        lines.append(f"   {mark(same)} {'byte-identical' if r['byte_identical'] else 'file text differs (see below)'}")
    return lines


def place(diffs, script_cmds):
    """Map each script command to the copy's match of it, or of the closest matched command before it."""
    copy_pos = {id(d.script): d.copy for d in diffs if d.script is not None and d.copy is not None}
    near = {}
    last = None
    for c in script_cmds:
        if id(c) in copy_pos:
            last = copy_pos[id(c)]
        near[id(c)] = last
    return near


def hunks(diffs, all_diffs, script_cmds, copy, style):
    """Render `diffs` as diff hunks (`-` script, `+` copy). `all_diffs` (matches included) places missing commands."""
    near = place(all_diffs, script_cmds)

    def key(d):
        anchor = d.copy if d.copy is not None and d.kind != "bytes" else near.get(id(d.script))
        return (anchor.pos if anchor else -1, d.script.pos if d.script else 1)
    out = []
    for d in sorted((d for d in diffs if d.kind != "bytes"), key=key):
        if d.kind == "missing":
            anchor = near.get(id(d.script))
            where = f"script line {d.script.loc.split(':')[-1]}, not in the {NAMES[copy]}"
            if anchor is not None:
                where += f" (after {short(anchor.loc)})"
        elif d.kind == "extra":
            where = f"{short(d.copy.loc)}, not in the script"
        else:
            where = f"{short(d.copy.loc)} · script line {d.script.loc.split(':')[-1]}"
            if d.kind == "optional":
                other = "red-dot slide" if copy == "slides" else NAMES[copy]
                where += (" · commented out in the script, required on the slide" if copy == "slides" and
                          d.script.optional else f" · commented out in the {'script' if d.script.optional else other} only")
        # On the slides, "optional" means a red-dot ("try this at home") slide, not a commented-out line
        if copy == "slides" and d.copy is not None and d.copy.optional and d.kind != "optional":
            where += " · red-dot slide"
        out.append(style.cyan(f"@@ {where} @@"))
        if d.script is not None:
            out.append(style.red(f"- {'# ' if d.script.optional else ''}{d.script.text}"))
        if d.copy is not None and d.kind != "missing":
            hash_ = "# " if d.copy.optional and copy != "slides" else ""
            out.append(style.green(f"+ {hash_}{d.copy.text}"))
        out.append("")
    return out


def report(meta, script_cmds, results, categories, entries, problems, style, show_accepted):
    """`results` maps copy -> dict(n, diffs, ref, byte_identical, byte_diff) or dict(error)."""
    for r in results.values():
        if not r.get("error"):
            check_counts(script_cmds, r)
    todo = {c: [d for d in r["diffs"] if d.kind not in ("match", "bytes") and not d.allowed_by]
            for c, r in results.items() if not r.get("error")}
    text_diff = {c for c, r in results.items() if not r.get("error")
                 and any(d.kind == "bytes" and not d.allowed_by for d in r["diffs"])}
    n_todo = sum(map(len, todo.values()))
    unread = [c for c, r in results.items() if r.get("error")]
    expired = [p for p in problems if p.startswith("❌")]

    if n_todo or text_diff or unread or expired:
        bits = [plural(n_todo, "unreconciled command") + " to review"] if n_todo else []
        bits += [f"the {NAMES[c]} file's text differs" for c in text_diff]
        bits += [f"the {NAMES[c]} could not be read" for c in unread]
        bits += [plural(len(expired), "accepted difference") + " expired"] if expired else []
        headline = style.bold(style.red("❌ " + "; ".join(bits)))
    else:
        headline = style.bold(style.green("✅ All commands reconciled"))

    n = len(script_cmds)
    by_type = {ty: sum(c.text.split()[0] == ty for c in script_cmds) for ty in ("cd", "fsleyes")}
    n_sct = n - sum(by_type.values())

    def mark(ok):
        return style.green("✅") if ok else style.red("❌")
    out = [headline, ""] + style.fence("text")
    out += [f"Script: {SCRIPT_PATH} (source: {meta['sct']})",
            f"   {n} commands: {n_sct} sct_*, {by_type['cd']} cd, {by_type['fsleyes']} fsleyes "
            f"({sum(c.optional for c in script_cmds)} commented out)"]
    for c, r in results.items():
        out.append("")
        if r.get("error"):
            out += [f"{mark(False)} {NAMES[c]} (source: {r['ref']})", f"   {mark(False)} could not be read"]
            continue
        out += [f"{mark(not todo[c] and c not in text_diff)} {NAMES[c]} (source: {r['ref']})"] + summary_block(n, r, mark, categories)
    if "slides" not in results:
        out += ["", f"   slides: {meta['slides']}"]
    out += style.end_fence()

    for c, r in results.items():
        if r.get("error"):
            out += ["", style.bold(f"Could not read the {NAMES[c]}"), "", r["error"]]
    for c, items in todo.items():
        if not items:
            continue
        out += ["", style.bold(f"{NAMES[c]} ({len(items)})"), ""] + style.fence("diff")
        out += hunks(items, results[c]["diffs"], script_cmds, c, style)
        out = out[:-1] + style.end_fence()
    for c in text_diff:
        out += ["", style.bold(f"Text differences: {NAMES[c]} (the commands match)"), ""] + style.fence("diff")
        out += [style.red(ln) if ln.startswith("-") else style.green(ln) if ln.startswith("+")
                else style.cyan(ln) if ln.startswith("@@") else ln for ln in results[c]["byte_diff"]]
        out += style.end_fence()
    if problems:
        out += ["", style.bold("Accepted differences to review"), ""] + [f"- {p}" for p in problems]

    accepted = {c: [d for d in r.get("diffs", []) if d.allowed_by and d.kind != "match"] for c, r in results.items()}
    n_acc = sum(map(len, accepted.values()))
    if show_accepted and n_acc:
        reasons = {e["id"]: " ".join(e["reason"].split()) for e in entries}
        for c, items in accepted.items():
            if not items:
                continue
            out += ["", style.bold(f"Accepted: {NAMES[c]} ({len(items)})")]
            for cat_id, cat in categories.items():
                in_cat = [d for d in items if d.category == cat_id]
                if not in_cat:
                    continue
                out += ["", style.bold(f"{cat['label']} ({len(in_cat)})") + f": {cat['about']}"]
                for e in entries:
                    ds = [d for d in in_cat if d.allowed_by == e["id"]]
                    if not ds:
                        continue
                    out += ["", f"{style.bold(e['id'])} ({len(ds)}): {reasons[e['id']]}", ""] + style.fence("diff")
                    out += hunks(ds, results[c]["diffs"], script_cmds, c, style)
                    out = out[:-1] + style.end_fence()
    elif n_acc:
        out += ["", f"Run with --show-accepted to list the {n_acc} accepted differences and why they're accepted."]
    deck = f" Deck: {meta['deck_url']}" if meta.get("deck_url") else ""
    out += ["", f"{meta['generated']}. Accepted differences are listed in {DEFAULT_ALLOWLIST.name}.{deck}"]
    return "\n".join(out).rstrip() + "\n"


def plural(n, word, words=None):
    return f"{n} {word if n == 1 else (words or word + 's')}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sct-ref", default="master", help="SCT ref holding the script and the tutorials.")
    p.add_argument("--sct-dir", type=Path, default=HERE.parent.parent.parent,
                   help="SCT clone to read `--sct-ref` from. Default: the repo holding this file.")
    p.add_argument("--tutorial-data-ref", default="master", help="sct_tutorial_data ref holding its copy.")
    p.add_argument("--tutorial-data-dir", type=Path,
                   help=f"Local sct_tutorial_data clone. Default: read {TUTORIAL_DATA_REPO} with `gh api`.")
    p.add_argument("--slides", default=DEFAULT_DECK_ID,
                   help="Google Slides URL or deck ID (link-viewable), or a downloaded `.pptx`.")
    p.add_argument("--no-slides", action="store_true", help="Skip the slides (no download).")
    p.add_argument("--show-accepted", action="store_true", help="Also list the accepted differences, with reasons.")
    p.add_argument("--color", choices=["auto", "always", "never"], default="auto",
                   help="Colour the output (default: when writing to a terminal). Without colour, the output is "
                        "markdown, e.g. for a GitHub job summary.")
    p.add_argument("--allowlist", type=Path, default=DEFAULT_ALLOWLIST)
    p.add_argument("--today", type=datetime.date.fromisoformat, default=datetime.date.today(),
                   help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    color = args.color == "always" or (args.color == "auto" and sys.stdout.isatty() and not os.environ.get("NO_COLOR"))

    sct = GitRepo(args.sct_dir, args.sct_ref)
    script_text = sct.read(SCRIPT_PATH)
    script_cmds = read_bash(script_text.decode("utf-8"), SCRIPT_PATH)
    meta = {"sct": f"{args.sct_ref} @ {sct.sha[:9]}"}
    results = {}

    # 1. sct_tutorial_data's copy of the script
    td = GitRepo(args.tutorial_data_dir, args.tutorial_data_ref) if args.tutorial_data_dir \
        else GitHubRepo(TUTORIAL_DATA_REPO, args.tutorial_data_ref)
    td_text = td.read(TUTORIAL_DATA_SCRIPT_PATH)
    td_cmds = read_bash(td_text.decode("utf-8"), TUTORIAL_DATA_SCRIPT_PATH)
    diffs = compare(script_cmds, td_cmds)
    r = {"n": len(td_cmds), "byte_identical": td_text == script_text,
         "ref": f"{args.tutorial_data_ref} @ {td.sha[:9]}"}
    if not r["byte_identical"]:
        diffs.append(Diff("bytes", copy=Cmd(TUTORIAL_DATA_SCRIPT_PATH, False, TUTORIAL_DATA_SCRIPT_PATH)))
        udiff = list(difflib.unified_diff(script_text.decode().splitlines(), td_text.decode().splitlines(),
                                          SCRIPT_PATH, TUTORIAL_DATA_SCRIPT_PATH, lineterm="", n=1))
        r["byte_diff"] = udiff[:80] + ([f"... ({len(udiff) - 80} more lines)"] if len(udiff) > 80 else [])
    results["tutorial_data"] = dict(r, diffs=diffs)

    # 2. the tutorials, at the same SCT ref
    rst = {f: sct.read(f).decode("utf-8") for f in sct.list(TUTORIALS_DIR) if f.endswith(".rst")}
    tut_cmds = read_rst_files(rst)
    results["tutorials"] = {"n": len(tut_cmds), "diffs": compare(script_cmds, tut_cmds, optional_ok={(True, False)}),
                            "ref": f"{args.sct_ref} @ {sct.sha[:9]}, {len(rst)} .rst files"}

    # 3. the slides
    if args.no_slides:
        meta["slides"] = "skipped (--no-slides)"
    else:
        try:
            if os.path.isfile(args.slides):
                pptx_path = Path(args.slides)
                ref = f"local file {pptx_path.name}"
            else:
                deck_id = deck_id_of(args.slides)
                info = deck_metadata(deck_id)
                ref = ("course deck" if deck_id == DEFAULT_DECK_ID else f"deck {deck_id}") + \
                    f" revision {info['revision']}"
                if not info["modified"].startswith("unknown"):
                    ref += f", last edited {info['modified']}"
                pptx_path = download_deck(deck_id, Path(tempfile.mkdtemp()) / "deck.pptx")
            slide_cmds, n_slides = read_slides(pptx_path)
            results["slides"] = {"n": len(slide_cmds), "ref": f"{ref}, {n_slides} slides",
                                 "diffs": compare(script_cmds, slide_cmds, optional_ok={(False, True)}, copy_shows_once=True)}
        except SlidesUnavailable as e:
            results["slides"] = {"error": str(e), "ref": args.slides}
    meta["deck_url"] = f"{DECKS_URL}/{deck_id_of(args.slides)}/edit" \
        if not args.no_slides and not os.path.isfile(args.slides) else ""
    meta["generated"] = f"Generated {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M} UTC"

    categories, entries = load_allowlist(args.allowlist, args.today)
    for copy, r in results.items():
        apply_allowlist(copy, r.get("diffs", []), entries)
    problems = []
    for e in entries:
        if e["_expired"]:
            problems.append(f"❌ {e['id']} expired on {e['review_by']}: re-review it, then bump `review_by` or "
                            f"delete it. ({' '.join(e['reason'].split())})")
        elif not e["_used"] and not (args.no_slides and e.get("where") == "slides"):
            problems.append(f"⚠️ {e['id']} matched nothing; remove it.")

    print(report(meta, script_cmds, results, categories, entries, problems, Style(color), args.show_accepted), end="")
    failed = any(r.get("error") or any(d.kind != "match" and not d.allowed_by for d in r["diffs"])
                 for r in results.values()) or any(e["_expired"] for e in entries)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
