#!/usr/bin/env python3
"""Hard validation gate for the Nonlinear Optimization Exam Prep Site (stdlib only)."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Ensure sibling import works regardless of CWD
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_reduced_script  # noqa: E402


PART1_TOPIC_SLUGS = [
    "foundations-linalg",
    "existence",
    "convexity-vi",
    "unconstrained-opt",
    "general-descent",
    "step-size-control",
    "gradient-newton",
    "quasi-newton-bfgs",
    "conjugate-gradient",
    "trust-region",
    "nelder-mead",
]

PART2_TOPIC_SLUGS = [
    "cones-cqs",
    "kkt-conditions",
    "constrained-sosc",
    "linear-quadratic",
    "penalty-methods",
    "augmented-lagrangian",
    "barrier-methods",
    "sqp-algorithms",
    "active-set-1",
    "active-set-2-pdas",
]

ALL_TOPIC_SLUGS = PART1_TOPIC_SLUGS + PART2_TOPIC_SLUGS

INTERACTIVE_SVG_IDS = {
    "convexity-vi": "convexity-svg",
    "step-size-control": "stepsize-svg",
    "gradient-newton": "gradnewton-svg",
    "trust-region": "dogleg-svg",
    "cones-cqs": "cones-svg",
    "kkt-conditions": "kkt-svg",
    "constrained-sosc": "sosc-svg",
    "penalty-methods": "penalty-svg",
    "barrier-methods": "barrier-svg",
    "sqp-algorithms": "sqp-svg",
    "active-set-1": "activeset-svg",
}

REQUIRED_SCRIPT_SECTIONS = (
    [f"sec-{i}" for i in range(1, 22) if i != 13]
    + ["sec-13", "sec-13a", "sec-13b", "proof-patterns-index"]
)

REQUIRED_PATTERN_ANCHORS = [
    "pattern-spectral-rayleigh",
    "pattern-radial-existence",
    "pattern-convex-vi",
    "pattern-sonc-sosc-mvt",
    "pattern-spd-uniform-angle",
    "pattern-monotone-cauchy",
    "pattern-armijo-unit-step",
    "pattern-powell-wolfe-bfgs",
    "pattern-aux-qtilde",
    "pattern-cauchy-decrease",
    "pattern-tangent-taylor",
    "pattern-straight-line-cq",
    "pattern-licq-uniqueness",
    "pattern-convex-kkt",
    "pattern-unit-sphere-compactness",
    "pattern-ker-a-coercivity",
    "pattern-two-step-monotonicity",
    "pattern-l1-saddle-chain",
    "pattern-neg-mult-semismooth",
]

REQUIRED_COMPRESSED_ANCHORS = [
    "alg-10-3",
    "thm-10-5",
    "def-12-1",
    "alg-12-2",
    "alg-21-2",
    "lem-21-3",
    "def-21-5",
    "thm-21-10",
    "cor-21-14",
]

EXPECTED_CLUSTERS = {
    "foundations",
    "unconstrained-spine",
    "unconstrained-alt",
    "constrained-theory",
    "constrained-alg",
}

EXPECTED_EDGE_TYPES = {
    "builds-on",
    "generalizes",
    "feeds-solver",
    "contrasts-with",
}

UNICODE_MATH_CHARS = set(
    "∇λ∈∉∀∃≤≥≠→⇒⇔↔⊂⊆⊊≻⪰≺⪯⊥‖⁻¹ᵀ⊤²³⁰¹⁴⁵⁶⁷⁸⁹₀₁₂κρσγαβμτΔΣℓℝℕ∞×∂−′″⋆∗"
)

BLOCK_TAGS = {
    "p", "div", "li", "td", "th", "h1", "h2", "h3", "h4", "h5", "h6",
    "article", "section", "blockquote", "details", "summary", "tr", "header",
    "main", "aside", "nav", "footer",
}

IGNORED_MATH_TAGS = {"script", "style", "code", "pre", "svg", "noscript", "textarea"}


class SiteHTMLInspector(HTMLParser):
    """Collects IDs, duplicate IDs, links, script blocks, SVG text, badges, and prose/math text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.ids: Set[str] = set()
        self.duplicate_ids: List[str] = []
        self.links: List[Tuple[str, str, int]] = []  # (tag, url, line)
        self.module_scripts: List[int] = []
        self.script_contents: List[Tuple[int, str]] = []
        self.math_chunks: List[str] = []
        self.svg_texts: List[Tuple[int, str]] = []
        self.badge_spans: List[Tuple[int, Set[str], str]] = []

        self._ignore_stack: List[str] = []
        self._in_script = False
        self._script_start_line = 0
        self._script_buf: List[str] = []
        self._svg_depth = 0
        self._in_svg_text = False
        self._svg_text_line = 0
        self._svg_text_buf: List[str] = []
        self._span_stack: List[Optional[Tuple[int, Set[str], List[str]]]] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v if v is not None else "") for k, v in attrs}

        if "id" in attr_map and attr_map["id"]:
            elem_id = attr_map["id"]
            if elem_id in self.ids:
                self.duplicate_ids.append(elem_id)
            else:
                self.ids.add(elem_id)

        line = self.getpos()[0]
        if t in ("a", "link") and "href" in attr_map:
            self.links.append((t, attr_map["href"], line))
        if t in ("script", "img") and "src" in attr_map:
            self.links.append((t, attr_map["src"], line))
        if t == "script":
            if attr_map.get("type", "").strip().lower() == "module":
                self.module_scripts.append(line)
            self._in_script = True
            self._script_start_line = line
            self._script_buf = []

        if t == "svg":
            self._svg_depth += 1
        elif self._svg_depth > 0 and t == "text":
            self._in_svg_text = True
            self._svg_text_line = line
            self._svg_text_buf = []

        if t == "span":
            cls_tokens = set(attr_map.get("class", "").split())
            if "badge" in cls_tokens:
                self._span_stack.append((line, cls_tokens, []))
            else:
                self._span_stack.append(None)

        if t in IGNORED_MATH_TAGS:
            self._ignore_stack.append(t)
        elif not self._ignore_stack and t in BLOCK_TAGS:
            self.math_chunks.append("\n\n")

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v if v is not None else "") for k, v in attrs}
        if "id" in attr_map and attr_map["id"]:
            elem_id = attr_map["id"]
            if elem_id in self.ids:
                self.duplicate_ids.append(elem_id)
            else:
                self.ids.add(elem_id)
        line = self.getpos()[0]
        if t in ("a", "link") and "href" in attr_map:
            self.links.append((t, attr_map["href"], line))
        if t in ("script", "img") and "src" in attr_map:
            self.links.append((t, attr_map["src"], line))

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "script" and self._in_script:
            self._in_script = False
            self.script_contents.append((self._script_start_line, "".join(self._script_buf)))
            self._script_buf = []

        if t == "text" and self._in_svg_text:
            self.svg_texts.append((self._svg_text_line, "".join(self._svg_text_buf)))
            self._in_svg_text = False
            self._svg_text_buf = []
        elif t == "svg" and self._svg_depth > 0:
            self._svg_depth -= 1
            if self._svg_depth == 0:
                self._in_svg_text = False
                self._svg_text_buf = []

        if t == "span" and self._span_stack:
            entry = self._span_stack.pop()
            if entry is not None:
                ln, cls_tokens, buf = entry
                self.badge_spans.append((ln, cls_tokens, "".join(buf)))

        if self._ignore_stack and t in IGNORED_MATH_TAGS:
            # Pop matching tag cleanly
            for idx in range(len(self._ignore_stack) - 1, -1, -1):
                if self._ignore_stack[idx] == t:
                    del self._ignore_stack[idx:]
                    break
        elif not self._ignore_stack and t in BLOCK_TAGS:
            self.math_chunks.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._script_buf.append(data)
        if self._svg_depth > 0 and self._in_svg_text:
            self._svg_text_buf.append(data)
        for entry in self._span_stack:
            if entry is not None:
                entry[2].append(data)
        if not self._ignore_stack:
            self.math_chunks.append(data)

    def handle_entityref(self, name: str) -> None:
        if not self._ignore_stack:
            self.math_chunks.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if not self._ignore_stack:
            self.math_chunks.append(f"&#{name};")


def strip_js_comments(js_text: str) -> str:
    """Strip // and /* */ JS comments while preserving string literals."""
    out: List[str] = []
    i = 0
    n = len(js_text)
    in_str: Optional[str] = None
    while i < n:
        ch = js_text[i]
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(js_text[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'", "`"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and js_text[i + 1] == "/":
            i += 2
            while i < n and js_text[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and js_text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (js_text[i] == "*" and js_text[i + 1] == "/"):
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def check_balanced_katex(text: str, source_label: str) -> List[str]:
    """Verify every $...$ and $$...$$ delimiter pair is balanced and non-empty."""
    errors: List[str] = []
    i = 0
    n = len(text)
    mode: Optional[str] = None  # None | '$' | '$$'
    start_pos = 0
    line = 1

    while i < n:
        ch = text[i]
        if ch == "\n":
            line += 1
        if ch == "\\" and i + 1 < n and text[i + 1] == "$":
            i += 2
            continue

        if ch == "$" and i + 1 < n and text[i + 1] == "$":
            if mode == "$":
                errors.append(
                    f"{source_label}: line {line}: encountered '$$' while inline '$' was still open"
                )
                return errors
            if mode is None:
                mode = "$$"
                start_pos = i + 2
                start_line = line
            else:
                inner = text[start_pos:i]
                if not inner.strip():
                    errors.append(f"{source_label}: line {start_line}: empty '$$$$' display math span")
                mode = None
            i += 2
            continue

        if ch == "$":
            if mode == "$$":
                errors.append(
                    f"{source_label}: line {line}: unescaped '$' inside open '$$' display math"
                )
                return errors
            if mode is None:
                mode = "$"
                start_pos = i + 1
                start_line = line
            else:
                inner = text[start_pos:i]
                if not inner.strip():
                    errors.append(f"{source_label}: line {start_line}: empty '$...$' math span")
                elif "\n\n" in inner:
                    errors.append(
                        f"{source_label}: line {start_line}: inline '$...$' spans across a blank line"
                    )
                mode = None
            i += 1
            continue

        i += 1

    if mode is not None:
        errors.append(
            f"{source_label}: line {start_line}: unclosed '{mode}' KaTeX delimiter at end of file"
        )
    return errors


def strip_markdown_non_math(md_text: str) -> str:
    """Strip HTML comments, fenced code blocks, and inline code spans from Markdown."""
    # Remove HTML comments
    text = re.sub(r"<!--[\s\S]*?-->", "", md_text)
    # Remove fenced code blocks line by line
    lines = text.splitlines(keepends=True)
    kept: List[str] = []
    in_fence = False
    for ln in lines:
        if ln.lstrip().startswith("```"):
            in_fence = not in_fence
            kept.append("\n")
            continue
        kept.append("\n" if in_fence else ln)
    text = "".join(kept)
    # Remove inline backtick spans (preserving newlines)
    text = re.sub(r"(`+)([^`\n]*?)\1", lambda m: " " * len(m.group(0)), text)
    return text


def extract_json_assignment(js_text: str, var_name: str) -> object:
    """Extract and strictly parse `window.<var_name> = <JSON>;` using json.loads()."""
    m = re.search(rf"window\.{re.escape(var_name)}\s*=\s*", js_text)
    if not m:
        raise ValueError(f"Missing assignment window.{var_name}")
    idx = m.end()
    n = len(js_text)
    while idx < n and js_text[idx].isspace():
        idx += 1
    if idx >= n or js_text[idx] not in "[{":
        raise ValueError(f"Expected JSON object/array for window.{var_name}")

    open_ch = js_text[idx]
    close_ch = "]" if open_ch == "[" else "}"
    depth = 0
    in_str = False
    end_idx = -1
    i = idx
    while i < n:
        ch = js_text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    end_idx = i + 1
                    break
        i += 1
    if end_idx == -1:
        raise ValueError(f"Unterminated JSON literal for window.{var_name}")

    literal = js_text[idx:end_idx]
    return json.loads(literal)


def check_hover_math_hygiene(value: str, context: str) -> List[str]:
    """Validate KaTeX-only math hygiene on hover-card strings."""
    errors: List[str] = []
    bad_unicode = sorted({ch for ch in value if ch in UNICODE_MATH_CHARS})
    if bad_unicode:
        errors.append(
            f"{context}: raw Unicode math character(s) {bad_unicode} — must use LaTeX inside $...$"
        )

    # Scan for $...$ and outside-math _ or ^
    i = 0
    n = len(value)
    in_math = False
    while i < n:
        ch = value[i]
        if ch == "\\" and i + 1 < n and value[i + 1] == "$":
            i += 2
            continue
        if ch == "$":
            in_math = not in_math
            i += 1
            continue
        if not in_math and ch in ("_", "^"):
            errors.append(
                f"{context}: raw '{ch}' outside $...$ delimiters in {value!r}"
            )
            break
        i += 1
    if in_math:
        errors.append(f"{context}: unbalanced '$' delimiter in {value!r}")
    return errors


def build_wave_scope(wave: int) -> Tuple[List[str], Set[str], List[str]]:
    """Return (required_files, deferred_files, in_scope_topic_slugs) relative to 03 Exam Prep."""
    required = [
        "assets/styles.css",
        "assets/app.js",
        "scripts/build_reduced_script.py",
        "scripts/validate_site.py",
        "reduced-script.md",
        "reduced-script.html",
        "midterm1.md",
    ]
    part1_files = [f"topics/{s}.html" for s in PART1_TOPIC_SLUGS]
    part2_files = [f"topics/{s}.html" for s in PART2_TOPIC_SLUGS]

    if wave == 1:
        deferred = {"index.html", "assets/graph-data.js", "exercises.html", *part1_files, *part2_files}
        return required, deferred, []

    required.extend(["index.html", "assets/graph-data.js", *part1_files])
    if wave == 2:
        deferred = {"exercises.html", *part2_files}
        return required, deferred, list(PART1_TOPIC_SLUGS)

    required.extend(part2_files)
    if wave == 3:
        deferred = {"exercises.html"}
        return required, deferred, list(ALL_TOPIC_SLUGS)

    required.extend(["exercises.html", "scripts/verify_exercises.py"])
    return required, set(), list(ALL_TOPIC_SLUGS)


def validate_site(root: Path, wave: int) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    notes: List[str] = []

    required_files, deferred_files, in_scope_slugs = build_wave_scope(wave)
    root_resolved = root.resolve()

    # Check 1: File Inventory
    for rel in required_files:
        p = root / rel
        if not p.is_file():
            errors.append(f"[Inventory] Missing required file for wave {wave}: {rel}")
        elif p.stat().st_size == 0:
            errors.append(f"[Inventory] Empty file for wave {wave}: {rel}")

    if errors:
        return errors, notes

    # Check JS files for file:// violations (fetch / XMLHttpRequest)
    js_files = ["assets/app.js"] + (["assets/graph-data.js"] if wave >= 2 else [])
    for rel_js in js_files:
        js_txt = (root / rel_js).read_text(encoding="utf-8")
        stripped_js = strip_js_comments(js_txt)
        if re.search(r"\bfetch\s*\(", stripped_js):
            errors.append(f"[file:// Safety] Forbidden fetch() call in {rel_js}")
        if re.search(r"\bXMLHttpRequest\b", stripped_js):
            errors.append(f"[file:// Safety] Forbidden XMLHttpRequest in {rel_js}")

    # Parse all in-scope HTML files
    html_files = [rel for rel in required_files if rel.endswith(".html")]
    inspectors: Dict[str, SiteHTMLInspector] = {}
    for rel_html in html_files:
        raw_html = (root / rel_html).read_text(encoding="utf-8")
        insp = SiteHTMLInspector()
        insp.feed(raw_html)
        insp.close()
        inspectors[rel_html] = insp

        # Duplicate ID check
        for dup in sorted(set(insp.duplicate_ids)):
            errors.append(f"[Duplicate ID] #{dup} appears multiple times in {rel_html}")

        # Module script & inline fetch/XHR check
        for ln in insp.module_scripts:
            errors.append(f"[file:// Safety] Forbidden <script type=\"module\"> at {rel_html}:{ln}")
        for ln, sc in insp.script_contents:
            stripped_sc = strip_js_comments(sc)
            if re.search(r"\bfetch\s*\(", stripped_sc):
                errors.append(f"[file:// Safety] Forbidden fetch() in inline script at {rel_html}:{ln}")
            if re.search(r"\bXMLHttpRequest\b", stripped_sc):
                errors.append(f"[file:// Safety] Forbidden XMLHttpRequest in inline script at {rel_html}:{ln}")

        # Check 4: KaTeX balanced delimiters in HTML
        math_text = "".join(insp.math_chunks)
        errors.extend(check_balanced_katex(math_text, rel_html))

        # Regression check: reject unrendered LaTeX brace syntax (_{ or ^{) in <svg><text>
        for ln, svg_txt in insp.svg_texts:
            if "_{" in svg_txt or "^{" in svg_txt:
                errors.append(
                    f"[SVG Text] Unrendered LaTeX brace syntax in <svg><text> at {rel_html}:{ln}: {svg_txt.strip()!r}"
                )

    # Regression check: Core (compact)/(trimmed) badges in reduced-script.html must use .badge-core
    for ln, cls_tokens, badge_txt in inspectors["reduced-script.html"].badge_spans:
        if badge_txt.strip().lower().startswith("core"):
            if "badge-core" not in cls_tokens or "badge-compressed" in cls_tokens:
                errors.append(
                    f"[Badge Class] '{badge_txt.strip()}' at reduced-script.html:{ln} "
                    f"must use .badge-core (not .badge-compressed)"
                )

    # Check 4 (Markdown): KaTeX balanced delimiters in reduced-script.md
    md_text = (root / "reduced-script.md").read_text(encoding="utf-8")
    md_for_math = strip_markdown_non_math(md_text)
    errors.extend(check_balanced_katex(md_for_math, "reduced-script.md"))

    # Check 2 & 3: Links and Anchor Targets in HTML files
    def validate_link(source_rel: str, raw_url: str, line_info: str) -> None:
        url = raw_url.strip()
        if not url or url.startswith(("http://", "https://", "mailto:", "data:", "javascript:")):
            return
        if url.startswith("/"):
            errors.append(f"[file:// Safety] Root-relative URL '{url}' in {source_rel}{line_info}")
            return

        if "#" in url:
            path_part, frag = url.split("#", 1)
        else:
            path_part, frag = url, ""
        path_part = path_part.split("?", 1)[0]

        if not path_part:
            target_rel = source_rel
        else:
            target_abs = ((root / source_rel).parent / path_part).resolve()
            try:
                target_rel = target_abs.relative_to(root_resolved).as_posix()
            except ValueError:
                if not target_abs.exists():
                    errors.append(f"[Broken Link] '{url}' in {source_rel}{line_info} does not exist")
                return

        if target_rel in deferred_files:
            return

        target_path = root / target_rel
        if not target_path.exists():
            errors.append(f"[Broken Link] '{url}' -> '{target_rel}' missing (from {source_rel}{line_info})")
            return

        if frag and target_rel in inspectors:
            if frag not in inspectors[target_rel].ids:
                errors.append(
                    f"[Broken Anchor] '#{frag}' in '{url}' not found in {target_rel} (from {source_rel}{line_info})"
                )

    for rel_html, insp in inspectors.items():
        for tag, url, ln in insp.links:
            validate_link(rel_html, url, f":{ln}")

    # Also validate links inside reduced-script.md
    md_link_re = re.compile(r'\[[^\]]+\]\(([^)\s]+)\)')
    for ln_no, line in enumerate(md_text.splitlines(), start=1):
        for m in md_link_re.finditer(line):
            validate_link("reduced-script.md", m.group(1), f":{ln_no}")

    # Check 3: Explicit Required Anchors
    rs_ids = inspectors["reduced-script.html"].ids
    for req_id in REQUIRED_SCRIPT_SECTIONS + REQUIRED_PATTERN_ANCHORS + REQUIRED_COMPRESSED_ANCHORS:
        if req_id not in rs_ids:
            errors.append(f"[Missing Anchor] Required #{req_id} missing in reduced-script.html")

    for slug in in_scope_slugs:
        rel_topic = f"topics/{slug}.html"
        t_ids = inspectors[rel_topic].ids
        if "visual" not in t_ids:
            errors.append(f"[Missing Anchor] Required #visual section missing in {rel_topic}")
        if slug in INTERACTIVE_SVG_IDS:
            svg_id = INTERACTIVE_SVG_IDS[slug]
            if svg_id not in t_ids:
                errors.append(f"[Missing Anchor] Required interactive SVG #{svg_id} missing in {rel_topic}")

    # Check 5: graph-data.js schema & hover-card math hygiene (Wave 2+)
    if wave >= 2:
        gd_text = (root / "assets/graph-data.js").read_text(encoding="utf-8")
        try:
            clusters = extract_json_assignment(gd_text, "NLOPT_CLUSTERS")
            edge_types = extract_json_assignment(gd_text, "NLOPT_EDGE_TYPES")
            nodes = extract_json_assignment(gd_text, "NLOPT_NODES")
            edges = extract_json_assignment(gd_text, "NLOPT_EDGES")
        except Exception as exc:
            errors.append(f"[graph-data.js] JSON parse failure: {exc}")
            clusters = edge_types = nodes = edges = None

        if isinstance(clusters, list) and isinstance(edge_types, dict) and isinstance(nodes, list) and isinstance(edges, list):
            if len(clusters) != 5:
                errors.append(f"[graph-data.js] Expected 5 clusters, found {len(clusters)}")
            cluster_ids = {c.get("id") for c in clusters if isinstance(c, dict)}
            if cluster_ids != EXPECTED_CLUSTERS:
                errors.append(f"[graph-data.js] Cluster IDs mismatch: {sorted(cluster_ids)}")

            if set(edge_types.keys()) != EXPECTED_EDGE_TYPES:
                errors.append(f"[graph-data.js] Edge types mismatch: {sorted(edge_types.keys())}")

            if len(nodes) != 21:
                errors.append(f"[graph-data.js] Expected 21 nodes, found {len(nodes)}")
            if len(edges) != 37:
                errors.append(f"[graph-data.js] Expected 37 edges, found {len(edges)}")

            node_ids: Set[str] = set()
            for idx, node in enumerate(nodes):
                nid = node.get("id", f"<idx:{idx}>")
                if nid in node_ids:
                    errors.append(f"[graph-data.js] Duplicate node id '{nid}'")
                node_ids.add(nid)

                if node.get("cluster") not in cluster_ids:
                    errors.append(f"[graph-data.js] Node '{nid}' has invalid cluster '{node.get('cluster')}'")
                expected_url = f"topics/{nid}.html"
                if node.get("url") != expected_url:
                    errors.append(
                        f"[graph-data.js] Node '{nid}' url must be '{expected_url}', got {node.get('url')!r}"
                    )
                elif expected_url not in deferred_files and not (root / expected_url).is_file():
                    errors.append(f"[graph-data.js] Node '{nid}' target missing: {expected_url}")

                sa = node.get("scriptAnchor", "")
                if not isinstance(sa, str) or not sa.startswith("reduced-script.html#"):
                    errors.append(
                        f"[graph-data.js] Node '{nid}' scriptAnchor must start with 'reduced-script.html#', got {sa!r}"
                    )
                else:
                    frag = sa.split("#", 1)[1]
                    if frag not in rs_ids:
                        errors.append(
                            f"[graph-data.js] Node '{nid}' scriptAnchor '#{frag}' not found in reduced-script.html"
                        )

                for field in ("title", "intuition", "trap"):
                    val = node.get(field, "")
                    if not isinstance(val, str) or not val.strip():
                        errors.append(f"[graph-data.js] Node '{nid}' missing/empty '{field}'")
                    else:
                        errors.extend(check_hover_math_hygiene(val, f"graph-data.js[{nid}.{field}]"))

                tags = node.get("tags", [])
                if not isinstance(tags, list) or not tags:
                    errors.append(f"[graph-data.js] Node '{nid}' missing/empty 'tags'")
                else:
                    for t_idx, tag_val in enumerate(tags):
                        errors.extend(
                            check_hover_math_hygiene(str(tag_val), f"graph-data.js[{nid}.tags[{t_idx}]]")
                        )

            for e_idx, edge in enumerate(edges):
                if edge.get("from") not in node_ids:
                    errors.append(f"[graph-data.js] Edge {e_idx} invalid from='{edge.get('from')}'")
                if edge.get("to") not in node_ids:
                    errors.append(f"[graph-data.js] Edge {e_idx} invalid to='{edge.get('to')}'")
                if edge.get("type") not in EXPECTED_EDGE_TYPES:
                    errors.append(f"[graph-data.js] Edge {e_idx} invalid type='{edge.get('type')}'")

    # Check 6: Reduced Script Parity & Exercises Verification
    actual_rs_html = (root / "reduced-script.html").read_text(encoding="utf-8")
    expected_rs_html = build_reduced_script.compile_reduced_script(md_text)
    if actual_rs_html != expected_rs_html:
        errors.append(
            "[Parity] reduced-script.html is out of sync with reduced-script.md "
            "(re-run scripts/build_reduced_script.py)"
        )

    if wave == 4:
        ex_ids = inspectors["exercises.html"].ids
        for slug in ALL_TOPIC_SLUGS:
            tid = f"topic-{slug}"
            if tid not in ex_ids:
                errors.append(f"[Exercises] Missing #{tid} section anchor in exercises.html")
        found_ex = [f"ex-{i:02d}" for i in range(1, 56) if f"ex-{i:02d}" in ex_ids]
        missing_ex = [f"ex-{i:02d}" for i in range(1, 56) if f"ex-{i:02d}" not in ex_ids]
        extra_ex = sorted(eid for eid in ex_ids if re.fullmatch(r"ex-\d+", eid) and eid not in set(found_ex))
        if missing_ex:
            errors.append(f"[Exercises] Missing problem IDs in exercises.html: {missing_ex}")
        if extra_ex:
            errors.append(f"[Exercises] Unexpected extra ex-* IDs in exercises.html: {extra_ex}")

        verify_script = root / "scripts/verify_exercises.py"
        proc = subprocess.run(
            [sys.executable, str(verify_script)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            errors.append(
                f"[Exercises] verify_exercises.py failed (exit {proc.returncode}): "
                f"{(proc.stderr or proc.stdout).strip()}"
            )
        else:
            notes.append("verify_exercises.py passed (exit 0)")

    notes.append(f"Validated wave {wave}: {len(html_files)} HTML file(s), {len(rs_ids)} reduced-script IDs")
    return errors, notes


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Nonlinear Optimization Exam Prep Site.")
    parser.add_argument(
        "--wave",
        type=int,
        choices=[1, 2, 3, 4],
        default=4,
        help="Validation wave scope (1, 2, 3, or 4; default: 4)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=SCRIPTS_DIR.parent,
        help="Path to '03 Exam Prep' directory",
    )
    args = parser.parse_args(argv)

    errors, notes = validate_site(args.root, args.wave)
    for note in notes:
        print(f"INFO: {note}")
    if errors:
        print(f"\nFAILED wave {args.wave} validation with {len(errors)} error(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"PASS: Wave {args.wave} validation succeeded with 0 errors.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
