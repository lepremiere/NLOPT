#!/usr/bin/env python3
"""Deterministic, zero-dependency compiler: reduced-script.md -> reduced-script.html."""

from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = DEFAULT_ROOT / "reduced-script.md"
DEFAULT_OUTPUT = DEFAULT_ROOT / "reduced-script.html"

ANCHOR_TAG_RE = re.compile(r'<a\s+id=["\']([^"\']+)["\']\s*>\s*</a>', re.IGNORECASE)
META_COMMENT_RE = re.compile(r'^\s*<!--\s*meta:\s*(.*?)\s*-->\s*$', re.IGNORECASE)
CHAPTER_H1_RE = re.compile(r'^#\s+(Chapter\s+\d+\s*[:\u2014-].*)$')
CALLOUT_RE = re.compile(r'^\[!(PROOF|TRAP|NOTE|INFO)\]\s*(.*)$', re.IGNORECASE)
TABLE_SEP_RE = re.compile(
    r'^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$'
)
UNORDERED_LIST_RE = re.compile(r'^(\s*)[-*+]\s+(.*)$')
ORDERED_LIST_RE = re.compile(r'^(\s*)(\d+)[.)]\s+(.*)$')
HR_RE = re.compile(r'^\s*(?:-{3,}|\*{3,}|_{3,})\s*$')

INLINE_HTML_TAG_RE = re.compile(
    r'<(?:/?(?:a|span|code|strong|em|b|i|sub|sup|br|wbr|small|mark|del|kbd)(?:\s+[^>]*)?\s*/?)>',
    re.IGNORECASE,
)


def escape_math_html(math_inner: str) -> str:
    """Escape &, <, > inside math spans so HTML parser never breaks before KaTeX."""
    return (
        math_inner.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def escape_prose_text(text: str) -> str:
    """Escape stray <, >, and unescaped & in prose outside shielded tokens."""
    text = re.sub(r'&(?!#?\w+;)', '&amp;', text)
    text = text.replace("<", "&lt;").replace(">", "&gt;")
    return text


def cov_badge_class(cov: str) -> str:
    if cov == "Drilled":
        return "badge-drilled"
    if cov == "Upcoming":
        return "badge-upcoming"
    return "badge-skipped"


def shield_inline_spans(text: str) -> Tuple[str, List[str]]:
    """
    Tokenize and shield inline code, $$...$$, $...$, explicit inline HTML tags,
    and backslash-escaped characters BEFORE applying Markdown formatting.
    """
    tokens: List[str] = []
    out: List[str] = []
    i = 0
    n = len(text)

    def add_token(val: str) -> str:
        idx = len(tokens)
        tokens.append(val)
        return f"\x00T{idx}\x00"

    while i < n:
        ch = text[i]

        # Backslash escapes outside math/code
        if ch == "\\" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "$":
                out.append(add_token("&#36;"))
                i += 2
                continue
            if nxt in ("*", "_", "[", "]", "\\", "`", "<", ">", "|"):
                out.append(add_token(html.escape(nxt, quote=False)))
                i += 2
                continue

        # Inline code (`...` or ``...``)
        if ch == "`":
            tick_len = 1
            while i + tick_len < n and text[i + tick_len] == "`":
                tick_len += 1
            fence = "`" * tick_len
            end = text.find(fence, i + tick_len)
            if end != -1:
                inner = text[i + tick_len : end]
                if tick_len > 1 and inner.startswith(" ") and inner.endswith(" ") and inner.strip():
                    inner = inner[1:-1]
                out.append(add_token(f"<code>{html.escape(inner, quote=False)}</code>"))
                i = end + tick_len
                continue

        # Display math $$...$$ inline
        if ch == "$" and i + 1 < n and text[i + 1] == "$":
            j = i + 2
            found = -1
            while j < n - 1:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == "$" and text[j + 1] == "$":
                    found = j
                    break
                j += 1
            if found != -1:
                inner = text[i + 2 : found]
                out.append(add_token(f"$${escape_math_html(inner)}$$"))
                i = found + 2
                continue

        # Inline math $...$
        if ch == "$":
            j = i + 1
            found = -1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == "$":
                    found = j
                    break
                j += 1
            if found != -1:
                inner = text[i + 1 : found]
                out.append(add_token(f"${escape_math_html(inner)}$"))
                i = found + 1
                continue

        # Explicit inline HTML tags
        if ch == "<":
            m = INLINE_HTML_TAG_RE.match(text, i)
            if m:
                out.append(add_token(m.group(0)))
                i = m.end()
                continue

        out.append(ch)
        i += 1

    return "".join(out), tokens


def unshield_tokens(text: str, tokens: List[str]) -> str:
    def repl(m: re.Match[str]) -> str:
        return tokens[int(m.group(1))]

    # Apply twice in case a link label contained tokens
    for _ in range(2):
        if "\x00T" not in text:
            break
        text = re.sub(r"\x00T(\d+)\x00", repl, text)
    return text


def format_inline(text: str) -> str:
    """Shield math/code/HTML, then format links, bold, italic, and restore."""
    shielded, tokens = shield_inline_spans(text)
    shielded = escape_prose_text(shielded)

    # Markdown links [label](url) -> shield rendered <a> tag so bold/italic won't touch url
    def link_repl(m: re.Match[str]) -> str:
        label = m.group(1)
        url = m.group(2).strip()
        # Unescape any shielded tokens inside url? (urls normally plain)
        url_clean = html.escape(unshield_tokens(url, tokens), quote=True)
        extra = ' target="_blank" rel="noopener"' if url_clean.startswith(("http://", "https://")) else ""
        idx = len(tokens)
        # Format bold/italic inside label
        label_fmt = format_emphasis(label)
        tokens.append(f'<a href="{url_clean}"{extra}>{label_fmt}</a>')
        return f"\x00T{idx}\x00"

    shielded = re.sub(r'\[([^\]]+)\]\(([^)\s]+)\)', link_repl, shielded)
    shielded = format_emphasis(shielded)
    return unshield_tokens(shielded, tokens)


def format_emphasis(text: str) -> str:
    text = re.sub(r'\*\*\*(.+?)\*\*\*', r'<strong><em>\1</em></strong>', text)
    text = re.sub(r'\*\*([^\s*](?:.*?[^\s*])?)\*\*', r'<strong>\1</strong>', text)
    text = re.sub(r'(?<!\*)\*([^\s*](?:[^*\n]*?[^\s*])?)\*(?!\*)', r'<em>\1</em>', text)
    text = re.sub(r'(?<![\w\x00])_([^\s_](?:[^_\n]*?[^\s_])?)_(?![\w\x00])', r'<em>\1</em>', text)
    return text


def split_table_row(line: str) -> List[str]:
    """Split a Markdown table row on | outside math ($...$) and code (`...`)."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    cells: List[str] = []
    buf: List[str] = []
    i = 0
    n = len(s)
    in_math = False
    in_code = False
    while i < n:
        ch = s[i]
        if ch == "\\" and i + 1 < n:
            buf.append(s[i : i + 2])
            i += 2
            continue
        if ch == "`" and not in_math:
            in_code = not in_code
            buf.append(ch)
            i += 1
            continue
        if ch == "$" and not in_code:
            in_math = not in_math
            buf.append(ch)
            i += 1
            continue
        if ch == "|" and not in_math and not in_code:
            cells.append("".join(buf).strip())
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    cells.append("".join(buf).strip())
    return cells


def extract_anchors(text: str) -> Tuple[List[str], str]:
    ids: List[str] = []

    def repl(m: re.Match[str]) -> str:
        ids.append(m.group(1))
        return ""

    cleaned = ANCHOR_TAG_RE.sub(repl, text).strip()
    return ids, cleaned


def parse_meta(comment_line: str) -> Dict[str, str]:
    m = META_COMMENT_RE.match(comment_line)
    if not m:
        return {}
    meta: Dict[str, str] = {}
    for part in m.group(1).split("|"):
        part = part.strip()
        if "=" in part:
            k, v = part.split("=", 1)
            meta[k.strip()] = v.strip()
    return meta


class IdRegistry:
    def __init__(self) -> None:
        self.seen: set[str] = set()

    def register(self, anchor_id: str) -> str:
        if anchor_id in self.seen:
            raise ValueError(f"Duplicate anchor id detected during build: #{anchor_id}")
        self.seen.add(anchor_id)
        return anchor_id


def render_blocks(lines: List[str], ids: IdRegistry) -> str:
    """Render Markdown lines (inside a section, item, or callout) to HTML."""
    out: List[str] = []
    i = 0
    n = len(lines)
    pending_anchor_id: Optional[str] = None

    def flush_pending_anchor() -> None:
        nonlocal pending_anchor_id
        if pending_anchor_id is not None:
            ids.register(pending_anchor_id)
            out.append(f'<span id="{html.escape(pending_anchor_id, quote=True)}"></span>')
            pending_anchor_id = None

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # HTML comment (skip non-meta comments cleanly)
        if stripped.startswith("<!--"):
            if "-->" in stripped:
                i += 1
                continue
            i += 1
            while i < n and "-->" not in lines[i]:
                i += 1
            i += 1
            continue

        # Standalone <a id="..."></a> line -> attach to next callout if applicable
        if ANCHOR_TAG_RE.fullmatch(stripped):
            flush_pending_anchor()
            m_a = ANCHOR_TAG_RE.fullmatch(stripped)
            assert m_a is not None
            pending_anchor_id = m_a.group(1)
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            flush_pending_anchor()
            fence = stripped[:3]
            lang = stripped[3:].strip()
            code_lines: List[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith(fence):
                code_lines.append(lines[i])
                i += 1
            i += 1  # consume closing fence
            cls = f' class="language-{html.escape(lang, quote=True)}"' if lang else ""
            escaped_code = html.escape("\n".join(code_lines), quote=False)
            out.append(f"<pre><code{cls}>{escaped_code}</code></pre>")
            continue

        # Block display math $$...$$
        if stripped.startswith("$$"):
            flush_pending_anchor()
            if stripped != "$$" and stripped.endswith("$$") and len(stripped) >= 4 and not stripped.endswith(r"\$$"):
                inner = stripped[2:-2]
                out.append(f'<div class="math-block">$${escape_math_html(inner)}$$</div>')
                i += 1
                continue
            math_lines = [line]
            i += 1
            while i < n:
                math_lines.append(lines[i])
                cur_s = lines[i].strip()
                if cur_s == "$$" or (cur_s.endswith("$$") and not cur_s.endswith(r"\$$")):
                    i += 1
                    break
                i += 1
            raw_math = "\n".join(math_lines).strip()
            if raw_math.startswith("$$") and raw_math.endswith("$$"):
                inner = raw_math[2:-2]
            else:
                inner = raw_math
            out.append(f'<div class="math-block">$${escape_math_html(inner)}$$</div>')
            continue

        # Horizontal rule
        if HR_RE.match(stripped):
            flush_pending_anchor()
            out.append("<hr />")
            i += 1
            continue

        # Subheadings #### / #####
        m_sub = re.match(r'^(#{4,6})\s+(.*)$', line)
        if m_sub:
            flush_pending_anchor()
            lvl = len(m_sub.group(1))
            found_ids, title_txt = extract_anchors(m_sub.group(2))
            id_attr = ""
            extra_spans = ""
            if found_ids:
                ids.register(found_ids[0])
                id_attr = f' id="{html.escape(found_ids[0], quote=True)}"'
                for eid in found_ids[1:]:
                    ids.register(eid)
                    extra_spans += f'<span id="{html.escape(eid, quote=True)}"></span>'
            out.append(f"<h{lvl}{id_attr}>{extra_spans}{format_inline(title_txt)}</h{lvl}>")
            i += 1
            continue

        # Blockquote / Semantic Callout (> [!PROOF|TRAP|NOTE|INFO])
        if stripped.startswith(">"):
            bq_lines: List[str] = []
            while i < n and lines[i].strip().startswith(">"):
                # Strip exactly one leading '>' and optional single space
                raw_bq = lines[i].lstrip()
                if raw_bq.startswith("> "):
                    bq_lines.append(raw_bq[2:])
                else:
                    bq_lines.append(raw_bq[1:])
                i += 1

            first = bq_lines[0].strip() if bq_lines else ""
            m_call = CALLOUT_RE.match(first)
            if m_call:
                kind = m_call.group(1).upper()
                title_raw = m_call.group(2).strip()
                cls_map = {
                    "PROOF": "callout proof",
                    "TRAP": "callout trap",
                    "NOTE": "callout note",
                    "INFO": "callout",
                }
                cls = cls_map[kind]
                call_ids, title_clean = extract_anchors(title_raw)
                div_id = None
                extra_ids: List[str] = []
                if pending_anchor_id is not None:
                    div_id = pending_anchor_id
                    pending_anchor_id = None
                    extra_ids.extend(call_ids)
                elif call_ids:
                    div_id = call_ids[0]
                    extra_ids.extend(call_ids[1:])

                id_attr = ""
                if div_id is not None:
                    ids.register(div_id)
                    id_attr = f' id="{html.escape(div_id, quote=True)}"'
                extra_spans = ""
                for eid in extra_ids:
                    ids.register(eid)
                    extra_spans += f'<span id="{html.escape(eid, quote=True)}"></span>'

                inner_html = render_blocks(bq_lines[1:], ids)
                title_html = f'<span class="callout-title">{extra_spans}{format_inline(title_clean)}</span>' if title_clean else extra_spans
                out.append(f'<div{id_attr} class="{cls}">\n{title_html}\n{inner_html}\n</div>')
            else:
                flush_pending_anchor()
                inner_html = render_blocks(bq_lines, ids)
                out.append(f"<blockquote>\n{inner_html}\n</blockquote>")
            continue

        # Any other block starts: flush pending standalone anchor
        flush_pending_anchor()

        # Markdown Table
        if "|" in line and i + 1 < n and TABLE_SEP_RE.match(lines[i + 1]):
            headers = split_table_row(line)
            i += 2  # skip header + separator
            rows: List[List[str]] = []
            while i < n and lines[i].strip() and "|" in lines[i]:
                rows.append(split_table_row(lines[i]))
                i += 1
            th_html = "".join(f"<th>{format_inline(h)}</th>" for h in headers)
            body_rows_html: List[str] = []
            for r in rows:
                # Pad or align cells to header count
                padded = r + [""] * max(0, len(headers) - len(r))
                tds = "".join(f"<td>{format_inline(c)}</td>" for c in padded[: len(headers)])
                body_rows_html.append(f"<tr>{tds}</tr>")
            out.append(
                f'<table class="clean"><thead><tr>{th_html}</tr></thead>'
                f'<tbody>{"".join(body_rows_html)}</tbody></table>'
            )
            continue

        # Lists (unordered or ordered)
        m_ul = UNORDERED_LIST_RE.match(line)
        m_ol = ORDERED_LIST_RE.match(line)
        if m_ul or m_ol:
            list_html, i = parse_list(lines, i, ids)
            out.append(list_html)
            continue

        # Paragraph (collect contiguous lines until blank or special block start)
        para_lines: List[str] = [line]
        i += 1
        while i < n:
            nxt = lines[i]
            nxt_s = nxt.strip()
            if not nxt_s:
                break
            if (
                nxt_s.startswith(("```", "$$", ">", "<!--"))
                or re.match(r'^#{1,6}\s+', nxt)
                or HR_RE.match(nxt_s)
                or UNORDERED_LIST_RE.match(nxt)
                or ORDERED_LIST_RE.match(nxt)
                or ANCHOR_TAG_RE.fullmatch(nxt_s)
                or ("|" in nxt and i + 1 < n and TABLE_SEP_RE.match(lines[i + 1]))
            ):
                break
            para_lines.append(nxt)
            i += 1
        para_text = "\n".join(p.strip() for p in para_lines)
        out.append(f"<p>{format_inline(para_text)}</p>")

    flush_pending_anchor()
    return "\n".join(out)


def parse_list(lines: List[str], start: int, ids: IdRegistry) -> Tuple[str, int]:
    """Parse contiguous unordered or ordered list including nested lists & multi-line items."""
    n = len(lines)
    first_ul = UNORDERED_LIST_RE.match(lines[start])
    first_ol = ORDERED_LIST_RE.match(lines[start])
    is_ordered = first_ol is not None
    base_indent = len((first_ol or first_ul).group(1))  # type: ignore[union-attr]
    tag = "ol" if is_ordered else "ul"
    items_html: List[str] = []
    i = start

    while i < n:
        line = lines[i]
        m_ul = UNORDERED_LIST_RE.match(line)
        m_ol = ORDERED_LIST_RE.match(line)
        m_cur = m_ol if is_ordered else m_ul
        if not m_cur or len(m_cur.group(1)) != base_indent:
            break

        item_lines = [m_cur.group(3 if is_ordered else 2)]
        i += 1

        # Gather indented continuation lines or nested sublists
        nested_blocks: List[str] = []
        while i < n:
            nxt = lines[i]
            nxt_s = nxt.strip()
            if not nxt_s:
                # Look ahead to see if list continues
                if i + 1 < n:
                    la = lines[i + 1]
                    la_ul = UNORDERED_LIST_RE.match(la)
                    la_ol = ORDERED_LIST_RE.match(la)
                    if (la_ul and len(la_ul.group(1)) > base_indent) or (
                        la_ol and len(la_ol.group(1)) > base_indent
                    ):
                        i += 1
                        continue
                break

            sub_ul = UNORDERED_LIST_RE.match(nxt)
            sub_ol = ORDERED_LIST_RE.match(nxt)
            if sub_ul or sub_ol:
                sub_indent = len((sub_ul or sub_ol).group(1))  # type: ignore[union-attr]
                if sub_indent > base_indent:
                    sub_html, i = parse_list(lines, i, ids)
                    nested_blocks.append(sub_html)
                    continue
                break

            leading = len(nxt) - len(nxt.lstrip(" "))
            if leading >= base_indent + 2:
                # Blockquote or display math inside list item?
                if nxt_s.startswith(">") or nxt_s.startswith("$$"):
                    block_lines: List[str] = []
                    while i < n and (len(lines[i]) - len(lines[i].lstrip(" ")) >= base_indent + 2):
                        block_lines.append(lines[i][base_indent + 2 :])
                        i += 1
                    nested_blocks.append(render_blocks(block_lines, ids))
                    continue
                item_lines.append(nxt_s)
                i += 1
                continue
            break

        item_inline = format_inline(" ".join(item_lines))
        if nested_blocks:
            items_html.append(f"<li>{item_inline}\n{''.join(nested_blocks)}</li>")
        else:
            items_html.append(f"<li>{item_inline}</li>")

    return f"<{tag}>\n" + "\n".join(items_html) + f"\n</{tag}>", i


def strip_leading_sec_prefix(title: str, sec_badge: str) -> str:
    if not sec_badge:
        return title
    pattern = re.compile(rf'^{re.escape(sec_badge)}\s*(?:[:\u2014-]\s*)?')
    stripped = pattern.sub("", title, count=1).strip()
    return stripped or title


def compile_reduced_script(md_text: str) -> str:
    """Compile reduced-script.md content into deterministic reduced-script.html."""
    lines = md_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ids = IdRegistry()

    page_title = "Reduced Script — Nonlinear Optimization (§§1–21)"
    intro_lines: List[str] = []
    chapters: List[Dict[str, object]] = []
    current_chapter: Optional[Dict[str, object]] = None
    standalone_sections: List[Dict[str, object]] = []

    # Partition top-level structure: intro, # Chapters, ## Sections, ### Items
    i = 0
    n = len(lines)
    seen_first_chapter = False

    def ensure_chapter(title: str, chap_id: str) -> Dict[str, object]:
        ch: Dict[str, object] = {"id": chap_id, "title": title, "sections": [], "intro": []}
        chapters.append(ch)
        return ch

    while i < n:
        line = lines[i]
        if line.startswith("# ") and not line.startswith("## "):
            raw_h1 = line[2:].strip()
            h1_ids, clean_h1 = extract_anchors(raw_h1)
            m_ch = CHAPTER_H1_RE.match(line)
            if m_ch:
                seen_first_chapter = True
                ch_num = len(chapters) + 1
                ch_id = h1_ids[0] if h1_ids else f"chapter-{ch_num}"
                ids.register(ch_id)
                current_chapter = ensure_chapter(clean_h1, ch_id)
                i += 1
                continue
            elif not seen_first_chapter:
                page_title = clean_h1
                i += 1
                continue
            else:
                # Non-chapter H1 after chapters (e.g. Master Proof Patterns Index)
                ch_num = len(chapters) + 1
                ch_id = h1_ids[0] if h1_ids else f"chapter-{ch_num}"
                ids.register(ch_id)
                current_chapter = ensure_chapter(clean_h1, ch_id)
                i += 1
                continue

        if line.startswith("## ") and not line.startswith("### "):
            raw_h2 = line[3:].strip()
            h2_ids, clean_h2 = extract_anchors(raw_h2)
            i += 1
            # Optional blank lines then <!-- meta: ... -->
            meta: Dict[str, str] = {}
            j = i
            while j < n and not lines[j].strip():
                j += 1
            if j < n and META_COMMENT_RE.match(lines[j]):
                meta = parse_meta(lines[j])
                i = j + 1

            sec_id = h2_ids[0] if h2_ids else re.sub(r"[^a-z0-9]+", "-", clean_h2.lower()).strip("-")
            ids.register(sec_id)
            extra_sec_ids = h2_ids[1:]
            for eid in extra_sec_ids:
                ids.register(eid)

            sec_obj: Dict[str, object] = {
                "id": sec_id,
                "extra_ids": extra_sec_ids,
                "raw_title": clean_h2,
                "meta": meta,
                "intro_lines": [],
                "items": [],
            }

            # Collect section body until next # or ##
            cur_item: Optional[Dict[str, object]] = None
            while i < n:
                cur_line = lines[i]
                if (cur_line.startswith("# ") and not cur_line.startswith("## ")) or (
                    cur_line.startswith("## ") and not cur_line.startswith("### ")
                ):
                    break
                if cur_line.startswith("### ") and not cur_line.startswith("#### "):
                    raw_h3 = cur_line[4:].strip()
                    h3_ids, clean_h3 = extract_anchors(raw_h3)
                    item_id = h3_ids[0] if h3_ids else None
                    if item_id is not None:
                        ids.register(item_id)
                    for eid in h3_ids[1:]:
                        ids.register(eid)
                    cur_item = {
                        "id": item_id,
                        "extra_ids": h3_ids[1:],
                        "title": clean_h3,
                        "lines": [],
                    }
                    sec_obj["items"].append(cur_item)  # type: ignore[attr-defined]
                    i += 1
                    continue
                if cur_item is not None:
                    cur_item["lines"].append(cur_line)  # type: ignore[attr-defined]
                else:
                    sec_obj["intro_lines"].append(cur_line)  # type: ignore[attr-defined]
                i += 1

            if current_chapter is not None:
                current_chapter["sections"].append(sec_obj)  # type: ignore[attr-defined]
            else:
                standalone_sections.append(sec_obj)
            continue

        # Intro lines before first ## or # Chapter
        if current_chapter is None:
            intro_lines.append(line)
        else:
            current_chapter["intro"].append(line)  # type: ignore[attr-defined]
        i += 1

    # Helper to render a single section
    def render_section(sec: Dict[str, object]) -> str:
        sec_id = str(sec["id"])
        extra_ids: List[str] = sec["extra_ids"]  # type: ignore[assignment]
        raw_title = str(sec["raw_title"])
        meta: Dict[str, str] = sec["meta"]  # type: ignore[assignment]

        sec_badge = meta.get("sec", "")
        tier = meta.get("tier", "")
        coverage = meta.get("coverage", "ALL" if sec_id == "proof-patterns-index" else "")
        coverage_label = meta.get("coverageLabel", coverage)
        topic_url = meta.get("topic", "")

        display_title = strip_leading_sec_prefix(raw_title, sec_badge)

        badges_html: List[str] = []
        if sec_badge and sec_badge.lower() != "index":
            badges_html.append(f'<span class="badge badge-sec">{html.escape(sec_badge)}</span>')
        extra_spans = "".join(
            f'<span id="{html.escape(eid, quote=True)}"></span>' for eid in extra_ids
        )
        badges_html.append(f"<h2>{extra_spans}{format_inline(display_title)}</h2>")
        if tier:
            tier_cls = "badge-core" if tier.lower().startswith("core") else "badge-compressed"
            badges_html.append(f'<span class="badge {tier_cls}">{html.escape(tier)}</span>')
        if coverage and coverage.upper() != "ALL":
            badges_html.append(
                f'<span class="badge {cov_badge_class(coverage)}">{html.escape(coverage_label)}</span>'
            )
        if topic_url:
            badges_html.append(
                f'<a class="ref-pill topic" href="{html.escape(topic_url, quote=True)}">Open Intuition &amp; Visual →</a>'
            )

        sec_header = (
            f'<div id="{html.escape(sec_id, quote=True)}" class="rs-sec-header">\n'
            f'  {" ".join(badges_html)}\n'
            f'</div>'
        )

        body_parts: List[str] = []
        sec_intro = render_blocks(sec["intro_lines"], ids)  # type: ignore[arg-type]
        if sec_intro.strip():
            body_parts.append(sec_intro)

        for item in sec["items"]:  # type: ignore[attr-defined]
            item_id = item["id"]
            item_extra: List[str] = item["extra_ids"]
            item_title = str(item["title"])
            item_body = render_blocks(item["lines"], ids)
            item_extra_spans = "".join(
                f'<span id="{html.escape(eid, quote=True)}"></span>' for eid in item_extra
            )
            if item_id is not None:
                body_parts.append(
                    f'<article id="{html.escape(item_id, quote=True)}" class="card script-item">\n'
                    f'  <div class="script-item-head">\n'
                    f'    <strong>{item_extra_spans}{format_inline(item_title)}</strong>\n'
                    f'    <code class="script-item-id">#{html.escape(item_id)}</code>\n'
                    f'  </div>\n'
                    f'{item_body}\n'
                    f'</article>'
                )
            else:
                body_parts.append(
                    f'<article class="card script-item">\n'
                    f'  <div class="script-item-head">\n'
                    f'    <strong>{item_extra_spans}{format_inline(item_title)}</strong>\n'
                    f'  </div>\n'
                    f'{item_body}\n'
                    f'</article>'
                )

        cov_attr = coverage if coverage else "ALL"
        tier_attr = tier if tier else "Core"
        return (
            f'<section class="rs-section" data-sec-id="{html.escape(sec_id, quote=True)}" '
            f'data-coverage="{html.escape(cov_attr, quote=True)}" '
            f'data-tier="{html.escape(tier_attr, quote=True)}">\n'
            f'{sec_header}\n'
            f'{"".join(p + chr(10) for p in body_parts)}'
            f'</section>'
        )

    # Build TOC sidebar groups + main HTML
    toc_groups_html: List[str] = []
    main_sections_html: List[str] = []

    if intro_lines:
        intro_rendered = render_blocks(intro_lines, ids)
        if intro_rendered.strip():
            main_sections_html.append(f'<div class="rs-intro">{intro_rendered}</div>')

    for sec in standalone_sections:
        main_sections_html.append(render_section(sec))
        sec_id = str(sec["id"])
        if sec_id != "proof-patterns-index":
            meta = sec["meta"]  # type: ignore[assignment]
            cov = meta.get("coverage", "ALL")  # type: ignore[attr-defined]
            toc_groups_html.append(
                f'<a class="rs-toc-link" href="#{html.escape(sec_id, quote=True)}" '
                f'data-sec-id="{html.escape(sec_id, quote=True)}" '
                f'data-coverage="{html.escape(cov, quote=True)}">{html.escape(str(sec["raw_title"]))}</a>'
            )

    for ch in chapters:
        ch_id = str(ch["id"])
        ch_title = str(ch["title"])
        main_sections_html.append(
            f'<h2 id="{html.escape(ch_id, quote=True)}" class="rs-chapter-header">{format_inline(ch_title)}</h2>'
        )
        if ch["intro"]:
            ch_intro = render_blocks(ch["intro"], ids)  # type: ignore[arg-type]
            if ch_intro.strip():
                main_sections_html.append(ch_intro)

        group_links: List[str] = []
        for sec in ch["sections"]:  # type: ignore[attr-defined]
            main_sections_html.append(render_section(sec))
            sec_id = str(sec["id"])
            if sec_id == "proof-patterns-index":
                continue
            meta = sec["meta"]
            cov = meta.get("coverage", "ALL")
            group_links.append(
                f'<a class="rs-toc-link" href="#{html.escape(sec_id, quote=True)}" '
                f'data-sec-id="{html.escape(sec_id, quote=True)}" '
                f'data-coverage="{html.escape(cov, quote=True)}">{html.escape(str(sec["raw_title"]))}</a>'
            )

        if group_links:
            toc_groups_html.append(
                f'<div class="rs-toc-group">\n'
                f'  <div class="rs-toc-group-title">{html.escape(ch_title)}</div>\n'
                f'  {"".join(group_links)}\n'
                f'</div>'
            )

    has_patterns_index = "proof-patterns-index" in ids.seen
    quick_jump_html = (
        '<a class="rs-toc-link rs-toc-quick" href="#proof-patterns-index" '
        'data-sec-id="proof-patterns-index" data-coverage="ALL">★ Master Proof Patterns Index</a>'
        if has_patterns_index
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(page_title)}</title>
  <link rel="stylesheet" href="assets/styles.css" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
  <script defer src="assets/app.js"></script>
</head>
<body>
  <nav class="site-nav">
    <a class="site-brand" href="index.html">
      Nonlinear Optimization <span class="sub">Exam Prep Site</span>
    </a>
    <div class="nav-links">
      <a href="index.html">Concept Graph</a>
      <a href="reduced-script.html" class="active">Reduced Script</a>
      <a href="exercises.html">Exercise Book</a>
    </div>
  </nav>

  <div class="rs-layout" id="rs-layout">
    <aside class="rs-sidebar no-print" id="rs-sidebar" aria-label="Reduced Script Table of Contents">
      <div class="rs-sidebar-head">
        <span class="rs-sidebar-title">Contents (§§1–21)</span>
        <button type="button" class="rs-toggle-btn" id="rs-toggle-btn" aria-expanded="true" title="Toggle table of contents">◀</button>
      </div>
      <div class="rs-toc-body">
        {quick_jump_html}
        <div class="rs-toc-filters" id="rs-coverage-filters">
          <button type="button" class="filter-btn active" data-cov="ALL">All</button>
          <button type="button" class="filter-btn" data-cov="Drilled">Drilled</button>
          <button type="button" class="filter-btn" data-cov="Skipped in Part 1">Skipped in Part 1</button>
          <button type="button" class="filter-btn" data-cov="Upcoming">Upcoming</button>
        </div>
        {''.join(toc_groups_html)}
      </div>
    </aside>

    <main class="rs-main">
      <h1 style="margin:0 0 8px;font-size:28px;letter-spacing:-0.02em;">{format_inline(page_title)}</h1>
      {''.join(main_sections_html)}
    </main>
  </div>

  <script>
    document.addEventListener('DOMContentLoaded', function () {{
      var sidebar = document.getElementById('rs-sidebar');
      var layout = document.getElementById('rs-layout');
      var toggleBtn = document.getElementById('rs-toggle-btn');
      var filterBtns = document.querySelectorAll('#rs-coverage-filters .filter-btn');
      var sections = document.querySelectorAll('.rs-section');
      var tocLinks = document.querySelectorAll('.rs-toc-link');

      if (toggleBtn && sidebar && layout) {{
        toggleBtn.addEventListener('click', function () {{
          var collapsed = sidebar.classList.toggle('collapsed');
          layout.classList.toggle('sidebar-collapsed', collapsed);
          toggleBtn.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
          toggleBtn.textContent = collapsed ? '▶' : '◀';
        }});
      }}

      function applyCoverageFilter(cov) {{
        sections.forEach(function (sec) {{
          var secCov = sec.getAttribute('data-coverage') || 'ALL';
          var visible = cov === 'ALL' || secCov === 'ALL' || secCov === cov;
          sec.classList.toggle('is-hidden', !visible);
        }});
        tocLinks.forEach(function (lnk) {{
          var lnkCov = lnk.getAttribute('data-coverage') || 'ALL';
          var match = cov === 'ALL' || lnkCov === 'ALL' || lnkCov === cov;
          lnk.classList.toggle('is-dimmed', !match);
        }});
      }}

      filterBtns.forEach(function (btn) {{
        btn.addEventListener('click', function () {{
          filterBtns.forEach(function (b) {{ b.classList.remove('active'); }});
          btn.classList.add('active');
          applyCoverageFilter(btn.getAttribute('data-cov') || 'ALL');
        }});
      }});
    }});
  </script>
</body>
</html>
"""


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compile reduced-script.md to reduced-script.html.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to reduced-script.md")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Path to reduced-script.html")
    args = parser.parse_args(argv)

    md_text = args.input.read_text(encoding="utf-8")
    rendered = compile_reduced_script(md_text)
    args.output.write_text(rendered, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
