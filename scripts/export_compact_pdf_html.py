#!/usr/bin/env python3
"""Export a compact, PDF-ready HTML version of a Jupyter notebook.

Hides only boilerplate cell inputs tagged with `hide_input` (e.g., inline data
writers and inlined library definitions) while preserving 100% of markdown
narratives, team contribution tables, environment diagnostics, execution
outputs, tables, traces, and embedded figures.

Usage:
    python3 scripts/export_compact_pdf_html.py
    python3 scripts/export_compact_pdf_html.py \
        --notebook notebooks/Assignment1_PS2_Hybrid_Assistant_v2.ipynb \
        --output outputs/Assignment1_PS2_Hybrid_Assistant_v2_compact.html

Then open the generated HTML in Chrome/Edge -> Print -> Save as PDF
(Margins: Minimum, Scale: 85-90%, Background graphics: ON).
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

PRINT_CSS = """
<style>
  @page { size: A4 portrait; margin: 10mm 10mm 12mm 10mm; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 9.5pt;
    line-height: 1.42;
    color: #111827;
    max-width: 980px;
    margin: 0 auto;
    padding: 12px 16px;
  }
  h1 { font-size: 16pt; border-bottom: 2px solid #1e3a8a; padding-bottom: 4px; color: #1e3a8a; margin-top: 18px; }
  h2 { font-size: 13pt; color: #1e40af; margin-top: 14px; }
  h3 { font-size: 11pt; color: #1f2937; margin-top: 10px; }
  pre, code {
    font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
    font-size: 8pt;
  }
  pre {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 6px 8px;
    white-space: pre-wrap;
    word-break: break-word;
    overflow-wrap: anywhere;
    margin: 6px 0;
  }
  .cell { margin-bottom: 10px; }
  .cell-code-in { border-left: 3px solid #2563eb; padding-left: 8px; }
  .cell-exec-badge { font-size: 7.5pt; color: #475569; font-weight: 600; margin-bottom: 2px; }
  .cell-out { margin-top: 4px; }
  .hidden-note {
    font-size: 8pt;
    color: #64748b;
    font-style: italic;
    background: #f1f5f9;
    border-left: 3px solid #94a3b8;
    padding: 3px 8px;
    margin: 4px 0;
  }
  table {
    border-collapse: collapse;
    width: 100%;
    font-size: 7.8pt;
    margin: 6px 0;
    table-layout: auto;
  }
  th, td {
    border: 1px solid #cbd5e1;
    padding: 3px 5px;
    text-align: left;
    vertical-align: top;
    word-break: break-word;
  }
  th { background: #eff6ff; font-weight: 600; color: #1e3a8a; }
  tr:nth-child(even) td { background: #f8fafc; }
  img {
    max-width: 100%;
    height: auto;
    display: block;
    margin: 8px auto;
    page-break-inside: avoid;
  }
  blockquote {
    border-left: 3px solid #3b82f6;
    background: #eff6ff;
    padding: 6px 10px;
    margin: 6px 0;
    color: #1e293b;
  }
  @media print {
    body { max-width: none; padding: 0; }
    .cell-out img { page-break-inside: avoid; }
    h1, h2, h3 { page-break-after: avoid; }
  }
</style>
"""


def _render_markdown_basic(md_text: str) -> str:
    """Lightweight Markdown-to-HTML renderer (headings, tables, lists, bold/code)."""
    lines = md_text.splitlines()
    out: List[str] = []
    i = 0

    def _inline(s: str) -> str:
        s = html.escape(s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
        return s

    while i < len(lines):
        ln = lines[i]
        stripped = ln.strip()
        if not stripped:
            i += 1
            continue
        if stripped == "---":
            out.append("<hr/>")
            i += 1
            continue
        if stripped.startswith("### "):
            out.append(f"<h3>{_inline(stripped[4:])}</h3>")
            i += 1
            continue
        if stripped.startswith("## "):
            out.append(f"<h2>{_inline(stripped[3:])}</h2>")
            i += 1
            continue
        if stripped.startswith("# "):
            out.append(f"<h1>{_inline(stripped[2:])}</h1>")
            i += 1
            continue
        if stripped.startswith("> "):
            bq_lines = []
            while i < len(lines) and lines[i].strip().startswith("> "):
                bq_lines.append(_inline(lines[i].strip()[2:]))
                i += 1
            out.append(f"<blockquote>{'<br/>'.join(bq_lines)}</blockquote>")
            continue
        # Pipe table
        if "|" in stripped and i + 1 < len(lines) and re.match(r"^\s*\|?[\s:\-|]+\|?\s*$", lines[i + 1]):
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            tbl = ["<table><thead><tr>"]
            for h in headers:
                tbl.append(f"<th>{_inline(h)}</th>")
            tbl.append("</tr></thead><tbody>")
            for r in rows:
                tbl.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>")
            tbl.append("</tbody></table>")
            out.append("".join(tbl))
            continue
        # Bullet or numbered list
        if re.match(r"^[-*]\s+", stripped) or re.match(r"^\d+\.\s+", stripped):
            is_ol = bool(re.match(r"^\d+\.\s+", stripped))
            tag = "ol" if is_ol else "ul"
            items = []
            while i < len(lines):
                s = lines[i].strip()
                if is_ol and re.match(r"^\d+\.\s+", s):
                    items.append(f"<li>{_inline(re.sub(r'^\d+\.\s+', '', s))}</li>")
                    i += 1
                elif (not is_ol) and re.match(r"^[-*]\s+", s):
                    items.append(f"<li>{_inline(re.sub(r'^[-*]\s+', '', s))}</li>")
                    i += 1
                else:
                    break
            out.append(f"<{tag}>" + "".join(items) + f"</{tag}>")
            continue
        # Paragraph
        para = []
        while i < len(lines) and lines[i].strip() and not lines[i].strip().startswith(("#", ">", "---", "|")):
            if re.match(r"^([-*]|\d+\.)\s+", lines[i].strip()):
                break
            para.append(_inline(lines[i].strip()))
            i += 1
        if para:
            out.append(f"<p>{' '.join(para)}</p>")
        else:
            out.append(f"<p>{_inline(stripped)}</p>")
            i += 1
    return "\n".join(out)


def _render_fallback_html(nb: Dict[str, Any], title: str) -> tuple[str, int]:
    """Render notebook to clean compact HTML without requiring nbconvert."""
    parts: List[str] = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>",
        f"<title>{html.escape(title)}</title>",
        PRINT_CSS,
        "</head><body>",
    ]
    hidden_count = 0
    for idx, cell in enumerate(nb["cells"]):
        ctype = cell.get("cell_type")
        src = "".join(cell.get("source", []))
        tags = set(cell.get("metadata", {}).get("tags", []))

        if ctype == "markdown":
            parts.append(f"<div class='cell cell-md'>{_render_markdown_basic(src)}</div>")
            continue

        if ctype != "code":
            continue

        ec = cell.get("execution_count")
        outs = cell.get("outputs", [])
        if "hide_input" in tags:
            hidden_count += 1
            if not outs:
                continue
        else:
            badge = f"In [{ec if ec is not None else ' '}]:"
            parts.append(
                "<div class='cell cell-code-in'>"
                f"<div class='cell-exec-badge'>{badge}</div>"
                f"<pre><code>{html.escape(src)}</code></pre>"
                "</div>"
            )

        if outs:
            out_parts = ["<div class='cell cell-out'>"]
            for o in outs:
                ot = o.get("output_type")
                if ot == "stream":
                    txt = "".join(o.get("text", []))
                    out_parts.append(f"<pre>{html.escape(txt)}</pre>")
                elif ot == "error":
                    tb = "\n".join(o.get("traceback", []))
                    out_parts.append(f"<pre style='color:#b91c1c'>{html.escape(tb)}</pre>")
                elif ot in ("display_data", "execute_result"):
                    d = o.get("data", {})
                    if "image/png" in d:
                        b64 = d["image/png"]
                        if isinstance(b64, list):
                            b64 = "".join(b64)
                        b64 = b64.strip()
                        out_parts.append(f"<img src='data:image/png;base64,{b64}' alt='Cell {idx} Figure'/>")
                    elif "text/html" in d:
                        out_parts.append("".join(d["text/html"]))
                    elif "text/markdown" in d:
                        out_parts.append(_render_markdown_basic("".join(d["text/markdown"])))
                    elif "text/plain" in d:
                        out_parts.append(f"<pre>{html.escape(''.join(d['text/plain']))}</pre>")
            out_parts.append("</div>")
            parts.append("\n".join(out_parts))

    if hidden_count:
        parts.insert(
            4,
            f"<div class='hidden-note'>Compact PDF Export: {hidden_count} boilerplate data-writer/library "
            "code cells (tagged <code>hide_input</code>) are omitted from printed source view; "
            "100% of executable code remains intact inside the submitted <code>.ipynb</code> file, "
            "and 100% of outputs, metrics, traces, and charts are rendered below.</div>",
        )
    parts.append("</body></html>")
    return "\n".join(parts), hidden_count


def export_compact_html(notebook_path: Path, output_path: Path, prefer_nbconvert: bool = True) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))

    if prefer_nbconvert and shutil.which("jupyter"):
        cmd = [
            "jupyter",
            "nbconvert",
            "--to",
            "html",
            "--TagRemovePreprocessor.enabled=True",
            "--TagRemovePreprocessor.remove_input_tags",
            "hide_input",
            "--output",
            output_path.name,
            "--output-dir",
            str(output_path.parent.resolve()),
            str(notebook_path.resolve()),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and output_path.exists():
            # Inject print-friendly CSS into nbconvert HTML
            raw_html = output_path.read_text(encoding="utf-8")
            if "</head>" in raw_html:
                raw_html = raw_html.replace("</head>", PRINT_CSS + "\n</head>", 1)
                output_path.write_text(raw_html, encoding="utf-8")
            print(f"[nbconvert] Exported compact HTML -> {output_path}")
            return output_path

    html_doc, hidden_n = _render_fallback_html(nb, title=notebook_path.stem)
    output_path.write_text(html_doc, encoding="utf-8")
    print(
        f"[builtin-html] Exported compact PDF-ready HTML -> {output_path} "
        f"({hidden_n} hide_input cells omitted from printed code view; {output_path.stat().st_size / 1024:.1f} KB)"
    )
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Export compact PDF-ready HTML from a tagged Jupyter notebook.")
    parser.add_argument(
        "--notebook",
        default="notebooks/Assignment1_PS2_Hybrid_Assistant_v2.ipynb",
        help="Path to input .ipynb file",
    )
    parser.add_argument(
        "--output",
        default="outputs/Assignment1_PS2_Hybrid_Assistant_v2_compact.html",
        help="Path to output PDF-ready .html file",
    )
    args = parser.parse_args()
    nb_path = Path(args.notebook)
    if not nb_path.exists():
        print(f"ERROR: Notebook not found: {nb_path}", file=sys.stderr)
        return 1
    export_compact_html(nb_path, Path(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
