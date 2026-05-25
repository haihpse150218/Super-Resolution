"""Render report/report.md to a styled, self-contained report/report.html.

Workflow for PDF on Windows (Pandoc/weasyprint not installed):
    python scripts/render_report_html.py
    start report/report.html      # opens in default browser
    # In Chrome/Edge: Ctrl+P -> Destination: Save as PDF -> Margins: Default

Flags:
    --no-embed   keep <img src="figures/..."> instead of base64-embedding
    --out PATH   override output path (default: report/report.html)
"""
from __future__ import annotations

import argparse
import base64
import mimetypes
import re
import sys
from pathlib import Path

import markdown
from markdown.extensions.codehilite import CodeHiliteExtension
from markdown.extensions.tables import TableExtension
from markdown.extensions.toc import TocExtension
from pygments.formatters import HtmlFormatter

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
SRC_MD = REPORT_DIR / "report.md"


CSS_TEMPLATE = """
@page {{ size: A4; margin: 18mm 16mm; }}

:root {{
  --fg: #1a1a1a;
  --muted: #4a4a4a;
  --accent: #1f3a93;
  --border: #d0d0d0;
  --code-bg: #f6f8fa;
  --table-stripe: #fafafa;
}}

html {{ font-size: 11pt; }}
body {{
  color: var(--fg);
  font-family: "Charter", "Georgia", "Cambria", "Liberation Serif", serif;
  line-height: 1.55;
  max-width: 190mm;
  margin: 0 auto;
  padding: 0 4mm;
  text-rendering: optimizeLegibility;
}}

h1, h2, h3, h4, h5, h6 {{
  font-family: "Inter", "Helvetica Neue", "Segoe UI", "Liberation Sans", sans-serif;
  color: var(--accent);
  line-height: 1.25;
  margin-top: 1.6em;
  margin-bottom: 0.5em;
  page-break-after: avoid;
}}
h1 {{ font-size: 1.9rem; border-bottom: 2px solid var(--accent); padding-bottom: .25em; }}
h2 {{ font-size: 1.45rem; border-bottom: 1px solid var(--border); padding-bottom: .2em; }}
h3 {{ font-size: 1.2rem; }}
h4 {{ font-size: 1.05rem; color: var(--muted); }}

p {{ margin: .55em 0; }}
strong {{ color: #000; }}
em {{ color: #2a2a2a; }}
hr {{ border: 0; border-top: 1px solid var(--border); margin: 1.4em 0; }}

a {{ color: var(--accent); text-decoration: none; }}
a:hover {{ text-decoration: underline; }}

ul, ol {{ margin: .4em 0 .8em 1.4em; }}
li {{ margin: .15em 0; }}

blockquote {{
  border-left: 3px solid var(--accent);
  margin: 1em 0;
  padding: .3em 1em;
  color: var(--muted);
  background: #f8f9fc;
}}

code {{
  font-family: "JetBrains Mono", "Consolas", "Liberation Mono", monospace;
  font-size: .9em;
  background: var(--code-bg);
  padding: 1px 4px;
  border-radius: 3px;
}}
pre {{
  background: var(--code-bg);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: .7em .9em;
  overflow-x: auto;
  font-size: .85em;
  line-height: 1.4;
  page-break-inside: avoid;
}}
pre code {{ background: transparent; padding: 0; }}

table {{
  border-collapse: collapse;
  width: 100%;
  margin: 1em 0;
  font-size: .9em;
  page-break-inside: avoid;
}}
th, td {{
  border: 1px solid var(--border);
  padding: 5px 9px;
  text-align: left;
  vertical-align: top;
}}
th {{
  background: #eef1f8;
  font-family: "Inter", "Segoe UI", sans-serif;
  font-weight: 600;
  color: var(--accent);
}}
tbody tr:nth-child(even) {{ background: var(--table-stripe); }}

img {{
  display: block;
  max-width: 100%;
  height: auto;
  margin: 1em auto;
  page-break-inside: avoid;
}}

/* Caption convention: bare italic line directly after an image */
img + em, p > img + em {{ display: block; text-align: center; color: var(--muted); font-size: .9em; }}

.toc {{
  background: #f8f9fc;
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: .8em 1.2em;
  margin: 1.2em 0;
  page-break-inside: avoid;
}}
.toc > ul {{ margin: 0 0 0 1em; }}
.toc a {{ color: var(--fg); }}

{pygments_css}
""".strip()


_SRC_ATTR = re.compile(r'\bsrc="([^"]+)"')


def embed_images(html: str, base_dir: Path) -> tuple[str, int]:
    """Rewrite src="figures/X.png" -> data URI on every <img> tag, regardless of attribute order."""
    embedded = 0

    def rewrite_tag(tag_match: re.Match[str]) -> str:
        nonlocal embedded
        tag = tag_match.group(0)

        def rewrite_src(src_match: re.Match[str]) -> str:
            nonlocal embedded
            src = src_match.group(1)
            if src.startswith(("http://", "https://", "data:")):
                return src_match.group(0)
            img_path = (base_dir / src).resolve()
            if not img_path.exists():
                print(f"  warn: missing image {img_path}", file=sys.stderr)
                return src_match.group(0)
            mime, _ = mimetypes.guess_type(str(img_path))
            mime = mime or "image/png"
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            embedded += 1
            return f'src="data:{mime};base64,{b64}"'

        return _SRC_ATTR.sub(rewrite_src, tag)

    html = re.sub(r"<img\b[^>]*>", rewrite_tag, html)
    return html, embedded


def render(src: Path, out: Path, embed: bool = True) -> None:
    md_text = src.read_text(encoding="utf-8")

    md = markdown.Markdown(
        extensions=[
            TableExtension(),
            "fenced_code",
            CodeHiliteExtension(guess_lang=False, noclasses=False),
            TocExtension(title="Contents", anchorlink=True),
            "sane_lists",
            "smarty",
        ],
        output_format="html5",
    )
    body_html = md.convert(md_text)

    pygments_css = HtmlFormatter(style="friendly").get_style_defs(".codehilite")
    css = CSS_TEMPLATE.format(pygments_css=pygments_css)

    title = "Image Super-Resolution for Low-Quality Images"
    full_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>{css}</style>
</head>
<body>
{body_html}
</body>
</html>
"""

    n_embedded = 0
    if embed:
        full_html, n_embedded = embed_images(full_html, src.parent)

    out.write_text(full_html, encoding="utf-8")
    size_kb = out.stat().st_size / 1024
    detail = f"{n_embedded} image(s) embedded" if embed else "images linked"
    print(f"wrote {out}  ({size_kb:,.1f} KB, {detail})")
    if embed:
        print("Open in Chrome/Edge -> Ctrl+P -> Save as PDF for the final deliverable.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=REPORT_DIR / "report.html")
    ap.add_argument("--no-embed", action="store_true", help="keep relative <img src> instead of base64")
    ap.add_argument("--src", type=Path, default=SRC_MD)
    args = ap.parse_args()

    if not args.src.exists():
        sys.exit(f"missing source: {args.src}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    render(args.src, args.out, embed=not args.no_embed)


if __name__ == "__main__":
    main()
