"""Render the markdown deliverables to styled HTML and print-to-PDF via Chrome.

Usage (conda env ``ds``):

    python make_document_pdfs.py [paper] [methodology] [comparison]

With no arguments all three documents are rebuilt. Images referenced in the
markdown are inlined as base64 so the HTML/PDF are self-contained.
"""
from __future__ import annotations

import base64
import mimetypes
import re
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS_PAPER = """
@page{size:A4;margin:18mm 18mm}
body{font-family:Georgia,'Times New Roman',serif;color:#111;line-height:1.5;font-size:10.5pt;text-align:justify}
h1{font-family:-apple-system,'Segoe UI',Arial,sans-serif;font-size:18pt;line-height:1.25;text-align:left;margin-bottom:4px}
h2{font-family:-apple-system,'Segoe UI',Arial,sans-serif;font-size:13pt;color:#16365c;margin-top:20px;border-bottom:1px solid #ccc;padding-bottom:2px;page-break-after:avoid}
h3{font-family:-apple-system,'Segoe UI',Arial,sans-serif;font-size:11pt;color:#34495e;page-break-after:avoid}
p{margin:6px 0}hr{border:none;border-top:1px solid #ccc;margin:10px 0}
p:has(+ table){break-after:avoid;page-break-after:avoid}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:8.8pt;page-break-inside:avoid;text-align:left}
th,td{border:1px solid #c8d0da;padding:4px 7px}th{background:#eef3fa;font-weight:bold}tr:nth-child(even){background:#f8fafc}
code{background:#f1f5f9;padding:1px 4px;border-radius:3px;font-family:Menlo,monospace;font-size:8.8pt}
img{max-width:88%;height:auto;display:block;margin:10px auto 2px;page-break-inside:avoid}
em{color:#333}p:has(img)+p em{display:block;text-align:center;font-size:8.8pt;font-style:italic;margin:0 auto 12px;max-width:92%}
"""

CSS_TECH = """
@page{size:A4;margin:16mm 14mm}
body{font-family:-apple-system,'Segoe UI',Helvetica,Arial,sans-serif;color:#1a1a1a;line-height:1.45;font-size:11pt}
h1{font-size:20pt;border-bottom:3px solid #2c5aa0;padding-bottom:6px}
h2{font-size:14pt;margin-top:18px;border-bottom:1px solid #ddd;padding-bottom:3px;color:#2c5aa0;page-break-after:avoid}
h3{font-size:12pt;color:#34495e;page-break-after:avoid}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:8.6pt;page-break-inside:avoid}
th,td{border:1px solid #cbd5e0;padding:4px 7px;text-align:left}
th{background:#eef3fa;font-weight:600}tr:nth-child(even){background:#f8fafc}
code{background:#f1f5f9;padding:1px 4px;border-radius:3px;font-size:9pt}
pre{background:#f6f8fa;border:1px solid #e2e8f0;border-radius:6px;padding:9px;font-size:8.6pt;page-break-inside:avoid}
pre code{background:none;padding:0}
img{max-width:100%;height:auto;display:block;margin:8px auto 2px;border:1px solid #e2e8f0;border-radius:4px;page-break-inside:avoid}
em{color:#475569}p:has(img)+p em{display:block;text-align:center;font-size:8.8pt}
"""

CSS_LANDSCAPE = CSS_TECH.replace("size:A4;", "size:A4 landscape;")

DOCS = {
    "paper": ("Caspian_Sea_Level_Decline_PAPER", CSS_PAPER),
    "methodology": ("Caspian_Methodology_Revised_EN", CSS_TECH),
    "comparison": ("Caspian_Results_Comparison", CSS_LANDSCAPE),
}


def embed_images(html: str) -> str:
    def repl(m: re.Match) -> str:
        src = m.group(1)
        p = ROOT / src
        if not p.exists():
            print(f"  [warn] missing image: {src}")
            return m.group(0)
        mime = mimetypes.guess_type(p.name)[0] or "image/png"
        data = base64.b64encode(p.read_bytes()).decode()
        return m.group(0).replace(src, f"data:{mime};base64,{data}")
    return re.sub(r'<img[^>]*? src="([^"]+)"', repl, html)


def build(name: str) -> None:
    stem, css = DOCS[name]
    md_path = ROOT / f"{stem}.md"
    body = markdown.markdown(md_path.read_text(), extensions=["tables", "fenced_code"])
    body = embed_images(body)
    html = ("<!doctype html><html><head><meta charset='utf-8'><style>"
            + css + "</style></head><body>" + body + "</body></html>")
    html_path = ROOT / f"{stem}.html"
    html_path.write_text(html)
    pdf_path = ROOT / f"{stem}.pdf"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--virtual-time-budget=12000", f"--print-to-pdf={pdf_path}",
                    f"file://{html_path}"], check=True, capture_output=True)
    print(f"  {pdf_path.name}: {pdf_path.stat().st_size/1e6:.1f} MB")


def build_paper_docx() -> None:
    """Rebuild the paper DOCX from the markdown (requires python-docx + htmldocx)."""
    from htmldocx import HtmlToDocx
    from docx import Document

    stem, _ = DOCS["paper"]
    body = markdown.markdown((ROOT / f"{stem}.md").read_text(),
                             extensions=["tables", "fenced_code"])
    body = re.sub(r'src="(output/[^"]+)"', lambda m: f'src="{ROOT / m.group(1)}"', body)
    # htmldocx can merge a centered DIV with the preceding paragraph. Use a
    # real paragraph for display equations so Word keeps them separate.
    body = re.sub(
        r'<div style="text-align:center">(.*?)</div>',
        r'<p style="text-align:center">\1</p>',
        body,
        flags=re.DOTALL,
    )
    doc = Document()
    HtmlToDocx().add_html_to_document(body, doc)
    # htmldocx preserves image pixel dimensions, which can exceed the page and
    # be clipped by Word. Scale inline figures to the usable page width while
    # preserving their aspect ratios.
    section = doc.sections[0]
    usable_width = section.page_width - section.left_margin - section.right_margin
    for shape in doc.inline_shapes:
        if shape.width > usable_width:
            scale = usable_width / shape.width
            shape.width = int(shape.width * scale)
            shape.height = int(shape.height * scale)
    doc.save(ROOT / f"{stem}.docx")
    print(f"  {stem}.docx rebuilt")


def main() -> None:
    targets = sys.argv[1:] or list(DOCS)
    for name in targets:
        print(f"[{name}]")
        build(name)
        if name == "paper":
            build_paper_docx()


if __name__ == "__main__":
    main()
