"""Render REPORT.md to REPORT.html and REPORT.pdf (via headless Microsoft Edge)."""
import subprocess
from pathlib import Path

import markdown

root = Path(__file__).parent
body = markdown.markdown((root / "REPORT.md").read_text(encoding="utf-8"), extensions=["tables"])
css = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: 'Times New Roman', Times, serif; font-size: 10.5pt; line-height: 1.4; color: #111; max-width: 180mm; margin: auto; }
h1 { font-size: 17pt; text-align: center; margin-bottom: 4pt; }
h2 { font-size: 12pt; margin-top: 14pt; border-bottom: 1px solid #999; }
h3 { font-size: 11pt; margin-top: 10pt; }
table { border-collapse: collapse; width: 100%; font-size: 9pt; margin: 6pt 0; page-break-inside: avoid; }
th, td { border: 1px solid #aaa; padding: 2pt 4pt; text-align: left; }
th { background: #eee; }
img { display: block; max-width: 70%; margin: 8pt auto 2pt; }
code { font-size: 9pt; }
hr { border: 0; border-top: 1px solid #ccc; }
"""
html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Report</title><style>{css}</style></head><body>{body}</body></html>"
(root / "REPORT.html").write_text(html, encoding="utf-8")

edge_candidates = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]
edge = next(p for p in edge_candidates if p.exists())
subprocess.run(
    [str(edge), "--headless", "--disable-gpu", "--no-pdf-header-footer",
     f"--print-to-pdf={root / 'REPORT.pdf'}", (root / "REPORT.html").as_uri()],
    check=True,
)
print("wrote", root / "REPORT.pdf")
