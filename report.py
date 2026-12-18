"""Typeset the Chinese experimental section with Chromium."""
from pathlib import Path

import mistune
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "实验复现与对比分析.md"
CSS = """
@page { size: A4; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; color: #192e43; font: 10.4pt/1.63 "Noto Sans CJK SC", sans-serif; }
section { height: 296.8mm; padding: 13mm 18mm 15mm; position: relative; break-after: page; }
section:last-child { break-after: auto; }
header, footer { display: flex; justify-content: space-between; color: #40617b; font-size: 8.6pt; }
header { border-bottom: 1.4pt solid #164b6b; padding-bottom: 1.7mm; margin-bottom: 4.5mm; }
footer { position: absolute; bottom: 9mm; left: 18mm; right: 18mm; border-top: .6pt solid #becfd6;
         padding-top: 1.6mm; }
h1, h2 { line-height: 1.35; color: #153b59; }
h1 { margin: 0 0 3.5mm; font-size: 18.5pt; }
h2 { margin: 4.2mm 0 2.1mm; font-size: 13.6pt; }
p { margin: 0 0 2.3mm; text-align: justify; }
strong { color: #103d5d; }
code { font: 9.2pt "DejaVu Sans Mono"; }
a { color: #006963; text-decoration: none; }
table { border-collapse: collapse; width: 100%; font-size: 9.55pt; margin: 3mm 0 2mm; }
td, th { padding: 1.17mm 1.8mm; text-align: right; font-variant-numeric: tabular-nums; }
section:nth-child(3) :is(td, th) { text-align: left; }
section:nth-child(n+3) :is(td, th) { padding-block: .72mm; }
section:first-child table:first-of-type :is(td, th):nth-child(2) { text-align: left; }
section:first-child table:first-of-type td:not(:first-child) strong { color: #006963; }
section:is(:nth-child(2), :last-child) tbody tr:nth-child(-n+3) td { background: #e7f3f2; }
section:is(:nth-child(2), :last-child) tbody tr:nth-child(3) td { border-bottom: 1pt solid #478b87; }
td:first-child, th:first-child { text-align: left; }
th { color: white; background: #174464; }
tr:nth-child(even) td { background: #f0f5f7; }
td { border-bottom: .5pt solid #d2dfe4; }
blockquote, p:has(em) { margin: 0 0 3mm; color: #455e71; font-size: 8.95pt; line-height: 1.55; }
blockquote { border-left: 2pt solid #4b8c8b; padding-left: 2.6mm; }
em { font-style: normal; }
img { width: 100%; display: block; }
p:has(img) { margin: 3.8mm 0 2mm; }
"""


def render():
    md = mistune.create_markdown(plugins=["table"])
    raw = SOURCE.read_text(encoding="utf-8")
    first, rest = raw.split("## 5.3 ")
    second, rest = rest.split("## 5.4 ")
    third, fourth = rest.split("## 5.6 ")
    pages = [first, "## 5.3 " + second, "## 5.4 " + third, "## 5.6 " + fourth]
    html = f'<html lang="zh-CN"><meta charset="utf-8"><base href="{ROOT.as_uri()}/">'
    html += f"<title>检索增强问答：实验复现与对比分析</title><style>{CSS}</style>"
    for i, part in enumerate(pages, 1):
        html += f"""<section>
            <header><span>机器学习课程设计　 /　检索增强问答</span><span>Natural Questions　·　NQ-DPR</span></header>
            <main>{md(part)}</main>
            <footer><span>实验复现与对比分析</span><span>{i}　/　{len(pages)}</span></footer>
            </section>"""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 794, "height": 1123})
        page.goto(SOURCE.as_uri())
        page.set_content(html + "</html>")
        page.emulate_media(media="print")
        page.evaluate("document.fonts.ready")
        assert page.evaluate("Array.from(document.images).every(e => e.naturalWidth > 0)")
        gaps = page.evaluate("""Array.from(document.querySelectorAll('section'), s =>
            s.querySelector('footer').getBoundingClientRect().top -
            s.querySelector('main').getBoundingClientRect().bottom)""")
        print("Space above footer (px):", gaps)
        assert min(gaps) >= 6, "Body overlaps footer"
        page.pdf(path=SOURCE.with_suffix(".pdf"), print_background=True, prefer_css_page_size=True)
        browser.close()


if __name__ == "__main__":
    render()
