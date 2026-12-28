"""Check frozen evidence and exercise both local viewing modes of the report."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import csv
import gzip
import json
import math
import re
import shutil
import subprocess
import threading
import time
import unittest
from collections import Counter
from contextlib import contextmanager
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from statistics import median
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from export_report_views import measurements
from test_blind_data import load
from verify_stage_a import check_readme


# ===========================================================
#                Report Locations and Viewports
# ===========================================================
ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "report.html"
PREFIX = "/CrystalScout/"
VIEWS = ("overview", "method", "physics", "experiments")
WIDTHS = (1920, 1440, 1366, 1280, 1024, 941, 940, 880, 820, 801, 800, 768, 761, 760, 600, 430, 390, 375, 360, 320)
LABELS = ("结果与指标", "系统架构", "理化特征", "实验对比")
INTERNAL_TERMS = re.compile(
    r"池|席|派发|派工|实派|轨|波|封存|v5_react|v4_clean|no_llm_open|no_llm_rule|v6_fusion|wave_w2"
    r"|预选面板|高能尾部连续会话复核|R4|展望"
)


# ===========================================================
#                     Local Report Server
# ===========================================================
class ReportHandler(SimpleHTTPRequestHandler):
    """Serve only the report and its local assets below a project prefix."""
    def do_GET(self):
        """Emulate a subdirectory installation, allowing no repository traversal."""
        path = unquote(urlsplit(self.path).path)
        target = (ROOT / path.removeprefix(PREFIX)).resolve()
        if not path.startswith(PREFIX) or not target.is_relative_to(ROOT):
            self.send_error(404)
            return
        if target != PAGE and not target.is_relative_to(ROOT / "assets") and not target.is_relative_to(ROOT / "data"):
            self.send_error(404)
            return
        if not target.is_file():
            self.send_error(404)
            return
        content = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", self.guess_type(str(target)))
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, *args):
        """Keep normal browser requests out of the unit-test log."""


@contextmanager
def local_report():
    """Bind an ephemeral loopback port and join the server thread after the test."""
    with HTTPServer(("127.0.0.1", 0), ReportHandler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}{PREFIX}"
        finally:
            server.shutdown()
            thread.join()


# ===========================================================
#                    Rendered Chart Bounds
# ===========================================================
CHART_CHECK = """() => {
    const problems = [];
    const section = document.querySelector("main > section:not([hidden])") || document;
    const box = el => el.getBoundingClientRect();
    const fits = (inset, frame) => inset.left >= frame.left - 0.5
        && inset.right <= frame.right + 0.5 && inset.top >= frame.top - 0.5
        && inset.bottom <= frame.bottom + 0.5;
    const touches = (a,b) => Math.min(a.right,b.right) - Math.max(a.left,b.left) > 0.5
        && Math.min(a.bottom,b.bottom) - Math.max(a.top,b.top) > 0.5;
    for (const svg of section.querySelectorAll("svg")) {
        const frame = box(svg);
        const labels = Array.from(svg.querySelectorAll("text:not(:has(tspan)), text > tspan"));
        for (const [index, el] of labels.entries()) {
            const bounds = box(el);
            if (!bounds.width || !bounds.height || !fits(bounds, frame)) problems.push(el.textContent);
            const panel = el.closest("g.step, g.memory")?.querySelector('rect[rx="12"]');
            if (panel) {
                const edge = box(panel);
                const gap = Math.min(bounds.left - edge.left, edge.right - bounds.right,
                                     bounds.top - edge.top, edge.bottom - bounds.bottom);
                if (gap < 4) problems.push(["padding", el.textContent, gap]);
            }
            for (const prev of labels.slice(0,index)) {
                if (touches(bounds, box(prev))) problems.push([el.textContent, prev.textContent]);
            }
            for (const rect of svg.querySelectorAll("rect")) {
                const card = svg === document.documentElement && (rect.hasAttribute("rx") && rect.getAttribute("rx") !== "4")
                    && touches(bounds, box(rect));
                if (card ? !fits(bounds,box(rect)) : touches(bounds,box(rect))) problems.push(el.textContent);
            }
        }
        // 按路径弧长采样并转换至视口坐标，折线的空白包围区域不算碰撞。
        const bounds = labels.map(box);
        for (const path of svg.querySelectorAll("path[marker-end]")) {
            const length = path.getTotalLength(), matrix = path.getScreenCTM();
            for (let i = 0; i <= length; i++) {
                const p = path.getPointAtLength(i).matrixTransform(matrix);
                const j = bounds.findIndex(b => p.x >= b.left - 1 && p.x <= b.right + 1
                    && p.y >= b.top - 1 && p.y <= b.bottom + 1);
                if (j >= 0) {
                    problems.push(["arrow", labels[j].textContent]);
                    break;
                }
            }
        }
    }
    for (const eq of section.querySelectorAll(".equation")) {
        const display = eq.querySelectorAll(".katex-display");
        const bases = eq.querySelectorAll(".katex-display .katex-html > .base");
        if (display.length !== 1 || !bases.length || eq.scrollWidth > eq.clientWidth
            || getComputedStyle(eq).overflowY !== "hidden") {
            problems.push("missing or oversized formula");
        }
        for (const base of bases) if (!fits(box(base), box(eq))) problems.push(base.textContent);
        if (eq.scrollHeight > eq.clientHeight) {
            problems.push(["equation scroll", eq.innerText]);
        }
    }
    // 用标点字符自身的排版边界与公式最后一个字形块比较，验证两者处在同一行。
    for (const el of section.querySelectorAll("p, li, figcaption")) {
        if (!el.getClientRects().length) continue;
        const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
        while (walker.nextNode()) {
            const node = walker.currentNode;
            if (node.parentElement.closest(".katex")) continue;
            for (const match of node.data.matchAll(/[。，；：、）】》]/g)) {
                const range = document.createRange();
                range.setStart(node, match.index);
                range.setEnd(node, match.index + 1);
                const mark = range.getBoundingClientRect();
                if (!mark.width) continue;
                if (mark.left <= box(el).left + 0.5) problems.push(["line start", node.data.slice(0, 30)]);
                if (match.index !== 0) continue;
                const math = node.previousSibling;
                if (!math?.classList?.contains("katex")) continue;
                const tail = box(math.querySelector(".katex-html").lastElementChild);
                if (mark.top >= tail.bottom || mark.bottom <= tail.top) {
                    problems.push(["detached punctuation", math.textContent]);
                }
            }
        }
    }
    for (const el of section.querySelectorAll(".hero, .hero-head, .intro, .links, .breakdown, .breakdown-bottom, .evaluation-protocol, .panel, #coords, #lattice, #catalog, .structure, .defs article, #postTicks, #filters, .history, .kpi, .class-rows > div, #benchmark-table, .summary")) {
        if (el.clientWidth && el.scrollWidth > el.clientWidth + 1) problems.push(el.id || el.className);
    }
    for (const cell of section.querySelectorAll(".class-rows dt, .class-rows dd")) {
        if (cell.scrollWidth > cell.clientWidth + 1) problems.push(cell.textContent);
        if (box(cell).height > 1.5 * parseFloat(getComputedStyle(cell).lineHeight)) problems.push(cell.textContent);
    }
    const ticks = Array.from(section.querySelectorAll("#postTicks span"));
    for (const [i, tick] of ticks.entries()) {
        if (i && touches(box(tick), box(ticks[i - 1]))) problems.push("request ticks");
    }
    return problems;
}"""


# ===========================================================
#              Evidence and Offline Report Checks
# ===========================================================
class BlindReport(unittest.TestCase):
    """Exercise both local viewing modes and verify report-specific measurements."""

    def test_local_links_and_bindings(self):
        """Check navigation targets, script syntax and local dependencies."""
        html = PAGE.read_text(encoding="utf-8")
        ids = re.findall(r'\bid="([^"]+)"', html)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(tuple(re.findall(r'data-view="([^"]+)"', html)), VIEWS)
        for link in re.findall(r'(?:href|src|srcset)="([^"]+)"', html):
            if link == "data:,":
                continue
            if link.startswith("#"):
                self.assertIn(link[1:], ids)
            else:
                self.assertTrue((ROOT / link).is_file(), link)
        script = (ROOT / "assets/blind.js").read_text(encoding="utf-8")
        for key in re.findall(r'\$\("([^"]+)"\)', script):
            self.assertIn(key, ids)
        self.assertNotRegex(html, r"https?://")
        self.assertEqual(tuple(re.findall(r'data-view="[^"]+">([^<]+)</button>', html)), LABELS)
        self.assertEqual(len(re.findall(r"<h1>[^<]+</h1>\s*<p\b", html)), len(VIEWS))
        displays = re.findall(r'<div class="equation">(.+?)</div>', html, re.S)
        self.assertEqual(len(displays), 15)
        for equation in displays:
            self.assertRegex(equation, r"^\$\$[^$]+\$\$$")
            self.assertNotIn("<", equation)
        self.assertEqual(html.count("$$"), 2 * len(displays))
        self.assertIn('src="data/blind-data.js"', html)
        if node := shutil.which("node"):
            for source in re.findall(r'src="([^"]+\.js)"', html):
                subprocess.run([node, "--check", ROOT / source], check=True)

    def test_readme_summary(self):
        """Check the public headings, terminology and six strategy rows against the saved data."""
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        check_readme(readme)
        self.assertNotRegex(readme, INTERNAL_TERMS)
        self.assertNotIn("\u3000", readme)
        for term in ("$", "美元", "USD", "费用", "计费", "R4", "三视角", "预选面板", "派工", "封存"):
            with self.subTest(term=term), self.assertRaises(ValueError):
                check_readme(term)
        self.assertEqual(re.findall(r"^## (.+)$", readme, re.M), [
            "Introduction", "Architecture", "Results", "Interactive Report", "Quick Start",
            "Documentation & Structure", "References", "License",
        ])
        self.assertIn('src="assets/architecture.svg"', readme)
        self.assertIn('<source media="(max-width: 1023px)" srcset="assets/architecture-mobile.svg">', readme)
        self.assertIn("[CrystalEditor](https://github.com/tr1v1a1/CrystalEditor)", readme)
        self.assertIn("README.md#results", (ROOT / "SEARCH.md").read_text(encoding="utf-8"))
        results = readme.split("## Results\n", 1)[1].split("\n## ", 1)[0]
        for term in ("chgnet==0.4.2", "CHGNet 0.3.0", "XBERT", "5,000 条参考记录"):
            self.assertIn(term, results)
        table = [line for line in results.splitlines() if line.startswith("|")]
        self.assertEqual(table, [line for line in readme.splitlines() if line.startswith("|")])
        self.assertEqual(table[0], "| 策略 | 普通 S.U.N. | 严格拓扑 S.U.N.（产率） | 高置信候选 | 联合凸包 J⁺ |")
        names = ("几何随机", "热力学排序", "全代理局部编辑", "宏观规划", "固定双路由基线", "连续会话选择策略")
        arms = load("baseline_v3.js", "blindRun")["arms"]
        best = max(arm["T"] for arm in arms)
        self.assertEqual(arms[-1]["T"], best)
        for line, name, arm in zip(table[2:], names, arms, strict=True):
            # 产率以有效导出数 N 为分母，不能用正式评估次数 F。J⁺ 按约化化学式计数。
            self.assertEqual(arm["N"], 1000)
            rate = f"{arm['T']}/{arm['N']:,} ({arm['T'] / arm['N']:.1%})"
            expected = [name, str(arm["S"]), rate, str(arm["I"]), str(arm["Jshift"])]
            if arm["T"] == best:
                expected = [f"**{cell}**" for cell in expected]
            self.assertEqual([cell.strip() for cell in line.strip("|").split("|")], expected)

    def test_documentation_links(self):
        """Resolve inline links and heading fragments in the public Markdown guides."""
        docs = (ROOT / "README.md", ROOT / "SEARCH.md", ROOT / "scripts/REPRODUCTION.md", *(ROOT / "docs").glob("*.md"))
        sources = {p: re.sub(r"^```.*?^```", "", p.read_text(encoding="utf-8"), flags=re.M | re.S) for p in docs}
        navigation = sources[ROOT / "README.md"].split("## Documentation & Structure\n", 1)[1].split("\n## ", 1)[0]
        self.assertEqual(re.findall(r"\]\(([^)]+)\)", navigation), [
            "docs/methods.md#终检与电子诊断", "docs/methods.md#联合凸包与能量敏感性",
            "docs/methods.md#千条盲评的计数与归因", "SEARCH.md#已记录的实验结果",
            "docs/usage.md#复现范围", "scripts/REPRODUCTION.md",
        ])
        anchors = {
            path: {re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
                   for title in re.findall(r"^#{1,6} (.+)$", text, re.M)}
            for path, text in sources.items()
        }
        anchors[PAGE] = set(re.findall(r'\bid="([^"]+)"', PAGE.read_text(encoding="utf-8")))
        for path, text in sources.items():
            for md, html in re.findall(r'\]\(([^)\s]+)\)|\b(?:src|srcset|href)="([^"]+)"', text):
                url = urlsplit(md or html)
                if url.scheme or url.netloc:
                    continue
                with self.subTest(document=path.name, link=md or html):
                    target = (path.parent / unquote(url.path)).resolve() if url.path else path
                    self.assertTrue(target.is_relative_to(ROOT) and target.exists(), target)
                    if url.fragment:
                        self.assertIn(unquote(url.fragment), anchors.get(target, set()))

    def test_data_driven_report_scope(self):
        """Keep the report and public documentation within the proxy benchmark."""
        excluded = re.compile(
            r"DFT|SOC|第一性原理|密度泛函|PBE|HSE06|Wannier|Wilson|声子|自旋轨道|能带计算|待[^。；\n]*复核"
            r"|常规胞|加严候选|加严筛选|加严双表示|高置信拓扑候选"
        )
        sources = (
            ROOT / "README.md", ROOT / "SEARCH.md", PAGE, ROOT / "assets/blind.js", ROOT / "assets/blind.css",
            ROOT / "assets/architecture.svg", ROOT / "assets/architecture-mobile.svg",
            ROOT / "scripts/REPRODUCTION.md", *(ROOT / "docs").glob("*.md"),
        )
        for path in sources:
            with self.subTest(path=path.relative_to(ROOT)):
                self.assertNotRegex(path.read_text(encoding="utf-8"), excluded)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("[本地离线报告](report.html)", readme)
        self.assertNotIn("github.io", readme)
        self.assertIn("、".join(LABELS) + "四个页面", readme)
        self.assertNotRegex(readme, r"局限与展望|#(?:summary|nextstage)\b")
        html = PAGE.read_text(encoding="utf-8")
        self.assertNotRegex(html, r'#(?:summary|nextstage)\b|id="(?:summary|nextstage)"')
        self.assertIn('<p class="hero-sub">对称性约束与物理代理模型驱动的拓扑晶体搜索</p>', html)
        self.assertIn("CrystalEditor", html)
        experiments = html.split('<section id="experiments"', 1)[1].split("</section>", 1)[0]
        self.assertIn("161 组相同备选", experiments)
        self.assertIn("固定双路由基线获得 62 个严格命中", experiments)
        self.assertIn("最低静态能规则（min-E）与语言模型均获得 106 个", experiments)
        self.assertNotRegex(re.sub(r"<[^>]*>", "\n", html), INTERNAL_TERMS)

    def test_architecture_and_quantitative_labels(self):
        """Check both responsive canvases and the shared two-layer architecture."""
        html = PAGE.read_text(encoding="utf-8")
        labels = []
        for path, width, height in (("architecture.svg", 1152, 532), ("architecture-mobile.svg", 378, 1128)):
            diagram = ElementTree.parse(ROOT / "assets" / path).getroot()
            self.assertEqual(diagram.attrib["viewBox"], f"0 0 {width} {height}")
            self.assertEqual((diagram.attrib["width"], diagram.attrib["height"]), (str(width), str(height)))
            self.assertIsNone(diagram.find("{*}title"))
            self.assertEqual(len(diagram.findall(".//{*}rect[@rx='12']")), 6)
            self.assertEqual(len(diagram.findall(".//{*}text")), 28)
            self.assertEqual(len(diagram.findall(".//{*}path[@marker-end='url(#go)']")), 3)
            self.assertEqual(len(diagram.findall(".//{*}path[@marker-end='url(#back)']")), 4)
            self.assertNotRegex("\n".join(diagram.itertext()), INTERNAL_TERMS)
            self.assertNotRegex(diagram.attrib["aria-label"], INTERNAL_TERMS)
            labels.append(["".join(node.itertext()) for node in diagram.findall(".//{*}text")])
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[0][2:18:4], ["路由决策", "算子编辑材料", "代理打分与决策", "弛豫与终评"])
        self.assertEqual(labels[0][0], "01   /   算子编辑、代理预筛与决策评估")
        self.assertIn("399 个可编辑母体 · 每组导出 1,000 个结构", labels[0])
        self.assertIn("固定双路由均分名额，路线耗尽后转让余量", labels[0])
        self.assertIn("名单冻结后比对 5,000 条参考记录", labels[0])
        self.assertIn("虚线仅传递搜索反馈，冻结前不读新颖性参考库", labels[0])
        self.assertIn('<source media="(max-width: 800px)" srcset="assets/architecture-mobile.svg">', html)
        self.assertIn('<img src="assets/architecture.svg"', html)
        method = html.split('<section id="method"', 1)[1].split("</section>", 1)[0]
        self.assertEqual(re.findall(r"<h2>(.+?)</h2>", method), [
            "候选筛选与搜索决策机制", "结构编辑、代理预筛与骨架配额", "搜索与终评的数据隔离",
        ])
        paths = re.findall(r'<code class="path">runtime/src/([^<]+)</code>', method)
        self.assertEqual(set(paths), {"agent", "llm", "memory", "tools", "physics", "physics/evaluation"})
        self.assertTrue(all((ROOT / "runtime/src" / path).is_dir() for path in paths))
        self.assertEqual(len(paths), method.count('<article class="panel">'))

    def test_saved_cell_composition(self):
        """Separate the saved-cell classes of all exports from those passing strict gates."""
        with (ROOT / "candidates_summary.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        full = load("baseline_v3.js", "blindRun")
        self.assertEqual([r["id"] for r in rows], [r["id"] for r in full["rows"]])
        self.assertEqual(len({r["id"] for r in rows}), 1000)
        self.assertEqual(len({r["formula"] for r in rows}), 986)
        strict = [r for r in rows if r["T"] == "True"]
        self.assertEqual(len({r["formula"] for r in strict}), 821)
        for sample, totals in ((rows, [494, 460, 46]), (strict, [417, 415, 0])):
            counts = Counter(r["label"] for r in sample)
            self.assertEqual([counts[k] for k in ("TI_or_TCI", "TSM", "trivial")], totals)
            self.assertEqual(len(sample), sum(totals))
        self.assertEqual([len(rows), len(strict)], [1000, 832])
        self.assertTrue(all(float(r["mp"]) >= 0 for r in rows if r["label"] != "trivial" and r["T"] != "True"))
        self.assertEqual([a["T"] for a in full["arms"]], [231, 551, 754, 760, 790, 832])

    def test_common_metrics(self):
        """Recompute the six counts with independent filling diagnostics and the inclusive energy cut."""
        rows = load("baseline_v3.js", "blindRun")["rows"]
        audit = json.loads((ROOT / "evidence/experiments/candidate_audit.json").read_text(encoding="utf-8"))
        # 保存胞分类决定严格命中，双标准胞的非平庸判定只用于高置信筛选。
        strict = [r for r in rows if r["T"]]
        deep = [r for r in strict if r["mp"] <= -25]
        confident = [r for r in deep if r["force"] <= 0.05 and r["probability"] >= 0.80
                     and "trivial" not in (r["primitive"], r["conventional"])]
        self.assertEqual([r["id"] for r in confident], [r["id"] for r in rows if r["I"]])
        self.assertEqual(sum(r["mp"] <= -25 for r in rows), 483)
        self.assertEqual(sum(-25 < r["mp"] < 0 for r in strict), 362)
        self.assertEqual(sum(r["primitive"] == r["conventional"] == "TI_or_TCI" for r in confident), 187)
        # 另用两组容差下的封存核验结果检查空间群填充，不能只根据电子数为偶数判定。
        compatible = {r["id"] for r in audit if r["final_filling"]["status"] == "passed"}
        filled = [r for r in strict if r["label"] == "TI_or_TCI" and r["id"] in compatible]
        low_moment = [r for r in strict if r["moment"] < 0.10]
        self.assertEqual([len(rows), len(strict), len(deep), len(confident), len(filled), len(low_moment)],
                         [1000, 832, 470, 438, 417, 832])

    def test_abstract_and_protocol(self):
        """Keep the introduction separate from the protocol and its dispatch denominator."""
        html = PAGE.read_text(encoding="utf-8")
        intro = html.split('<div class="intro">', 1)[1].split('<div class="links">', 1)[0]
        self.assertEqual(intro.count('<p class="abstract-text">'), 3)
        self.assertEqual(re.findall(r'data-stat="(\w+)"', intro), ["E", "T", "rateT", "gain"])
        self.assertEqual(intro.count("<strong>"), 3)
        self.assertNotRegex(intro, r"<code\b|预选面板|高能尾部连续会话复核|派工|席位|封存后方接入")
        protocol = html.split('<aside class="evaluation-protocol"', 1)[1].split("</aside>", 1)[0]
        self.assertIn("chgnet 0.4.2 软件包", protocol)
        self.assertIn("CHGNet 0.3.0（MPtrj）预训练权重", protocol)
        self.assertIn('aria-labelledby="protocol-title"', protocol)
        self.assertIn('id="protocol-title"', protocol)
        self.assertNotIn("<h2", protocol)
        self.assertEqual(re.findall(r'data-stat="(\w+)"', protocol), ["F", "E"])

    def test_overview_structure(self):
        """Keep the overview links, six measures and six definitions in reading order."""
        html = PAGE.read_text(encoding="utf-8")
        self.assertNotIn("加严", html + (ROOT / "assets/blind.js").read_text(encoding="utf-8"))
        overview = html.split('<section id="overview"', 1)[1].split("</section>", 1)[0]
        self.assertEqual(re.findall(r'<div id="([^"]+)" class="chapter">', overview),
                         ["benchmark", "definitions", "candidates"])
        self.assertNotIn("<dialog", html)
        self.assertNotRegex(html + (ROOT / "assets/blind.js").read_text(encoding="utf-8"), r"\$\s+[。，；：、）】》]")
        self.assertIn('id="viewer"', overview.split('id="candidates"', 1)[1])
        self.assertEqual(re.findall(r'<strong data-stat="(\w+)"', overview.split('class="kpi-grid"', 1)[1]),
                         ["E", "T", "deep", "I", "fill", "low"])
        definitions = overview.split('class="defs"', 1)[1].split('class="callout"', 1)[0]
        equations = re.findall(r'<div class="equation">(.+?)</div>', definitions)
        self.assertEqual(len(equations), 6)
        for equation in equations:
            self.assertIn(r"|\{", equation)
            self.assertIn(r"\}|", equation)
        self.assertEqual(re.findall(r"<h3>([^（<]+)", definitions), [
            "有效交付与普通 S.U.N.", "严格拓扑 S.U.N.", "深稳拓扑候选", "高置信候选",
            "填充相容绝缘体候选", "低磁矩严格拓扑",
        ])

    def test_frozen_measurements(self):
        """Reproduce the supplemental view using only saved cells and evaluation data."""
        source = (ROOT / "data/blind-data.js").read_text(encoding="utf-8")
        info = json.loads(source.split("window.blindData = ", 1)[1].removesuffix(";\n"))
        self.assertEqual(info, measurements(ROOT))
        audit = json.loads((ROOT / "evidence/experiments/candidate_audit.json").read_text(encoding="utf-8"))
        index = info["fields"].index("final_filling")
        self.assertEqual(
            [(values[0], values[index]) for values in info["records"]],
            [(item["id"], item["final_filling"]["status"]) for item in audit],
        )
        data = load("baseline_v3.js", "blindRun")
        rows = data["rows"]
        self.assertEqual([r[0] for r in info["records"]], [r["id"] for r in rows])
        self.assertEqual(sum(r[5] for r in info["records"]), 1000)
        self.assertEqual(sum(r["moment"] < 0.10 for r in rows), 999)
        volume = info["fields"].index("volume_per_atom")
        self.assertEqual(sum(15 <= r[volume] < 25 for r in info["records"]), 728)
        self.assertEqual(len({r["cluster"] for r in rows}), 316)
        self.assertEqual(len({r["cluster"] for r in rows if r["I"]}), 175)
        tier = info["fields"].index("electronic_tier")
        tiers = Counter(r[tier] for r, row in zip(info["records"], rows, strict=True) if row["J"])
        self.assertEqual(sum(tiers.values()) - tiers["odd_filling"], 649)
        self.assertEqual(tiers["even_common_balance"] + tiers["even_broad_balance_only"], 179)
        self.assertEqual(len({r["cluster"] for r in rows if r["J"]}), 262)
        self.assertEqual(len({r["cluster"] for r in rows if r["T"]}), 275)
        self.assertEqual(data["arms"][-1]["curve"][981], [850, 816, 425])

    def test_crystal_statistics(self):
        """Check element coverage and minimum distances using only the saved final cells."""
        from pymatgen.core import Structure

        with gzip.open(ROOT / "evidence/relaxation/final_structures.json.gz", "rt", encoding="utf-8") as stream:
            cells = json.load(stream)
        rows = load("baseline_v3.js", "blindRun")["rows"]
        frequencies, components = Counter(), Counter()
        closest = []
        self.assertEqual(len(cells), len(rows))
        for record in cells:
            cell = Structure.from_dict(record)
            frequencies.update(cell.symbol_set)
            components[len(cell.symbol_set)] += 1
            # 同一位点的非零周期镜像也可能是最近邻。只排除原点自配对。
            i, j, images, distances = cell.get_neighbor_list(6.0, numerical_tol=0.0)
            mask = (i != j) | (images != 0).any(axis=1)
            closest.append(distances[mask].min())
        self.assertEqual(len(frequencies), 61)
        self.assertNotIn("Fe", frequencies)
        self.assertEqual(components, {2: 40, 3: 439, 4: 462, 5: 57, 6: 2})
        self.assertAlmostEqual(min(closest), 1.402, places=3)
        self.assertAlmostEqual(median(closest), 2.511, places=3)
        self.assertEqual(sum(r["primitive"] == r["conventional"] for r in rows), 965)

    def test_symmetry_and_cif_conventions(self):
        """Distinguish the inferred space group from the explicit P1 coordinate listing."""
        rows = load("baseline_v3.js", "blindRun")["rows"]
        cifs = load("blind_cifs.js", "blindCifs")
        audit = json.loads((ROOT / "evidence/experiments/candidate_audit.json").read_text(encoding="utf-8"))
        changed = Counter()
        for row, record in zip(rows, audit, strict=True):
            self.assertEqual(row["id"], record["id"])
            self.assertRegex(cifs[row["id"]], r"(?m)^_symmetry_Int_Tables_number[ ]+1$")
            # 两组距离容差比较同一末态，不能据此改写原始拓扑分类。
            filling = record["final_filling"]
            first, second = (filling["symprec_A"][k] for k in ("0.10", "0.01"))
            self.assertEqual(row["sg"], first["sg"])
            keys = {k for k in ("sg", "primitive_Z") if first[k] != second[k]}
            changed.update(keys)
            if len(keys) == 2:
                changed["both"] += 1
            if row["dual_I"]:
                self.assertEqual(filling["status"], "passed")
        self.assertEqual(changed, {"sg": 64, "primitive_Z": 11, "both": 8})

    def check_hero(self, hero, width):
        """Measure the card against the abstract and links after the fonts have loaded."""
        columns = hero.evaluate("el => getComputedStyle(el).gridTemplateColumns")
        self.assertEqual(len(columns.split()), 1 if width <= 940 else 2)
        self.assertEqual(hero.locator(".intro > .abstract-text:visible").count(), 3)
        boxes = hero.evaluate("""hero => {
            const box = selector => hero.querySelector(selector).getBoundingClientRect();
            const card = box(".breakdown"), lower = box(".breakdown-bottom");
            const parts = [...hero.querySelectorAll(".hero-head h1, .hero-sub, .abstract-text, .links, .breakdown")];
            const rects = parts.map(el => el.getBoundingClientRect());
            const pad = parseFloat(getComputedStyle(hero.querySelector(".breakdown")).paddingBottom);
            return {
                top: card.top - box(".abstract-text").top, bottom: card.bottom - box(".links").bottom,
                gap: lower.top - box(".strict-mix").bottom, width: card.width,
                ordered: rects.every((rect, i) => !i || rect.top >= rects[i - 1].bottom - 1),
                slack: card.bottom - lower.bottom - pad
            };
        }""")
        if width > 940:
            self.assertLessEqual(abs(boxes["top"]), 2)
            self.assertLessEqual(abs(boxes["bottom"]), 2)
            self.assertGreaterEqual(boxes["width"], 340)
            self.assertGreaterEqual(boxes["gap"], 0)
            self.assertLessEqual(boxes["gap"], 140)
        else:
            self.assertTrue(boxes["ordered"])
            self.assertAlmostEqual(boxes["gap"], 24, delta=1)
            self.assertAlmostEqual(boxes["slack"], 0, delta=1)

    def check_views(self, page):
        """Require unclipped labels and correct tab routing across desktop and mobile breakpoints."""
        self.assertEqual(tuple(page.locator("#navigation button").all_text_contents()), LABELS)
        self.assertEqual(page.locator(".chapter > h2 + p + .result-pair").count(), 1)
        self.assertEqual(page.locator(".result-pair > figure.panel > figcaption").count(), 1)
        self.assertEqual(page.locator(".result-pair > .stats table").count(), 2)
        self.assertEqual(page.locator(".result-pair h2").count(), 0)
        self.assertEqual(page.locator("dialog, .compact-flow, #flow svg").count(), 0)
        for width in WIDTHS:
            page.set_viewport_size({"width": width, "height": 1000})
            for key in VIEWS:
                with self.subTest(url=page.url, width=width, section=key):
                    if width < 760:
                        page.click("#toggle")
                    page.click(f'[data-view="{key}"]')
                    page.wait_for_selector("#" + key)
                    page.evaluate("document.fonts.ready")
                    self.assertEqual(urlsplit(page.url).fragment, key)
                    self.assertEqual(page.locator("main > section:visible").count(), 1)
                    self.assertEqual(page.evaluate("document.documentElement.scrollWidth"), width)
                    self.assertEqual(page.evaluate(CHART_CHECK), [])
                    self.assertTrue(page.locator(f'[data-view="{key}"][aria-current="page"]').count())
                    # 只检查读者能看到或由辅助技术读出的文字，保留筛选键与下载数据的原始标识。
                    copy = page.evaluate("""() => {
                        const texts = [document.title, document.body.innerText];
                        for (const el of document.querySelectorAll("option, svg title, svg desc")) {
                            texts.push(el.textContent);
                        }
                        for (const name of ["title", "aria-label", "alt", "placeholder", "data-label"]) {
                            for (const el of document.querySelectorAll("[" + name + "]")) {
                                texts.push(el.getAttribute(name));
                            }
                        }
                        return texts;
                    }""")
                    self.assertNotRegex("\n".join(copy), INTERNAL_TERMS)
                    if key == "overview":
                        self.check_hero(page.locator("#overview .hero"), width)
                    if key in ("overview", "experiments"):
                        chart = page.locator(f"#{key} .curves")
                        ticks = ["0", "500", "1,000"] if width < 350 else ["0", "200", "400", "600", "800", "1,000"]
                        self.assertEqual(chart.locator('text[text-anchor="middle"]').all_text_contents(), ticks)
                        self.assertEqual(chart.locator("dl").evaluate(
                            "dl => new Set(Array.from(dl.children, row => row.offsetTop)).size"
                        ), 6)
                    if key == "method":
                        source = "architecture-mobile.svg" if width <= 800 else "architecture.svg"
                        page.locator("#flow img").evaluate("img => img.decode()")
                        self.assertTrue(page.locator("#flow img").evaluate("img => img.currentSrc").endswith(source))
                        self.assertIsNone(page.locator("#flow img").get_attribute("title"))
                    self.assertNotRegex(page.inner_text("main"), r"\$|NaN|undefined|\bnull\b")
            self.assertEqual(page.locator(".katex-error").count(), 0)
            self.assertEqual(page.locator(".equation .katex-display").count(), 15)
            self.assertEqual(page.locator(".equation .katex").count(), 15)
            self.assertGreater(page.locator("p .katex").count(), 40)
            self.assertEqual(page.locator("p .katex-display").count(), 0)

    def check_overview_anchor(self, page, key):
        """Check the URL and landing position below the fixed navigation bar."""
        target = "candidates" if key == "viewer" else key
        self.assertEqual(urlsplit(page.url).fragment, key)
        page.wait_for_function("""id => {
            const y = document.getElementById(id).getBoundingClientRect().top;
            return y >= document.querySelector(".masthead").offsetHeight - 1 && y <= 95;
        }""", arg=target)
        self.assertTrue(page.locator("#overview").is_visible())

    def check_abstract(self, page):
        """Compare the rendered abstract with the README and check the evaluation terms."""
        head = page.locator("#overview .hero > .hero-head:first-child")
        self.assertEqual(head.locator(":scope > h1").inner_text(), "CrystalScout")
        self.assertEqual(head.locator(":scope > .hero-sub").inner_text(), "对称性约束与物理代理模型驱动的拓扑晶体搜索")
        intro = page.locator("#overview .hero > .intro")
        self.assertEqual(intro.locator(":scope > p").count(), 3)
        self.assertEqual(intro.locator(":scope > *").count(), 4)
        self.assertEqual(intro.locator("code").count(), 0)
        self.assertEqual(intro.locator(":scope > .links:last-child a").all_inner_texts(),
                         ["指标定义 →", "基准对照 →", "晶胞检视 →"])
        paragraphs = intro.locator(":scope > .abstract-text").all_inner_texts()
        self.assertEqual(len(paragraphs), 3)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        introduction = readme.split("## Introduction\n", 1)[1].split("\n## ", 1)[0]
        self.assertEqual(paragraphs, introduction.strip().replace("**", "").split("\n\n"))
        abstract = "".join(paragraphs)
        for term in ("晶体结构的组合空间", "物理代理模型", "399", "1,000", "832", "83.2%", "42 个", "相同的严格命中数"):
            self.assertIn(term, abstract)
        self.assertNotRegex(abstract, r"预选面板|高能尾部连续会话复核|派工|席位|封存后方接入")
        emphasis = intro.locator("strong")
        self.assertEqual(emphasis.all_inner_texts(), ["832", "83.2%", "42 个"])
        self.assertEqual(emphasis.evaluate_all("els => els.map(el => getComputedStyle(el).color)"),
                         ["rgb(180, 83, 47)"] * 3)
        protocol = page.locator("#overview .evaluation-protocol")
        self.assertEqual(protocol.count(), 1)
        self.assertEqual(page.locator(".kpi-grid + #evaluation-protocol + #benchmark").count(), 1)
        self.assertIn("5,000 条参考记录", protocol.inner_text())
        self.assertIn("核心命中率以有效导出结构数为分母，本次共进行 1,018 次正式评估，获得 1,000 个有效导出结构。",
                      protocol.inner_text())

    def check_overview(self, page):
        """Check live class shares, KPI values, all strategy rows and both viewer links."""
        self.check_abstract(page)
        self.assertEqual(page.locator(".breakdown p").count(), 0)
        self.assertEqual(page.locator(".breakdown > .breakdown-bottom > #compositionKey.class-rows:last-child").count(), 1)
        self.assertNotIn("XBERT", page.inner_text(".breakdown"))
        self.assertEqual(page.inner_text(".curve-title small"), "每组 1,000 个导出")
        self.assertEqual(page.locator('input[type="range"]').evaluate_all("xs => xs.map(x => x.id)"), ["postIndex"])
        self.assertEqual(page.locator("#deliveryStats td").all_text_contents(), [
            "1,000 / 1,018（98.23%）", "988 / 1,000 · 1,000 / 1,000", "986 种 · 1,000 / 1,000",
            "866 / 1,000（86.6%）", "832 / 1,000（83.2%）",
        ])
        self.assertEqual(page.locator("#energyStats td").all_text_contents(), [
            "483 / 1,000", "-28.87", "866 / 1,000", "-24.34", "966 / 1,000", "40.00", "-369.84", "+106.50",
        ])
        self.assertIn("总体标准差", page.inner_text("#energyStats"))
        self.assertEqual(page.locator(".kpi-grid > article").count(), 6)
        delivery = page.locator(".kpi").first
        self.assertEqual(delivery.locator('[data-stat="F"]').inner_text(), "1,018")
        self.assertEqual(delivery.locator('[data-stat="exportRate"]').inner_text(), "98.23%")
        self.assertEqual(page.locator("#benchmark-table thead th").count(), 8)
        self.assertEqual(page.locator("#catalog thead th").count(), 9)
        self.assertEqual(page.locator("#catalog th small").all_text_contents()[:2], ["meV/atom", "eV/Å"])
        self.assertEqual(page.locator("#catalog th small annotation").all_text_contents(), [r"\mu_{\mathrm B}"])
        self.assertEqual(page.locator(".defs > article").count(), 6)
        self.assertEqual(page.locator(".kpi strong").all_text_contents(), ["1,000", "832", "470", "438", "417", "832"])
        self.assertEqual(page.locator(".class-rows b").all_text_contents(), ["494", "460", "46"])
        self.assertEqual(page.locator(".class-rows small").all_text_contents(), ["严格命中 417", "严格命中 415", "严格命中 0"])
        self.assertEqual(page.locator(".class-rows dd:first-of-type").all_text_contents(),
                         ["494（49.4%）", "460（46.0%）", "46（4.6%）"])
        self.assertEqual(page.locator(".composition span").evaluate_all("xs => xs.map(x => +x.style.flexGrow)"),
                         [494, 460, 46])
        self.assertIn("998 / 1,000（99.8%）", page.inner_text(".stats .note"))
        self.assertIn("91.30%", page.inner_text(".summary"))
        self.assertEqual(page.locator("#strategies tr").count(), 6)
        for i, arm in enumerate(load("baseline_v3.js", "blindRun")["arms"]):
            actual = page.locator("#strategies tr").nth(i).locator("td").all_text_contents()
            self.assertEqual(actual[1:], [
                f"{arm['F']:,} / {arm['N']:,}", str(arm["S"]), f"{arm['T']}（{arm['T'] / arm['N']:.1%}）",
                f"{arm['TI']} · {arm['TSM']}", f"{arm['I']}（{arm['dual']}）", str(arm["Jshift"]), str(arm["calls"]),
            ])
        for key in ("definitions", "benchmark", "viewer", "candidates"):
            if key == "candidates":
                page.evaluate("location.hash = 'candidates'")
            else:
                page.click(f'.links a[href="#{key}"]')
            self.check_overview_anchor(page, key)

    def check_controls(self, page):
        """Compare curves, request history and per-ticket alternatives with the records."""
        page.set_viewport_size({"width": 1280, "height": 850})
        for legacy in ("summary", "nextstage"):
            page.evaluate("name => location.hash = name", legacy)
            page.wait_for_function("location.hash === '#overview'")
            self.assertTrue(page.locator("#overview").is_visible())
        page.click('.links a[href="#viewer"]')
        page.wait_for_selector("#results tr")
        self.check_overview_anchor(page, "viewer")
        page.click('[data-view="physics"]')
        page.wait_for_selector("#physics")
        self.assertEqual(page.locator("#elements button").count(), 62)
        self.assertEqual(page.locator(".diagnosis button").count(), 0)
        equations = page.locator(".diagnosis .equation annotation").all_text_contents()
        self.assertEqual(len(equations), 5)
        self.assertIn(r"d_{\mathrm{conn}} \le 6\ \text{\AA}", equations[2])
        self.assertIn(r"\delta_{\angle} = 5^\circ", equations[4])
        self.assertEqual(page.locator("#moments .katex annotation").all_text_contents(),
                         ["8.13", r"40.65\,\text{\AA}^3/\mathrm{atom}"])
        self.assertIn("对角线表示两种晶胞的预测类别相同，共 965 个末态。", page.inner_text("#matrix .note"))
        self.assertIn("Trivial", page.locator("#matrix th").all_text_contents())
        labels = page.locator('#funnel text[text-anchor="start"]').all_text_contents()
        self.assertEqual(labels[:2], ["有效导出 E", "普通 S.U.N. S"])
        counts = page.locator('#funnel text[text-anchor="end"]').all_text_contents()
        self.assertEqual(counts, ["1,000", "866", "832", "743", "414", "407", "349"])
        self.assertEqual(page.locator('#funnel rect[x="4"]').count(), 2 * len(counts))
        page.click('#physics a[href="#candidates"]')
        page.wait_for_selector("#results tr")
        self.assertEqual(urlsplit(page.url).fragment, "candidates")
        self.check_overview(page)
        page.click('.summary a[href="#experiments"]')
        page.wait_for_selector("#votes")
        self.assertEqual(page.locator("#comparison thead th").count(), 13)
        panel_rows = page.locator("#panels tr")
        self.assertEqual(panel_rows.count(), 6)
        # 正文只比较差值，表中保留各组的簇数和上移后的联合凸包计数。
        for index, clusters, shifted in ((2, None, 424), (4, [279, 179], 406), (5, [275, 175], 414)):
            cells = panel_rows.nth(index).locator("td").all_text_contents()
            if clusters:
                self.assertEqual(list(map(int, cells[9].split(" / ")[1:])), clusters)
            self.assertEqual(int(cells[11]), shifted)
        self.assertEqual(page.locator("#postBars button").count(), 41)
        page.locator("#postBars button").first.click()
        selected = page.locator('#postBars button[aria-pressed="true"]')
        self.assertIn("2,787", page.inner_text("#postDetail"))
        self.assertIn("第 1 次", selected.get_attribute("aria-label"))
        page.locator("#postIndex").fill("25")
        self.assertIn("3,257", page.inner_text("#postDetail"))
        self.assertIn("第 25 次", selected.get_attribute("aria-label"))
        self.assertEqual(selected.evaluate("b => getComputedStyle(b, '::before').borderLeftStyle"), "dashed")
        self.assertEqual(selected.evaluate("b => getComputedStyle(b).backgroundColor"), "rgba(0, 0, 0, 0)")
        self.assertIn("92.03%", page.inner_text("#billing"))
        page.click('#groupMetric [data-metric="I"]')
        self.assertTrue(page.locator('#experimentCurve [data-metric="I"][aria-pressed="true"]').count())
        self.assertIn("438", page.inner_text("#groupSummary"))
        self.assertEqual(page.locator("#voteMode button").all_text_contents(), [
            "全部备选 161 组", "最低静态能与语言模型选择不同的 14 组", "被替换结构弛豫后分解能为正的 56 组",
        ])
        for key, counts in (("diff", [8, 7, 3]), ("rescue", [48, 48, 21]), ("all", [113, 106, 37])):
            page.click(f'[data-pool="{key}"]')
            self.assertNotRegex(page.inner_text("#voteTable"), INTERNAL_TERMS)
            actual = page.locator("#votes tr:last-child td").all_text_contents()
            self.assertEqual(list(map(int, actual[1:])), counts)
        data = load("baseline_v3.js", "blindRun")
        for view, box in [("experiments", "experimentCurve"), ("overview", "heroCurve")]:
            page.click(f'[data-view="{view}"]')
            chart = page.locator("#" + box)
            self.assertEqual(chart.locator('input, .tip, output, [stroke-dasharray]').count(), 0)
            self.assertEqual(chart.locator("button").all_text_contents(), ["T · 严格拓扑", "S · 普通", "I · 高置信"])
            for index, metric in enumerate("STI"):
                chart.locator(f'button[data-metric="{metric}"]').click()
                if view == "experiments":
                    self.assertTrue(page.locator(f'#groupMetric [data-metric="{metric}"][aria-pressed="true"]').count())
                expected = [a["curve"][-1][index] for a in reversed(data["arms"])]
                self.assertEqual(list(map(int, chart.locator("dd").all_text_contents())), expected)
                # 每条曲线包含原点及 1,000 个导出，末端圆点和图例均对应固定预算的终值。
                endpoints = chart.locator("svg").evaluate("""svg => {
                    const dots = svg.querySelectorAll("circle");
                    const lines = svg.querySelectorAll("polyline");
                    if (dots.length !== 6 || lines.length !== 6) return [];
                    return Array.from(lines, (line, i) => {
                        const dot = dots[i], points = line.points;
                        const end = points.getItem(points.length - 1);
                        return [points.length, end.x, end.y, dot.cx.baseVal.value, dot.cy.baseVal.value,
                                dot.getAttribute("r"), dot.getAttribute("stroke"),
                                dot.getAttribute("fill") === line.getAttribute("stroke")];
                    });
                }""")
                self.assertEqual(len(endpoints), 6)
                for length, x, y, cx, cy, radius, border, same in endpoints:
                    self.assertEqual((length, radius, border, same), (1001, "3.8", "#ffffff", True))
                    self.assertAlmostEqual(x, cx, places=2)
                    self.assertAlmostEqual(y, cy, places=2)
                self.assertEqual(len({point[1] for point in endpoints}), 1)
                self.assertEqual(chart.locator('text[text-anchor="end"]').all_text_contents(),
                                 ["0", "200", "400", "600", "800", "1,000"])
            self.assertEqual(chart.locator(".plot").evaluate("el => getComputedStyle(el).cursor"), "auto")
            self.assertTrue(chart.locator(".plot").evaluate(
                "el => !el.onpointermove && !el.onmousemove && !el.onclick"
            ))

    def check_candidates(self, page):
        """Check intersecting filters, pagination, the crystal canvas and both downloads."""
        page.click('button[type="reset"]')
        page.wait_for_selector('#results tr.selected[data-id="D000002"]')
        self.assertEqual(page.locator("#results tr").count(), 8)
        self.assertEqual(page.inner_text("#formula"), "LaAsPt")
        self.assertEqual(page.locator("#legend b").all_text_contents(), ["As × 1", "La × 1", "Pt × 1"])
        self.assertIn("高置信 I", page.inner_text("#facts"))
        self.assertIn("惯用胞非平庸概率", page.inner_text("#facts"))
        self.assertIn("root_0389", page.inner_text("#trace"))
        self.assertIn("双容差填充诊断通过", page.inner_text("#trace"))
        self.assertEqual(page.locator('[data-stat="fill"]').all_text_contents(), ["417", "417"])
        page.click("#results tr:first-child td:nth-child(2)")
        self.assertIn("D000001", page.inner_text("#identity"))
        self.assertEqual(page.inner_text("#results .selected td:last-child"), "T · 严格")
        for symbol, total in (("Ni", 200), ("H", 5), ("Hf", 114)):
            page.click('[data-view="physics"]')
            page.click(f'[data-element="{symbol}"]')
            page.wait_for_selector("#results button")
            self.assertEqual(page.input_value("#element"), symbol)
            self.assertEqual(urlsplit(page.url).fragment, "viewer")
            self.assertIn(symbol, page.locator("#legend b").evaluate_all("xs=>xs.map(el=>el.textContent.split(' ')[0])"))
            self.assertIn(f"共 {total} 条", page.inner_text("#range"))
        page.select_option("#element", "Fe")
        self.assertTrue(page.is_disabled("#export"))
        page.select_option("#element", "")
        for key, total in (
            ("S", 866), ("T", 832), ("deep", 470), ("I", 438), ("dual_I", 187), ("J", 743),
            ("Jshift", 414), ("swap", 87), ("denseShift", 407), ("noPair", 349),
        ):
            page.select_option("#level", key)
            self.assertIn(f"共 {total} 条", page.inner_text("#range"))
        page.select_option("#level", "J")
        for tier, n in (("odd_filling", 94), ("even_common_balance", 18),
                        ("even_broad_balance_only", 161), ("even_unbalanced", 470)):
            page.select_option("#tier", tier)
            self.assertIn(f"共 {n} 条", page.inner_text("#range"))
        page.click('button[type="reset"]')
        page.locator("#range").filter(has_text="共 1,000 条").wait_for()
        with page.expect_download() as full:
            page.click("#export")
        with full.value.path().open(encoding="utf-8-sig") as stream:
            exported = list(csv.DictReader(stream))
        rows = load("baseline_v3.js", "blindRun")["rows"]
        self.assertEqual(len(exported), 1000)
        audit = json.loads((ROOT / "evidence/experiments/candidate_audit.json").read_text(encoding="utf-8"))
        for row, actual, item in zip(rows, exported, audit, strict=True):
            self.assertEqual(actual["id"], item["id"])
            self.assertEqual(actual["final_filling"], item["final_filling"]["status"])
            self.assertEqual((actual["id"], actual["formula"]), (row["id"], row["formula"]))
            for name, key in (("mp_meV_atom", "mp"), ("force_eV_A", "force"), ("moment_muB", "moment")):
                self.assertEqual(float(actual[name]), row[key])
        if page.url.startswith("file:"):
            self.check_all_cifs(page, rows)
            page.click('button[type="reset"]')
            page.locator("#range").filter(has_text="第 1–8 条").wait_for()
        page.click("#next")
        self.assertIn("9–16", page.inner_text("#range"))
        page.select_option("#route", "ordered_2x_shortest")
        page.select_option("#sort", "mp")
        with page.expect_download() as download:
            page.click("#export")
        with download.value.path().open(encoding="utf-8-sig") as stream:
            exported = list(csv.DictReader(stream))
        self.assertEqual(len(exported), 276)
        energy = [float(r["mp_meV_atom"]) for r in exported]
        self.assertEqual(energy, sorted(energy))
        page.select_option("#route", "")
        for query in ("Hf2AlN", "root_0210", "194", "D000154"):
            page.fill("#query", query)
            self.assertTrue(page.locator("#results button").count())
        page.click("#results button")
        self.assertEqual(page.inner_text("#formula"), "Hf2AlN")
        self.assertIn("D000154", page.inner_text("#identity"))
        self.assertIn("联合凸包", page.inner_text("#trace"))
        self.assertEqual(page.locator("#lattice tbody tr").count(), 3)
        self.assertGreater(page.locator("#coords tbody tr").count(), 0)
        self.assertNotIn("$", page.inner_text("#inspector"))
        self.assertTrue(page.evaluate("document.querySelector('#cell').width > 0"))
        before = page.locator("#cell").evaluate("canvas => canvas.toDataURL()")
        page.locator("#cell").press("ArrowRight")
        self.assertNotEqual(before, page.locator("#cell").evaluate("canvas => canvas.toDataURL()"))
        page.click("#resetView")
        self.assertEqual(before, page.locator("#cell").evaluate("canvas => canvas.toDataURL()"))
        with page.expect_download() as download:
            page.click("#download")
        self.assertEqual(download.value.suggested_filename, "D000154.cif")
        cifs = load("blind_cifs.js", "blindCifs")
        self.assertEqual(download.value.path().read_bytes(), cifs["D000154"].encode())
        page.fill("#query", "missing")
        self.assertTrue(page.is_disabled("#export"))

    def check_all_cifs(self, page, rows):
        """Download each structure and compare its displayed lattice and sites to the original CIF."""
        cifs = load("blind_cifs.js", "blindCifs")
        # Chromium 限制连续下载。上一批全部完成后再计时，避免慢页的末几次下载与下一页重叠。
        for index, row in enumerate(rows):
            if index % 8 == 0:
                time.sleep(1.1)
            with page.expect_download() as download:
                snapshot = page.evaluate("""i => {
                    if (i && i % 8 === 0) document.querySelector("#next").click();
                    const row = document.querySelectorAll("#results tr")[i % 8];
                    row.click();
                    document.querySelector("#download").click();
                    const cells = sel => Array.from(document.querySelectorAll(sel), td => td.textContent);
                    return [cells("#results tr.selected td"), cells("#lattice td"), cells("#coords td")];
                }""", index)
            saved = download.value
            self.assertEqual(saved.suggested_filename, row["id"] + ".cif")
            cif = cifs[row["id"]]
            self.assertEqual(saved.path().read_bytes(), cif.encode())
            saved.delete()
            cells, lattice, coords = snapshot
            self.assertEqual(cells[1:3], [row["id"], row["root"]])
            self.assertEqual(cells[5], f"{row['mp']:+.2f}" if abs(row["mp"]) >= 0.005 else "0.00")
            for key, value in zip(("force", "moment"), cells[6:8], strict=True):
                self.assertEqual(value, "< 0.0001" if 0 < row[key] < 0.00005 else f"{row[key]:.4f}")
            # 独立检查右手基的边长和夹角，容差仅来自矢量表的五位小数舍入。
            self.assertEqual(lattice[::4], ["a", "b", "c"])
            for value in (x for i, x in enumerate(lattice) if i % 4):
                self.assertRegex(value, r"^-?\d+\.\d{5}$")
            vectors = [list(map(float, lattice[i + 1:i + 4])) for i in (0, 4, 8)]
            self.assertTrue(all(v[i] > 0 and not any(v[i + 1:]) for i, v in enumerate(vectors)))
            params = {k: float(v) for k, v in re.findall(r"_cell_(\w+)\s+(\S+)", cif)}
            for i, key in enumerate("abc"):
                self.assertAlmostEqual(math.hypot(*vectors[i]), params["length_" + key], delta=1e-5)
            for key, i, j in (("alpha", 1, 2), ("beta", 0, 2), ("gamma", 0, 1)):
                u, v = vectors[i], vectors[j]
                cosine = sum(a * b for a, b in zip(u, v, strict=True)) / (math.hypot(*u) * math.hypot(*v))
                self.assertAlmostEqual(cosine, math.cos(math.radians(params["angle_" + key])), delta=1e-5)
            sites = cif.split("_atom_site_occupancy", 1)[1].strip().splitlines()
            self.assertEqual(len(coords), 4 * len(sites))
            for i, line in enumerate(sites):
                site = line.split()
                self.assertEqual(coords[4 * i], f"{i} {site[0]}")
                for value, raw in zip(coords[4 * i + 1:4 * i + 4], site[3:6], strict=True):
                    self.assertRegex(value, r"^-?\d+\.\d{6}$")
                    self.assertAlmostEqual(float(value), float(raw), delta=5.01e-7)

    def check_mobile_inspector(self, page):
        """Reach the selected example and all coordinate columns on narrow screens."""
        for width in (390, 320):
            page.set_viewport_size({"width": width, "height": 740})
            page.click("#example")
            page.wait_for_selector("#inspector")
            self.assertEqual(page.inner_text("#formula"), "Hf2AlN")
            self.assertEqual(page.locator("#results .selected").get_attribute("data-id"), "D000154")
            self.assertEqual(page.evaluate(CHART_CHECK), [])
            self.assertTrue(page.locator("#coords td").last.is_visible())

    def test_offline_browser(self):
        """Render local files and a project-relative HTTP page, blocking external requests."""
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("Browser checks require Playwright and Chromium")
        errors = []
        with sync_playwright() as pw, local_report() as local:
            browser = pw.chromium.launch(args=["--disable-background-networking", "--disable-dev-shm-usage"])
            try:
                for prefix in (ROOT.as_uri() + "/", local):
                    page = browser.new_page(offline=prefix != local, locale="zh-CN")
                    try:
                        page.set_default_timeout(8000)
                        page.on("pageerror", lambda error: errors.append(str(error)))
                        page.on("requestfailed", lambda request: errors.append(request.url))
                        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
                        page.on("response", lambda res: errors.append(res.url) if res.status >= 400 else None)
                        page.on("request", lambda req, base=prefix: errors.append(req.url) if not req.url.startswith(base) else None)
                        if prefix == local:
                            page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(local) else r.abort())
                        page.goto(prefix + "report.html#viewer")
                        page.evaluate("document.fonts.ready")
                        self.check_overview_anchor(page, "viewer")
                        for image, w, h in (("architecture.svg", 1152, 532), ("architecture-mobile.svg", 378, 1128)):
                            page.set_viewport_size({"width": w, "height": h})
                            page.goto(prefix + "assets/" + image)
                            self.assertEqual(page.evaluate(CHART_CHECK), [])
                            # 优先使用各平台的中文字体，缺字时回退。额外放宽字距检查窄卡片的余量。
                            for family in ("PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC"):
                                page.evaluate("""async family => {
                                    for (const el of document.querySelectorAll("text")) {
                                        el.style.fontFamily = '"' + family + '", "Noto Sans CJK SC", sans-serif';
                                        el.style.letterSpacing = "0.08em";
                                    }
                                    await document.fonts.ready;
                                }""", family)
                                self.assertEqual(page.evaluate(CHART_CHECK), [], (image, family))
                        page.set_viewport_size({"width": 1440, "height": 900})
                        for legacy in ("summary", "nextstage"):
                            page.goto(prefix + "report.html#" + legacy)
                            page.wait_for_selector("#overview .hero-head")
                            page.wait_for_function("location.hash === '#overview'")
                            self.assertEqual(urlsplit(page.url).fragment, "overview")
                        page.goto(prefix + "report.html#method")
                        page.wait_for_selector("#flow img")
                        self.check_views(page)
                        self.check_controls(page)
                        self.check_candidates(page)
                        self.check_mobile_inspector(page)
                        self.assertEqual(errors, [])
                    finally:
                        page.close()
            finally:
                browser.close()
