"""Cross-check the portable report against the two separate frozen experiments."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
import re
import shutil
import statistics
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory


# ===========================================================
#                 Configuration and Constants
# ===========================================================
ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report.html"
if not REPORT.is_file():
    REPORT = ROOT / "runs/_offline_html_backup/report.html"
requires_page = unittest.skipUnless(REPORT.is_file(), "HTML report is not bundled")

# Measure in the SVG's own coordinate system, including all group translations.
SVG_GEOMETRY = """async () => {
  await document.fonts.ready;
  const root = document.documentElement, view = root.viewBox.baseVal, errors = [];
  const matrix = e => root.getCTM().inverse().multiply(e.getCTM());
  function box(e) {
    const b = e.getBBox(), m = matrix(e);
    const lo = new DOMPoint(b.x, b.y).matrixTransform(m);
    const hi = new DOMPoint(b.x+b.width, b.y+b.height).matrixTransform(m);
    return {x: lo.x, y: lo.y, right: hi.x, bottom: hi.y};
  }
  const clearance = (r, b) => Math.min(r.x-b.x, r.y-b.y, b.right-r.right, b.bottom-r.bottom);
  const overlap = (a, b) => a.x<b.right && b.x<a.right && a.y<b.bottom && b.y<a.bottom;
  const canvas = {x: 0, y: 0, right: view.width, bottom: view.height};
  const cards = new Map(), objects = [];
  for (const g of document.querySelectorAll('.stage')) {
    const r = box(g.querySelector('rect'));
    if (clearance(r, canvas) < 19.99) errors.push(g.id + ' outer margin');
    for (const other of cards.values()) if (overlap(r,other)) errors.push(g.id + ' overlaps card');
    cards.set(g.id,r);
  }
  for (const e of document.querySelectorAll('text, .icon')) {
    const r = box(e), card = e.closest('.stage'), name = e.textContent || card.id;
    if (e.tagName === 'text') {
      const width = e.getComputedTextLength();
      if (!(width>0) || width > r.right-r.x+1) errors.push(name + ' length');
    }
    if (card) {
      if (clearance(r,cards.get(card.id)) < 14.99) errors.push(name + ' padding');
    } else {
      for (const b of cards.values()) if (overlap(r,b)) errors.push(name + ' outside corridor');
    }
    if (clearance(r,canvas)<0) errors.push(name + ' clipped');
    for (const other of objects) if (overlap(r,other)) errors.push(name + ' overlap');
    objects.push(r);
  }
  for (const e of document.querySelectorAll('.route')) {
    const len=e.getTotalLength(), m=matrix(e);
    const at = s => e.getPointAtLength(s).matrixTransform(m);
    const a=at(0), tip=at(len), dest=cards.get(e.dataset.to);
    if (Math.abs(clearance({x:a.x,y:a.y,right:a.x,bottom:a.y},cards.get(e.dataset.from)))>0.1)
      errors.push(e.id + ' source');
    const gap=Math.hypot(Math.max(0,dest.x-tip.x,tip.x-dest.right),
                         Math.max(0,dest.y-tip.y,tip.y-dest.bottom));
    if (gap<1.99 || gap>4.01) errors.push(e.id + ' tip gap');
    // A 7 × 7 marker on a 2-unit stroke occupies the last 14 units.
    for (let i=0; i<=Math.ceil(len); i++) {
      const s=Math.min(i,len), p=at(s), pad=len-s<=14 ? 7 : 1;
      const r={x:p.x-pad,y:p.y-pad,right:p.x+pad,bottom:p.y+pad};
      if (objects.some(b=>overlap(r,b))) { errors.push(e.id + ' crosses label or icon'); break; }
      if ([...cards.values()].some(b=>p.x>b.x+.01 && p.x<b.right-.01 &&
                                     p.y>b.y+.01 && p.y<b.bottom-.01)) {
        errors.push(e.id + ' crosses card'); break;
      }
    }
  }
  return errors;
}"""


# ===========================================================
#                            Tables
# ===========================================================
class Tables(HTMLParser):
    """Provide a local Tables fixture."""
    def __init__(self):
        """Initialize Tables state and dependencies."""
        super().__init__()
        self.tables = {}
        self.table = self.cell = None
        self.ids = set()
        self.links = []
        self.empty = []
        self.sections = []
        self.details_depth = 0
        self.architecture = []
        self.article = None
        self.displays = defaultdict(list)
        self.formulas = []
        self.in_line = False

    def handle_starttag(self, tag, attrs):
        """记录报告中开始标签的属性。"""
        props = dict(attrs)
        key = props.get("id")
        if key:
            if key in self.ids:
                raise ValueError("Duplicate id " + key)
            self.ids.add(key)
        if tag == "a":
            self.links.append(props.get("href") or "")
        if tag == "section":
            self.sections.append(key)
        if tag == "details":
            self.details_depth += 1
        if tag == "img" and props.get("src") == "assets/architecture_v2.svg":
            self.architecture.append((self.sections[-1], self.details_depth))
        if tag == "article":
            self.article = key
        if "equation-line" in props.get("class", "").split():
            self.in_line = True
            self.displays[self.article].append([])
        if tag == "table":
            if not key:
                raise ValueError("Missing table id")
            self.table = self.tables[key] = []
        if tag == "tr" and self.table is not None:
            self.table.append([])
        if tag in ("td", "th", "h1", "h2", "h3"):
            self.cell = []

    def handle_data(self, data):
        """收集当前节点的文本。"""
        if self.cell is not None:
            self.cell.append(data)
        if "$" in data:
            # Auto-render matches delimiters within a text node, never across tags.
            for part in re.split(r"(\$\$[^$]+\$\$|\$[^$]+\$)", data):
                if "$" not in part:
                    continue
                tex = part.strip("$").strip()
                if not tex or not part.endswith("$") or not part.startswith("$"):
                    raise ValueError(f"Broken math delimiters in {data!r}")
                display = part.startswith("$$")
                if display != self.in_line:
                    raise ValueError(f"Misplaced math: {part!r}")
                self.formulas.append((tex, display))
                if display:
                    self.displays[self.article][-1].append(tex)

    def handle_endtag(self, tag):
        """结束对当前节点的检查。"""
        if tag == "details":
            self.details_depth -= 1
        if tag == "table":
            self.table = None
        if tag == "article":
            self.article = None
        if tag == "div":
            self.in_line = False
        if tag in ("td", "th", "h1", "h2", "h3"):
            value = "".join(self.cell).strip()
            if tag in ("td", "th") and self.table is not None:
                self.table[-1].append(value)
            elif not value:
                self.empty.append(tag)
            self.cell = None


# ===========================================================
#                         Report Tests
# ===========================================================
class Report(unittest.TestCase):
    """Exercise report behavior in isolation."""
    @classmethod
    def setUpClass(cls):
        """准备同组用例共享的测试数据。"""
        cls.doc = Tables()
        cls.html = REPORT.read_text() if REPORT.is_file() else ""
        cls.page = REPORT
        if cls.html and REPORT.parent != ROOT:
            # Resolve relative URLs in a private preview, leaving the backup untouched.
            preview = Path(cls.enterClassContext(TemporaryDirectory()))
            cls.page = preview / "report.html"
            shutil.copyfile(REPORT, cls.page)
            for folder in ("assets", "data"):
                (preview / folder).symlink_to(ROOT / folder, target_is_directory=True)
        cls.js = (ROOT / "assets/stage_v2.js").read_text()
        cls.doc.feed(cls.html)
        cls.doc.close()
        cls.ref = json.loads(
            (ROOT / "evidence/experiments/macroreact_verification.json").read_text()
        )
        text = (ROOT / "data/stage_v2.js").read_text()

        def array(key):
            """构造测试数组。"""
            return json.JSONDecoder().raw_decode(text.split("    " + key + ": ", 1)[1])[
                0
            ]

        fields = array("fields")
        cls.labels = array("labels")
        cls.rows = [dict(zip(fields, row, strict=True)) for row in array("rows")]
        cls.dispatch = array("dispatch")

    @requires_page
    def test_links_and_headings(self):
        """Check links and headings."""
        self.assertEqual(self.doc.empty, [])
        self.assertIn("#definitions", self.doc.links)
        for link in self.doc.links:
            self.assertTrue(link.startswith("#"), link)
            self.assertIn(link[1:], self.doc.ids)
        self.assertNotRegex(self.html, r"https?://")
        self.assertNotRegex(self.js, r"""<a\s|\.href\s*=|['"]href['"]""")
        self.assertIn('<img src="assets/architecture_v2.svg"', self.html)

    @requires_page
    def test_preview_navigation(self):
        """Exercise the report with native link handling disabled by the host."""
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("Browser check requires Playwright and Chromium")

        targets = ["definitions", "lookup", "exp-ablation", "exp-library", "exp-rules"]
        url = self.page.as_uri()
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(offline=True)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.add_init_script("""
                document.addEventListener('click', event => {
                    if (event.target.closest('a')) {
                        event.preventDefault();
                        event.stopImmediatePropagation();
                    }
                }, true);
                if (self !== top) history.pushState = () => { throw Error('URL change'); };
            """)
            page.goto(url)
            page.locator("#overview .jump a").nth(2).click()
            page.wait_for_url(url + "#exp-ablation")
            self.assertTrue(page.locator("#experiments").is_visible())
            page.go_back()
            page.locator("#overview").wait_for(state="visible")
            page.set_content(
                '<iframe src="report.html" width="390" height="800"></iframe>'
            )
            preview = page.frame_locator("iframe")
            for i, target in enumerate(targets):
                preview.locator("#overview .jump button").nth(i).click()
                title = preview.locator("#" + target)
                title.wait_for(state="visible")
                title.evaluate("el => document.fonts.ready")
                title.evaluate("el => new Promise(requestAnimationFrame)")
                y = title.evaluate("el => el.getBoundingClientRect().top")
                self.assertTrue(60 < y < 150, (target, y))
                self.assertEqual(title.evaluate("el => location.hash"), "")
                preview.locator(".wordmark").click()
            # The summary must link back to the visible diagram in an Orca preview.
            preview.locator("#toggle").click()
            preview.locator('nav [data-view="summary"]').click()
            preview.locator("#summary .jump button").click()
            diagram = preview.locator("#method #flow img")
            diagram.wait_for(state="visible")
            diagram.evaluate("img => img.decode()")
            self.assertTrue(
                diagram.evaluate(
                    "img => img.naturalWidth > 0 && !img.closest('details')"
                )
            )
            self.assertEqual(diagram.evaluate("img => location.hash"), "")
            self.assertEqual(errors, [])
            browser.close()

    @requires_page
    def test_report_figure(self):
        """Check report figure."""
        self.assertEqual(self.doc.architecture, [("method", 0)])
        self.assertEqual(len(self.doc.links), 25)
        full = self.ref["controlled"]["full_library"]
        figure = self.html.split('<figure id="flow"', 1)[1].split("</figure>", 1)[0]
        self.assertIn(
            '<source media="(max-width: 960px)" srcset="assets/architecture_v2_mobile.svg">',
            figure,
        )
        self.assertNotRegex(self.html, r"#flow[^{}]*\{[^}]*aspect-ratio")
        for term in (
            "派工",
            "下一波观测回流",
            "按需可选规划",
            "逐波 MP → 导出后联合凸包",
            f"{full['formal_per_wave']} 席",
            f"{full['workers']} 个进程",
            f"{full['full_phases']:,} 条 MP 参考相",
        ):
            self.assertIn(term, figure)
        for term in (
            f"{full['roots']:,} 个母体",
            f"每簇最多接纳 {full['framework_cap']} 个",
            "受控 AST",
        ):
            self.assertIn(term, self.html)

    def test_architecture(self):
        """Check architecture."""
        subprocess.run(
            [sys.executable, "scripts/diagram_v2.py", "--check"], cwd=ROOT, check=True
        )
        ns = {"": "http://www.w3.org/2000/svg"}
        stages = {
            "control": ("本地控制器", "开发集", "新骨架", "配额"),
            "edit": ("Wyckoff", "协同异价", "超胞", "预筛", "复合评分"),
            "physics": ("CHGNet", "逐波对照 MP", "分解能", "去重", "XBERT"),
            "observe": ("导出率", "骨架饱和度", "空间群", "竞争分解相"),
            "settle": (
                "结算",
                "完整参考库",
                "新颖性",
                "冻结目标",
                "导出后检查联合凸包",
            ),
            "planner": ("可选 LLM", "仅开局/受阻、默认零调用", "首次编译后冻结"),
        }
        graph = {
            ("control", "edit", "dispatch"),
            ("edit", "physics", "dispatch"),
            ("physics", "observe", "dispatch"),
            ("observe", "settle", "dispatch"),
            ("observe", "control", "feedback"),
            ("control", "planner", "plan"),
            ("planner", "control", "plan"),
        }
        labels = []
        for suffix in ("", "_mobile"):
            raw = (ROOT / f"assets/architecture_v2{suffix}.svg").read_text()
            root = ET.fromstring(raw)
            self.assertNotRegex(raw, r"@media|href=|<script|<foreignObject|url\((?!#)")
            self.assertEqual(root.tag, "{http://www.w3.org/2000/svg}svg")
            self.assertEqual(root.get("role"), "img")
            self.assertIn("Noto Sans CJK SC", raw)
            self.assertIn('fill="#f5f3ed"', raw)
            if not suffix:
                self.assertIn("Q", root.find(".//path[@id='next']", ns).get("d"))
            self.assertEqual(
                root.get("viewBox"), f"0 0 {root.get('width')} {root.get('height')}"
            )
            self.assertTrue(root.find("title", ns).text)
            self.assertTrue(root.find("desc", ns).text)
            cards = root.findall(".//g[@class='stage']", ns)
            self.assertEqual(cards[0].get("id"), "control")
            self.assertCountEqual([g.get("id") for g in cards], stages)
            content = {}
            for card in cards:
                key = card.get("id")
                self.assertEqual(len(card.findall("g[@class='icon']", ns)), 1)
                content[key] = [t.text for t in card.findall("text", ns)]
                self.assertEqual(len(content[key]), 4)
                for term in stages[key]:
                    self.assertIn(term, "".join(content[key]))
                box = card.find("rect", ns)
                self.assertEqual(box.get("rx"), "12")
                self.assertEqual(bool(box.get("stroke-dasharray")), key == "planner")
                self.assertEqual(
                    box.get("fill"), "#fff9f4" if key == "planner" else "white"
                )
                self.assertEqual(
                    box.get("stroke"), "#a54829" if key == "planner" else "#bdcdd8"
                )
            labels.append(content)
            paths = root.findall(".//path[@data-from]", ns)
            self.assertEqual(len(paths), len(graph))
            self.assertEqual(
                {
                    (p.get("data-from"), p.get("data-to"), p.get("class").split()[1])
                    for p in paths
                },
                graph,
            )
            for path in paths:
                kind = path.get("class").split()[1]
                self.assertEqual(path.get("stroke-width"), "2")
                self.assertEqual(
                    path.get("stroke"),
                    {"dispatch": "#255476", "feedback": "#31745f", "plan": "#a54829"}[
                        kind
                    ],
                )
                self.assertEqual(bool(path.get("stroke-dasharray")), kind == "plan")
                self.assertEqual(path.get("marker-end"), f"url(#tip-{kind})")
                self.assertRegex(path.get("d"), r"^M[0-9 HVQ]+$")
                marker = root.find(f"defs/marker[@id='tip-{kind}']", ns)
                self.assertEqual(
                    [
                        marker.get(k)
                        for k in ("markerWidth", "markerHeight", "orient", "refX")
                    ],
                    ["7", "7", "auto", "7"],
                )
                self.assertEqual(
                    marker.find("path", ns).get("fill"), path.get("stroke")
                )
        self.assertEqual(*labels)

    def test_architecture_browser(self):
        """Check architecture browser."""
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("Browser check requires Playwright and Chromium")
        errors = []
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(offline=True)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on(
                "request",
                lambda r: (
                    errors.append(r.url)
                    if r.url.startswith(("http:", "https:"))
                    else None
                ),
            )
            page.set_default_timeout(5000)
            for suffix in ("", "_mobile"):
                with self.subTest(svg=suffix):
                    page.goto((ROOT / f"assets/architecture_v2{suffix}.svg").as_uri())
                    self.assertEqual(page.evaluate(SVG_GEOMETRY), [])
            if self.html:
                url = self.page.as_uri()
                for width in (320, 390, 768, 960, 961, 1366):
                    page.set_viewport_size({"width": width, "height": 840})
                    page.goto(url)
                    with self.subTest(width=width, embedded=False):
                        self.check_report_frame(page.main_frame, width, False)
                    page.set_content(
                        "<style>body{margin:0}iframe{display:block;border:0;width:100%;height:820px}</style>"
                        '<iframe src="report.html"></iframe>'
                    )
                    with self.subTest(width=width, embedded=True):
                        self.check_report_frame(page.frames[1], width, True)
            browser.close()
        self.assertEqual(errors, [])

    def check_report_frame(self, frame, width, embedded):
        """检查报告框架和导航结构。"""
        frame.locator("nav [data-view=summary]").wait_for(state="attached")
        self.assertEqual(frame.evaluate("innerWidth"), width)
        self.assertEqual(frame.locator(".katex").count(), 133)
        self.assertEqual(frame.locator(".katex-error").count(), 0)
        links = frame.locator(".page-link" if embedded else 'a[href^="#"]')
        self.assertEqual(links.count(), len(self.doc.links))
        # Exercise each registered destination including links replaced by preview buttons.
        self.assertEqual(
            links.evaluate_all(
                """(links, hrefs) => {
          const errors = [];
          links.forEach((link, i) => {
            link.click();
            const dest = document.getElementById(hrefs[i].slice(1));
            if (!dest.getClientRects().length || document.documentElement.scrollWidth > innerWidth)
              errors.push(hrefs[i]);
          });
          return errors;
        }""",
                self.doc.links,
            ),
            [],
        )
        if frame.locator("#toggle").is_visible():
            frame.locator("#toggle").click()
        frame.locator('nav [data-view="summary"]').click()
        frame.locator("#summary .jump :is(a,button)").click()
        self.assertEqual(frame.evaluate("location.hash"), "" if embedded else "#flow")
        image = frame.locator("#method #flow picture img")
        image.wait_for(state="visible")
        size = image.evaluate("""async img => {
          await img.decode();
          await document.fonts.ready;
          await new Promise(requestAnimationFrame);
          const r = img.getBoundingClientRect();
          return {src: img.currentSrc.split('/').pop(), w: img.naturalWidth, h: img.naturalHeight,
                  width: r.width, height: r.height, center: r.x + r.width / 2,
                  overflow: document.documentElement.scrollWidth - innerWidth};
        }""")
        mobile = width <= 960
        self.assertEqual(
            size["src"],
            "architecture_v2_mobile.svg" if mobile else "architecture_v2.svg",
        )
        self.assertGreater(min(size["w"], size["h"], size["width"], size["height"]), 0)
        self.assertEqual(size["h"] > size["w"], mobile)
        self.assertAlmostEqual(
            size["height"], size["width"] * size["h"] / size["w"], delta=1
        )
        self.assertAlmostEqual(size["center"], width / 2, delta=1)
        self.assertLessEqual(size["overflow"], 0)
        if mobile:
            self.assertLessEqual(size["width"], 420)

    @requires_page
    def test_summary(self):
        """Check summary."""
        self.assertEqual(self.doc.sections[-1], "summary")
        self.assertNotRegex(
            self.html + self.js, r"nextstage|归档与复核|v1\.0 归档|report_v1"
        )
        self.assertIn("summary: '总结与计划'", self.js)
        summary = self.html.split('<section id="summary"', 1)[1].split("</section>")[0]
        self.assertIn("总结与下一步行动计划", summary)
        self.assertIn('href="#flow"', summary)
        columns = summary.split('<div class="plan-grid">', 1)[1].split("</div>", 1)[0]
        self.assertEqual(
            re.findall(r'<article id="([^"]+)">', columns), ["gains", "plans"]
        )
        gains, plans = re.findall(r"<article[^>]*>(.*?)</article>", columns, re.DOTALL)
        for column in (gains, plans):
            self.assertEqual(column.count("<li>"), 4)
        gains, plans = (re.sub(r"<[^>]+>", "", c) for c in (gains, plans))
        run = self.ref["library"]
        controlled = self.ref["controlled"]
        arms = {c["arm"]: c for c in controlled["full_library"]["configurations"]}
        panels = controlled["panels"]
        folds = self.ref["folds"]
        rules = self.ref["goals"]["strict_and_task"]
        for fact in (
            f"{run['F']:,} 次正式派工导出 {run['N']:,} 个结构",
            f"{run['T']} 个严格命中覆盖 {run['strict_clusters']} 类骨架",
            f"{run['I']} 个结构进入高置信档",
            f"{arms['single_only']['T']} 增至 {run['T']}",
            f"{arms['single_only']['I']} 增至 {run['I']}",
            f"{arms['single_no_topo_gate']['T']} 增至 {arms['no_topo_gate']['T']}",
            f"{arms['random_rank']['T']} 增至 {run['T']}",
            f"{panels['parents_each']} 个扩至 {run['selection'][-1]:,} 个",
            f"每簇最多 {run['cap']} 个",
            f"{panels['pairs'][0]['local']['clusters']} 类增至 {run['clusters']} 类",
            f"{folds['unique_clusters']} 类骨架、{folds['unique_strict']:,} 个独立严格命中",
            f"编译规则命中 {rules['compiled']}/{rules['exports_each_method']}",
            f"最佳表单命中 {rules['manual_form']}/{rules['exports_each_method']}",
        ):
            self.assertIn(fact, gains)
        for edit in ("wyckoff_orbit", "single_site"):
            a, b = arms["full"]["same_group"][edit]
            self.assertIn(f"{a}/{b}", gains)
        self.assertIn(
            f"最终保留 {run['physical']['no_core_pair']} 种配方",
            summary,
        )
        gaps = [
            abs(r["local"]["strict"] - r["online"]["strict"]) for r in panels["pairs"]
        ]
        goal = self.ref["goals"]["Sb_Bi_Te"]
        for fact in (
            "LLM 对搜索的增益仍不明显",
            f"{run['calls']} 次 LLM 调用就有 {run['T']}/{run['N']:,} 个严格命中",
            f"仅差 {min(gaps)} 至 {max(gaps)} 个严格命中",
            f"重规划命中 {goal['revised']['G']}/{goal['budget']}",
            f"冻结路线的 {goal['fixed']['G']}/{goal['budget']}",
            "多步晶体构造",
            "竞争分解相",
            "在线学习",
            "DFT + SOC",
        ):
            self.assertIn(fact, plans)

    @requires_page
    def test_math(self):
        """Check math."""
        self.assertEqual(len(self.doc.formulas), 133)
        required = {
            "def-ordinary": ("E_d", "S_i"),
            "def-strict": (r"\arg\max", "0.10", "0.01"),
            "def-invest": ("-25", "0.05", "0.80"),
            "def-joint": ("10^{-7}", r"\mu"),
            "def-shift": (
                r"\Delta",
                f"{self.ref['controlled']['full_library']['physics_shift_eV_per_atom'] * 1000:.4f}",
            ),
            "def-pairs": (">2", r"\not\subseteq"),
            "physics-elec": (r"\Theta", r"\pmod{m_g}", "220,4", "E_g"),
            "physics-mag": ("0.10", "G_6", "50"),
            "physics-thermo": (r"\min", "w_j", "hull", "live"),
            "physics-dup": ("D_{ij}", "Niggli", "fit", "A(U)"),
            "method-wyckoff": (r"\mathcal O_w", r"\Lambda"),
            "method-quota": ("a_k", "r_k"),
            "method-goal": ("G_i", "T_i"),
            "method-base": ("u_0", "live"),
            "method-rank": ("u_0", "0.90"),
        }
        for article, markers in required.items():
            lines = self.doc.displays[article]
            self.assertTrue(lines and all(lines), article)
            for marker in markers:
                self.assertIn(
                    marker, " ".join(tex for line in lines for tex in line), article
                )
        self.assertNotIn("katex-error", self.html)
        self.assertIn("renderMathInElement(", self.js)
        self.assertIn("throwOnError: true", self.js)
        katex = ROOT / "assets/vendor/katex/katex.min.js"
        source = katex.read_text()
        for tex, _ in self.doc.formulas:
            depth = 0
            for brace in re.findall(r"(?<!\\)[{}]", tex):
                depth += 1 if brace == "{" else -1
                self.assertGreaterEqual(depth, 0, tex)
            self.assertEqual(depth, 0, tex)
            for command in re.findall(r"\\[a-zA-Z]+", tex):
                self.assertTrue(json.dumps(command) in source, command)
        # Also run the bundled parser when Node is available on the test host.
        if node := shutil.which("node"):
            check = """
                const katex = require(process.argv[1]);
                for (const [tex, displayMode] of JSON.parse(require('fs').readFileSync(0))) {
                    const html = katex.renderToString(tex, {displayMode, throwOnError: true});
                    if (!html.includes('katex-html') || html.includes('katex-error')) throw Error(tex);
                }
            """
            subprocess.run(
                [node, "-e", check, str(katex)],
                input=json.dumps(self.doc.formulas),
                text=True,
                check=True,
            )

    def test_archive_separate(self):
        """Check archive separate."""
        archive = json.loads((ROOT / "result.json").read_text())
        data = json.loads(
            (ROOT / "data/stage_a.js").read_text().split("=", 1)[1].strip().rstrip(";")
        )
        for flag, label in [
            ("ordinary", "Y_S"),
            ("strict", "Y_T"),
            ("invest", "Y_T_invest"),
        ]:
            self.assertEqual(sum(r[flag] for r in data["rows"]), archive[label])

    def test_rows(self):
        """Check rows."""
        run = self.ref["library"]
        rows = self.rows
        self.assertEqual(len(rows), run["N"])
        self.assertEqual(
            [r["id"] for r in rows],
            [f"D{i:06}" for i, a in enumerate(self.dispatch[0], 1) if a != "-"],
        )
        for r, flag in zip(rows, self.dispatch[0].replace("-", ""), strict=True):
            self.assertEqual(
                (r["ordinary"], r["strict"], r["invest"]),
                (flag in "STI", flag in "TI", flag == "I"),
            )
            self.assertTrue(
                r["strict"] >= r["joint"] >= r["pressure"] >= r["dense"] >= r["pairs"]
            )
        self.assertEqual(
            [sum(r["strict"] for r in rows[i : i + 250]) for i in range(0, 1000, 250)],
            run["physical"]["strict_by_quarter"],
        )
        self.assertEqual(
            sum(r["primitive"] == r["conventional"] for r in rows), run["dual_same"]
        )
        self.assertEqual(
            sum(r["primitive"] == r["conventional"] and r["invest"] for r in rows),
            run["I_same"],
        )
        self.assertEqual(len({r["formula"] for r in rows}), run["v5"]["compositions"])
        self.assertEqual(len({r["framework"] for r in rows}), run["clusters"])
        self.assertEqual(
            max(Counter(r["framework"] for r in rows).values()), run["cap"]
        )
        self.assertEqual(
            [sum(r["mp_ed"] < x for r in rows) for x in (0, 0.03, 0.1)],
            run["v5"]["stability_counts"],
        )

    def test_physical_subsets(self):
        """Check physical subsets."""
        run = self.ref["library"]["physical"]
        for name, col in zip(
            ["strict", "joint", "pressure", "dense", "pairs"],
            ["strict_formulas", "joint_low", "shifted_low", "dense", "no_core_pair"],
            strict=True,
        ):
            self.assertEqual(
                len({r["formula"] for r in self.rows if r[name]}), run[col]
            )
        retained = [r for r in self.rows if r["joint"]]
        self.assertEqual(len(retained), run["joint_low"])
        self.assertEqual(
            [sum(r["tier"] == i for r in retained) for i in range(6)],
            list(run["electronic"].values()),
        )
        for symbol, expected in run["elements"].items():
            self.assertEqual(
                sum(
                    symbol in re.findall("[A-Z][a-z]?", r["formula"]) for r in retained
                ),
                expected,
            )
        if self.html:
            even = [r for r in retained if r["electrons"] % 2 == 0]
            gap = [r for r in even if r["gap"] >= 0.5]
            self.assertIn(f"{len(retained) - len(even)} 种奇电子", self.html)
            self.assertIn(f"{len(even)} 种偶电子配方</strong>中有 {len(gap)} 种", self.html)
            self.assertIn(f"其中 {sum(r['tier'] == 0 for r in gap)} 种还能", self.html)

    @requires_page
    def test_ablation(self):
        """Check ablation."""
        configs = self.ref["controlled"]["full_library"]["configurations"]
        table = self.doc.tables["data-long"][1:]
        for c, events, row in zip(configs, self.dispatch, table, strict=True):
            self.assertEqual(
                [
                    len(events),
                    len(events.replace("-", "")),
                    sum(a in "STI" for a in events),
                    sum(a in "TI" for a in events),
                    events.count("I"),
                ],
                [c[k] for k in ("F", "N", "S", "T", "I")],
            )
            self.assertEqual(
                [int(t.replace(",", "")) for t in row[1:3]], [c["T"], c["I"]]
            )
            self.assertEqual(
                [t.replace(",", "") for t in row[3:]],
                [
                    str(c["S"]),
                    f"{c['T_pct']:.1f}%",
                    str(c["F"]),
                    f"{c['T_per_F_pct']:.1f}%",
                    str(c["static"]),
                    f"{c['effective_min']:.2f}",
                    str(c["clusters"]),
                    str(c["T_clusters"]),
                ],
            )
        checks = self.doc.tables["data-checks"][1:]
        self.assertEqual([r[0] for r in checks], [r[0] for r in table])
        for c, events, row in zip(configs, self.dispatch, checks, strict=True):
            prefix = events[:1000]
            self.assertEqual(
                list(map(int, row[1:])),
                [
                    sum(a in "TI" for a in prefix),
                    prefix.count("I"),
                    c["TSM"],
                    c["TI_or_TCI"],
                    *c["pressure"],
                ],
            )

    @requires_page
    def test_folds_and_goals(self):
        """Check folds and goals."""
        folds = self.ref["folds"]
        table = self.doc.tables["data-folds"][1:]
        for i, (f, r) in enumerate(zip(folds["runs"], table, strict=True), 1):
            self.assertEqual(r[0], f"{i} / {f['seed']}")
            self.assertEqual(r[5], f"{100 * f['S'] / f['N']:.2f}%")
            self.assertEqual(r[10], f"{f['wall_min']:.2f}")
            self.assertEqual(
                list(map(int, [r[i] for i in (1, 2, 3, 4, 6, 8, 9)])),
                [f[k] for k in ("roots", "F", "N", "S", "T", "I", "clusters")],
            )
            self.assertEqual(r[7], f"{100 * f['T'] / f['N']:.2f}%")
        self.assertEqual(
            sum(f["N"] for f in folds["runs"])
            - sum(p["shared"] for p in folds["pairs"])
            + folds["all"]["shared"],
            folds["all"]["union"],
        )
        goal = self.ref["goals"]["Sb_Bi_Te"]
        table = self.doc.tables["data-goals"][1:]
        for k, row in zip(["fixed", "revised"], table, strict=True):
            g = goal[k]
            self.assertEqual(
                list(map(int, row[1:5])), [g[key] for key in ("F", "N", "T", "G")]
            )
            self.assertEqual(row[5], f"{100 * g['G'] / g['N']:.1f}%")
            self.assertEqual(row[6], f"{100 * g['G'] / goal['budget']:.1f}%")
            suffix = "" if k == "fixed" else "_including_opening"
            self.assertEqual(
                [int(v.replace(",", "")) for v in row[7:]],
                [g["goal_clusters"], g["calls" + suffix], g["tokens" + suffix]],
            )

    @requires_page
    def test_v5_tables(self):
        """Check V5 tables."""
        run = self.ref["library"]
        n, v5 = run["N"], run["v5"]
        nov = v5["novelty"]
        comp = nov["composition_novelty"]
        counts = [
            (v5["validity"]["valid_structures"], n),
            (v5["relaxed_valid"], n),
            (v5["validity"]["valid_compositions"], n),
            (v5["structures"], n),
            (v5["compositions"], n),
            (comp["novel_compositions"], comp["total_compositions"]),
            (nov["structural_novelty"]["novel_structures"], n),
            (nov["both_novel_count"], n),
            (nov["sun_both_novel_count"], n),
        ]
        self.assertEqual(
            [r[1:] for r in self.doc.tables["data-validity"][1:]],
            [[f"{a / b:.3f}", f"{a:,} / {b:,}"] for a, b in counts],
        )
        self.assertEqual(
            self.doc.tables["data-stability"][1:],
            [
                [f"Ed < {x}", f"{c / n:.3f}", str(c)]
                for x, c in zip(
                    ("0", "0.03", "0.10"), v5["stability_counts"], strict=True
                )
            ],
        )
        energies = [r["mp_ed"] for r in self.rows]
        stats = {
            "mean": statistics.mean,
            "median": statistics.median,
            "std": statistics.pstdev,
            "min": min,
            "max": max,
        }
        for (key, fn), row in zip(
            stats.items(), self.doc.tables["data-energy"][1:], strict=True
        ):
            value = v5["signed_eV_atom"][key + "_e_hull"]
            self.assertAlmostEqual(fn(energies), value, places=7)
            self.assertEqual(float(row[1].replace("−", "-")), round(value, 4))

    @requires_page
    def test_gates_and_geometry(self):
        """Check gates and geometry."""
        run = self.ref["library"]
        physics = run["physical"]
        hull = set()
        for r in self.rows:
            self.assertEqual(r["ordinary"], r["mp_ed"] < 0)
            if r["strict"] and r["joint_ed"] <= 1e-7:
                hull.add(r["formula"])
            if r["invest"]:
                self.assertLessEqual(r["mp_ed"], -0.025)
                self.assertTrue(r["primitive"] and r["conventional"])
            symbols = set(re.findall("[A-Z][a-z]?", r["formula"]))
            risk = any(p <= symbols for p in ({"Zr", "Hf"}, {"Pd", "Pt"}, {"Rh", "Ir"}))
            joint = r["strict"] and r["joint_ed"] <= 1e-7 and r["moment"] < 0.1
            shifted = joint and r["shifted_ed"] <= 1e-7
            dense = shifted and r["reference_count"] > 2
            self.assertEqual(
                (r["joint"], r["pressure"], r["dense"], r["pairs"]),
                (joint, shifted, dense, dense and not risk),
                r["id"],
            )
        self.assertEqual(len(hull), physics["on_joint_hull"])
        self.assertEqual(
            Counter(self.labels[r["label"]] for r in self.rows if r["strict"]),
            run["strict_classes"],
        )
        for flag, clusters in zip(
            ("strict", "joint", "pressure", "dense", "pairs"),
            [run["strict_clusters"], *physics["clusters"]],
            strict=True,
        ):
            self.assertEqual(
                len({r["framework"] for r in self.rows if r[flag]}), clusters
            )
        self.assertEqual(
            [r[1:] for r in self.doc.tables["data-geometry"][1:]],
            [
                [f"{run['N']:,}", str(f["clusters"]), str(f["maximum"])]
                for f in physics["frameworks"].values()
            ],
        )
        self.assertIn(
            f"{sum(r['moment'] < 0.1 for r in self.rows)} 个</strong>通过末态低磁矩检查",
            self.html,
        )
        sizes = Counter(r["framework"] for r in self.rows)
        full = sum(size == run["cap"] for size in sizes.values())
        self.assertIn(f"{full} 簇达到上限", self.html)
        a, b = [r for r in self.rows if r["formula"] == "Y2ScP2"]
        self.assertTrue(a["invest"] and b["invest"] and b["joint_ed"] == 0)
        self.assertIn(f"{a['id']} 与 {b['id']}", self.html)
        self.assertIn(
            f"−{-1000 * a['mp_ed']:.2f} 和 −{-1000 * b['mp_ed']:.2f}", self.html
        )
        self.assertIn(f"高于联合凸包 {1000 * a['joint_ed']:.2f}", self.html)

    @requires_page
    def test_factorial_and_panels(self):
        """Check factorial and panels."""
        full = self.ref["controlled"]["full_library"]
        t = {c["arm"]: c["T"] for c in full["configurations"]}
        d = full["factorial"]["T"]
        self.assertEqual(
            self.doc.tables["data-factorial"][1:],
            [
                [
                    "仅单点",
                    str(t["single_no_topo_gate"]),
                    str(t["single_only"]),
                    f"+{d['gate_single']}",
                ],
                [
                    "混合轨道",
                    str(t["no_topo_gate"]),
                    str(t["full"]),
                    f"+{d['gate_mixed']}",
                ],
                [
                    "混合相对单点",
                    f"+{d['orbit_gate_off']}",
                    f"+{d['orbit_gate_on']}",
                    f"交互差 −{-d['interaction']}",
                ],
            ],
        )
        panels = self.ref["controlled"]["panels"]["pairs"]
        for pair, row in zip(panels, self.doc.tables["data-panels"][1:], strict=True):
            a, b = pair["online"], pair["local"]
            self.assertEqual(
                row[1:],
                [
                    str(a["strict"]),
                    str(b["strict"]),
                    f"{b['strict'] - a['strict']:+d}",
                    str(a["invest"]),
                    str(b["invest"]),
                    f"{a['tokens']:,}",
                ],
            )
        local, run = panels[0]["local"], self.ref["library"]
        local_keys = [
            "exports",
            "ordinary",
            "strict",
            "invest",
            "clusters",
            "active_min",
            "tokens",
        ]
        run_keys = ["N", "S", "T", "I", "clusters", "effective_min", "tokens"]
        for row, (record, keys) in zip(
            self.doc.tables["data-library"][1:],
            [(local, local_keys), (run, run_keys)],
            strict=True,
        ):
            n, s, t, i, c, m, tokens = (record[k] for k in keys)
            self.assertEqual(
                row[1:],
                [
                    f"{n:,}",
                    str(s),
                    str(t),
                    f"{t / n:.1%}",
                    str(i),
                    str(c),
                    f"{m:.2f}",
                    str(tokens),
                ],
            )

    @requires_page
    def test_overlap_and_experiment_totals(self):
        """Check overlap and experiment totals."""
        folds = self.ref["folds"]
        self.assertEqual(
            [r[1:] for r in self.doc.tables["data-overlap"][1:]],
            [
                [str(f["shared"]), f"{f['union']:,}", f"{f['shared'] / f['union']:.2%}"]
                for f in [*folds["pairs"], folds["all"]]
            ],
        )
        self.assertIn(
            f"{sum(f['N'] for f in folds['runs']):,} 个导出合并为 {folds['all']['union']:,} 个终态",
            self.html,
        )
        self.assertIn(
            f"{folds['unique_strict']:,} 个独立严格命中和 {folds['unique_clusters']} 类骨架",
            self.html,
        )
        for key in ["S_pct", "T_pct"]:
            mean, sd = folds["mean_sd"][key]
            self.assertIn(f"{mean:.2f}% ± {sd:.2f}%", self.html)
        goals = self.ref["goals"]
        tasks = goals["strict_and_task"]
        chart = self.js.split("bars('compileBars'", 1)[1].split("], '", 1)[0]
        keys = [
            "unconditional",
            "one_pass_form",
            "manual_form",
            "adaptive_form",
            "compiled",
        ]
        self.assertEqual(
            [int(n) for n in re.findall(r"\['[^']+', (\d+)", chart)],
            [tasks[k] for k in keys],
        )
        self.assertIn(
            f"每种方法的分母均为五项任务合计 {tasks['exports_each_method']} 个导出",
            self.js,
        )
        sample = goals["sample"]
        self.assertIn(
            f"完整覆盖 {sample['exact']} 项、部分覆盖 {sample['partial']} 项、无法覆盖 {sample['unsupported']} 项",
            self.html,
        )
        replay = goals["cubic_Bi"]["fixed_replay_wave_s"]
        for times in replay.values():
            for t in times:
                self.assertIn(f", {t:.2f},", self.js)
            self.assertIn(f"{sum(times):.2f} 秒", self.js)
        online = goals["cubic_Bi"]["independent_online"]
        self.assertIn(f"{online['G']}/{online['N']} 个导出", self.html)
        self.assertIn(f"{online['G']}/{online['budget']}", self.html)
        self.assertIn(
            f"{online['wall_s']:.1f} 秒，{online['calls']} 次请求、{online['tokens']:,} Token",
            self.html,
        )
        for formula in online["formulas"]:
            self.assertIn(formula, re.sub("</?sub>", "", self.html))
