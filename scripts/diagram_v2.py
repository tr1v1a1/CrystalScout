"""Generate the two offline ReAct figures from a single set of stages and edges."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import argparse
from html import escape
from pathlib import Path


# ===========================================================
#                 Configuration and Constants
# ===========================================================
ASSETS = Path(__file__).resolve().parents[1] / "assets"
COLORS = {"dispatch": "#255476", "feedback": "#31745f", "plan": "#a54829"}
TITLE = "ReAct 搜索闭环"
DESCRIPTION = (
    "本地控制器从开发集轮选母体，派工编辑、预筛和物理评估。"
    "观测只在继续搜索时回流。达标或停止则结算。"
    "物理门控时序为逐波 MP → 导出后联合凸包。定向任务可按需启用 LLM 规划。"
)
# Coordinates in the icons use a local 28 × 28 grid.
STAGES = {
    "control": (
        "本地控制器",
        ("从开发集轮选母体", "优先探索新骨架", "按骨架配额与算子权重派工"),
        '<path d="M1 5H6M12 5H27M1 14H16M22 14H27M1 23H9M15 23H27"/>'
        '<circle cx="9" cy="5" r="3"/><circle cx="19" cy="14" r="3"/>'
        '<circle cx="12" cy="23" r="3"/>',
    ),
    "edit": (
        "候选编辑",
        (
            "沿 Wyckoff 等价轨道替位",
            "协同异价替位或构造超胞",
            "静态预筛后按复合评分排序",
        ),
        '<path d="M14 1L26 7V21L14 27L2 21V7ZM2 7L14 13L26 7M14 13V27"/>'
        '<path d="M14 1V15L2 21M14 15L26 21" stroke-dasharray="2 3"/>'
        '<circle cx="14" cy="13" r="3" fill="white"/>',
    ),
    "physics": (
        "物理评估",
        ("CHGNet 弛豫与批内去重", "逐波对照 MP 计算分解能", "XBERT 复核原胞与惯用胞"),
        '<path d="M2 1V26H27M6 8L13 20L21 17L27 4"/>'
        '<circle cx="13" cy="20" r="2" fill="white"/>'
        '<circle cx="21" cy="17" r="2" fill="white"/><circle cx="16" cy="9" r="2"/>',
    ),
    "observe": (
        "逐波观测",
        (
            "汇总导出率与目标命中数",
            "跟踪剩余动作和骨架饱和度",
            "分析空间群变化与竞争分解相",
        ),
        '<circle cx="12" cy="12" r="10"/><path d="M19 19L27 27M7 15V12M12 15V7M17 15V10"/>',
    ),
    "settle": (
        "导出与结算",
        ("对照完整参考库检查新颖性", "按冻结目标重判终态", "导出后检查联合凸包"),
        '<path d="M16 26H4V2H17L24 9V14M17 2V9H24M9 12H15M9 17H13M16 21L20 25L27 17"/>',
    ),
    "planner": (
        "可选 LLM 规划",
        (
            "仅开局/受阻、默认零调用",
            "首次编译后冻结终态目标",
            "调整母体、算子与过滤规则",
        ),
        '<path d="M14 7V14H4V21M14 14H24V21"/>'
        '<circle cx="14" cy="4" r="3"/><circle cx="4" cy="24" r="3"/>'
        '<circle cx="24" cy="24" r="3"/>',
    ),
}

# Each route starts on the source edge and ends 3 units short of its destination.
# refX=7 places the arrow tip exactly at the path endpoint.
EDGES = {
    "select": ("control", "edit", "dispatch", "选取母体"),
    "send": ("edit", "physics", "dispatch", "派工"),
    "measure": ("physics", "observe", "dispatch", "汇总"),
    "exit": ("observe", "settle", "dispatch", "达标或停止"),
    "request": ("control", "planner", "plan", "按需"),
    "revise": ("planner", "control", "plan", ""),
    "next": ("observe", "control", "feedback", "下一波"),
}

WIDE = (
    (1120, 484),
    {
        "control": (24, 24, 292, 170),
        "edit": (414, 24, 292, 170),
        "physics": (804, 24, 292, 170),
        "observe": (804, 290, 292, 170),
        "settle": (414, 290, 292, 170),
        "planner": (24, 290, 292, 170),
    },
    {
        "select": ("M316 109H411", 365, 95),
        "send": ("M706 109H801", 755, 95),
        "measure": ("M1018 194V287", 1051, 247),
        "exit": ("M804 375H709", 755, 361),
        "request": ("M84 194V287", 118, 247),
        "revise": ("M262 290V197", None, None),
        # Jump over the orange update route without creating a junction.
        "next": ("M862 290V242H273Q262 220 251 242H178V197", 560, 229),
    },
)

PORTRAIT = (
    (360, 1178),
    {
        "control": (54, 24, 282, 150),
        "planner": (98, 220, 238, 150),
        "edit": (54, 416, 282, 150),
        "physics": (54, 612, 282, 150),
        "observe": (54, 808, 282, 150),
        "settle": (54, 1004, 282, 150),
    },
    {
        "select": ("M72 174V413", 124, 398),
        "send": ("M195 566V609", 228, 594),
        "measure": ("M195 762V805", 228, 790),
        "exit": ("M195 958V1001", 249, 986),
        "request": ("M144 174V217", 177, 202),
        "revise": ("M290 220V177", None, None),
        "next": ("M54 883H22V99H51", 62, 790),
    },
)


# ===========================================================
#                           Diagram
# ===========================================================
def diagram(mobile):
    """绘制实验流程图。"""
    (width, height), boxes, routes = PORTRAIT if mobile else WIDE
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{TITLE}</title><desc id="desc">{DESCRIPTION}</desc>',
        "<defs>",
    ]
    for kind, color in COLORS.items():
        parts.append(
            f'<marker id="tip-{kind}" markerWidth="7" markerHeight="7" refX="7" '
            f'refY="3.5" orient="auto"><path d="M0 0L7 3.5L0 7Z" fill="{color}"/></marker>'
        )
    parts.extend(
        [
            '</defs><rect width="100%" height="100%" rx="16" fill="#f5f3ed"/>',
            '<g font-family="Arial, PingFang SC, Noto Sans CJK SC, Microsoft YaHei, sans-serif" '
            'stroke-linejoin="round" stroke-linecap="round">',
        ]
    )
    dash = ' stroke-dasharray="6 5"'
    for key, (x, y, w, h) in boxes.items():
        title, lines, icon = STAGES[key]
        optional = key == "planner"
        color = COLORS[
            "plan" if optional else "feedback" if key == "observe" else "dispatch"
        ]
        fill, stroke = ("#fff9f4", color) if optional else ("white", "#bdcdd8")
        parts.extend(
            [
                f'<g id="{key}" class="stage" transform="translate({x} {y})">',
                f'<rect width="{w}" height="{h}" rx="12" fill="{fill}" stroke="{stroke}"'
                f"{dash if optional else ''}/>",
                f'<g class="icon" transform="translate(18 17)" stroke="{color}" '
                f'stroke-width="2" fill="none">{icon}</g>',
                f'<text x="59" y="39" font-size="20" font-weight="700" fill="{color}">{title}</text>',
            ]
        )
        for line, baseline in zip(
            lines, (73, 99, 125) if mobile else (82, 113, 144), strict=True
        ):
            parts.append(
                f'<text x="18" y="{baseline}" font-size="{15 if mobile else 16}" '
                f'fill="#343f45">{escape(line)}</text>'
            )
        parts.append("</g>")
    for key, (src, dst, kind, label) in EDGES.items():
        path, x, y = routes[key]
        color = COLORS[kind]
        if key == "next" and not mobile:
            # Clear the line underneath the apex of the bridge.
            parts.append('<circle cx="262" cy="231" r="5" fill="#f5f3ed"/>')
        parts.append(
            f'<path id="{key}" class="route {kind}" data-from="{src}" data-to="{dst}" '
            f'd="{path}" stroke="{color}" stroke-width="2" fill="none"'
            f'{dash if kind == "plan" else ""} marker-end="url(#tip-{kind})"/>'
        )
        if label:
            parts.append(
                f'<text class="label" x="{x}" y="{y}" fill="{color}" text-anchor="middle" '
                f'font-size="{14 if mobile else 15}" font-weight="600">{label}</text>'
            )
    return "\n".join([*parts, "</g></svg>", ""])


# ===========================================================
#                   Command Line Entry Point
# ===========================================================
def main():
    """解析命令行选项并启动对应任务。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Compare both files without writing"
    )
    check = parser.parse_args().check
    stale = []
    for mobile, suffix in ((False, ""), (True, "_mobile")):
        path = ASSETS / f"architecture_v2{suffix}.svg"
        data = diagram(mobile).encode("utf-8")
        if check:
            if not path.is_file() or path.read_bytes() != data:
                stale.append(path.name)
        else:
            path.write_bytes(data)
    if stale:
        parser.error("Run python3 scripts/diagram_v2.py to update " + ", ".join(stale))


if __name__ == "__main__":
    main()
