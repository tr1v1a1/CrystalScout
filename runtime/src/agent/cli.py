"""Search the development library or reuse a validated natural-language goal."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


# ===========================================================
#                 Configuration and Constants
# ===========================================================
FILES = ("development.json", "anonymous.json", "phases.jsonl", "proxy.json")


# ===========================================================
#                        Library Paths
# ===========================================================
def library_paths(root, resources):
    """Prefer the public paths, reusing an existing installation when present."""
    data = resources / "development"
    cache = root / ".search-cache"
    if not data.exists() and (resources / "macroreact").is_dir():
        data = resources / "macroreact"
    if not cache.exists() and (root / ".macroreact").is_dir():
        cache = root / ".macroreact"
    data = os.environ.get("DEVELOPMENT_DIR") or os.environ.get("MACROREACT_DATA_DIR") or data
    cache = os.environ.get("SEARCH_CACHE_DIR") or os.environ.get("MACROREACT_CACHE_DIR") or cache
    return Path(data).expanduser().resolve(), Path(cache).expanduser().resolve()


def recipe_dir(mp_blind, decision_tools, panel_pilot):
    """确定当前目标和搜索模式使用的配方目录。"""
    if not mp_blind:
        return "recipes"
    return (
        "recipes_mp_"
        + ("panel" if panel_pilot else "full")
        + ("_tools" if decision_tools else "_base")
    )


# ===========================================================
#                    Command Line Arguments
# ===========================================================
def parse_args(argv=None, *, prepare=False):
    """解析搜索方式并检查互斥选项和参数范围。"""
    if prepare:
        parser = argparse.ArgumentParser(
            prog="generate.sh --prepare",
            allow_abbrev=False,
            description="Build the geometry index for the four files in DEVELOPMENT_DIR.",
        )
        parser.add_argument(
            "--ranked", action="store_true", help="Include optional dual-cell ranking"
        )
        parser.add_argument(
            "--check", action="store_true", help="Validate existing data and caches only"
        )
        opts = parser.parse_args(argv)
        return parser, argparse.Namespace(
            check_assets=opts.check,
            prepare_index=not opts.check and not opts.ranked,
            prepare_ranking=opts.ranked and not opts.check,
            use_ranking=opts.check and opts.ranked,
            run_dir=None,
            live=False,
            cache_info=False,
            mp_blind=False,
            decision_tools=False,
            panel_pilot=False,
        )

    parser = argparse.ArgumentParser(
        prog="generate.sh --search", description=__doc__, allow_abbrev=False
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--target-exports",
        choices=("150", "1000"),
        help="Export target (default 150). A goal has a separate budget.",
    )
    mode.add_argument(
        "--r4-panel", type=int, choices=(80, 200, 1000),
        help="Fixed blind panel with balanced local and shortest-axis edits. Optional --live enables a bounded slate guard.",
    )
    mode.add_argument("--goal", help="Describe the final structure and search preferences")
    parser.add_argument(
        "--ranked",
        dest="use_ranking",
        action="store_true",
        help="Use the ranking built by --prepare --ranked for this goal",
    )
    parser.add_argument(
        "--inspect",
        dest="cache_info",
        action="store_true",
        help="Inspect the saved goal without running a search",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Allow paid calls for goal planning or fixed-panel selection",
    )
    parser.add_argument(
        "--refresh",
        dest="refresh_recipe",
        action="store_true",
        help="Recompile the opening plan (requires --live)",
    )
    parser.add_argument(
        "--mp-blind",
        action="store_true",
        help="Use pure MP, unlabeled geometry and no gap model. Score novelty only at the end.",
    )
    parser.add_argument(
        "--decision-tools",
        action="store_true",
        help="Enable six decision tools and extended edits for a goal. Implies --mp-blind.",
    )
    parser.add_argument(
        "--panel-pilot",
        action="store_true",
        help="Use the bundled 400-parent geometry panel for a blind goal pilot (2 waves, 8 calls).",
    )
    parser.add_argument("--run-dir", type=Path, help="New output directory")

    # Keep previously published command lines valid without advertising duplicate switches.
    for flag in ("--prepare-index", "--prepare-ranking", "--check-assets", "--full-default"):
        mode.add_argument(flag, action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--profile", choices=("small", "1000"), help=argparse.SUPPRESS)
    for flag, dest in (
        ("--use-ranking", "use_ranking"),
        ("--cache-info", "cache_info"),
        ("--refresh-recipe", "refresh_recipe"),
    ):
        parser.add_argument(flag, dest=dest, action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.r4_panel:
        if args.use_ranking or args.refresh_recipe or args.cache_info or args.panel_pilot or args.decision_tools:
            parser.error("Use --r4-panel with optional --run-dir and --live")
        args.mp_blind = args.panel_pilot = True
    elif args.decision_tools or args.panel_pilot:
        if args.goal is None:
            parser.error("--decision-tools and --panel-pilot require --goal")
        args.mp_blind = True
    if args.mp_blind and (
        args.use_ranking
        or args.prepare_index
        or args.prepare_ranking
        or args.check_assets
    ):
        parser.error("Blind search cannot load historical labels or a prepared index")
    if args.target_exports:
        args.profile = "small" if args.target_exports == "150" else "1000"
    del args.target_exports
    if args.goal is not None and not args.goal.strip():
        parser.error("--goal must not be empty")
    if args.prepare_index or args.prepare_ranking or args.check_assets:
        if (
            args.run_dir
            or args.live
            or args.refresh_recipe
            or args.cache_info
            or (args.use_ranking and not args.check_assets)
        ):
            parser.error("Use --prepare alone or with --check and/or --ranked")
    elif args.goal is None and not args.r4_panel and (
        args.live or args.refresh_recipe or args.cache_info or args.use_ranking
    ):
        parser.error("Default searches are offline. These options require --goal")
    if args.cache_info and (args.live or args.refresh_recipe or args.run_dir):
        parser.error("Goal inspection cannot start a run")
    if args.refresh_recipe and not args.live:
        parser.error("Refresh requires explicit --live")
    if not (args.prepare_index or args.prepare_ranking or args.check_assets or args.use_ranking):
        args.mp_blind = True
        args.decision_tools = args.goal is not None or args.r4_panel is not None
    return parser, args


# ===========================================================
#                   Command Line Entry Point
# ===========================================================
def main(argv=None):
    """解析命令行选项并启动对应任务。"""
    execute(*parse_args(argv))


def execute(parser, args):
    """Load scientific dependencies only after validating the requested action."""
    from agent.campaign import open_library, revision_id, run_campaign
    from memory import paths
    from physics.assets import BENCH
    from tools.compiler.recipe import RecipeCache

    try:
        if args.cache_info:
            cache = RecipeCache(
                paths.CACHE_DIR
                / recipe_dir(args.mp_blind, args.decision_tools, args.panel_pilot),
                args.goal,
                revision_id(),
                ranked=args.use_ranking,
            )
            record = cache.inspect()
            result = dict(
                status=cache.status,
                path=str(cache.path),
                final_goal=record[0].record() if record else None,
                opening=record[1] if record else None,
            )
        elif args.prepare_ranking:
            from physics.ranking import build, load

            lib = open_library(prepare=True)
            result = load(lib)
            if result["missing"]:
                result = build(lib)
        elif args.check_assets or args.prepare_index:
            lib = open_library(prepare=args.prepare_index, ranked=args.use_ranking)
            result = lib.index_info if args.prepare_index else lib.summary()
            if args.use_ranking:
                result["ranking"] = lib.ranking_info
        else:
            dest = args.run_dir or BENCH / "runs" / time.strftime("search_%Y%m%d_%H%M%S")
            guard = None
            if args.r4_panel and args.live:
                from agent.slate_guard import SlateGuard
                from llm.slate_session import SlateSession

                guard = SlateGuard(SlateSession.live(dest / "slate_posts"))
            result = run_campaign(
                dest,
                "1000" if args.full_default else args.profile or "small",
                task=args.goal,
                live=args.live,
                refresh=args.refresh_recipe,
                use_ranking=args.use_ranking,
                mp_blind=args.mp_blind,
                decision_tools=args.decision_tools,
                panel_pilot=args.panel_pilot,
                r4_exports=args.r4_panel,
                guard=guard,
            )
        print(json.dumps(result, allow_nan=False))
    except FileExistsError as exc:
        parser.error(f"Path already exists: {exc.filename}. Use a new --run-dir")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
