"""Check public imports, isolated entry points and offline worker packaging."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import colab_cpu
from _runtime import ROOT


# ===========================================================
#                  Runtime Import Boundaries
# ===========================================================
SOURCE = ROOT / "runtime/src"
PACKAGES = ("agent", "llm", "memory", "physics", "tools")
COLD_START = """
import sys

def forbid_data(event, args):
    if event == "open" and any(part in str(args[0]) for part in ("/runtime/data/", "/runtime/resources/")):
        raise AssertionError(args[0])

sys.addaudithook(forbid_data)
sys.path.insert(0, sys.argv[1])
import agent, llm, memory, physics, tools
from arch_v2.macroreact import cli

assert agent.parse_args is cli.parse_args
assert agent.parse_args(["--target-exports", "1000"])[1].profile == "1000"
assert not {"numpy", "pymatgen", "torch", "chgnet", "requests"}.intersection(sys.modules)
"""


# ===========================================================
#             Public Interfaces and Compatibility
# ===========================================================
class AgentPackages(TestCase):
    """Check the supported interfaces independently of the old import order."""

    def test_cold_imports(self):
        """Require the five roots and argument parser to work with the standard library alone."""
        subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", COLD_START, str(SOURCE)],
            check=True,
            timeout=30,
        )

    def test_public_interfaces(self):
        """Resolve every documented interface from its implementation module."""
        for name in (*PACKAGES, "tools.compiler", "physics.evaluation"):
            package = import_module(name)
            self.assertTrue(package.__all__)
            for symbol in package.__all__:
                with self.subTest(package=name, symbol=symbol):
                    value = getattr(package, symbol)
                    self.assertTrue(value.__module__.startswith(name + "."))
                    self.assertIs(value, getattr(import_module(value.__module__), symbol))

    def test_old_module_identities(self):
        """Resolve all legacy names to one canonical module object each."""
        files = [*SOURCE.glob("*.py"), *(SOURCE / "arch_v2").rglob("*.py")]
        legacy = [
            ".".join(path.relative_to(SOURCE).with_suffix("").parts)
            for path in files if path.name != "__init__.py"
        ]
        self.assertEqual(len(legacy), 70)
        targets = set()
        for name in sorted(legacy):
            with self.subTest(name=name):
                module = import_module(name)
                self.assertIn(module.__name__.split(".")[0], PACKAGES)
                self.assertIs(module, import_module(module.__name__))
                targets.add(module.__name__)
        self.assertEqual(len(targets), len(legacy))

    def test_symbols_and_patches(self):
        """Patches on the existing API must affect the functions used by live code."""
        for old, new, symbol in (
            ("arch_v2.macroreact.campaign", "agent.campaign", "run_campaign"),
            ("arch_v2.macroreact.cli", "agent.cli", "parse_args"),
            ("arch_v2.macroreact.planner", "llm.planner", "https_transport"),
            ("arch_v2.macroreact.frontier", "memory.frontier", "physical_protection"),
            ("arch_v2.compiler_agent.sandbox", "tools.compiler.sandbox", "evaluate"),
            ("arch_v2.stage_a.batch_gates", "memory.admission", "DynamicJointHull"),
            ("arch_v2.worker_pool", "physics.worker_pool", "PersistentPhysicsPool"),
            ("aligned_quality", "physics.evaluation.quality", "target_eligibility"),
        ):
            with self.subTest(old=old):
                canonical = import_module(new)
                value = getattr(canonical, symbol)
                self.assertIs(value, getattr(import_module(old), symbol))
                with patch(f"{old}.{symbol}") as stub:
                    self.assertIs(stub, getattr(canonical, symbol))
                self.assertIs(value, getattr(canonical, symbol))

    def test_route_ownership(self):
        """Keep the original route names bound to the dispatcher and the shared frontier."""
        from agent import routes
        from arch_v2.macroreact import frontier
        from memory import Frontier

        self.assertIs(frontier.Frontier, Frontier)
        self.assertIs(frontier.Route, routes.Route)
        self.assertIs(frontier.Companion, routes.Companion)
        self.assertIs(routes.frontier, frontier)

    def test_planning_tools(self):
        """Both planner paths must send the ordered public schemas and exclude local diagnostics."""
        from arch_v2.macroreact import planner
        from tools import schemas

        self.assertIs(planner.tools, schemas.tools)
        self.assertEqual(planner.prefix()["tools"], schemas.tools())
        self.assertEqual(
            [schema["name"] for schema in schemas.tools()],
            ["search_library", "probe_route", "compile_recipe", "inspect_frontier",
             "configure_strategy", "run_route"],
        )

    def test_policy_helpers(self):
        """Keep charge compensation, selection and relaxation accessible at the old entry point."""
        from agent import selection
        from arch_v2.stage_a import oral_a
        from physics import (
            charge_balance,
            edit_geometry,
            filling,
            physical_gates,
            relaxation,
        )

        self.assertIs(oral_a._primitive_filling, filling._primitive_filling)
        self.assertIs(oral_a.WATANABE_MULT, filling.WATANABE_MULT)
        self.assertIs(oral_a.aliovalent_co_actions, charge_balance.aliovalent_co_actions)
        self.assertIs(oral_a.compute_prescale, edit_geometry.compute_prescale)
        self.assertIs(oral_a.relax_candidate_vc, relaxation.relax_candidate_vc)
        self.assertIs(oral_a.clone_hull, physical_gates.clone_hull)
        self.assertIs(oral_a.candidate_utility, selection.candidate_utility)

    def test_filling_tolerances(self):
        """Separate the two-tolerance diagnostic from the insulating-channel admission rule."""
        from physics import filling

        for second, diagnostic, admitted in (
            ((1, 2), "passed", True),
            ((1, 3), "failed", False),
            ((220, 4), "failed", True),
            ((19, 4), "failed", True),
        ):
            with self.subTest(second=second):
                with patch.object(filling, "_primitive_filling", side_effect=[(1, 2), second]):
                    self.assertEqual(filling.diagnostic_filling(None)["status"], diagnostic)
                with patch.object(filling, "_primitive_filling", side_effect=[(1, 2), second]):
                    self.assertEqual(filling.ti_filling_consistent(None), admitted)


# ===========================================================
#              Command Line and Worker Boundaries
# ===========================================================
class RuntimeEntrypoints(TestCase):
    """Exercise standalone commands and their packaged files without any external service."""

    def test_legacy_commands(self):
        """Preserve both old module entry points, including the seed runner."""
        env = dict(os.environ, PYTHONPATH=str(SOURCE))
        for module, flag in (
            ("arch_v2.macroreact.campaign", "--r4-panel"),
            ("arch_v2.stage_a.runner", "--smoke-test"),
        ):
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable, "-B", "-m", module, "--help"],
                    text=True, capture_output=True, env=env, timeout=120,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(flag, result.stdout)
                self.assertNotIn("RuntimeWarning", result.stderr)

    def test_paths_and_isolated_geometry(self):
        """Evaluate a periodic observable in the isolated predicate interpreter."""
        from physics import assets, structures
        from tools.compiler import sandbox

        self.assertEqual(assets.BENCH, ROOT)
        self.assertEqual(assets.RUNTIME, ROOT / "runtime")
        self.assertEqual(structures.ROOT, assets.RUNTIME)
        source = "def predicate(parent, action, child):\n    return periodic_ranks([0], [])[0]['rank'] == 0"
        self.assertIs(sandbox.evaluate(source, {}, {}, {}), True)

    def test_offline_package(self):
        """Use the real Git file list and ZIP writer but no credentials, resources or VM."""
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "payload.zip"
            colab_cpu.pack(path, {"session": "offline"}, {}, Path(temporary))
            with ZipFile(path) as bundle:
                members = set(bundle.namelist())
                for file in SOURCE.rglob("*.py"):
                    self.assertIn(file.relative_to("/").as_posix(), members)
                self.assertFalse(any(name.endswith((".api.env", ".device.env")) for name in members))
