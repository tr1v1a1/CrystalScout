"""Check tracked text, section headings, Python documentation and shell entry points."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path
from unittest import TestCase


# ===========================================================
#                 Configuration and Constants
# ===========================================================
ROOT = Path(__file__).resolve().parents[1]
PROLOGUE = ["#!/usr/bin/env bash", "set +x", "set -euo pipefail"]
GENERATE_SECTIONS = [
    "External LLM API Configuration (Live Run Only)",
    "Evaluation & Runtime Configuration",
    "Path Resolution & Credential Loading",
    "CLI Mode Dispatch & Help",
    "Execution & Runner Handoff",
]
EMOJI = re.compile(
    r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u20E3\u231A\u231B"
    r"\u23E9-\u23F3\u23F8-\u23FA\u2B50\u2B55\u3030\u303D\u3297\u3299]"
)
DOCUMENTED = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
DELIMITERS = {
    ".py": ("# ", ""),
    ".sh": ("# ", ""),
    ".js": ("// ", ""),
    ".css": ("/* ", " */"),
}


# ===========================================================
#              Tracked Files and Source Selection
# ===========================================================
def tracked_paths():
    """List files in the Git index, independent of the caller's directory."""
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode()
    return [ROOT / name for name in names.split("\0") if name]


def handwritten(path):
    """Select Python, shell, report code and the supplemental data header."""
    return path.suffix in {".py", ".sh"} or path.relative_to(ROOT).as_posix() in {
        "assets/blind.js",
        "assets/blind.css",
        "data/blind-data.js",
    }


# ===========================================================
#                     Source Style Checks
# ===========================================================
class CodeStyle(TestCase):
    """Keep the release and the optional offline report under the same checks."""

    def test_tracked_text(self):
        """Reject emoji in every tracked UTF-8 text file."""
        for path in tracked_paths():
            with self.subTest(path=path.relative_to(ROOT)):
                try:
                    text = path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                match = EMOJI.search(text)
                if match:
                    self.fail(f"Unexpected U+{ord(match[0]):04X} at index {match.start()}")

    def headings(self, lines, suffix):
        """Validate both bars, the centered title and exact surrounding spacing."""
        prefix, end = DELIMITERS[suffix]
        bar = prefix + "=" * 59 + end
        bars = [
            i for i, line in enumerate(lines)
            if re.match(r"^\s*(?:#|//|/\*)\s*={8,}", line)
        ]
        self.assertTrue(bars)
        self.assertEqual(len(bars) % 2, 0)
        titles = []
        for top, bottom in zip(bars[::2], bars[1::2], strict=True):
            self.assertEqual(bottom, top + 2)
            self.assertEqual(lines[top], bar)
            self.assertEqual(lines[bottom], bar)
            label = lines[top + 1].removeprefix(prefix).removesuffix(end).strip()
            self.assertRegex(label, r"^[A-Za-z][A-Za-z0-9 &(),./+-]{0,58}$")
            self.assertEqual(lines[top + 1], (prefix + label.center(59) + end).rstrip())
            if top:
                self.assertGreaterEqual(top, 3)
                self.assertTrue(lines[top - 3].strip())
                self.assertEqual(lines[top - 2:top], ["", ""])
            self.assertLess(bottom + 1, len(lines))
            self.assertTrue(lines[bottom + 1].strip())
            titles.append(label)
        return titles

    def test_sections_and_entry_points(self):
        """Check every source banner and the public shell command's section order."""
        for path in tracked_paths():
            if not handwritten(path):
                continue
            with self.subTest(path=path.relative_to(ROOT)):
                lines = path.read_text(encoding="utf-8").splitlines()
                titles = self.headings(lines, path.suffix)
                if path.suffix == ".sh":
                    self.assertEqual(lines[:3], PROLOGUE)
                if path == ROOT / "generate.sh":
                    self.assertEqual(titles, GENERATE_SECTIONS)

    def test_python_docstrings(self):
        """Require triple double quotes on modules, classes and nested callables."""
        for path in tracked_paths():
            if path.suffix != ".py":
                continue
            source = path.read_text(encoding="utf-8")
            lines = source.splitlines()
            for node in ast.walk(ast.parse(source, filename=str(path))):
                if isinstance(node, DOCUMENTED):
                    line = node.body[0].lineno
                    with self.subTest(path=path.relative_to(ROOT), line=line):
                        self.assertTrue((ast.get_docstring(node) or "").strip())
                        self.assertTrue(lines[line - 1].lstrip().startswith('"""'))
