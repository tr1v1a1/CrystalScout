"""Use the registered element domain in tests that do not run physics."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from unittest import TestCase
from unittest.mock import patch

import _runtime as _runtime
from physics import element_domain as tiers


# ===========================================================
#                      Offline Tier Case
# ===========================================================
class OfflineTierCase(TestCase):
    """Provide a local Offline Tier Case fixture."""
    @classmethod
    def setUpClass(cls):
        """准备同组用例共享的测试数据。"""
        super().setUpClass()
        spec = tiers.read(tiers.OUT / "tier_update_task.json")
        domain = spec["element_tier_architecture"]["tiers"][tiers.TIER2]
        symbols = frozenset(domain["elements"])
        # Only substitute the external embedding and phase reference inventories.
        # Keep the real tier construction, bans and substitution rules in use.
        tiers._build_tier.cache_clear()
        cls.enterClassContext(
            patch.object(tiers, "resource_coverage", return_value=(symbols, symbols))
        )
        cls.addClassCleanup(tiers._build_tier.cache_clear)
