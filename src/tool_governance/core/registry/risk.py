"""Static minimum-privilege risk tier classification and manual override table."""

from __future__ import annotations

from tool_governance.config.settings import RiskOverrideConfig
from tool_governance.models.tool import CanonicalToolSchema, RiskTier, SideEffectLevel, Tier1Rule

_TIER2_VERBS = {"execute", "delete", "send", "transfer"}
_TIER2_TARGETS = {"shell", "payment", "email"}
_TIER1_VERBS = {"write", "create", "update", "modify"}


class StaticRiskClassifier:
    """Assigns Tier 0 / Tier 1 / Tier 2 risk levels from canonical side effects and overrides."""

    def __init__(self, overrides: dict[str, RiskOverrideConfig] | None = None) -> None:
        self._overrides: dict[str, RiskOverrideConfig] = dict(overrides or {})

    def set_override(self, tool_id: str, override: RiskOverrideConfig) -> None:
        self._overrides[tool_id] = override

    def get_override(self, tool_id: str) -> RiskOverrideConfig | None:
        return self._overrides.get(tool_id)

    def classify(
        self, tool_id: str, canonical: CanonicalToolSchema
    ) -> tuple[RiskTier, Tier1Rule, bool]:
        """Return (risk_tier, tier1_rule, was_overridden)."""
        override = self._overrides.get(tool_id)
        if override is not None:
            return override.risk_tier, override.tier1_rule, True

        verb = canonical.action_verb.lower()
        target = canonical.target_object.lower()

        if (
            canonical.side_effect_level == SideEffectLevel.EXTERNAL_OR_IRREVERSIBLE
            or verb in _TIER2_VERBS
            or (target in _TIER2_TARGETS and verb != "read" and verb != "list" and verb != "search")
        ):
            return RiskTier.TIER_2_HIGH_RISK, Tier1Rule(), False

        if (
            canonical.side_effect_level == SideEffectLevel.LOCAL_REVERSIBLE_WRITE
            or verb in _TIER1_VERBS
        ):
            return RiskTier.TIER_1_REVERSIBLE_WRITE, Tier1Rule(), False

        return RiskTier.TIER_0_READ_ONLY, Tier1Rule(), False
