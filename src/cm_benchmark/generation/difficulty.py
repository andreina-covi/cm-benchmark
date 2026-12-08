"""Difficulty tier of an item: easy / medium / hard from one stored factor.

The rule per construct lives in ``configs/generation.yaml`` (``difficulty``). It
reads a field the planner already stores in the item context, so items generated
before the tier existed can be tiered the same way.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from cm_benchmark.generation.config import GenerationConfig, get_generation_config

TIERS = ('easy', 'medium', 'hard')


def tier_for_value(value: Any, edges: tuple[float, float]) -> Optional[str]:
    """``easy`` below ``edges[0]``, ``medium`` up to ``edges[1]`` inclusive, else ``hard``."""
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if v < edges[0]:
        return TIERS[0]
    if v <= edges[1]:
        return TIERS[1]
    return TIERS[2]


def difficulty_tier(
    construct: str,
    context: Optional[Mapping[str, Any]],
    cfg: Optional[GenerationConfig] = None,
) -> Optional[str]:
    """Tier for an item of ``construct`` with stored ``context``; None when no rule applies."""
    rule = (cfg or get_generation_config()).difficulty.get(construct)
    ctx = context or {}
    if rule is None:
        return None
    if rule.template is not None and ctx.get('template_mode') != rule.template:
        return None
    return tier_for_value(ctx.get(rule.factor), rule.edges)


def item_difficulty_tier(item: Mapping[str, Any], cfg: Optional[GenerationConfig] = None) -> Optional[str]:
    """The item's stored ``difficulty_tier``, or the tier computed from its context."""
    if 'difficulty_tier' in item:
        return item.get('difficulty_tier')
    ctx = item.get('context') or item.get('extra') or {}
    return difficulty_tier(str(item.get('construct')), ctx if isinstance(ctx, Mapping) else {}, cfg)
