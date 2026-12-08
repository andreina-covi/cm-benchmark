"""Difficulty tiers: config rules, item field, and accuracy by tier."""

from __future__ import annotations

from dataclasses import replace

import pytest

from cm_benchmark.evaluation.score import tier_metrics
from cm_benchmark.generation.config import (
    DifficultyRule,
    generation_config_from_mapping,
    get_generation_config,
    use_generation_config,
)
from cm_benchmark.generation.difficulty import (
    difficulty_tier,
    item_difficulty_tier,
    tier_for_value,
)


def test_bins_match_rotation_bin_edges():
    # Same edge rule as score.rotation_bin: <180 / 180-360 inclusive / >360.
    edges = (180.0, 360.0)
    assert [tier_for_value(v, edges) for v in (0, 179.9, 180, 360, 405)] == [
        'easy', 'easy', 'medium', 'medium', 'hard'
    ]
    assert tier_for_value(None, edges) is None
    assert tier_for_value('n/a', edges) is None


@pytest.mark.parametrize(
    'construct, ctx, tier',
    [
        ('egocentric_encoding', {'n_frames_shown': 1}, 'easy'),
        ('egocentric_encoding', {'n_frames_shown': 8}, 'medium'),
        ('egocentric_encoding', {'n_frames_shown': 9}, 'hard'),
        ('spatial_updating', {'rotation_since_last_seen': 405.0}, 'hard'),
        ('invisible_displacement', {'rotation_since_last_seen': 90.0}, 'easy'),
        ('perspective_taking', {'disparity_bin': 1}, 'easy'),
        ('perspective_taking', {'disparity_bin': 2}, 'medium'),
        ('perspective_taking', {'disparity_bin': 3}, 'hard'),
        ('route_knowledge', {'total_turns': 2}, 'easy'),
        ('route_knowledge', {'total_turns': 3}, 'medium'),
        ('route_knowledge', {'total_turns': 4}, 'hard'),
        ('spatial_working_memory', {'template_mode': 'heading_change', 'total_rotation_deg': 630.0}, 'hard'),
        # Count has no rule (template mismatch); survey has no rule at all.
        ('spatial_working_memory', {'template_mode': 'recall_count', 'total_rotation_deg': 630.0}, None),
        ('survey_based_route_planning', {'total_turns': 4}, None),
        ('spatial_updating', {}, None),
    ],
)
def test_default_rules(construct, ctx, tier):
    assert difficulty_tier(construct, ctx) == tier


def test_rules_come_from_the_config():
    cfg = get_generation_config()
    custom = replace(
        cfg, difficulty={**cfg.difficulty, 'route_knowledge': DifficultyRule('total_turns', (4.0, 4.0))}
    )
    with use_generation_config(custom):
        assert difficulty_tier('route_knowledge', {'total_turns': 3}) == 'easy'
    assert difficulty_tier('route_knowledge', {'total_turns': 3}) == 'medium'


def test_bad_edges_are_rejected():
    import yaml

    from cm_benchmark.generation.config import default_config_path

    raw = yaml.safe_load(default_config_path().read_text())
    raw['difficulty']['route_knowledge']['edges'] = [3, 2]
    with pytest.raises(ValueError, match='ascending'):
        generation_config_from_mapping(raw)


def test_stored_tier_wins_over_context():
    item = {'construct': 'route_knowledge', 'context': {'total_turns': 4}}
    assert item_difficulty_tier(item) == 'hard'
    assert item_difficulty_tier({**item, 'difficulty_tier': 'easy'}) == 'easy'


def test_tier_metrics_orders_tiers_and_skips_untiered_items():
    def item(i, turns, construct='route_knowledge'):
        return {
            'item_id': f'i{i}', 'construct': construct, 'answer': 'A',
            'options': {'A': 'x', 'B': 'y'}, 'context': {'total_turns': turns},
        }

    items = [item(0, 4), item(1, 2), item(2, 2), item(3, 4, construct='survey_based_route_planning')]
    out = tier_metrics(items, {'i0': 'B', 'i1': 'A', 'i2': 'B', 'i3': 'A'})
    assert list(out) == ['route_knowledge']
    assert list(out['route_knowledge']) == ['easy', 'hard']
    assert out['route_knowledge']['easy']['n_correct'] == 1
    assert out['route_knowledge']['easy']['n'] == 2
    assert out['route_knowledge']['hard']['accuracy'] == 0.0
