"""Image budgets: one frame list per budget (frames.budgets) for multi-frame items."""

from cm_benchmark.generation.config import get_generation_config
from cm_benchmark.generation.planner import (
    PlannedFact,
    _budget_frame_lists,
    _expand_frame_budgets,
)
from cm_benchmark.generation.templates import _stable_item_id


def test_short_span_is_one_list_for_every_budget():
    lists = _budget_frame_lists(range(10), [0, 9])
    assert lists == [(list(range(10)), list(get_generation_config().frames.budgets))]


def test_span_between_budgets_is_sampled_for_the_small_budget_only():
    lists = _budget_frame_lists(range(20), [0, 19])
    assert len(lists) == 2
    (small, small_budgets), (full, full_budgets) = lists
    assert small_budgets == [16] and full_budgets == [32, 64, 128]
    assert len(small) == 16 and small[0] == 0 and small[-1] == 19
    max_gap = get_generation_config().frames.max_gap_steps
    assert all(b - a <= max_gap for a, b in zip(small, small[1:]))
    assert full == list(range(20))


def test_required_frames_are_kept_in_every_list():
    for shown, _budgets in _budget_frame_lists(range(40), [0, 13, 14, 39]):
        assert {0, 13, 14, 39} <= set(shown)


def test_span_too_long_for_the_gap_rule_offers_no_budget():
    # 700 steps with at most 5 between shown frames needs ~140 frames > 128.
    assert _budget_frame_lists(range(700), [0, 699]) == []


def _fact(**extra):
    return PlannedFact(
        construct='route_knowledge',
        status='ok',
        query_step=9,
        encoding_step=0,
        queried_object_id='Box|1',
        answer_label='m,r',
        image_paths=['a.png'],
        extra=dict(extra),
    )


def test_expand_makes_one_fact_per_frame_list_with_distinct_ids():
    variants = [
        {'budgets': [16], 'shown_frame_steps': [0, 9], 'image_paths': ['a', 'b'],
         'image_roles': ['r0', 'r1'], 'source_frame': 1, 'goal_frame': 2},
        {'budgets': [24, 32], 'shown_frame_steps': [0, 5, 9], 'image_paths': ['a', 'c', 'b'],
         'image_roles': ['r0', 'r2', 'r1'], 'source_frame': 1, 'goal_frame': 3},
    ]
    facts = _expand_frame_budgets({}, [_fact(frame_variants=variants)])
    assert [f.extra['frame_budgets'] for f in facts] == [[16], [24, 32]]
    assert [f.extra['frame_variant'] for f in facts] == ['f16', 'f24']
    assert facts[1].extra['goal_frame'] == 3 and facts[1].image_paths == ['a', 'c', 'b']
    assert all('frame_variants' not in f.extra for f in facts)
    ids = {_stable_item_id('ep', f, 'concise') for f in facts}
    groups = {_stable_item_id('ep', f, 'concise', with_variant=False) for f in facts}
    assert len(ids) == 2 and len(groups) == 1


def test_fact_with_no_budget_becomes_unsupported():
    facts = _expand_frame_budgets({}, [_fact(frame_variants=[])])
    assert [(f.status, f.reason) for f in facts] == [('unsupported', 'frames_exceed_budgets')]


def test_max_frame_span_is_the_longest_span_a_budget_can_show():
    from cm_benchmark.generation.planner import max_frame_span_steps

    span = max_frame_span_steps()
    gap = get_generation_config().frames.max_gap_steps
    # Reachable when the required frames already sit max_gap apart...
    assert _budget_frame_lists(range(span + 1), list(range(0, span + 1, gap)))
    # ...and no span beyond it fits any budget.
    assert _budget_frame_lists(range(span + 2), [0, span + 1]) == []
    assert _budget_frame_lists(range(span + 2), list(range(0, span + 1, gap)) + [span + 1]) == []


def test_sighting_search_stops_at_max_span(monkeypatch):
    from cm_benchmark.generation import planner

    episode = {'steps': [{'step': i} for i in range(50)]}
    monkeypatch.setattr(
        planner, '_distinguishable_encoding_sighting', lambda ep, si, oid, **kw: si in (5, 30)
    )
    assert planner._last_distinguishable_sighting(episode, 'o', 40) == 30
    assert planner._last_distinguishable_sighting(episode, 'o', 30) == 5
    assert planner._last_distinguishable_sighting(episode, 'o', 30, max_span=20) is None
    assert planner._last_distinguishable_sighting(episode, 'o', 30, max_span=25) == 5


def _pose_episode(poses):
    """Episode whose step i has agent pose ``poses[i]`` (x, heading)."""
    return {
        'steps': [
            {'step': i, 'agent': {'position': [x, 0.9, 0.0], 'rotation': [0.0, h, 0.0]}}
            for i, (x, h) in enumerate(poses)
        ]
    }


def test_repeated_pose_frames_are_dropped_but_kept_steps_stay():
    from cm_benchmark.generation.planner import _drop_repeated_poses

    # 1 and 2 repeat 0 (failed moves); 4 repeats 3; 5 turns back toward 3's heading.
    ep = _pose_episode([(0, 0), (0, 0), (0, 0), (1, 0), (1, 0), (1, 90), (1, 0)])
    assert _drop_repeated_poses(ep, range(7)) == [0, 3, 5, 6]
    # A kept step replaces the frame it repeats.
    assert _drop_repeated_poses(ep, range(7), keep=[4]) == [0, 4, 5, 6]


def test_unsampled_pool_is_offered_only_at_budgets_that_hold_it_whole():
    lists = _budget_frame_lists(range(20), [0, 19], sample=False)
    assert lists == [(list(range(20)), [32, 64, 128])]
    assert _budget_frame_lists(range(140), [0, 139], sample=False) == []


def test_gap_rule_counts_pool_frames_not_steps():
    # Steps 1..9 were dropped as repeats: the jump 0 -> 10 is one pool frame.
    pool = [0, *range(10, 40)]
    for shown, _budgets in _budget_frame_lists(pool, [0, 39]):
        assert shown[0] == 0 and shown[-1] == 39


def test_spatial_working_memory_frames_are_never_sampled():
    from cm_benchmark.generation.planner import _frame_variants_for_fact

    ep = _pose_episode([(i, 0) for i in range(20)])
    for st in ep['steps']:
        st['image_path'] = f"img_{st['step']}.png"
    fact = PlannedFact(
        construct='spatial_working_memory',
        status='ok',
        query_step=19,
        encoding_step=0,
        queried_object_id='Box|1',
        answer_label='ahead of you',
        image_paths=[f'img_{i}.png' for i in range(20)],
        extra={'shown_frame_steps': list(range(20))},
    )
    variants = _frame_variants_for_fact(ep, fact)
    assert [v['budgets'] for v in variants] == [[32, 64, 128]]
    assert variants[0]['shown_frame_steps'] == list(range(20))
