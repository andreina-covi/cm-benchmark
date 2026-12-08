"""Spatial updating, pointing back to the start (template_mode homing)."""

import math

import pytest

from cm_benchmark.generation.geometry import ego_label_from_world_pose
from cm_benchmark.generation.planner import _plan_homing, heading_turn_events, _heading_rows


def _walk_episode(spec):
    """Physically consistent walk: 'R'/'L' turn 45 deg, 'M' moves 0.5 m ahead.

    Yaw 0 faces +z and yaw 90 faces +x (AI2-THOR), so a move adds
    (sin yaw, cos yaw) * 0.5.
    """
    yaw, x, z = 0.0, 0.0, 0.0
    poses = [(0, yaw, x, z)]
    for i, a in enumerate(spec, start=1):
        if a == 'R':
            yaw += 45.0
        elif a == 'L':
            yaw -= 45.0
        else:
            x += 0.5 * math.sin(math.radians(yaw))
            z += 0.5 * math.cos(math.radians(yaw))
        poses.append((i, yaw % 360.0, round(x, 6), round(z, 6)))
    steps = [
        {
            'step': si,
            'image_path': f'/img_{si}.png',
            'agent': {'position': [px, 0.9, pz], 'rotation': [0.0, y, 0.0]},
            'visible_objects': {},
            'non_visible_objects': {},
            'edges_egocentric': [],
        }
        for si, y, px, pz in poses
    ]
    return {
        'scene_id': 'house_test',
        'steps': steps,
        'agent_trajectory': [
            {'step': s['step'], **s['agent'], 'image_path': s['image_path']} for s in steps
        ],
        'agent_actions': [],
        'displacement_events': [],
        'object_catalog': {},
    }


# 2 m north, turn right 90, 2 m east, turn right 90, 2 m south: the start is 2 m
# to the right of the final pose.
SQUARE = 'MMMM' + 'RR' + 'MMMM' + 'RR' + 'MMMM'


@pytest.mark.near_cardinal
@pytest.mark.label_margin
def test_homing_gold_is_the_start_spot_from_the_final_pose():
    ep = _walk_episode(SQUARE)
    facts = _plan_homing(ep, 50)
    assert facts
    for f in facts:
        i, n = f.encoding_step, f.query_step
        start = ep['steps'][i]['agent']['position']
        end = ep['steps'][n]['agent']
        assert f.answer_label == ego_label_from_world_pose(end['position'], end['rotation'], start, ep)
        rows = _heading_rows(ep, i, n)
        assert len(heading_turn_events(rows)[2]) >= 2
        assert f.extra['displacement_m'] >= 1.0
        assert f.extra['template_mode'] == 'homing'
        assert f.extra['rotation_since_last_seen'] == f.extra['total_rotation_deg']
        assert f.queried_object_id is None
        assert f.answer_label in f.options_pool and len(set(f.options_pool)) == 4
        tags = {s.split('::')[0] for s in f.distractor_seeds}
        assert tags <= {'rotation_ignored', 'mirrored', 'straight_back'}
    # The full square: start is right of the final pose (facing -z, right is -x).
    full = ep['steps'][-1]['agent']
    assert ego_label_from_world_pose(full['position'], full['rotation'], [0.0, 0.9, 0.0], ep) == 'to your right'


@pytest.mark.near_cardinal
def test_homing_needs_two_turn_events_and_distance():
    # One turn only: never enough.
    assert _plan_homing(_walk_episode('MMMM' + 'RR' + 'MMMM'), 50) == []
    # Two turns but the start is within 1 m of the end.
    assert _plan_homing(_walk_episode('M' + 'RR' + 'M' + 'RR' + 'M'), 50) == []


@pytest.mark.near_cardinal
@pytest.mark.label_margin
@pytest.mark.frame_fraction_floor
def test_homing_items_carry_question_tier_and_no_direction_words():
    from cm_benchmark.generation.pipeline import generate_items_for_episode

    items = generate_items_for_episode(
        _walk_episode(SQUARE), constructs=['spatial_updating'], max_per_construct=20
    )
    homing = [
        it for it in items
        if it.get('status') == 'ok' and (it.get('context') or {}).get('template_mode') == 'homing'
    ]
    assert homing
    for it in homing:
        q = it['question']
        assert 'Where is the spot where you stood in frame ' in q
        assert 'relative to you in the last frame (frame ' in q
        for word in ('left', 'right', 'behind', 'ahead', 'turn', 'walk'):
            assert word not in q.lower()
        assert it['difficulty_tier'] in ('easy', 'medium', 'hard')
        assert it['context']['n_frames_shown'] == len(it['image_paths'])
