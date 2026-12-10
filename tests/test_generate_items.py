"""Tests for taxonomy Q&A item generation."""

from copy import deepcopy
from pathlib import Path

import pytest

from cm_benchmark.generator.ai2thor_nav_generator import Ai2ThorNavGenerator
from cm_benchmark.generation.constructs import object_type_from_id, select_template
from cm_benchmark.generation.pipeline import generate_items_for_episode
from cm_benchmark.generation.planner import plan_episode
from cm_benchmark.generation.templates import _core_question, build_verbose_preamble

FIXTURES = Path(__file__).parent / 'fixtures'
NAV_CSV = FIXTURES / 'navigation_tiny.csv'
OBJ_CSV = FIXTURES / 'objects_tiny.csv'
EPISODE_DIR = FIXTURES / 'episode_tiny'


@pytest.fixture
def tiny_episode(tmp_path):
    gen = Ai2ThorNavGenerator(
        path_navigation=str(NAV_CSV),
        path_objects=str(OBJ_CSV),
        output_path=str(tmp_path),
        output_filename='episode.json',
    )
    return gen.collect_episode_data(extra_data={'scene': 'TinyScene'})


@pytest.fixture
def folder_episode(tmp_path):
    gen = Ai2ThorNavGenerator(
        csv_path_folder=str(EPISODE_DIR),
        output_path=str(tmp_path),
        output_filename='folder_episode.json',
    )
    return gen.collect_episode_data(extra_data={'scene': 'ignore'})


_CORNER_LANDMARKS = ('Armchair', 'Sofa', 'Dresser', 'Bed')


def _free_action(facts):
    """Class-4 landmark-pair facts (free-action diagnostic subset)."""
    return [
        f for f in facts
        if f.status == 'ok' and (f.extra or {}).get('diagnostic_subset') == 'free_action'
    ]


def _route_mc(facts):
    """Class-4 multiple-choice facts."""
    return [
        f for f in facts
        if f.status == 'ok' and (f.extra or {}).get('answer_format') == 'route_mc'
    ]


def _corridor_episode(cells, grid: float = 0.25, scene_id: str = 'corridor') -> dict:
    """Synthetic episode whose navigable space is a corridor along ``cells``.

    The agent walks the cells in order; a Fridge sits at the first cell and a
    Toilet at the last, both distinguishable at the near end of the walk. Each
    corner holds a distinct landmark, in view while the agent turns there, so
    multiple-choice class-4 routes can name their turns.
    """

    def ego(target):
        return {
            'source': 'agent',
            'target': target,
            'distance_metric': 1.0,
            'distance_label': 'near',
            'visible': True,
            'angle_relation': ['', '', 'front'],
            'inferred': False,
        }

    def detection(category, position):
        return {
            'category': category,
            'position': position,
            'bbox': [100, 60, 220, 190],
            'bbox_area': 15600.0,
            'min_side': 120.0,
            'visible_pixels': 12000.0,
            'occupancy_ratio': 0.6,
            'obj_distance': 1.0,
            'local_point': [160, 125],
        }

    cells = [(round(x, 3), round(z, 3)) for x, z in cells]
    open_cells = set()
    for x, z in cells:
        for dx in (-grid, 0.0, grid):
            for dz in (-grid, 0.0, grid):
                open_cells.add((round(x + dx, 3), round(z + dz, 3)))
    nodes = [
        {'node_id': f'n{i}', 'x': x, 'y': 1.0, 'z': z}
        for i, (x, z) in enumerate(sorted(open_cells))
    ]
    nav_graph = {
        'snapshots': {
            'episode_start': {
                'params': {
                    'grid_size': grid,
                    'agent_move_m': grid,
                    'agent_rotation_deg': 45.0,
                    'edge_connectivity': '8',
                },
                'nodes': nodes,
                'edges': [],
            }
        }
    }
    poses, action_rows = [], []
    corner_of_pose: dict[int, tuple[str, tuple]] = {}  # pose index -> (type, xz)
    n_corners = 0
    yaw = 0.0
    rot = 45.0
    x0, z0 = cells[0]
    poses.append({'position': [x0, 1.0, z0], 'rotation': [0.0, yaw, 0.0]})
    action_rows.append({'step': 0, 'action': 'move_ahead', 'action_success': True, 'degrees': rot})
    step = 1
    for i in range(1, len(cells)):
        px, pz = cells[i - 1]
        x, z = cells[i]
        if z > pz:
            desired = 0.0
        elif z < pz:
            desired = 180.0
        elif x > px:
            desired = 90.0
        else:
            desired = 270.0
        dyaw = (desired - yaw + 180.0) % 360.0 - 180.0
        nrot = int(round(abs(dyaw) / rot))
        token = 'rotate_right' if dyaw > 0 else 'rotate_left'
        if nrot and i > 1 and n_corners < len(_CORNER_LANDMARKS):
            corner = (_CORNER_LANDMARKS[n_corners], (px, pz))
            n_corners += 1
            for k in range(len(poses) - 1, len(poses) + nrot + 1):
                corner_of_pose[k] = corner
        for _ in range(nrot):
            yaw = (yaw + rot) % 360.0 if token == 'rotate_right' else (yaw - rot) % 360.0
            poses.append({'position': [px, 1.0, pz], 'rotation': [0.0, yaw, 0.0]})
            action_rows.append({'step': step, 'action': token, 'action_success': True, 'degrees': rot})
            step += 1
        poses.append({'position': [x, 1.0, z], 'rotation': [0.0, yaw, 0.0]})
        action_rows.append({'step': step, 'action': 'move_ahead', 'action_success': True, 'degrees': rot})
        step += 1
    trajectory, steps = [], []
    n = len(poses)
    for i, pose in enumerate(poses):
        trajectory.append({'step': i, 'image_path': f'/img_{i}.png', **pose})
        visible, ego_edges = {}, []
        if i <= 1:
            first = cells[0]
            visible['Fridge|1'] = detection('Fridge', [first[0], 1.0, first[1]])
            ego_edges.append(ego('Fridge|1'))
        if i >= n - 2:
            last = cells[-1]
            visible['Toilet|1'] = detection('Toilet', [last[0], 1.0, last[1]])
            ego_edges.append(ego('Toilet|1'))
        if i in corner_of_pose:
            cat, (cx, cz) = corner_of_pose[i]
            visible[f'{cat}|1'] = detection(cat, [cx, 1.0, cz])
            ego_edges.append(ego(f'{cat}|1'))
        act = action_rows[i]
        steps.append(
            {
                'step': i,
                'image_path': f'/img_{i}.png',
                'action': act['action'],
                'degrees': act['degrees'],
                'agent': pose,
                'visible_objects': visible,
                'non_visible_objects': {},
                'edges_egocentric': ego_edges,
                'edges_allocentric': [],
                'edges_object_frame': [],
                'edges_inferred': [],
            }
        )
    catalog = {}
    for cat, (cx, cz) in set(corner_of_pose.values()):
        catalog[f'{cat}|1'] = {
            'category': cat,
            'position': [cx, 1.0, cz],
            'aabb_min': [cx - 0.2, 0.0, cz - 0.2],
            'aabb_max': [cx + 0.2, 1.0, cz + 0.2],
            'pickupable': False,
            'moveable': False,
        }
    return {
        'episode_id': scene_id,
        'scene_id': scene_id,
        'environment': 'ai2thor',
        'episode_meta': {
            'camera': {'width': 396, 'height': 224, 'fov_vertical_deg': 59},
            'agent': {'rotation_deg': 45, 'movement_constant': grid},
        },
        **({'object_catalog': catalog} if catalog else {}),
        'nav_graph': nav_graph,
        'agent_trajectory': trajectory,
        'steps': steps,
        'agent_actions': action_rows,
    }


@pytest.fixture
def u_corridor_episode():
    """U-shaped corridor (+Z 12 cells, +X 6, -Z 12): two real corners, big detour.

    The collected episodes on hand are single straight rooms, which legitimately
    produce no route item; this scene exercises the path that does.
    """
    g = 0.25
    cells = (
        [(0.0, k * g) for k in range(13)]
        + [(k * g, 12 * g) for k in range(1, 7)]
        + [(6 * g, (12 - k) * g) for k in range(1, 13)]
    )
    return _corridor_episode(cells, grid=g, scene_id='u_corridor')


def _two_room_episode() -> dict:
    """Two rooms joined by one open door; the agent only ever walks room A.

    Room B is sighted through the doorway, so every A-B pair is never-walked but
    viewed — the survey_based_route_planning setup.
    """
    g = 0.25

    def frange(a, b):
        out, x = [], a
        while x <= b + 1e-9:
            out.append(round(x, 3))
            x += g
        return out

    def ego(target):
        return {
            'source': 'agent',
            'target': target,
            'distance_metric': 2.0,
            'distance_label': 'near',
            'visible': True,
            'angle_relation': ['', '', 'front'],
            'inferred': False,
        }

    def detection(category, position):
        return {
            'category': category,
            'position': position,
            'bbox': [100, 60, 220, 190],
            'bbox_area': 15600.0,
            'min_side': 120.0,
            'visible_pixels': 12000.0,
            'occupancy_ratio': 0.6,
            'obj_distance': 2.0,
            'local_point': [160, 125],
        }

    cells = set()
    for x in frange(0.0, 2.0):
        for z in frange(0.0, 3.0):
            cells.add((x, z))
    for z in frange(1.25, 1.75):
        cells.add((2.25, z))
    for x in frange(2.5, 4.5):
        for z in frange(0.0, 3.0):
            cells.add((x, z))
    nodes = [
        {'node_id': f'n{i}', 'x': x, 'y': 1.0, 'z': z}
        for i, (x, z) in enumerate(sorted(cells))
    ]
    nav_graph = {
        'snapshots': {
            'episode_start': {
                'params': {
                    'grid_size': g,
                    'agent_move_m': g,
                    'agent_rotation_deg': 45.0,
                    'edge_connectivity': '8',
                },
                'nodes': nodes,
                'edges': [],
            }
        }
    }
    landmarks = {
        'Fridge|1': ('Fridge', 'roomA', [0.0, 1.0, 0.0]),
        'CounterTop|1': ('CounterTop', 'roomA', [0.0, 1.0, 3.0]),
        'Toilet|1': ('Toilet', 'roomB', [4.5, 1.0, 0.0]),
        'Bed|1': ('Bed', 'roomB', [4.5, 1.0, 3.0]),
        'Sofa|1': ('Sofa', 'roomB', [3.0, 1.0, 1.5]),
    }
    walk = [(0.0, z) for z in frange(0.0, 3.0)]
    walk += [(x, 3.0) for x in frange(0.25, 2.0)]
    walk += [(2.0, z) for z in reversed(frange(1.5, 2.75))]
    door_step = len(walk) - 1
    # Toilet is sighted over more frames, so it sorts first by salience even
    # though its pair is the easiest. That makes `ids` enumeration order and
    # difficulty order disagree, which is what the ranking test needs.
    shown_at = {
        'Fridge|1': {8, 9},
        'CounterTop|1': {16, 17, door_step - 1, door_step},
        'Toilet|1': set(range(door_step - 5, door_step + 1)),
        'Bed|1': {door_step - 1, door_step},
        'Sofa|1': {door_step - 1, door_step},
    }
    trajectory, steps = [], []
    yaw = 0.0
    for i, (x, z) in enumerate(walk):
        if i > 0:
            px, pz = walk[i - 1]
            yaw = 0.0 if z > pz else (180.0 if z < pz else (90.0 if x > px else 270.0))
        pose = {'position': [x, 1.0, z], 'rotation': [0.0, yaw, 0.0]}
        trajectory.append({'step': i, 'image_path': f'/img_{i}.png', **pose})
        visible, ego_edges = {}, []
        for oid, frames in shown_at.items():
            if i in frames:
                category, _region, position = landmarks[oid]
                visible[oid] = detection(category, position)
                ego_edges.append(ego(oid))
        steps.append(
            {
                'step': i,
                'image_path': f'/img_{i}.png',
                'action': 'move_ahead',
                'degrees': 45,
                'agent': pose,
                'visible_objects': visible,
                'non_visible_objects': {},
                'edges_egocentric': ego_edges,
                'edges_allocentric': [],
                'edges_object_frame': [],
                'edges_inferred': [],
            }
        )
    layout = {
        'landmarks': [
            {
                'landmark_id': oid,
                'obj-type': category,
                'region_id': region,
                'position': {'x': pos[0], 'y': pos[1], 'z': pos[2]},
            }
            for oid, (category, region, pos) in landmarks.items()
        ],
        'passages': [
            {
                'passage_id': 'door|1',
                'passage_type': 'door',
                'from_region': 'roomA',
                'to_region': 'roomB',
                'position': {'x': 2.25, 'y': 1.0, 'z': 1.5},
            }
        ],
    }
    return {
        'episode_id': 'two_room',
        'scene_id': 'two_room',
        'environment': 'ai2thor',
        'episode_meta': {
            'camera': {'width': 396, 'height': 224, 'fov_vertical_deg': 59},
            'agent': {'rotation_deg': 45, 'movement_constant': g},
        },
        'nav_graph': nav_graph,
        'agent_trajectory': trajectory,
        'steps': steps,
        'world_layout': layout,
        'passage_state': [
            {
                'passage_id': 'door|1',
                'is_open': True,
                'timestep': door_step,
                'from_region': 'roomA',
                'to_region': 'roomB',
            }
        ],
        'agent_actions': [
            {'step': i, 'action': 'move_ahead', 'degrees': 45} for i in range(len(walk))
        ],
    }


@pytest.fixture
def stub_route_mc(monkeypatch):
    """Survey-gate tests: skip the landmark-and-turn options.

    The two-room BFS references turn away from any landmark, so the real
    builder rejects them; these tests check the survey gates, ranking and
    frames. ``tests/test_route_mc.py`` and the U-corridor route test cover it.
    """
    import cm_benchmark.generation.planner as planner_mod

    def fake(episode, graph, ref, variants, *, source_id, goal_id, key):
        texts = [f'route {c} ({key})' for c in 'ABCD']
        return {
            'answer_label': texts[0],
            'options_pool': texts,
            'distractor_seeds': [f'mirrored_turn::{t}' for t in texts[1:]],
            'frame_variants': variants,
            'route_steps': {'start_turn': 'straight', 'turns': ['left'],
                            'landmark_ids': [None], 'landmark_names': [None], 'landmark_gaps_m': [None],
                            'named_turns': 0, 'total_turns': 1},
            'route_options_key': key,
            'turn_landmark_ids': [],
            'n_route_steps': 2,
            'consensus_heuristic_agrees': None,
        }

    monkeypatch.setattr(planner_mod, '_class4_route_mc', fake)


@pytest.fixture
def two_room_episode():
    return _two_room_episode()


@pytest.fixture
def straight_corridor_episode():
    """Single straight run: no detour and no turns, so route must stay unsupported."""
    g = 0.25
    return _corridor_episode(
        [(0.0, k * g) for k in range(25)], grid=g, scene_id='straight_corridor'
    )


@pytest.fixture
def delayed_episode(tiny_episode):
    """Tiny episode extended so SWM/SU exercise multi-step delay with translation."""
    episode = deepcopy(tiny_episode)
    # Keep Cup well inside one sector after the agent walks +X: the default
    # 0.1 m box at z=0.8 straddles ahead/left at the query pose under the
    # AABB-corner refuse gate.
    cup = (episode.get('object_catalog') or {}).get('Cup|1')
    if isinstance(cup, dict):
        cup['size'] = (0.02, 0.02, 0.02)
        cup['position'] = (0.0, 1.0, 1.5)
        cup['bbox_center'] = (0.0, 1.0, 1.5)
    for step in episode.get('steps') or []:
        for bag in ('visible_objects', 'non_visible_objects'):
            odata = (step.get(bag) or {}).get('Cup|1')
            if isinstance(odata, dict):
                odata['position'] = (0.0, 1.0, 1.5)
                odata['bbox_center'] = (0.0, 1.0, 1.5)
                odata['size'] = (0.02, 0.02, 0.02)
    # Ensure every step has a distinct floor position (tiny starts rotate-only).
    for i, pose in enumerate(episode.get('agent_trajectory') or []):
        new_pos = (0.25 * i, 1.0, 0.0)
        pose['position'] = new_pos
        step = next(
            (s for s in episode['steps'] if int(s['step']) == int(pose['step'])),
            None,
        )
        if step is not None:
            step.setdefault('agent', {})['position'] = new_pos
            step['agent']['rotation'] = pose.get('rotation')

    last_pos = list(episode['agent_trajectory'][-1]['position'])
    base = int(episode['steps'][-1]['step'])
    for i, step_idx in enumerate((base + 1, base + 2), start=1):
        step = deepcopy(episode['steps'][-1])
        step['step'] = step_idx
        step['image_path'] = f'/img_{step_idx}.png'
        step['action'] = 'MoveAhead'
        new_pos = (float(last_pos[0]) + 0.25 * i, float(last_pos[1]), float(last_pos[2]))
        step['agent'] = {
            **(step.get('agent') or {}),
            'position': new_pos,
            'rotation': (step.get('agent') or {}).get('rotation')
            or episode['agent_trajectory'][-1]['rotation'],
        }
        episode['steps'].append(step)

        pose = deepcopy(episode['agent_trajectory'][-1])
        pose.update(step=step_idx, image_path=step['image_path'], position=new_pos)
        episode['agent_trajectory'].append(pose)
        episode['agent_actions'].append(
            {'step': step_idx, 'action': 'MoveAhead', 'degrees': None}
        )
    return episode


def test_egocentric_item_has_answer_source(tiny_episode):
    items = generate_items_for_episode(
        tiny_episode,
        constructs=['egocentric_encoding'],
        max_per_construct=1,
        styles=('concise',),
    )
    assert items
    item = items[0]
    assert item['status'] == 'ok'
    assert item['construct'] == 'egocentric_encoding'
    assert item['answer'] in item['options']
    assert item['answer_source']
    assert 'equal-wedge' in item['answer_source'][0]
    from cm_benchmark.generation.geometry import ego_label_from_world_pose, agent_pose_at_step

    step_idx = item['query_step']
    oid = item['queried_object_id']
    ag_pos, ag_rot = agent_pose_at_step(tiny_episode, step_idx)
    obj_pos = tiny_episode['steps'][step_idx]['visible_objects'][oid]['position']
    assert item['options'][item['answer']] == ego_label_from_world_pose(
        ag_pos,
        ag_rot,
        obj_pos,
        tiny_episode,
        ahead_half_width=20.0,
    )


def test_concise_verbose_pair_share_answer(tiny_episode):
    items = generate_items_for_episode(
        tiny_episode,
        constructs=['egocentric_encoding'],
        max_per_construct=1,
        styles=('concise', 'verbose'),
    )
    assert len(items) == 2
    a, b = items
    assert {a['question_style'], b['question_style']} == {'concise', 'verbose'}
    assert a['answer'] == b['answer']
    assert a['answer_source'] == b['answer_source']
    assert a['paired_item_id'] == b['item_id'] or b['paired_item_id'] == a['item_id']
    verbose = a if a['question_style'] == 'verbose' else b
    answer_text = verbose['options'][verbose['answer']]
    assert answer_text.lower() not in verbose['question'].lower()
    assert len(verbose['question']) > len(
        (a if a['question_style'] == 'concise' else b)['question']
    )


def test_invisible_displacement_swap_mode(folder_episode):
    facts = plan_episode(
        folder_episode, constructs=['invisible_displacement'], max_per_construct=4
    )
    swap = [
        f
        for f in facts
        if f.status == 'ok' and (f.extra or {}).get('template_mode') == 'swap'
    ]
    assert swap, f'expected swap facts, got {[f.reason for f in facts if f.status != "ok"]}'

    items = generate_items_for_episode(
        folder_episode,
        constructs=['invisible_displacement'],
        max_per_construct=4,
        styles=('concise',),
    )
    swap_items = [
        i
        for i in items
        if i.get('status') == 'ok'
        and (
            'used to be' in i['question']
            or 'previous location' in i['question']
        )
    ]
    assert swap_items
    for item in swap_items:
        assert item['frame_of_reference'] == 'egocentric'
        assert item.get('displacement_event', {}).get('moved_via') == 'swap'
        assert 'moved it onto' not in item['question']
        assert any(
            pid in (item.get('displacement_event') or {}).get('swap_partner_id', '')
            for pid in ('Cup|1', 'Plate|1')
        )


def test_invisible_displacement_dual_modes(folder_episode):
    facts = plan_episode(
        folder_episode, constructs=['invisible_displacement'], max_per_construct=4
    )
    assert facts
    ok = [f for f in facts if f.status == 'ok']
    assert ok, f'expected ok ID facts, got {[f.reason for f in facts]}'
    modes = {(f.extra or {}).get('template_mode') for f in ok}
    assert modes <= {'recall_direction', 'swap'}
    assert 'recall_direction' in modes or 'swap' in modes

    items = generate_items_for_episode(
        folder_episode,
        constructs=['invisible_displacement'],
        max_per_construct=4,
        styles=('concise',),
    )
    ok_items = [i for i in items if i.get('status') == 'ok']
    assert ok_items
    for item in ok_items:
        assert item.get('displacement_event')
        assert item['encoding_step'] is not None
        assert item['query_step'] is not None
        assert item['frame_of_reference'] == 'egocentric'
        labels = list(item['options'].values())
        assert len(labels) == len(set(labels))
        assert any('you' in lab for lab in labels)
        # Destination cue required: landmark name or partner object
        q = item['question']
        assert 'moved it onto' in q or 'moved to' in q or 'used to be' in q or 'previous location' in q
        assert not (
            q.strip().endswith('now?')
            and 'moved' not in q
            and 'previous location' not in q
        )


def test_invisible_displacement_replaces_duplicate_ego_labels(folder_episode):
    """A distractor that matches the answer label is replaced, not a dropped item."""
    from cm_benchmark.generation.constructs import EGO_DIRECTION_OPTIONS

    episode = folder_episode
    # Force all candidate positions identical → every distractor shares the answer label.
    for row in episode.get('displacement_candidates') or []:
        row['candidate_position'] = (0.2, 1.0, 0.5)
    for ev in episode.get('displacement_events') or []:
        ev['from_position'] = (0.2, 1.0, 0.5)
        ev['to_position'] = (0.2, 1.0, 0.5)
    facts = plan_episode(
        episode, constructs=['invisible_displacement'], max_per_construct=4
    )
    ok = [f for f in facts if f.status == 'ok']
    assert ok, [f.reason for f in facts]
    for fact in ok:
        labels = fact.options_pool or []
        assert fact.answer_label in EGO_DIRECTION_OPTIONS
        assert labels.count(fact.answer_label) == 1
        assert len(labels) == len(set(labels))
        assert len(labels) == 4


def test_invisible_displacement_skips_colliding_distractors(folder_episode):
    """Answer-colliding distractors are replaced; the option list stays unique."""
    facts = plan_episode(
        folder_episode, constructs=['invisible_displacement'], max_per_construct=4
    )
    ok = [f for f in facts if f.status == 'ok']
    assert ok
    for fact in ok:
        labels = fact.options_pool or []
        assert len(labels) == len(set(labels))
        assert len(labels) == 4
        assert fact.answer_label in labels
        assert (fact.extra or {}).get('template_mode') in ('recall_direction', 'swap')


def test_rotate_only_window_is_filtered(folder_episode):
    """No floor-plane translation → SWM/ID rejected; SU also needs net pose change."""
    from cm_benchmark.generation.planner import _has_real_move_between

    episode = folder_episode
    # Collapse all agent poses to one place and freeze heading (no net pose change).
    fixed = (0.0, 1.0, 0.0)
    fixed_rot = [0.0, 0.0, 0.0]
    for step in episode.get('steps') or []:
        agent = step.setdefault('agent', {})
        agent['position'] = fixed
        agent['rotation'] = list(fixed_rot)
    for pose in episode.get('agent_trajectory') or []:
        pose['position'] = fixed
        pose['rotation'] = list(fixed_rot)

    assert not _has_real_move_between(episode, 0, 2)

    for construct in (
        'spatial_working_memory',
        'spatial_updating',
        'invisible_displacement',
    ):
        facts = plan_episode(episode, constructs=[construct], max_per_construct=4)
        assert not any(f.status == 'ok' for f in facts), construct


def test_images_between_keeps_stationary_intermediates(folder_episode):
    from cm_benchmark.generation.planner import _images_between

    episode = folder_episode
    # step 0 and 1 same position, step 2 translated (fixture)
    paths = _images_between(episode, 0, 2)
    assert [Path(p).name for p in paths] == ['img_0.png', 'img_1.png', 'img_2.png']


def test_perspective_taking_abc_landmarks(folder_episode):
    """Perspective taking uses relational A→B heading — no intrinsic front required."""
    facts = plan_episode(
        folder_episode, constructs=['perspective_taking'], max_per_construct=1
    )
    assert facts
    if facts[0].status == 'unsupported':
        reason = facts[0].reason or ''
        assert 'landmark' in reason or 'ABC' in reason or 'triple' in reason
        return
    fact = facts[0]
    assert fact.extra.get('A') and fact.extra.get('B') and fact.extra.get('C')
    assert fact.answer_label in {
        'ahead of you',
        'to your right',
        'behind you',
        'to your left',
    }
    q = _core_question(fact).lower()
    assert 'imagine standing' in q
    assert 'facing' in q


def test_perspective_taking_tiny_may_be_ok_or_unsupported(tiny_episode):
    items = generate_items_for_episode(
        tiny_episode,
        constructs=['perspective_taking'],
        styles=('concise',),
    )
    assert len(items) == 1
    assert items[0]['status'] in ('ok', 'unsupported')
    if items[0]['status'] == 'ok':
        assert 'Imagine standing' in items[0]['question']


def test_allocentric_encoding_unsupported_without_facing(tiny_episode):
    items = generate_items_for_episode(
        tiny_episode,
        constructs=['allocentric_encoding'],
        styles=('concise',),
    )
    assert len(items) == 1
    assert items[0]['status'] == 'unsupported'
    assert 'facing' in items[0]['distractor_rationale'].get('reason', '')


def test_swm_encoding_uses_last_distinguishable_not_weak_last_seen():
    """EE in_sequence (former SWM relation) encode walks back past a weak FOV scrape."""
    from cm_benchmark.generation.planner import (
        _last_distinguishable_sighting,
        _plan_ee_in_sequence,
    )

    def _vis(area, side, pix, pos=(0.0, 1.0, 1.0)):
        return {
            'category': 'CounterTop',
            'position': list(pos),
            'bbox_area': area,
            'min_side': side,
            'visible_pixels': pix,
        }

    # step 0: clear sighting; step 2: weak scrape still in visible_objects;
    # step 4: object only in non_visible with last_seen=2
    episode = {
        'steps': [
            {
                'step': 0,
                'image_path': '/img_0.png',
                'agent': {'position': [0, 1, 0], 'rotation': [0, 0, 0]},
                'visible_objects': {'CounterTop|1': _vis(2000, 40, 500)},
                'non_visible_objects': {},
                'edges_egocentric': [
                    {
                        'source': 'agent',
                        'target': 'CounterTop|1',
                        'angle_relation': ['', '', 'front'],
                    }
                ],
            },
            {
                'step': 1,
                'image_path': '/img_1.png',
                'agent': {'position': [0.5, 1, 0], 'rotation': [0, 0, 0]},
                'visible_objects': {},
                'non_visible_objects': {
                    'CounterTop|1': {
                        'category': 'CounterTop',
                        'last_seen_step': 0,
                        'position': [0.0, 1.0, 1.0],
                    }
                },
                'edges_egocentric': [],
            },
            {
                'step': 2,
                'image_path': '/img_2.png',
                'agent': {'position': [1.0, 1, 0], 'rotation': [0, 0, 0]},
                # Weak scrape: in FOV list but fails QUERY_FOV gates
                'visible_objects': {'CounterTop|1': _vis(50, 5, 20)},
                'non_visible_objects': {},
                'edges_egocentric': [
                    {
                        'source': 'agent',
                        'target': 'CounterTop|1',
                        'angle_relation': ['right', '', ''],
                    }
                ],
            },
            {
                'step': 3,
                'image_path': '/img_3.png',
                'agent': {'position': [1.5, 1, 0], 'rotation': [0, 0, 0]},
                'visible_objects': {},
                'non_visible_objects': {
                    'CounterTop|1': {
                        'category': 'CounterTop',
                        'last_seen_step': 2,
                        'position': [0.0, 1.0, 1.0],
                    }
                },
                'edges_egocentric': [],
            },
            {
                'step': 4,
                'image_path': '/img_4.png',
                'agent': {'position': [2.0, 1, 0], 'rotation': [0, 0, 0]},
                'visible_objects': {},
                'non_visible_objects': {
                    'CounterTop|1': {
                        'category': 'CounterTop',
                        'last_seen_step': 2,
                        'position': [0.0, 1.0, 1.0],
                    }
                },
                'edges_egocentric': [],
            },
        ],
        'agent_trajectory': [
            {'step': i, 'position': [0.5 * i, 1, 0], 'rotation': [0, 0, 0], 'image_path': f'/img_{i}.png'}
            for i in range(5)
        ],
        'agent_actions': [
            {'step': i, 'action': 'MoveAhead', 'degrees': None} for i in range(1, 5)
        ],
        'displacement_events': [],
    }

    assert _last_distinguishable_sighting(episode, 'CounterTop|1', 4) == 0
    facts = _plan_ee_in_sequence(episode, max_items=5, min_delay=2)
    ok = [f for f in facts if f.status == 'ok' and f.queried_object_id == 'CounterTop|1']
    assert ok, 'expected EE in_sequence fact using clear encode, not weak last_seen=2'
    assert all(f.encoding_step == 0 for f in ok)
    assert all(f.encoding_step != 2 for f in ok)
    assert any(f.query_step >= 3 for f in ok)


def test_id_encode_requires_distinguishable_rejects_track_only():
    """Track FOV without visible distinguishable metrics must not encode ID."""
    from cm_benchmark.generation.planner import (
        _ID_ENCODE_FOV,
        _last_distinguishable_sighting,
        plan_invisible_displacement,
    )

    counter = {
        'category': 'CounterTop',
        'position': [2.0, 0.9, 1.0],
        'bbox_area': 5000.0,
        'min_side': 60.0,
        'visible_pixels': 4000.0,
    }
    episode = {
        'steps': [
            {
                'step': 0,
                'image_path': '/img_0.png',
                'agent': {'position': [0, 1, 0], 'rotation': [0, 0, 0]},
                'visible_objects': {},
                'edges_egocentric': [],
            },
            {
                'step': 1,
                'image_path': '/img_1.png',
                'agent': {'position': [1, 1, 0], 'rotation': [0, 0, 0]},
                'visible_objects': {'CounterTop|1': counter},
                'edges_egocentric': [
                    {
                        'source': 'agent',
                        'target': 'CounterTop|1',
                        'angle_relation': ['', '', 'front'],
                    }
                ],
            },
            {
                'step': 2,
                'image_path': '/img_2.png',
                'agent': {'position': [2, 1, 0], 'rotation': [0, 90, 0]},
                'visible_objects': {'CounterTop|1': counter},
                'edges_egocentric': [
                    {
                        'source': 'agent',
                        'target': 'CounterTop|1',
                        'angle_relation': ['right', '', ''],
                    }
                ],
            },
        ],
        'agent_trajectory': [
            {'step': 0, 'position': [0, 1, 0], 'rotation': [0, 0, 0], 'image_path': '/img_0.png'},
            {'step': 1, 'position': [1, 1, 0], 'rotation': [0, 0, 0], 'image_path': '/img_1.png'},
            {'step': 2, 'position': [2, 1, 0], 'rotation': [0, 90, 0], 'image_path': '/img_2.png'},
        ],
        'object_state_track': {
            'Cup|1': {
                'category': 'Cup',
                'entries': [
                    {
                        'step': 0,
                        'position': [0.5, 0.9, 0.5],
                        'visible': True,
                        'in_camera_fov': True,
                    },
                    {
                        'step': 2,
                        'position': [3.0, 0.9, 0.5],
                        'visible': False,
                        'in_camera_fov': False,
                    },
                ],
            }
        },
        'displacement_events': [
            {
                'event_id': 'disp_0',
                'obj_id': 'Cup|1',
                'hidden_during': True,
                'at_timestep': 2,
                'from_position': [0.5, 0.9, 0.5],
                'to_position': [3.0, 0.9, 0.5],
                'from_receptacle': 'Table|1',
                'to_receptacle': 'CounterTop|1',
                'moved_via': 'place',
            }
        ],
        'displacement_candidates': [
            {
                'event_id': 'disp_0',
                'obj_id': 'Cup|1',
                'candidate_role': 'chosen',
                'candidate_position': [3.0, 0.9, 0.5],
                'candidate_receptacle': 'CounterTop|1',
            },
            {
                'event_id': 'disp_0',
                'obj_id': 'Cup|1',
                'candidate_role': 'original_location',
                'candidate_position': [0.5, 0.9, 0.5],
                'candidate_receptacle': 'Table|1',
            },
        ],
    }
    assert _last_distinguishable_sighting(episode, 'Cup|1', 2, **_ID_ENCODE_FOV) is None
    facts = plan_invisible_displacement(episode, max_items=2)
    assert not any(f.status == 'ok' for f in facts)


def test_id_encode_soft_distinguishable_and_pads_to_four_options():
    """Soft-FOV distinguishable encode + invisible query; options padded to 4."""
    from cm_benchmark.generation.planner import (
        _pad_id_ego_options,
        plan_invisible_displacement,
    )

    cup = {
        'category': 'Cup',
        'position': [0.5, 0.9, 0.5],
        'bbox_area': 200.0,
        'min_side': 12.0,
        'visible_pixels': 80.0,
        'mark_xy': [20, 20],
    }
    counter = {
        'category': 'CounterTop',
        'position': [2.0, 0.9, 1.0],
        'bbox_area': 5000.0,
        'min_side': 60.0,
        'visible_pixels': 4000.0,
        'mark_xy': [80, 40],
    }
    dest = [0.0, 0.9, -3.0]
    episode = {
        'camera': {'width': 396, 'height': 224, 'fov_vertical_deg': 59},
        'episode_meta': {'fov_stride': 1, 'camera': {'width': 396, 'height': 224, 'fov_v': 59}},
        'object_catalog': {
            'Cup|1': {'category': 'Cup'},
            'CounterTop|1': {'category': 'CounterTop'},
        },
        'steps': [
            {
                'step': 0,
                'image_path': '/img_0.png',
                'agent': {'position': [0, 1, 0], 'rotation': [0, 0, 0]},
                'visible_objects': {'Cup|1': cup, 'CounterTop|1': counter},
                'edges_egocentric': [
                    {
                        'source': 'agent',
                        'target': 'Cup|1',
                        'angle_relation': ['', '', 'front'],
                    },
                    {
                        'source': 'agent',
                        'target': 'CounterTop|1',
                        'angle_relation': ['', '', 'front'],
                    },
                ],
            },
            {
                'step': 1,
                'image_path': '/img_1.png',
                'agent': {'position': [0, 1, 3], 'rotation': [0, 0, 0]},
                'visible_objects': {},
                'edges_egocentric': [],
            },
            {
                'step': 2,
                'image_path': '/img_2.png',
                'agent': {'position': [0, 1, 4], 'rotation': [0, 0, 0]},
                'visible_objects': {},
                'edges_egocentric': [],
            },
        ],
        'agent_trajectory': [
            {'step': 0, 'position': [0, 1, 0], 'rotation': [0, 0, 0], 'image_path': '/img_0.png'},
            {'step': 1, 'position': [0, 1, 3], 'rotation': [0, 0, 0], 'image_path': '/img_1.png'},
            {'step': 2, 'position': [0, 1, 4], 'rotation': [0, 0, 0], 'image_path': '/img_2.png'},
        ],
        'agent_actions': [
            {'step': 0, 'action': 'Pass', 'degrees': None},
            {'step': 1, 'action': 'MoveAhead', 'degrees': None},
            {'step': 2, 'action': 'MoveAhead', 'degrees': None},
        ],
        'object_state_track': {
            'Cup|1': {
                'category': 'Cup',
                'entries': [
                    {
                        'step': 0,
                        'position': [0.5, 0.9, 0.5],
                        'visible': True,
                        'in_camera_fov': True,
                    },
                    {
                        'step': 1,
                        'position': [0.5, 0.9, 0.5],
                        'visible': False,
                        'in_camera_fov': False,
                    },
                    {
                        'step': 2,
                        'position': [0.5, 0.9, 0.5],
                        'visible': False,
                        'in_camera_fov': False,
                    },
                ],
            }
        },
        'displacement_events': [
            {
                'event_id': 'disp_0',
                'obj_id': 'Cup|1',
                'hidden_during': True,
                'at_timestep': 2,
                'from_position': [0.5, 0.9, 0.5],
                'to_position': dest,
                'from_receptacle': 'Table|1',
                'to_receptacle': 'CounterTop|1',
                'moved_via': 'place',
            }
        ],
        'displacement_candidates': [
            {
                'event_id': 'disp_0',
                'obj_id': 'Cup|1',
                'candidate_role': 'chosen',
                'candidate_position': dest,
                'candidate_receptacle': 'CounterTop|1',
            },
            {
                'event_id': 'disp_0',
                'obj_id': 'Cup|1',
                'candidate_role': 'original_location',
                'candidate_position': [0.5, 0.9, 0.5],
                'candidate_receptacle': 'Table|1',
            },
        ],
    }
    padded, seeds = _pad_id_ego_options(
        'to your right', ['to your right', 'behind you'], ['original_location']
    )
    assert len(padded) == 4
    assert 'to your right' in padded and 'behind you' in padded
    assert 'opposite_direction' in seeds

    facts = plan_invisible_displacement(episode, max_items=2)
    ok = [f for f in facts if f.status == 'ok']
    assert ok, f'expected ID ok, got {[(f.status, f.reason) for f in facts]}'
    assert ok[0].encoding_step == 0
    assert ok[0].queried_object_id == 'Cup|1'
    assert len(ok[0].options_pool) == 4
    assert len(set(ok[0].options_pool)) == 4


def test_survey_rejects_when_agent_near_source_landmark():
    """Allocentric survey collapses if agent stands at the source landmark."""
    from cm_benchmark.generation.planner import (
        SURVEY_MIN_AGENT_SOURCE_DIST_M,
        _agent_near_landmark,
    )

    episode = {
        'steps': [
            {
                'step': 0,
                'agent': {'position': [1.0, 1.0, 1.0], 'rotation': [0, 0, 0]},
            }
        ],
        'agent_trajectory': [
            {'step': 0, 'position': [1.0, 1.0, 1.0], 'rotation': [0, 0, 0]}
        ],
    }
    near = {'x': 1.2, 'y': 0.5, 'z': 1.1}  # ~0.22 m
    far = {'x': 5.0, 'y': 0.5, 'z': 5.0}
    assert _agent_near_landmark(episode, near, [0])
    assert not _agent_near_landmark(episode, far, [0])
    assert not _agent_near_landmark(episode, near, [0], min_dist_m=0.1)
    assert SURVEY_MIN_AGENT_SOURCE_DIST_M == 1.0


def test_option_shuffle_depends_on_item_not_only_on_label():
    """The same answer text can land on different letters for different items."""
    from cm_benchmark.generation.templates import _shuffle_options

    labels = ['ahead of you', 'to your right', 'behind you', 'to your left']
    first, _, key_a = _shuffle_options(
        'ahead of you', labels, [], shuffle_key='house|ego|0'
    )
    again, _, key_b = _shuffle_options(
        'ahead of you', labels, [], shuffle_key='house|ego|0'
    )
    other, _, key_c = _shuffle_options(
        'ahead of you', labels, [], shuffle_key='house|ego|9'
    )
    assert first == again and key_a == key_b
    assert key_a in 'ABCD' and key_c in 'ABCD'
    assert list(first.values()) != list(other.values()) or key_a != key_c


def test_floor_standing_endpoints_drop_passages_and_non_layout_objects():
    from cm_benchmark.generation.planner import _salient_floor_landmark_ids

    episode = {
        'world_layout': {
            'landmarks': [
                {'landmark_id': 'Sofa|1', 'obj-type': 'Sofa'},
                {'landmark_id': 'door|1|2', 'obj-type': 'Doorway'},
            ]
        }
    }
    assert _salient_floor_landmark_ids(episode) == {'Sofa|1'}
    assert _salient_floor_landmark_ids({'world_layout': {'landmarks': []}}) is None


def test_confusable_named_pair_is_rejected():
    from cm_benchmark.generation.planner import _named_ids_confusable

    episode = {
        'object_catalog': {
            'Chair|1': {'category': 'Chair'},
            'Chair|2': {'category': 'Chair'},
            'Sofa|1': {'category': 'Sofa'},
        }
    }
    assert _named_ids_confusable(episode, ['Chair|1', 'Chair|2'])
    assert not _named_ids_confusable(episode, ['Chair|1', 'Sofa|1'])


def test_route_min_hop_count_is_two_not_r2r():
    """Route hop minimum is 2 (one edge), not R2R's 4–6."""
    from cm_benchmark.generation.planner import ROUTE_MIN_HOP_COUNT

    assert ROUTE_MIN_HOP_COUNT == 2


def test_route_reference_is_smoothed_and_scores_valid_success(u_corridor_episode):
    """A cornered scene yields a route whose stored reference is a valid success.

    The corridor is three straight runs, so the reference must read as long
    ``move_ahead`` runs with two 90° corners — not one rotation per lattice hop.
    """
    from cm_benchmark.generation.config import get_generation_config
    from cm_benchmark.generation.planner import (
        ROUTE_MIN_TURN_COUNT,
        _load_nav_graph_or_none,
        _rotation_deg,
        plan_route_knowledge,
    )
    from cm_benchmark.generation.nav_graph import score_route_action_sequence

    facts = _free_action(plan_route_knowledge(u_corridor_episode, max_items=2))
    assert facts, 'a U-shaped corridor must support route_knowledge'
    fact = facts[0]
    extra = fact.extra
    assert extra['turn_count'] >= ROUTE_MIN_TURN_COUNT
    # Three straight legs, two corners of two 45° increments each.
    assert extra['turn_count'] == 2
    actions = extra['action_sequence']
    assert actions.count('move_ahead') >= 24
    assert actions.count('rotate_right') + actions.count('rotate_left') == 4

    graph = _load_nav_graph_or_none(u_corridor_episode)
    score = score_route_action_sequence(
        graph,
        extra['source_node'],
        extra['goal_node'],
        actions,
        [tuple(e) for e in extra['traversed_edges']],
        start_heading_deg=extra['start_heading_deg'],
        start_pos=extra.get('start_pos'),
        goal_pos=extra.get('goal_pos'),
        rotation_deg=_rotation_deg(u_corridor_episode),
    )
    assert score['outcome'] == 'valid_success'
    assert score['success'] is True
    assert score['illegal_edges'] == []
    assert score['ndtw'] == pytest.approx(1.0)
    assert score['sdtw'] == pytest.approx(1.0)
    assert score['efficiency'] == score['route_efficiency']
    assert extra.get('scoring') == 'success_spl_sdtw'
    assert extra.get('answer_format') == 'action_sequence'
    assert extra.get('max_shown_gap_steps', 0) <= get_generation_config().frames.max_gap_steps
    roles = extra.get('image_roles') or []
    assert roles and roles[0].startswith('frame 1 of ')
    assert ', step ' in roles[0]


def test_route_rejects_straight_and_turnless_pairs(straight_corridor_episode):
    """Straight-line pairs are rejected by name, so small scenes stay honest."""
    from cm_benchmark.generation.planner import plan_route_knowledge

    facts = plan_route_knowledge(straight_corridor_episode, max_items=2)
    assert all(f.status == 'unsupported' for f in facts)
    reason = facts[0].reason or ''
    assert 'turns_lt_' in reason or 'geodesic_euclidean_ratio_lt_' in reason


def test_route_stretch_is_multiple_choice_2x2(u_corridor_episode):
    """The walk between the two corners becomes one landmark-and-turn MC item."""
    from cm_benchmark.generation.config import get_generation_config
    from cm_benchmark.generation.planner import plan_route_knowledge
    from cm_benchmark.generation.route_mc import consensus_pick

    facts = _route_mc(plan_route_knowledge(u_corridor_episode, max_items=5))
    assert sorted(f.extra['template_mode'] for f in facts) == ['return_route', 'route_mc']
    fact = next(f for f in facts if f.extra['template_mode'] == 'route_mc')
    extra = fact.extra
    assert extra['scoring'] == 'mcq'
    assert 'source_landmark_id' not in extra
    steps = extra['route_steps']
    assert steps['turns'] == ['right', 'right']
    assert steps['landmark_names'] == ['Armchair', 'Sofa']
    assert (extra['named_turns'], extra['total_turns']) == (2, 2)
    assert fact.answer_label == (
        'Walk to the Armchair, turn right, walk to the Sofa, turn right, walk to the end point'
    )
    shown = extra['shown_frame_steps']
    cfg = get_generation_config().frames
    assert extra['source_frame'] == 1 and extra['goal_frame'] == len(shown)
    for variant in extra['frame_variants']:
        assert len(variant['shown_frame_steps']) <= max(variant['budgets'])
        assert variant['max_shown_gap_steps'] <= cfg.max_gap_steps
    assert len(set(fact.options_pool)) == 4
    tags = [seed.split('::')[0] for seed in fact.distractor_seeds]
    assert tags == ['mirrored_turn', 'swapped_landmarks', 'mirrored_turn+swapped_landmarks']
    assert extra['consensus_heuristic_agrees'] == (
        consensus_pick(fact.options_pool, extra['route_options_key']) == 0
    )
    q = _core_question(fact)
    assert 'frame 1' in q and f'frame {len(shown)}' in q


def test_return_route_reverses_landmarks_and_mirrors_turns(u_corridor_episode):
    """Walked back, the corridor is: turn around, Sofa, turn left, Armchair, turn left."""
    from cm_benchmark.generation.planner import plan_route_knowledge

    facts = _route_mc(plan_route_knowledge(u_corridor_episode, max_items=5))
    fwd = next(f for f in facts if f.extra['template_mode'] == 'route_mc')
    ret = next(f for f in facts if f.extra['template_mode'] == 'return_route')
    steps = ret.extra['route_steps']
    assert steps['direction'] == 'return'
    assert steps['turns'] == ['left', 'left']
    assert steps['landmark_names'] == ['Sofa', 'Armchair']
    assert ret.answer_label == (
        'Turn around, walk to the Sofa, turn left, walk to the Armchair, turn left, '
        'walk to the end point'
    )
    assert ret.extra['shown_frame_steps'] == fwd.extra['shown_frame_steps']
    assert len(set(ret.options_pool)) == 4
    q = _core_question(ret)
    n = len(ret.extra['shown_frame_steps'])
    assert q.startswith(f'Start at your position in frame {n}, facing as in frame {n}.')
    assert 'The end point is your position in frame 1.' in q


def test_return_start_turn_uses_turns_after_the_last_move():
    from cm_benchmark.generation.planner import _return_start_turn

    labels = (90.0, 135.0, 180.0)
    assert _return_start_turn(['move_ahead'], 45.0, labels) == 'around'
    # Turned right 90 after the last move: the way back is another right 90.
    assert _return_start_turn(['move_ahead', 'rotate_right', 'rotate_right'], 45.0, labels) == 'right'
    assert _return_start_turn(['move_ahead', 'rotate_right'], 45.0, labels) == 'sharp_right'
    # Turned left 90 after the last move: 270 deg is a 90 deg left, not a right.
    assert _return_start_turn(['move_ahead', 'rotate_left', 'rotate_left'], 45.0, labels) == 'left'
    # 180 deg after the last move: already facing back.
    assert _return_start_turn(['move_ahead'] + ['rotate_left'] * 4, 45.0, labels) == 'straight'
    # 135 deg after the last move leaves 45 deg: no exact label.
    assert _return_start_turn(['move_ahead'] + ['rotate_left'] * 3, 45.0, labels) is None
    assert _return_start_turn(['rotate_left'], 45.0, labels) is None


def test_route_emits_hardest_pairs_first(u_corridor_episode):
    """Emitted pairs are ranked by difficulty, not by first-in-walk-order."""
    from cm_benchmark.generation.planner import plan_route_knowledge

    facts = _free_action(plan_route_knowledge(u_corridor_episode, max_items=5))
    ranks = [(f.extra['turn_count'], f.extra['geodesic_m']) for f in facts]
    assert ranks == sorted(ranks, reverse=True)


def test_survey_emits_hardest_pairs_first(two_room_episode, stub_route_mc):
    """Survey ranks by difficulty like route, instead of returning enumeration order.

    ``ids`` is salience-ordered, so the first pair the loop reaches can be the
    easiest in the scene; the fixture is built so that is true.
    """
    from cm_benchmark.generation.planner import (
        ROUTE_LANDMARK_SNAP_M,
        _build_landmark_node_map,
        _load_nav_graph_or_none,
        plan_survey_based_route_planning,
        select_landmark_candidates,
    )

    every = _free_action(plan_survey_based_route_planning(two_room_episode, max_items=99))
    assert len(every) >= 3, 'fixture must offer several survey pairs to rank'
    ranks = [
        (f.extra['turn_count'], f.extra['geodesic_m'], f.extra['hop_count'])
        for f in every
    ]
    assert ranks == sorted(ranks, reverse=True)

    graph = _load_nav_graph_or_none(two_room_episode)
    landmarks = select_landmark_candidates(two_room_episode, unique_category=False)
    id_to_node, _names, _meta = _build_landmark_node_map(
        graph, landmarks, max_distance_m=ROUTE_LANDMARK_SNAP_M
    )
    ids = [lm['obj_id'] for lm in landmarks if lm['obj_id'] in id_to_node]
    from cm_benchmark.generation.constructs import object_type_from_id

    position = {object_type_from_id(oid): i for i, oid in enumerate(ids)}

    def enumeration_key(fact):
        def _key(name: str) -> int:
            for typ, idx in position.items():
                if name == typ or name.startswith(typ + ' '):
                    return idx
            raise KeyError(name)

        a = _key(fact.extra['source'])
        b = _key(fact.extra['goal'])
        return (min(a, b), max(a, b))

    enum_top = sorted(every, key=enumeration_key)[:2]
    top = _free_action(plan_survey_based_route_planning(two_room_episode, max_items=2))
    assert [f.extra['turn_count'] for f in top] == [r[0] for r in ranks[:2]]
    # Salience order is not difficulty order. The sighting-pose target can
    # make the first salience pair the hardest, so compare the pairs themselves.
    assert [(f.extra['source'], f.extra['goal']) for f in top] != [
        (f.extra['source'], f.extra['goal']) for f in enum_top
    ]


def test_survey_reference_scores_valid_success(two_room_episode, stub_route_mc):
    """Survey stores a viewed-edge path, so the scorer must accept it."""
    from cm_benchmark.generation.planner import (
        _load_nav_graph_or_none,
        _rotation_deg,
        plan_survey_based_route_planning,
    )
    from cm_benchmark.generation.nav_graph import score_survey_action_sequence

    graph = _load_nav_graph_or_none(two_room_episode)
    facts = _free_action(plan_survey_based_route_planning(two_room_episode, max_items=99))
    assert facts
    assert len(_route_mc(plan_survey_based_route_planning(two_room_episode, max_items=99))) == len(facts)
    for fact in facts:
        extra = fact.extra
        score = score_survey_action_sequence(
            graph,
            extra['source_node'],
            extra['goal_node'],
            extra['action_sequence'],
            [tuple(e) for e in extra['viewed_edges']],
            [tuple(e) for e in extra['traversed_edges']],
            start_heading_deg=extra['start_heading_deg'],
            start_pos=extra.get('start_pos'),
            goal_pos=extra.get('goal_pos'),
            rotation_deg=_rotation_deg(two_room_episode),
        )
        assert score['outcome'] == 'valid_success'
        assert score['success'] is True
        assert score['illegal_edges'] == []
        assert score['novel_edges'], 'survey must leave the traversed edge set'
        assert extra.get('scoring') == 'success_spl'
        assert (extra.get('image_roles') or [''])[0].startswith('frame ')


def test_survey_does_not_require_through_door_evidence(two_room_episode, stub_route_mc):
    """Viewed-edge path existence is the visual-grounding gate, not a door instant."""
    from cm_benchmark.generation.planner import plan_survey_based_route_planning

    episode = dict(two_room_episode)
    episode['passage_state'] = []
    facts = [
        f
        for f in plan_survey_based_route_planning(episode, max_items=99)
        if f.status == 'ok'
    ]
    assert facts, 'survey must emit without passage_state / through-door coupling'
    for fact in facts:
        joined = ' '.join(fact.answer_source or [])
        assert 'through-opening' not in joined
        assert 'passage_state' not in joined


def test_scene_geodesic_floor_is_per_scene_and_adds_to_absolute_band():
    """Scene-relative floor: a percentile of this scene's own pair distribution."""
    import networkx as nx
    from cm_benchmark.generation.planner import (
        MIN_PAIR_GEODESIC_M,
        SCENE_PAIR_GEODESIC_PERCENTILE,
        _class4_pair_reject_reason,
        calibrate_scene_geodesic_floor_m,
    )

    assert SCENE_PAIR_GEODESIC_PERCENTILE == 0.5

    # Chain of five nodes 2 m apart: sorted pair geodesics are
    # [2, 2, 2, 2, 4, 4, 4, 6, 6, 8]. Index is int(p * (n - 1)) = 4, the same
    # nearest-rank convention calibrate_view_radius_m uses.
    g = nx.Graph()
    for i in range(5):
        g.add_node(f'n{i}', pos=(2.0 * i, 1.0, 0.0))
    for i in range(4):
        g.add_edge(f'n{i}', f'n{i + 1}', weight=2.0)
    nodes = [f'n{i}' for i in range(5)]

    floor = calibrate_scene_geodesic_floor_m(g, nodes)
    assert floor == 4.0
    assert floor > MIN_PAIR_GEODESIC_M

    near = ({'x': 0.0, 'z': 0.0}, {'x': 2.0, 'z': 0.0}, 'n0', 'n1')  # geodesic 2 m
    far = ({'x': 0.0, 'z': 0.0}, {'x': 6.0, 'z': 0.0}, 'n0', 'n3')  # geodesic 6 m
    # Both clear the absolute band; only the far pair clears the scene floor.
    assert _class4_pair_reject_reason(g, *near) is None
    assert (
        _class4_pair_reject_reason(g, *near, min_scene_geodesic_m=floor)
        == 'geodesic_below_scene_median'
    )
    assert _class4_pair_reject_reason(g, *far, min_scene_geodesic_m=floor) is None

    # Undefined distribution leaves only the absolute band in force.
    assert calibrate_scene_geodesic_floor_m(g, ['n0']) is None
    assert calibrate_scene_geodesic_floor_m(g, []) is None


def test_unique_endpoint_pair_ranks_ahead_of_a_harder_confusable_pair():
    from cm_benchmark.generation.planner import _class4_emit_key

    unique = _class4_emit_key(True, 2, 1.0, 2)
    confusable = _class4_emit_key(False, 12, 30.0, 10)
    assert unique > confusable


def test_route_pair_funnel_names_gates_and_walked_pool():
    from cm_benchmark.generation.planner import _ROUTE_PAIR_GATES, route_pair_funnel

    info = route_pair_funnel({'steps': [], 'agent_trajectory': []})
    assert [name for name, _count in info['gates']] == list(_ROUTE_PAIR_GATES)
    assert info['walked_pair_count'] <= info['full_scene_pair_count']
    assert info['route_percentile_pair_graph'] == 'traversed'
    assert info['survey_percentile_pair_graph'] == 'full'


def test_route_geodesic_floor_uses_walked_pairs_only():
    """Route's length and ratio floors ignore landmark pairs off traversed_edges."""
    import networkx as nx
    from cm_benchmark.generation.planner import _scene_class4_floors

    g = nx.Graph()
    for i, x in enumerate((0.0, 2.0, 4.0, 24.0)):
        g.add_node(f'n{i}', pos=(x, 1.0, 0.0))
    g.add_edge('n0', 'n1', weight=2.0)
    g.add_edge('n1', 'n2', weight=2.0)
    g.add_edge('n2', 'n3', weight=20.0)
    walked = nx.Graph()
    walked.add_nodes_from(['n0', 'n1', 'n2'])
    walked.add_edge('n0', 'n1', weight=2.0)
    walked.add_edge('n1', 'n2', weight=2.0)
    nodes = ['n0', 'n1', 'n2', 'n3']
    full_geo, _full_ratio = _scene_class4_floors(g, nodes, ratio_cap=1.1)
    walked_geo, walked_ratio = _scene_class4_floors(
        g, nodes, ratio_cap=1.1, pair_graph=walked
    )
    # Walked pairs are 2, 2, 4 m. The 20 m spur is a full-scene pair only.
    assert walked_geo == 2.0
    assert full_geo is not None and full_geo > walked_geo
    assert walked_ratio == 1.0


def test_scene_ratio_floor_is_capped_and_falls_back_on_open_plan():
    """Working ratio is min(1.1, scene p50): open-plan scenes get an achievable bar."""
    import networkx as nx
    from cm_benchmark.generation.planner import (
        ROUTE_MAX_GEODESIC_EUCLIDEAN_RATIO_CAP,
        calibrate_scene_ratio_floor,
    )

    assert ROUTE_MAX_GEODESIC_EUCLIDEAN_RATIO_CAP == 1.1

    straight = nx.Graph()
    for i in range(5):
        straight.add_node(f'n{i}', pos=(2.0 * i, 1.0, 0.0))
    for i in range(4):
        straight.add_edge(f'n{i}', f'n{i + 1}', weight=2.0)
    nodes = [f'n{i}' for i in range(5)]
    open_floor = calibrate_scene_ratio_floor(straight, nodes)
    assert open_floor == 1.0
    assert open_floor < ROUTE_MAX_GEODESIC_EUCLIDEAN_RATIO_CAP

    # Opposite corners of a 10 m square: geo=20, eucl≈14.14, ratio≈1.41 → cap.
    detour = nx.Graph()
    detour.add_node('a', pos=(0.0, 1.0, 0.0))
    detour.add_node('b', pos=(10.0, 1.0, 0.0))
    detour.add_node('c', pos=(10.0, 1.0, 10.0))
    detour.add_edge('a', 'b', weight=10.0)
    detour.add_edge('b', 'c', weight=10.0)
    capped = calibrate_scene_ratio_floor(detour, ['a', 'c'])
    assert capped == ROUTE_MAX_GEODESIC_EUCLIDEAN_RATIO_CAP

    assert calibrate_scene_ratio_floor(straight, []) == ROUTE_MAX_GEODESIC_EUCLIDEAN_RATIO_CAP


def test_scene_geodesic_floor_is_stricter_than_the_absolute_floor(u_corridor_episode):
    """On a real scene the scene-relative floor binds where the 1 m band does not."""
    from cm_benchmark.generation.planner import (
        MIN_PAIR_GEODESIC_M,
        ROUTE_LANDMARK_SNAP_M,
        _build_landmark_node_map,
        _load_nav_graph_or_none,
        calibrate_scene_geodesic_floor_m,
        select_landmark_candidates,
    )

    graph = _load_nav_graph_or_none(u_corridor_episode)
    landmarks = select_landmark_candidates(u_corridor_episode, unique_category=False)
    id_to_node, _names, _meta = _build_landmark_node_map(
        graph, landmarks, max_distance_m=ROUTE_LANDMARK_SNAP_M
    )
    floor = calibrate_scene_geodesic_floor_m(graph, list(id_to_node.values()))
    assert floor is not None
    assert floor >= MIN_PAIR_GEODESIC_M


def test_class4_pair_gate_is_geodesic_metres_not_percentile():
    """Class-4 pair length is 1–30 m geodesic (OVON/GOAT/HSSD) plus a ratio gate."""
    from cm_benchmark.generation.planner import (
        MIN_PAIR_GEODESIC_M,
        MAX_PAIR_GEODESIC_M,
        ROUTE_MAX_GEODESIC_EUCLIDEAN_RATIO_CAP,
        SURVEY_MIN_GEODESIC_EUCLIDEAN_RATIO,
        _class4_pair_reject_reason,
    )
    import networkx as nx

    assert MIN_PAIR_GEODESIC_M == 2.0
    assert MAX_PAIR_GEODESIC_M == 30.0
    assert SURVEY_MIN_GEODESIC_EUCLIDEAN_RATIO == 1.05
    assert ROUTE_MAX_GEODESIC_EUCLIDEAN_RATIO_CAP == 1.1

    g = nx.Graph()
    g.add_node('n0', pos=(0.0, 1.0, 0.0))
    g.add_node('n1', pos=(4.0, 1.0, 0.0))
    g.add_edge('n0', 'n1', weight=4.0)
    # Straight corridor, geo=4 m, ratio=1.0: length passes, both ratio caps reject.
    assert (
        _class4_pair_reject_reason(
            g, {'x': 0.0, 'z': 0.0}, {'x': 4.0, 'z': 0.0}, 'n0', 'n1', min_ratio=None
        )
        is None
    )
    for ratio in (SURVEY_MIN_GEODESIC_EUCLIDEAN_RATIO, ROUTE_MAX_GEODESIC_EUCLIDEAN_RATIO_CAP):
        assert (
            _class4_pair_reject_reason(
                g,
                {'x': 0.0, 'z': 0.0},
                {'x': 4.0, 'z': 0.0},
                'n0',
                'n1',
                min_ratio=ratio,
            )
            == f'geodesic_euclidean_ratio_lt_{ratio:g}'
        )
    g.add_node('n_close', pos=(0.4, 1.0, 0.0))
    g.add_edge('n0', 'n_close', weight=0.4)
    assert (
        _class4_pair_reject_reason(
            g,
            {'x': 0.0, 'z': 0.0},
            {'x': 0.4, 'z': 0.0},
            'n0',
            'n_close',
            min_ratio=None,
        )
        == 'geodesic_below_min'
    )
    g.add_node('n2', pos=(0.0, 1.0, 3.0))
    g.add_edge('n1', 'n2', weight=5.0)
    # Detour 4+5=9 over eucl 3 → ratio 3.0; both keep.
    assert (
        _class4_pair_reject_reason(
            g,
            {'x': 0.0, 'z': 0.0},
            {'x': 0.0, 'z': 3.0},
            'n0',
            'n2',
            min_ratio=SURVEY_MIN_GEODESIC_EUCLIDEAN_RATIO,
        )
        is None
    )


@pytest.mark.parametrize('dim_third_chair', [False, True])
def test_swm_reserves_recall_count_slots(dim_third_chair):
    """Count/load mode must not be starved by relation filling max_items first.

    A third Chair on screen that the visibility filter drops makes the count
    ambiguous (a viewer may count 3), so no count item is made.
    """
    from cm_benchmark.generation.planner import plan_spatial_working_memory

    # Minimal episode: two Chairs seen early, then navigate so delay+move hold.
    def step(i, visible, non_vis=None, edges=None, x=None):
        return {
            'step': i,
            'image_path': f'/img_{i}.png',
            'agent': {
                'position': [float(x if x is not None else i), 1.0, 0.0],
                'rotation': [0, 0, 0],
            },
            'visible_objects': visible,
            'non_visible_objects': non_vis or {},
            'edges_egocentric': edges or [],
        }

    chair = lambda oid, z: {
        'category': 'Chair',
        'position': [0.0, 1.0, float(z)],
        'bbox_area': 2000.0,
        'min_side': 40.0,
        'visible_pixels': 500.0,
    }
    episode = {
        'steps': [
            step(
                0,
                {'Chair|1': chair('Chair|1', 1.0), 'Chair|2': chair('Chair|2', 2.0)},
                edges=[
                    {
                        'source': 'agent',
                        'target': 'Chair|1',
                        'angle_relation': ['', '', 'front'],
                    },
                    {
                        'source': 'agent',
                        'target': 'Chair|2',
                        'angle_relation': ['right', '', ''],
                    },
                ],
            ),
            step(1, {}, non_vis={
                'Chair|1': {'category': 'Chair', 'last_seen_step': 0, 'position': [0, 1, 1]},
                'Chair|2': {'category': 'Chair', 'last_seen_step': 0, 'position': [0, 1, 2]},
            }),
            # Chair|1 leaves view at step 1 and comes back (re-identification).
            step(2, {'Chair|1': chair('Chair|1', 1.0)}, non_vis={
                'Chair|2': {'category': 'Chair', 'last_seen_step': 0, 'position': [0, 1, 2]},
            }),
        ],
        'agent_trajectory': [
            {
                'step': i,
                'position': [float(i), 1.0, 0.0],
                'rotation': [0, 0, 0],
                'image_path': f'/img_{i}.png',
            }
            for i in range(3)
        ],
        'agent_actions': [
            {'step': i, 'action': 'MoveAhead', 'degrees': None} for i in range(1, 3)
        ],
        'displacement_events': [],
    }
    if dim_third_chair:
        episode['steps'][1]['present_objects'] = {'Chair|3': 40.0}
    facts = plan_spatial_working_memory(episode, max_items=3, min_delay=2)
    modes = {(f.extra or {}).get('template_mode') for f in facts if f.status == 'ok'}
    if dim_third_chair:
        assert 'recall_count' not in modes
        return
    assert 'recall_count' in modes, f'expected recall_count among {facts}'
    count = next(f for f in facts if (f.extra or {}).get('template_mode') == 'recall_count')
    assert count.answer_label == '2'
    assert count.extra.get('load_n_objects') == 2
    assert count.extra.get('n_reseen_instances') == 1
    # Chair|1 counted twice (two sighting runs) + Chair|2 once.
    assert count.extra.get('double_counted') == 3
    assert 'double_counted::3' in count.distractor_seeds


def test_merge_role_images_dedupes_with_combined_labels():
    from cm_benchmark.generation.planner import merge_role_images

    paths, roles = merge_role_images(
        [
            (['/a.png'], 'A · stand (Table)'),
            (['/a.png'], 'B · face (Sofa)'),
            (['/c.png'], 'C · locate (Fridge)'),
        ]
    )
    assert paths == ['/a.png', '/c.png']
    assert roles[0] == 'A · stand (Table) + B · face (Sofa)'
    assert roles[1] == 'C · locate (Fridge)'


def test_item_persists_image_roles_and_context(folder_episode):
    from dataclasses import replace

    from cm_benchmark.generation.config import get_generation_config, use_generation_config

    # The folder fixture's landmarks sit ~0.35 m apart; the spacing gate has its own tests.
    cfg = get_generation_config()
    cfg = replace(cfg, perspective_taking=replace(cfg.perspective_taking, min_pair_gap_m=0.0))
    with use_generation_config(cfg):
        items = generate_items_for_episode(
            folder_episode,
            constructs=['perspective_taking'],
            max_per_construct=1,
            styles=('concise',),
        )
    ok = [i for i in items if i.get('status') == 'ok']
    if not ok:
        pytest.skip('no perspective_taking on tiny fixture')
    item = ok[0]
    assert item.get('image_roles')
    assert len(item['image_roles']) == len(item.get('image_paths') or [])
    ctx = item.get('context') or {}
    assert ctx.get('A') and ctx.get('B') and ctx.get('C')


def test_referring_display_name_requires_distinguishable_and_unique():
    from cm_benchmark.generation.planner import _referring_display_name

    def _vis(area, side, pix, pos):
        return {
            'category': 'Chair',
            'position': list(pos),
            'bbox_area': area,
            'min_side': side,
            'visible_pixels': pix,
        }

    lm = {
        'category': 'Table',
        'position': [0.0, 1.0, 3.0],
        'bbox_area': 5000.0,
        'min_side': 50.0,
        'visible_pixels': 2000.0,
    }
    episode = {
        'steps': [
            {
                'step': 0,
                'agent': {'position': [0, 1, 0], 'rotation': [0, 0, 0]},
                'visible_objects': {
                    'Chair|1': _vis(2000, 40, 500, (0.0, 1.0, 1.0)),
                    'Chair|2': _vis(2000, 40, 500, (6.0, 1.0, 1.0)),
                    'Table|1': lm,
                },
                'edges_egocentric': [
                    {'source': 'agent', 'target': 'Chair|1', 'angle_relation': ['', '', 'front']},
                    {'source': 'agent', 'target': 'Chair|2', 'angle_relation': ['right', '', '']},
                    {'source': 'agent', 'target': 'Table|1', 'angle_relation': ['', '', 'front']},
                ],
            }
        ]
    }
    # Unique landmark category → bare name
    assert _referring_display_name(episode, 0, 'Table|1') == 'Table'
    # Duplicate chairs with clear proximity margin to Table for Chair|1
    name = _referring_display_name(episode, 0, 'Chair|1')
    assert name is not None
    assert name.startswith('Chair')
    assert 'Table' in name


def test_perspective_taking_rejects_weak_landmarks():
    """PT must not mention landmarks that fail QUERY_FOV distinguishability."""
    from cm_benchmark.generation.planner import plan_perspective_taking

    weak = {
        'category': 'Cup',
        'position': [1.0, 1.0, 1.0],
        'bbox_area': 50.0,
        'min_side': 5.0,
        'visible_pixels': 20.0,
    }
    strong = {
        'category': 'Sofa',
        'position': [2.0, 1.0, 2.0],
        'bbox_area': 5000.0,
        'min_side': 50.0,
        'visible_pixels': 2000.0,
    }
    episode = {
        'steps': [
            {
                'step': 0,
                'image_path': '/a.png',
                'agent': {'position': [0, 1, 0], 'rotation': [0, 0, 0]},
                'visible_objects': {
                    'Cup|1': weak,
                    'Sofa|1': strong,
                    'Fridge|1': {
                        **strong,
                        'category': 'Fridge',
                        'position': [3.0, 1.0, 0.0],
                    },
                },
                'edges_egocentric': [
                    {'source': 'agent', 'target': 'Cup|1', 'angle_relation': ['', '', 'front']},
                    {'source': 'agent', 'target': 'Sofa|1', 'angle_relation': ['right', '', '']},
                    {'source': 'agent', 'target': 'Fridge|1', 'angle_relation': ['left', '', '']},
                ],
            }
        ],
        'world_layout': {'landmarks': []},
        'agent_trajectory': [
            {'step': 0, 'position': [0, 1, 0], 'rotation': [0, 0, 0], 'image_path': '/a.png'}
        ],
    }
    facts = plan_perspective_taking(episode, max_items=2)
    # Weak Cup must never appear as A/B/C
    for f in facts:
        if f.status != 'ok':
            continue
        blob = ' '.join(
            str((f.extra or {}).get(k) or '') for k in ('A', 'B', 'C')
        )
        assert 'Cup' not in blob


def test_perspective_taking_shared_frame_or_window():
    """One-frame mode needs A, B, C together; multi-frame mode shows the whole window."""
    from cm_benchmark.generation.planner import plan_perspective_taking

    def det(cat, pos):
        return {
            'category': cat,
            'position': pos,
            'bbox_area': 5000.0,
            'min_side': 50.0,
            'visible_pixels': 2000.0,
        }

    def step(idx, visible):
        return {
            'step': idx,
            'image_path': f'/img_{idx}.png',
            'agent': {'position': [0, 1, 0], 'rotation': [0, 0, 0]},
            'visible_objects': visible,
            'edges_egocentric': [
                {'source': 'agent', 'target': oid, 'angle_relation': ['', '', 'front']}
                for oid in visible
            ],
        }

    sofa = det('Sofa', [0.0, 0.5, 0.0])
    bed = det('Bed', [0.0, 0.5, 3.0])
    coat = det('Coatrack', [2.0, 0.5, 0.0])
    together = {
        'steps': [step(0, {'Sofa|1': sofa, 'Bed|1': bed, 'Coatrack|1': coat})],
        'agent_trajectory': [
            {'step': 0, 'position': [0, 1, 0], 'rotation': [0, 0, 0], 'image_path': '/img_0.png'}
        ],
    }
    facts = plan_perspective_taking(together, max_items=2)
    ok = [f for f in facts if f.status == 'ok']
    assert ok
    assert ok[0].image_paths == ['/img_0.png']
    assert ok[0].extra.get('shown_frame_steps') == [0]
    named = {ok[0].extra.get('A'), ok[0].extra.get('B'), ok[0].extra.get('C')}
    assert named == {'Sofa', 'Bed', 'Coat Rack'}

    split = {
        'steps': [
            step(0, {'Sofa|1': sofa}),
            step(1, {'Bed|1': bed}),
            step(2, {'Coatrack|1': coat}),
        ],
        'agent_trajectory': [
            {'step': i, 'position': [0, 1, 0], 'rotation': [0, 0, 0], 'image_path': f'/img_{i}.png'}
            for i in range(3)
        ],
    }
    from dataclasses import replace

    from cm_benchmark.generation.config import (
        get_generation_config,
        reset_generation_config,
        set_generation_config,
    )

    cfg = get_generation_config()
    token = set_generation_config(
        replace(cfg, perspective_taking=replace(cfg.perspective_taking, multi_frame=False))
    )
    try:
        facts = plan_perspective_taking(split, max_items=2)
    finally:
        reset_generation_config(token)
    assert not any(f.status == 'ok' for f in facts)

    token = set_generation_config(
        replace(cfg, perspective_taking=replace(cfg.perspective_taking, multi_frame=True))
    )
    try:
        facts = plan_perspective_taking(split, max_items=2)
    finally:
        reset_generation_config(token)
    ok = [f for f in facts if f.status == 'ok']
    assert ok
    assert ok[0].extra.get('shown_frame_steps') == [0, 1, 2]
    assert ok[0].extra.get('abc_co_visible') is False
    assert ok[0].image_paths == ['/img_0.png', '/img_1.png', '/img_2.png']


def test_border_scrape_cup_rejected_for_egocentric():
    """Thin left-edge Cup strip must not become an egocentric query target."""
    from cm_benchmark.generation.constructs import (
        bbox_not_border_scrape,
        fov_metrics_ok,
    )
    from cm_benchmark.generation.planner import (
        _distinguishable_encoding_sighting,
        plan_egocentric_encoding,
    )

    cup = {
        'category': 'Cup',
        'position': [0.1, 0.9, 0.5],
        'bbox': [0, 177, 25, 223],
        'bbox_area': 1150.0,
        'min_side': 25.0,
        'visible_pixels': 664.0,
        'occupancy_ratio': 0.577,
    }
    # Absolute floors alone (old 800/24/200) would pass; border scrape must fail.
    assert fov_metrics_ok(
        cup, min_bbox_area=800, min_side=24, min_visible_pixels=200
    )
    assert not bbox_not_border_scrape(cup, (396, 224))
    assert not fov_metrics_ok(
        cup,
        min_bbox_area=800,
        min_side=24,
        min_visible_pixels=200,
        image_wh=(396, 224),
    )

    episode = {
        'episode_meta': {'camera': {'width': 396, 'height': 224}},
        'steps': [
            {
                'step': 0,
                'image_path': '/img_0.png',
                'agent': {'position': [0, 1, 0], 'rotation': [0, 0, 0]},
                'visible_objects': {'Cup|2|9': cup},
                'edges_egocentric': [
                    {
                        'source': 'agent',
                        'target': 'Cup|2|9',
                        'angle_relation': ['left', '', ''],
                    }
                ],
            }
        ],
    }
    assert not _distinguishable_encoding_sighting(episode, 0, 'Cup|2|9')
    facts = plan_egocentric_encoding(episode, max_items=3)
    assert all(f.queried_object_id != 'Cup|2|9' for f in facts)


def test_swm_question_states_explicit_delay_k(delayed_episode):
    facts = plan_episode(
        delayed_episode, constructs=['egocentric_encoding'], max_per_construct=2
    )
    relation = [f for f in facts if (f.extra or {}).get('template_mode') == 'recall_relation']
    assert relation, 'expected at least one recall_relation (EE in_sequence) fact'
    fact = relation[0]
    assert fact.status == 'ok'
    assert fact.queried_object_id == 'Cup|1'
    k = fact.extra['k']
    assert k == fact.query_step - fact.encoding_step
    assert k >= 2
    # Every FOV frame from the sighting through the query, including turns in place.
    assert 2 <= len(fact.image_paths) <= k + 1
    from cm_benchmark.generation.planner import _has_real_move_between

    assert _has_real_move_between(
        delayed_episode, fact.encoding_step, fact.query_step
    )
    q = _core_question(fact)
    assert str(len(fact.image_paths) - 1) in q
    assert f'in frame 1 ({len(fact.image_paths) - 1} frames before the last frame)?' in q


def test_swm_delay_range_is_configurable(delayed_episode):
    items = generate_items_for_episode(
        delayed_episode,
        constructs=['egocentric_encoding'],
        max_per_construct=1,
        swm_min_delay=3,
        swm_max_delay=3,
        styles=('concise',),
    )
    ok = [
        item for item in items
        if item.get('status') == 'ok' and (item.get('context') or {}).get('condition') == 'in_sequence'
    ]
    assert ok, 'expected an EE in_sequence item at the requested delay'
    item = ok[0]
    assert item['query_step'] - item['encoding_step'] == 3
    assert len(item['image_paths']) == 4
    assert len(item['agent_trajectory']) == 4
    assert len(item['agent_actions']) == 3


def test_spatial_updating_mentions_now(delayed_episode):
    items = generate_items_for_episode(
        delayed_episode,
        constructs=['spatial_updating'],
        max_per_construct=1,
        styles=('concise',),
    )
    if not items or items[0].get('status') == 'unsupported':
        pytest.skip('no spatial_updating fact on delayed episode')
    item = items[0]
    q = item['question'].lower()
    assert 'in view in frame 1.' in q
    assert f"in the last frame (frame {len(item['image_paths'])})" in q
    assert len(item.get('image_paths') or []) >= 2
    assert item['query_step'] - item['encoding_step'] >= 2
    # Online sequential protocol: no bundled multi-image time-order cue.
    assert 'time order' not in q
    assert 'images are shown' not in q
    assert 'now' not in q


def test_delay_in_question_counts_shown_frames(delayed_episode):
    facts = plan_episode(
        delayed_episode, constructs=['egocentric_encoding'], max_per_construct=2
    )
    fact = next(f for f in facts if (f.extra or {}).get('template_mode') == 'recall_relation')
    enc, query = fact.encoding_step, fact.query_step
    # Frame-budget sampling kept only the encoding and query frames.
    fact.extra['shown_frame_steps'] = [enc, query]
    assert fact.extra['k'] == query - enc >= 2
    assert _core_question(fact).endswith('in frame 1 (1 frame before the last frame)?')
    fact.extra['shown_frame_steps'] = [enc, enc + 1, query]
    assert _core_question(fact).endswith('in frame 1 (2 frames before the last frame)?')


def test_spatial_updating_delay_range_is_configurable(delayed_episode):
    items = generate_items_for_episode(
        delayed_episode,
        constructs=['spatial_updating'],
        max_per_construct=1,
        su_min_delay=3,
        su_max_delay=3,
        styles=('concise',),
    )
    ok = [item for item in items if item.get('status') == 'ok']
    assert ok, 'expected a spatial_updating item at the requested delay'
    item = ok[0]
    assert item['query_step'] - item['encoding_step'] == 3
    assert len(item['image_paths']) == 4
    assert len(item['agent_trajectory']) == 4
    assert len(item['agent_actions']) == 3


def test_sample_steps_keeps_required_and_drops_when_over_budget():
    from cm_benchmark.generation.planner import _sample_steps_evenly

    got = _sample_steps_evenly(list(range(30)), 5, [0, 7, 29])
    assert got is not None
    assert got[0] == 0 and got[-1] == 29 and 7 in got
    assert len(got) == 5
    assert _sample_steps_evenly(list(range(10)), 3, [1, 2, 3, 4]) is None


def test_sample_class4_frames_keeps_rotations_and_enforces_gap():
    from cm_benchmark.generation.planner import _max_gap_steps, _sample_class4_frames

    pool = list(range(0, 41))
    required = [0, 10, 11, 20, 21, 40]  # sightings + rotation neighbors
    got = _sample_class4_frames(pool, 12, required, max_gap=5, straight_pool=pool)
    assert got is not None
    assert set(required) <= set(got)
    assert len(got) <= 12
    assert _max_gap_steps(got) <= 5
    # Required alone already exceeds budget → drop
    assert _sample_class4_frames(pool, 4, required, max_gap=5) is None
    # Gap impossible even with full pool → drop
    sparse = [0, 20, 40]
    assert _sample_class4_frames(sparse, 3, sparse, max_gap=5) is None


def test_route_frames_include_sightings_within_budget(u_corridor_episode):
    from cm_benchmark.generation.config import get_generation_config
    from cm_benchmark.generation.planner import plan_route_knowledge

    n_frames = max(get_generation_config().frames.budgets)
    facts = [
        f for f in plan_route_knowledge(u_corridor_episode, max_items=2) if f.status == 'ok'
    ]
    assert facts
    fact = facts[0]
    steps = fact.extra['shown_frame_steps']
    assert fact.encoding_step in steps
    assert fact.query_step in steps
    assert steps == sorted(steps)
    assert len(steps) <= n_frames
    assert len(fact.image_paths) == len(steps)


def test_survey_frames_include_sightings_within_budget(two_room_episode, stub_route_mc):
    from cm_benchmark.generation.config import get_generation_config
    from cm_benchmark.generation.planner import plan_survey_based_route_planning

    n_frames = max(get_generation_config().frames.budgets)
    facts = [
        f
        for f in plan_survey_based_route_planning(two_room_episode, max_items=2)
        if f.status == 'ok'
    ]
    assert facts
    for fact in facts:
        steps = fact.extra['shown_frame_steps']
        assert fact.encoding_step in steps
        assert fact.query_step in steps
        assert len(steps) <= n_frames
        assert len(fact.image_paths) == len(steps)


def test_route_knowledge_is_retrace_not_plan(folder_episode):
    """Class-4 route items retrace walked A→B as collected-format actions."""
    facts = plan_episode(
        folder_episode, constructs=['route_knowledge'], max_per_construct=2
    )
    assert facts
    if facts[0].status == 'unsupported':
        reason = facts[0].reason or ''
        assert (
            'nav_graph' in reason
            or 'landmark' in reason
            or 'trajectory' in reason
            or 'walk' in reason
        )
        return
    fact = facts[0]
    assert fact.extra.get('source')
    assert fact.extra.get('goal')
    assert fact.extra.get('path_nodes')
    assert fact.extra.get('answer_format') == 'route_mc'
    assert fact.extra.get('scoring') == 'mcq'
    assert fact.extra.get('graph_scope') == 'traversed'
    assert fact.extra.get('traversed_edges') is not None
    assert fact.extra.get('action_sequence')
    assert 'move_ahead' not in (fact.answer_label or '')
    q = _core_question(fact).lower()
    assert 'move_ahead' not in q
    assert 'rotate_left' not in q
    assert fact.extra.get('source_frame') is not None
    assert fact.extra.get('goal_frame') is not None
    si = fact.extra['source_frame']
    gi = fact.extra['goal_frame']
    assert f'start at your position in frame {si}'.lower() in q
    assert f'the {fact.extra["source"]} is in view'.lower() in q
    assert f'the end point is your position in frame {gi}'.lower() in q
    assert f'the {fact.extra["goal"]} is in view'.lower() in q
    assert 'which route retraces the walk you took' in q
    assert 'which of these' not in q
    shown = fact.extra.get('shown_frame_steps') or []
    assert shown[int(fact.extra['source_frame']) - 1] == fact.encoding_step
    assert shown[int(fact.extra['goal_frame']) - 1] == fact.query_step


def test_survey_based_route_planning_unsupported_without_novel_path(folder_episode):
    facts = plan_episode(
        folder_episode, constructs=['survey_based_route_planning'], max_per_construct=1
    )
    assert facts
    # Tiny fixture walk may cover all landmark pairs; accept unsupported reasons.
    if facts[0].status == 'unsupported':
        reason = facts[0].reason or ''
        assert (
            'nav_graph' in reason
            or 'novel' in reason
            or 'landmark' in reason
            or 'untraversed' in reason
            or 'viewed' in reason
            or 'traversed' in reason
        )
        return
    fact = facts[0]
    assert fact.extra.get('answer_format') == 'route_mc'
    assert fact.extra.get('scoring') == 'mcq'
    assert fact.extra.get('graph_scope') == 'viewed'
    assert fact.extra.get('viewed_edges') is not None
    assert fact.extra.get('traversed_edges') is not None
    assert fact.extra.get('action_sequence')
    assert 'move_ahead' not in (fact.answer_label or '')
    roles = fact.extra.get('image_roles') or []
    assert any('source' in r for r in roles)
    assert any('goal' in r for r in roles)
    assert any(r.startswith('frame ') and ', step ' in r for r in roles)


def test_object_type_skips_undefined_category():
    from cm_benchmark.generation.constructs import object_type_from_id

    assert (
        object_type_from_id(
            'ObjaScooter|4|5', {'ObjaScooter|4|5': {'category': 'Undefined'}}
        )
        == 'Scooter'
    )
    assert (
        object_type_from_id(
            'ObjaScooter|4|5', {'ObjaScooter|4|5': {'category': 'ObjaScooter'}}
        )
        == 'Scooter'
    )
    assert (
        object_type_from_id(
            'Objaverse_Lamp|1', {'Objaverse_Lamp|1': {'category': 'Undefined'}}
        )
        == 'Lamp'
    )
    assert (
        object_type_from_id('FloorLamp|4|2', {'FloorLamp|4|2': {'category': 'FloorLamp'}})
        == 'Floor Lamp'
    )
    assert object_type_from_id('Cup|1') == 'Cup'


def test_verbose_preamble_uses_object_room_not_agent():
    from cm_benchmark.generation.planner import PlannedFact

    episode = {
        'object_catalog': {},
        'steps': [
            {
                'step': 0,
                'current_room_type': 'Kitchen',
                'current_room': 'room|2',
                'visible_objects': {
                    'Chair|1': {
                        'category': 'Chair',
                        'position': [0.0, 0.0, 1.0],
                        'room_type': 'LivingRoom',
                        'room_id': 'room|4',
                    }
                },
            }
        ],
    }
    fact = PlannedFact(
        construct='egocentric_encoding',
        status='ok',
        query_step=0,
        encoding_step=0,
        queried_object_id='Chair|1',
        answer_label='ahead of you',
        extra={'object_type': 'Chair'},
    )
    preamble = build_verbose_preamble(episode, fact)
    assert 'LivingRoom' in preamble
    assert 'Kitchen' not in preamble


def test_verbose_preamble_does_not_leak_answer(tiny_episode):
    facts = plan_episode(tiny_episode, constructs=['egocentric_encoding'], max_per_construct=1)
    fact = facts[0]
    preamble = build_verbose_preamble(tiny_episode, fact)
    assert fact.answer_label.lower() not in preamble.lower()


def test_verbose_preamble_omits_spatial_relations(delayed_episode):
    """SWM/ID verbose may name co-visible types — never ego bearings/relations."""
    facts = plan_episode(
        delayed_episode, constructs=['spatial_working_memory'], max_per_construct=1
    )
    if not facts or facts[0].status != 'ok':
        pytest.skip('no SWM fact on delayed episode')
    fact = facts[0]
    preamble = build_verbose_preamble(delayed_episode, fact).lower()
    assert 'the frames show' in preamble
    # No unseen objects, and the queried object is left to the question.
    assert 'no longer in view' not in preamble
    assert 'in the scene' not in preamble and 'previously noticed' not in preamble
    assert '(to your' not in preamble
    assert 'ahead of you' not in preamble
    assert 'behind you' not in preamble
    assert 'to your left' not in preamble
    assert 'to your right' not in preamble


def test_verbose_scene_detail_scoped_to_taxonomy_exception(tiny_episode):
    """Class-1 verbose must not dump other object names (shared_rules default)."""
    facts = plan_episode(tiny_episode, constructs=['egocentric_encoding'], max_per_construct=1)
    fact = facts[0]
    if fact.status != 'ok':
        pytest.skip('no egocentric fact')
    step = tiny_episode['steps'][fact.query_step]
    other_types = [
        object_type_from_id(oid, {oid: odata}).lower()
        for oid, odata in (step.get('visible_objects') or {}).items()
        if oid != fact.queried_object_id
    ]
    preamble = build_verbose_preamble(tiny_episode, fact).lower()
    assert 'you can see' not in preamble
    assert 'also visible' not in preamble
    for typ in other_types:
        assert typ not in preamble, f'unexpected other-object name {typ!r} in class-1 verbose'


def test_core_question_covers_active_template_placeholders():
    """Guard against KeyError when formatting templates."""
    from cm_benchmark.generation.planner import PlannedFact

    from cm_benchmark.generation.constructs import template_count

    for construct, modes in (
        ('egocentric_encoding', [None]),
        ('invisible_displacement', ['recall_direction', 'swap']),
        ('spatial_updating', [None]),
        ('route_knowledge', [None]),
        ('survey_based_route_planning', [None]),
        ('perspective_taking', [None]),
        ('spatial_working_memory', ['recall_relation', 'recall_count']),
    ):
        for mode in modes:
            n_tmpl = max(1, template_count(construct, mode))
            for tidx in range(n_tmpl):
                tmpl = select_template(construct, template_mode=mode, index=tidx)
                assert isinstance(tmpl, str)
                fact = PlannedFact(
                    construct=construct,
                    status='ok',
                    query_step=5,
                    encoding_step=2,
                    queried_object_id='Cup|1',
                    reference_object_id='Table|1',
                    answer_label='to your left',
                    extra={
                        'object_type': 'Cup',
                        'object_category': 'Cup',
                        'reference_object': 'Table',
                        'source': 'Kitchen',
                        'goal': 'LivingRoom',
                        'A': 'Armchair',
                        'B': 'Sofa',
                        'C': 'Lamp',
                        'new_location': 'Shelf',
                        'other_object_type': 'Plate',
                        'condition': 'the door is closed',
                        'k': 3,
                        'template_mode': mode,
                        'template_index': tidx,
                        'disambiguator': '',
                    },
                )
                q = _core_question(fact)
                assert '{object' not in q
                assert '{k}' not in q
                assert '{disambiguator}' not in q
                assert '{new_location}' not in q
                assert '{other_object_type}' not in q
                assert '{A}' not in q and '{C}' not in q
                assert tmpl.split('{')[0] in q or 'Cup' in q or 'Kitchen' in q or 'Armchair' in q
                # Unique category → no referring phrase / no double spaces around type.
                if '{disambiguator}' in tmpl:
                    assert 'Cup  ' not in q
                    assert 'close to' not in q.lower()


def test_class4_reference_answers_score_success_and_report_frames(
    u_corridor_episode, two_room_episode
):
    """Every emitted route/survey reference must succeed; report frame/gap/turns."""
    from cm_benchmark.generation.config import get_generation_config
    from cm_benchmark.generation.nav_graph import (
        score_route_action_sequence,
        score_survey_action_sequence,
    )
    from cm_benchmark.generation.planner import (
        _load_nav_graph_or_none,
        _rotation_deg,
        plan_route_knowledge,
        plan_survey_based_route_planning,
    )

    max_gap = get_generation_config().frames.max_gap_steps
    route_facts = _free_action(plan_route_knowledge(u_corridor_episode, max_items=2))
    survey_facts = _free_action(plan_survey_based_route_planning(two_room_episode, max_items=2))
    assert route_facts, 'U-corridor must yield route items'
    ndtw_vals: list[float] = []
    rows: list[dict] = []

    graph_r = _load_nav_graph_or_none(u_corridor_episode)
    for fact in route_facts:
        extra = fact.extra or {}
        scored = score_route_action_sequence(
            graph_r,
            extra['source_node'],
            extra['goal_node'],
            extra['action_sequence'],
            [tuple(e) for e in extra['traversed_edges']],
            start_heading_deg=extra['start_heading_deg'],
            start_pos=extra.get('start_pos'),
            goal_pos=extra.get('goal_pos'),
            rotation_deg=_rotation_deg(u_corridor_episode),
        )
        assert scored['success'] is True
        assert scored['ndtw'] == pytest.approx(1.0)
        ndtw_vals.append(float(scored['ndtw']))
        gap = int(extra.get('max_shown_gap_steps') or 0)
        assert gap <= max_gap
        rows.append(
            {
                'construct': 'route_knowledge',
                'shown_frame_steps': extra.get('shown_frame_steps'),
                'max_shown_gap_steps': gap,
                'turns_covered': extra.get('turns_covered'),
            }
        )

    if survey_facts:
        graph_s = _load_nav_graph_or_none(two_room_episode)
        for fact in survey_facts:
            extra = fact.extra or {}
            scored = score_survey_action_sequence(
                graph_s,
                extra['source_node'],
                extra['goal_node'],
                extra['action_sequence'],
                [tuple(e) for e in extra['viewed_edges']],
                [tuple(e) for e in extra['traversed_edges']],
                start_heading_deg=extra['start_heading_deg'],
                start_pos=extra.get('start_pos'),
                goal_pos=extra.get('goal_pos'),
                rotation_deg=_rotation_deg(two_room_episode),
            )
            assert scored['success'] is True
            gap = int(extra.get('max_shown_gap_steps') or 0)
            assert gap <= max_gap
            rows.append(
                {
                    'construct': 'survey_based_route_planning',
                    'shown_frame_steps': extra.get('shown_frame_steps'),
                    'max_shown_gap_steps': gap,
                    'turns_covered': extra.get('turns_covered'),
                }
            )

    assert rows
    assert sum(ndtw_vals) / len(ndtw_vals) == pytest.approx(1.0)
    for row in rows:
        assert row['shown_frame_steps']
        assert row['turns_covered'] is not None


def test_class4_templates_match_taxonomy_wording():
    from cm_benchmark.generation.constructs import pick_template_index, template_count

    route = select_template('route_knowledge')
    assert route == select_template('route_knowledge', 'route_mc')
    assert '{i}' in route and '{j}' in route
    assert '{source}' not in route and '{goal}' not in route
    assert 'which route retraces the walk you took' in route.lower()
    assert 'move_ahead' not in route
    free = select_template('route_knowledge', 'action_sequence')
    assert 'the {source}' in free and 'the {goal}' in free
    assert 'retrace the route you walked' in free.lower()

    assert template_count('survey_based_route_planning', 'route_mc') == 1
    assert 'list the actions' in select_template('survey_based_route_planning', 'action_sequence').lower()
    survey = select_template('survey_based_route_planning', index=0)
    assert '{i}' in survey and '{j}' in survey
    assert 'the {source}' in survey and 'the {goal}' in survey
    assert 'the end point is your position in frame {j}' in survey.lower()
    assert 'shortest' not in survey.lower()
    assert 'move_ahead' not in survey
    assert pick_template_index('survey_based_route_planning', None, 'a', 'b') == 0


def test_class4_slide_panel_shows_source_goal_path_and_scoring():
    from cm_benchmark.generation.slide_copy import class4_slide_panel

    route = class4_slide_panel(
        'route_knowledge',
        {
            'source': 'Chair',
            'goal': 'Table',
            'path_nodes': ['n0', 'n1', 'n2', 'n3'],
            'action_sequence': ['move_ahead', 'rotate_left', 'move_ahead'],
            'hop_count': 3,
        },
    )
    assert 'Chair' in route['task'] and 'Table' in route['task']
    assert 'Retrace' in route['task']
    assert 'n0' not in route['path'] and 'n3' not in route['path']
    assert '↑' in route['path'] and '←' in route['path']
    assert 'bbox center' in route['actions']
    assert 'SDTW' in route['scoring']
    assert 'diagnostic' in route['scoring']

    survey = class4_slide_panel(
        'survey_based_route_planning',
        {'source': 'Door', 'goal': 'Window', 'path_nodes': ['a', 'b']},
        answer='move_ahead → rotate_right → move_ahead',
    )
    assert 'Plan' in survey['task']
    assert 'Door' in survey['task'] and 'Window' in survey['task']
    assert 'viewed' in survey['graph']
    assert 'success' in survey['scoring']
    assert 'diagnostic' in survey['scoring']
    assert '↑' in survey['path'] and '→' in survey['path']


def test_core_question_includes_disambiguator_only_when_set():
    from cm_benchmark.generation.planner import PlannedFact

    fact = PlannedFact(
        construct='egocentric_encoding',
        status='ok',
        query_step=0,
        encoding_step=0,
        queried_object_id='Chair|1',
        answer_label='ahead of you',
        extra={
            'object_type': 'Chair',
            'disambiguator': ' close to the Bread',
        },
    )
    q = _core_question(fact)
    assert 'the Chair close to the Bread relative to you' in q


def test_resolve_referring_disambiguator_unique_and_duplicate():
    from cm_benchmark.generation.constructs import resolve_referring_disambiguator

    def _vis(cat, pos, *, area=2000, side=40, pix=500, mark_xy=(40, 30)):
        row = {
            'category': cat,
            'position': pos,
            'bbox_area': area,
            'min_side': side,
            'visible_pixels': pix,
        }
        if mark_xy is not None:
            row['mark_xy'] = list(mark_xy)
        return row

    unique_step = {
        'visible_objects': {
            'Cup|1': _vis('Cup', [0.0, 0.0, 1.0]),
            'Bread|1': _vis('Bread', [0.5, 0.0, 1.0]),
        }
    }
    assert resolve_referring_disambiguator(unique_step, 'Cup|1') == ''

    # Clear margin: Chair|1 next to Bread, Chair|2 far away
    dup_step = {
        'visible_objects': {
            'Chair|1': _vis('Chair', [0.0, 0.0, 1.0]),
            'Chair|2': _vis('Chair', [3.0, 0.0, 1.0]),
            'Bread|1': _vis('Bread', [0.1, 0.0, 1.0]),
        }
    }
    phrase = resolve_referring_disambiguator(
        dup_step, 'Chair|1', {'heading': 0.0}
    )
    assert phrase == ' close to the Bread'

    # Tiny margin only — proximity fails, numbered mark is the fallback
    tight = {
        'visible_objects': {
            'Chair|1': _vis('Chair', [0.0, 0.0, 1.0]),
            'Chair|2': _vis('Chair', [0.4, 0.0, 1.0]),
            'Bread|1': _vis('Bread', [0.1, 0.0, 1.0]),
        }
    }
    assert resolve_referring_disambiguator(tight, 'Chair|1') in (
        ' marked with the number 1', ' marked with the number 2'
    )

    # Landmark too small in FOV — proximity fails, mark fallback
    tiny_lm = {
        'visible_objects': {
            'Chair|1': _vis('Chair', [0.0, 0.0, 1.0]),
            'Chair|2': _vis('Chair', [3.0, 0.0, 1.0]),
            'Bread|1': _vis('Bread', [0.1, 0.0, 1.0], area=50, side=5, pix=20),
        }
    }
    assert resolve_referring_disambiguator(tiny_lm, 'Chair|1') in (
        ' marked with the number 1', ' marked with the number 2'
    )

    # No unique landmark → mark (not a landmark-relative direction)
    bare_dups = {
        'visible_objects': {
            'Chair|1': _vis('Chair', [0.0, 0.0, 1.0]),
            'Chair|2': _vis('Chair', [2.0, 0.0, 1.0]),
        }
    }
    assert resolve_referring_disambiguator(bare_dups, 'Chair|1') in (
        ' marked with the number 1', ' marked with the number 2'
    )

    no_point = {
        'visible_objects': {
            'Chair|1': _vis('Chair', [0.0, 0.0, 1.0], mark_xy=None),
            'Chair|2': _vis('Chair', [2.0, 0.0, 1.0], mark_xy=None),
        }
    }
    assert resolve_referring_disambiguator(no_point, 'Chair|1') is None

    # More instances than mark_max_ids → skip
    overflow = {
        'visible_objects': {
            f'Chair|{i}': _vis('Chair', [float(i), 0.0, 1.0]) for i in range(1, 9)
        }
    }
    assert resolve_referring_disambiguator(overflow, 'Chair|1') is None


@pytest.mark.parametrize(
    'construct', ['spatial_working_memory', 'spatial_updating']
)
def test_trajectory_hooks_are_scoped_to_item_frames(delayed_episode, construct):
    items = generate_items_for_episode(
        delayed_episode,
        constructs=[construct],
        max_per_construct=1,
        styles=('concise',),
    )
    ok = [i for i in items if i.get('status') == 'ok']
    if not ok:
        pytest.skip(f'no ok {construct} item')
    item = ok[0]

    poses = item.get('agent_trajectory')
    assert poses, 'expected pose per item frame'
    assert len(poses) == len(item['image_paths'])
    assert len(poses) <= len(delayed_episode['agent_trajectory'])
    for pose in poses:
        assert set(pose) <= {'step', 'x', 'z', 'heading'}
        assert {'x', 'z', 'heading'} <= set(pose)
        assert 'position' not in pose and 'rotation' not in pose
        assert 'image_path' not in pose

    actions = item.get('agent_actions') or []
    steps = [a['step'] for a in actions]
    assert all(item['encoding_step'] < s <= item['query_step'] for s in steps)
    assert len(actions) <= item['query_step'] - item['encoding_step']
    for act in actions:
        assert 'action' in act
        assert set(act) <= {'step', 'action', 'degrees'}
        assert 'position' not in act and 'rotation' not in act


def test_route_knowledge_does_not_leak_action_list(folder_episode):
    items = generate_items_for_episode(
        folder_episode,
        constructs=['route_knowledge'],
        max_per_construct=1,
        styles=('concise',),
    )
    ok = [i for i in items if i.get('status') == 'ok']
    if not ok:
        pytest.skip('no ok route item')
    assert ok[0].get('agent_actions') is None
    assert ok[0].get('options') == {}
    assert 'move_ahead' in (ok[0].get('answer') or '')


def test_write_items_json(folder_episode, tmp_path):
    from cm_benchmark.generation.episode_io import write_items

    items = generate_items_for_episode(
        folder_episode,
        constructs=['egocentric_encoding', 'invisible_displacement', 'perspective_taking'],
        max_per_construct=1,
        styles=('concise',),
    )
    out = write_items(items, tmp_path / 'items.json')
    assert out.is_file()
    import json

    data = json.loads(out.read_text())
    assert data['n_items'] == len(items)


def test_generate_items_reads_nav_json_root(folder_episode, tmp_path):
    """Nav output root in, one items file per scene subfolder out."""
    import json

    from cm_benchmark.generation.generate_items import main

    nav = tmp_path / 'nav_data'
    for scene in ('house_007514', 'house_001030'):
        episode = dict(folder_episode)
        episode['scene'] = scene
        meta = dict(episode.get('episode_meta') or {})
        meta['scene_id'] = scene
        episode['episode_meta'] = meta
        dest = nav / scene / f'nav_{scene}.json'
        dest.parent.mkdir(parents=True)
        dest.write_text(json.dumps(episode))

    out = tmp_path / 'items'
    # Tiny fixture objects sit below the 1% named-object floor; this test is about file layout.
    no_floor = tmp_path / 'no_floor.yaml'
    no_floor.write_text('visibility:\n  named_min_frame_fraction: 0.0\n')
    main([
        '--episode_json', str(nav),
        '--output_path', str(out),
        '--config', str(no_floor),
        '--constructs', 'egocentric_encoding',
        '--max_per_construct', '1',
        '--styles', 'concise',
    ])
    written = sorted(p.relative_to(out).as_posix() for p in out.rglob('*.json'))
    assert written == [
        'house_001030/items_house_001030.json',
        'house_007514/items_house_007514.json',
    ]
    total = 0
    for scene in ('house_007514', 'house_001030'):
        payload = json.loads((out / scene / f'items_{scene}.json').read_text())
        total += payload['n_items']
        if payload['items']:
            assert payload['items'][0]['scene_id'] == scene
    assert total >= 1


@pytest.mark.parametrize('workers', ['1', '2'])
def test_generate_items_batches_and_resume(folder_episode, tmp_path, monkeypatch, capsys, workers):
    """Provisional files appear per batch; a rerun reuses scenes and gives the same files."""
    import json

    from cm_benchmark.generation import generate_items as gi

    nav = tmp_path / 'nav_data'
    scenes = ('house_000001', 'house_000002', 'house_000003')
    for scene in scenes:
        episode = dict(folder_episode)
        episode['scene'] = scene
        episode['episode_meta'] = dict(episode.get('episode_meta') or {}, scene_id=scene)
        dest = nav / scene / f'nav_{scene}.json'
        dest.parent.mkdir(parents=True)
        dest.write_text(json.dumps(episode))
    no_floor = tmp_path / 'no_floor.yaml'
    no_floor.write_text('visibility:\n  named_min_frame_fraction: 0.0\n')
    out = tmp_path / 'items'
    argv = [
        '--episode_json', str(nav), '--output_path', str(out),
        '--config', str(no_floor), '--constructs', 'egocentric_encoding',
        '--workers', workers,
    ]

    def contents():
        return {p.name: p.read_bytes() for p in sorted(out.rglob('items_*.json'))}

    # Interrupt after the first two scenes: their item files are already there.
    real = gi._iter_scene_results

    def interrupted(jobs, n):
        yield from real(jobs[:2], n)
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(gi, '_iter_scene_results', interrupted)
        with pytest.raises(KeyboardInterrupt):
            gi.main(argv + ['--batch_size', '1'])
    assert len(contents()) == 2

    capsys.readouterr()
    gi.main(argv)
    assert capsys.readouterr().out.count('reused checkpoint') == 2
    resumed = contents()
    assert len(resumed) == 3
    assert sum(json.loads(v)['n_items'] for v in resumed.values()) > 0

    # An uninterrupted run from scratch gives identical bytes.
    import shutil

    shutil.rmtree(tmp_path / 'items_checkpoints')
    shutil.rmtree(out)
    gi.main(argv + ['--batch_size', '1'])
    assert 'reused checkpoint' not in capsys.readouterr().out
    assert contents() == resumed

    # A changed setting invalidates every checkpoint.
    gi.main(argv + ['--styles', 'concise'])
    assert 'reused checkpoint' not in capsys.readouterr().out


def _write_fake_items(root: Path, scene: str) -> Path:
    dest = root / scene / f'items_{scene}.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text('{"n_items": 0, "items": []}')
    return dest.resolve()


def test_list_item_jsons_from_generate_items_root(tmp_path):
    from cm_benchmark.generation.episode_io import list_item_jsons

    root = tmp_path / 'items'
    first = _write_fake_items(root, 'house_007514')
    second = _write_fake_items(root, 'house_001030')
    assert list_item_jsons(root) == [second, first]


def test_list_item_jsons_scene_folder_or_file(tmp_path):
    from cm_benchmark.generation.episode_io import list_item_jsons

    dest = _write_fake_items(tmp_path / 'items', 'house_007514')
    assert list_item_jsons(dest.parent) == [dest]
    assert list_item_jsons(dest) == [dest]


def test_balance_round_robin_three_scenes():
    """Per-scene cap, then a seeded round-robin, then the label cap."""
    from cm_benchmark.generation.generate_items import balance_scene_items

    def _pair(scene: str, index: int, label: str, letter: str) -> list[dict]:
        item_id = f'{scene}_{index}'
        base = {
            'construct': 'egocentric_encoding',
            'status': 'ok',
            'scene_id': scene,
            'options': {letter: label},
            'answer': letter,
            'context': {},
        }
        return [
            {**base, 'item_id': item_id, 'question_style': 'concise', 'paired_item_id': item_id + '_v'},
            {**base, 'item_id': item_id + '_v', 'question_style': 'verbose', 'paired_item_id': item_id},
        ]

    def _scenes(label_of) -> list[tuple[str, list[dict]]]:
        built = []
        for scene in ('scene_a', 'scene_b', 'scene_c'):
            items = []
            for index in range(5):
                label, letter = label_of(scene, index)
                items.extend(_pair(scene, index, label, letter))
            items.append(
                {
                    'item_id': f'{scene}_alloc',
                    'construct': 'allocentric_encoding',
                    'status': 'unsupported',
                    'question_style': 'concise',
                    'scene_id': scene,
                    'options': {},
                    'answer': None,
                }
            )
            built.append((scene, items))
        return built

    def _concise(result, construct='egocentric_encoding'):
        return {
            name: [
                item
                for item in items
                if item['construct'] == construct
                and item.get('question_style') != 'verbose'
                and item['status'] == 'ok'
            ]
            for name, items in result
        }

    varied = _scenes(lambda scene, index: (f'{scene}-{index}', 'ABCD'[index % 4]))
    spread = balance_scene_items(
        varied,
        max_per_construct=1,
        max_per_scene=2,
        max_label_share=0.4,
        seed=0,
    )
    assert {name: len(rows) for name, rows in _concise(spread).items()} == {
        'scene_a': 1,
        'scene_b': 1,
        'scene_c': 1,
    }
    for _name, items in spread:
        ids = {item['item_id'] for item in items}
        for item in items:
            if item.get('question_style') == 'concise' and item['status'] == 'ok':
                assert item['paired_item_id'] in ids
        alloc = [item for item in items if item['construct'] == 'allocentric_encoding']
        assert len(alloc) == 1 and alloc[0]['status'] == 'unsupported'
    again = balance_scene_items(
        varied,
        max_per_construct=1,
        max_per_scene=2,
        max_label_share=0.4,
        seed=0,
    )
    assert [[item['item_id'] for item in items] for _name, items in again] == [
        [item['item_id'] for item in items] for _name, items in spread
    ]

    capped = balance_scene_items(
        varied,
        max_per_construct=10,
        max_per_scene=2,
        max_label_share=0.4,
        seed=1,
    )
    assert {name: len(rows) for name, rows in _concise(capped).items()} == {
        'scene_a': 2,
        'scene_b': 2,
        'scene_c': 2,
    }

    mono = _scenes(lambda _scene, _index: ('left', 'A'))
    trimmed = balance_scene_items(
        mono,
        max_per_construct=4,
        max_per_scene=2,
        max_label_share=0.4,
        seed=0,
    )
    kept = [
        item
        for _name, items in trimmed
        for item in items
        if item['status'] == 'ok' and item.get('question_style') != 'verbose'
    ]
    assert len(kept) == 1
    assert kept[0]['options'][kept[0]['answer']] == 'left'


def test_list_item_jsons_missing(tmp_path):
    from cm_benchmark.generation.episode_io import list_item_jsons

    empty = tmp_path / 'items'
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match='items_<scene>.json'):
        list_item_jsons(empty)
    with pytest.raises(NotADirectoryError):
        list_item_jsons(tmp_path / 'missing')


def test_generate_items_several_roots_and_sample(folder_episode, tmp_path):
    """Scenes from several nav roots; --sample_scenes draws a seeded subset; clashes fail."""
    import json

    from cm_benchmark.generation.generate_items import main

    def write_scene(root, scene):
        episode = dict(folder_episode)
        episode['scene'] = scene
        episode['episode_meta'] = dict(episode.get('episode_meta') or {}, scene_id=scene)
        dest = root / scene / f'nav_{scene}.json'
        dest.parent.mkdir(parents=True)
        dest.write_text(json.dumps(episode))

    root_a, root_b = tmp_path / 'server_a', tmp_path / 'server_b'
    for scene in ('house_000001', 'house_000002'):
        write_scene(root_a, scene)
    for scene in ('house_000003', 'house_000004'):
        write_scene(root_b, scene)
    no_floor = tmp_path / 'no_floor.yaml'
    no_floor.write_text('visibility:\n  named_min_frame_fraction: 0.0\n')
    common = ['--config', str(no_floor), '--constructs', 'egocentric_encoding',
              '--styles', 'concise']

    def run(out, *extra):
        main(['--episode_json', str(root_a), str(root_b), '--output_path', str(out),
              *common, *extra])
        return sorted(p.parent.name for p in out.rglob('items_*.json'))

    assert run(tmp_path / 'all') == [
        'house_000001', 'house_000002', 'house_000003', 'house_000004']

    picked = run(tmp_path / 's1', '--sample_scenes', '2', '--sample_seed', '3')
    assert len(picked) == 2
    assert run(tmp_path / 's2', '--sample_scenes', '2', '--sample_seed', '3') == picked
    manifest = json.loads((tmp_path / 's1' / 'sample_scenes.json').read_text())
    assert manifest['n_available'] == 4
    assert sorted(manifest['scenes']) == picked

    write_scene(root_b, 'house_000001')
    with pytest.raises(SystemExit):
        run(tmp_path / 'clash')
