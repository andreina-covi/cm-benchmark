"""Task planner: select construct-eligible facts from episode GT (deterministic)."""

from __future__ import annotations

import bisect
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import networkx as nx

from cm_benchmark.generation.config import get_generation_config, legacy_constant
from cm_benchmark.generation.difficulty import difficulty_tier
from cm_benchmark.generation.disambiguation import (
    _aabb_minmax,
    active_margin_m,
    aggregate_disambiguation,
    object_aabb_gap_m,
    passing_objects_in_frames,
    resolve_named_objects,
)
from cm_benchmark.generation.synsets import (
    confusable_components,
    confusable_group_of,
    group_is_unique,
    objects_are_confusable,
    type_of,
)
from cm_benchmark.generation.constructs import (
    EGO_DIRECTION_OPTIONS,
    HEADING_OPTIONS,
    MIRRORED_LR,
    PT_DIRECTION_OPTIONS,
    OPPOSITE,
    ORTHOGONAL,
    camera_size_wh,
    find_ego_edge,
    fov_metrics_ok,
    never_named,
    is_fov_step,
    humanize_receptacle,
    imagined_perspective_label,
    signed_rel_bearing_deg_xz,
    net_pose_changed,
    object_type_from_id,
    pick_template_index,
    resolve_referring_disambiguator,
    step_by_index,
    xyz_as_dict,
)
from cm_benchmark.generation.geometry import (
    agent_pose_at_step,
    ego_bearing_deg,
    ego_label_from_world_pose,
    near_cardinal,
    off_axis_deg,
    point_in_camera_frustum,
)
from cm_benchmark.generation.nav_graph import (
    nearest_node_xz,
    calibrate_view_radius_m,
    continuous_bfs_actions,
    continuous_bfs_to_goals,
    count_direction_changes,
    episode_motion,
    follow_path_actions,
    format_nav_actions,
    node_within_goal_tolerance,
    path_exists,
    path_start_heading_deg,
    path_to_nav_actions,
    sanitize_world_layout,
    score_route_action_sequence,
    score_survey_action_sequence,
    shortest_path,
    simulate_nav_action_sequence,
    snap_landmark_to_graph,
    snap_to_nearest_of,
    snap_trajectory_to_graph,
    subgraph_from_traversed_edges,
    trajectory_snap_tolerance,
    traversed_edges_from_snapped,
    traversed_node_ids,
    viewed_edges_from_trajectory,
    xz_reaches_goal,
)
from cm_benchmark.generation.route_mc import (
    FLIP,
    TURN_SIGN,
    consensus_pick,
    point_box_gap_xz,
    route_distractors,
    turn_clusters,
    turn_label,
)
from cm_benchmark.generation.route_replay import (
    collapse_rotations,
    recorded_actions_between,
    recorded_steps_between,
)
from cm_benchmark.generator.visibility_filters import (
    apply_question_visibility_to_episode,
    visibility_model_from_episode,
)


def _cfg():
    """Active generation config (quality numbers)."""
    return get_generation_config()


def _id_encode_fov() -> dict[str, float]:
    """Soft FOV kwargs for invisible-displacement encode when no DecisionTree is loaded."""
    return _cfg().visibility.id_encode.as_kwargs()


def _n_options() -> int:
    return _cfg().options.n_options


@dataclass
class PlannedFact:
    """Locked spatial fact for one item (before wording)."""

    construct: str
    status: str  # ok | thin | unsupported
    query_step: Optional[int] = None
    encoding_step: Optional[int] = None
    queried_object_id: Optional[str] = None
    reference_object_id: Optional[str] = None
    answer_label: Optional[str] = None
    answer_source: Optional[list[str]] = None
    image_paths: list[str] = None
    options_pool: list[str] = None
    distractor_seeds: list[str] = None
    displacement_event: Optional[dict] = None
    reason: Optional[str] = None
    extra: Optional[dict] = None

    def __post_init__(self):
        """Replace None list/dict fields with fresh empty containers."""
        if self.image_paths is None:
            self.image_paths = []
        if self.options_pool is None:
            self.options_pool = []
        if self.distractor_seeds is None:
            self.distractor_seeds = []
        if self.extra is None:
            self.extra = {}


def _img(step: Optional[dict]) -> list[str]:
    """The step's frame path as a 0/1-element list (lets callers concatenate)."""
    p = (step or {}).get('image_path')
    return [p] if p else []


def merge_role_images(
    pairs: Sequence[tuple[Sequence[str], str]],
) -> tuple[list[str], list[str]]:
    """Dedup image paths in order; merge role labels when the same path repeats.

    ``pairs`` is ``[(paths, role), ...]``. Returns ``(paths, roles)`` aligned.
    """
    paths: list[str] = []
    roles: list[str] = []
    index: dict[str, int] = {}
    for imgs, role in pairs:
        label = str(role or '').strip() or 'view'
        for p in imgs:
            if not p:
                continue
            if p in index:
                i = index[p]
                if label not in roles[i]:
                    roles[i] = f'{roles[i]} + {label}'
            else:
                index[p] = len(paths)
                paths.append(p)
                roles.append(label)
    return paths, roles


def _step_for_image_path(episode: dict, path: str) -> Optional[int]:
    """Step index whose ``image_path`` is ``path``, or None.

    Full-path match first. A unique basename in this episode also matches, so
    marked copies named ``img_12.png`` still bind to that step.
    """
    text = str(path or '')
    if not text:
        return None
    for step in episode.get('steps') or []:
        if step.get('image_path') == text:
            return int(step['step'])
    name = Path(text).name
    hits = [
        int(step['step'])
        for step in episode.get('steps') or []
        if step.get('image_path') and Path(str(step['image_path'])).name == name
    ]
    return hits[0] if len(hits) == 1 else None


def _named_ids_for_fact(episode: dict, fact: PlannedFact, frames: list[int]) -> list[str]:
    """Object ids the question names (queried, landmarks, ID dest / partner)."""
    extra = fact.extra or {}
    ids: list[str] = []

    def add(oid):
        if oid and oid not in ids:
            ids.append(oid)

    add(fact.queried_object_id)
    for key in (
        'swap_partner_id',
        'floor_anchor_id',
        'destination_landmark_id',
        'landmark_a_id',
        'landmark_b_id',
        'landmark_c_id',
        'source_landmark_id',
        'goal_landmark_id',
    ):
        add(extra.get(key))
    for oid in extra.get('turn_landmark_ids') or []:
        add(oid)
    to_r = extra.get('to_receptacle')
    if to_r and not _is_floor_receptacle(to_r) and not extra.get('destination_landmark_id'):
        for si in frames:
            step = step_by_index(episode, si)
            if not step:
                continue
            oid = _visible_oid_matching(step, to_r)
            if oid:
                add(oid)
                extra['destination_landmark_id'] = oid
                break
    return ids


def _named_ids_confusable(episode: dict, obj_ids: Sequence[str]) -> bool:
    """True when two different named objects are confusable under the synset rule."""
    ids = [oid for oid in dict.fromkeys(obj_ids) if oid]
    for i, left in enumerate(ids):
        for right in ids[i + 1 :]:
            if objects_are_confusable(episode, left, right):
                return True
    return False


_PASSAGE_STEMS = frozenset({'door', 'doorway', 'doorframe'})


def _is_passage_landmark(obj_id: str, category: Optional[str] = None) -> bool:
    """Doors and doorways. SPOC ``salient_landmarks`` does not use them as endpoints."""
    stem = (category or str(obj_id).split('|')[0]).strip().lower()
    if stem in _PASSAGE_STEMS:
        return True
    lowered = str(obj_id).lower()
    return lowered.startswith(('door|', 'doorway|', 'doorframe|'))


def _salient_floor_landmark_ids(episode: dict) -> Optional[set[str]]:
    """Floor-standing endpoint ids from ``world_layout`` landmarks.

    That list is the collector's ``salient_landmarks`` set: non-pickupable
    objects whose box sits on the floor. Passages are removed. ``None`` means
    the episode has no layout list, so callers keep every non-passage landmark
    (unit fixtures).
    """
    layout = (episode.get('world_layout') or {}).get('landmarks') or []
    if not layout:
        return None
    ids: set[str] = set()
    for lm in layout:
        if not isinstance(lm, dict):
            continue
        oid = lm.get('landmark_id') or lm.get('obj_id')
        if not oid:
            continue
        category = lm.get('obj-type') or lm.get('category')
        if _is_passage_landmark(str(oid), None if category is None else str(category)):
            continue
        ids.add(str(oid))
    return ids


def _rewrite_fact_names(fact: PlannedFact, names: dict) -> None:
    """Overwrite display phrases on ``fact.extra`` from whole-item results."""
    extra = fact.extra or {}
    qid = fact.queried_object_id
    if extra.get('landmark_a_id') in names:
        extra['A'] = names[extra['landmark_a_id']].display_name
        extra['source'] = extra['A']
    if extra.get('landmark_b_id') in names:
        extra['B'] = names[extra['landmark_b_id']].display_name
        extra['goal'] = extra['B']
    if extra.get('landmark_c_id') in names:
        extra['C'] = names[extra['landmark_c_id']].display_name
        extra['object_type'] = extra['C']
    if extra.get('source_landmark_id') in names:
        extra['source'] = names[extra['source_landmark_id']].display_name
        extra['A'] = extra['source']
    if extra.get('goal_landmark_id') in names:
        extra['goal'] = names[extra['goal_landmark_id']].display_name
        extra['B'] = extra['goal']
        extra['object_type'] = extra['goal']
    if extra.get('swap_partner_id') in names:
        extra['other_object_type'] = names[extra['swap_partner_id']].display_name
    if extra.get('floor_anchor_id') in names:
        extra['floor_anchor_landmark'] = names[extra['floor_anchor_id']].display_name
        extra['new_location'] = humanize_receptacle(
            extra.get('to_receptacle'),
            floor_anchor_landmark=extra['floor_anchor_landmark'],
        )
    elif extra.get('destination_landmark_id') in names:
        extra['new_location'] = names[extra['destination_landmark_id']].display_name
    if qid in names and fact.construct not in (
        'perspective_taking',
        'route_knowledge',
        'survey_based_route_planning',
    ):
        extra['disambiguator'] = names[qid].phrase
        extra['object_type'] = names[qid].object_type


def _relabel_fact(episode: dict, fact: PlannedFact) -> Optional[PlannedFact]:
    """Re-resolve every named object across the frames the item actually shows."""
    extra = fact.extra if fact.extra is not None else {}
    fact.extra = extra
    frames = [int(s) for s in (extra.get('shown_frame_steps') or [])]
    if not frames:
        frames = [
            si
            for p in (fact.image_paths or [])
            if (si := _step_for_image_path(episode, p)) is not None
        ]
    extra['shown_frame_steps'] = frames
    ids = _named_ids_for_fact(episode, fact, frames)
    if not ids:
        extra.setdefault('disambiguation', 'none')
        extra.setdefault('disambiguation_landmark', None)
        extra.setdefault('marks', {})
        return fact
    names = resolve_named_objects(
        episode, frames or [0], ids, also_ids=_endpoint_sibling_ids(episode, fact)
    )
    if names is None:
        return None
    extra.update(aggregate_disambiguation(names))
    _rewrite_fact_names(fact, names)
    if fact.construct in ('route_knowledge', 'survey_based_route_planning'):
        src_name = extra.get('source')
        goal_name = extra.get('goal')
        if src_name and goal_name and src_name == goal_name:
            return None
        if extra.get('route_steps') and not _rename_route_options(fact, names):
            return None
    return fact


def _rename_route_options(fact: PlannedFact, names: dict) -> bool:
    """Class-4 options with the turn-landmark names of the whole-item pass.

    A duplicate turn landmark gets its proximity phrase or numbered mark here,
    the same one drawn on the frames. False when two turn names collide, a
    turn name equals the source or goal, or the renamed route runs short of
    distractors.
    """
    extra = fact.extra
    steps = dict(extra['route_steps'])
    renamed = [
        (names[oid].display_name if oid in names else name) if oid else None
        for oid, name in zip(steps['landmark_ids'], steps['landmark_names'])
    ]
    shown = [n for n in renamed if n]
    if len(set(shown)) != len(shown) or {extra.get('source'), extra.get('goal')} & set(shown):
        return False
    steps['landmark_names'] = renamed
    options = _route_options(steps, extra.get('route_options_key') or fact.construct)
    if options is None:
        return False
    extra['route_steps'] = steps
    extra['consensus_heuristic_agrees'] = options['consensus_heuristic_agrees']
    fact.answer_label = options['answer_label']
    fact.options_pool = options['options_pool']
    fact.distractor_seeds = options['distractor_seeds']
    return True


def _apply_whole_item_names(episode: dict, facts: list[PlannedFact]) -> list[PlannedFact]:
    """Drop facts that cannot be named across their shown frames."""
    by_c: dict[str, list[PlannedFact]] = {}
    order: list[str] = []
    for fact in facts:
        if fact.construct not in by_c:
            order.append(fact.construct)
            by_c[fact.construct] = []
        by_c[fact.construct].append(fact)
    out: list[PlannedFact] = []
    for construct in order:
        group = by_c[construct]
        kept: list[PlannedFact] = []
        had_ok = False
        dropped_confusable = False
        for fact in group:
            if fact.status != 'ok':
                kept.append(fact)
                continue
            had_ok = True
            frames = [int(s) for s in ((fact.extra or {}).get('shown_frame_steps') or [])]
            named_ids = _named_ids_for_fact(episode, fact, frames)
            if _named_ids_confusable(episode, named_ids):
                dropped_confusable = True
                continue
            updated = _relabel_fact(episode, fact)
            if updated is not None:
                kept.append(updated)
        if had_ok and not any(f.status == 'ok' for f in kept):
            kept.append(
                PlannedFact(
                    construct=construct,
                    status='unsupported',
                    reason=(
                        'confusable_named_objects'
                        if dropped_confusable
                        else 'duplicate_unnameable_across_shown_frames'
                    ),
                )
            )
        out.extend(kept)
    return out


def _images_between(episode: dict, start_step: int, end_step: int) -> list[str]:
    """Every FOV frame in the inclusive step window, in time order.

    A turn or look in place stays in the sequence. Dropping it would hide a
    step the question counts.
    """
    window: list[tuple[int, str]] = []
    for step in episode.get('steps') or []:
        step_idx = int(step['step'])
        if (
            start_step <= step_idx <= end_step
            and step.get('image_path')
            and is_fov_step(episode, step_idx)
        ):
            window.append((step_idx, step['image_path']))
    window.sort(key=lambda pair: pair[0])
    return [path for _step_idx, path in window]


def _fov_step_indices(episode: dict, start_step: int, end_step: int) -> list[int]:
    """FOV steps with an image in the inclusive window, in time order."""
    out: list[int] = []
    for step in episode.get('steps') or []:
        step_idx = int(step['step'])
        if (
            start_step <= step_idx <= end_step
            and step.get('image_path')
            and is_fov_step(episode, step_idx)
        ):
            out.append(step_idx)
    return sorted(set(out))


def _sample_steps_evenly(
    pool: Sequence[int],
    n: int,
    required: Sequence[int],
) -> Optional[list[int]]:
    """Even sample of ``pool``, always keeping ``required``.

    Returns None when a required step is missing from the pool or the required
    set is larger than ``n``. Prefer ``_sample_class4_frames`` for route/survey.
    """
    ordered = sorted({int(s) for s in pool})
    need = sorted({int(s) for s in required})
    if n < 1 or not ordered or any(step not in ordered for step in need):
        return None
    if len(need) > n:
        return None
    if len(ordered) <= n:
        return ordered
    span = len(ordered) - 1
    if n == 1:
        picked = [ordered[0]]
    else:
        picked = [ordered[int(round(i * span / (n - 1)))] for i in range(n)]
    have = set(picked)
    for step in need:
        if step in have:
            continue
        victims = [s for s in have if s not in need]
        if not victims:
            return None
        victim = min(victims, key=lambda s: (abs(s - step), s))
        have.remove(victim)
        have.add(step)
    return sorted(have)


def _is_rotate_action(action) -> bool:
    name = str(action or '').strip().casefold().replace(' ', '_').replace('-', '_')
    return 'rotate' in name or name in {'turn_left', 'turn_right'}


def _rotation_action_steps(episode: dict, t0: int, t1: int) -> list[int]:
    """Successful rotate actions with ``t0 < step <= t1`` (arrival convention)."""
    lo, hi = int(t0), int(t1)
    if hi < lo:
        lo, hi = hi, lo
    out: list[int] = []
    for rec in episode.get('agent_actions') or []:
        try:
            step = int(rec.get('step'))
        except (TypeError, ValueError):
            continue
        if step <= lo or step > hi:
            continue
        if rec.get('action_success') is False:
            continue
        if _is_rotate_action(rec.get('action')):
            out.append(step)
    return out


def _rotation_neighbor_frames(
    pool: Sequence[int], rotation_steps: Sequence[int]
) -> list[int]:
    """FOV frames immediately before and after each rotation step."""
    ordered = sorted({int(s) for s in pool})
    if not ordered:
        return []
    need: set[int] = set()
    for rot in rotation_steps:
        r = int(rot)
        before = [s for s in ordered if s < r]
        after = [s for s in ordered if s >= r]
        if before:
            need.add(before[-1])
        if after:
            need.add(after[0])
    return sorted(need)


def _max_gap_steps(shown: Sequence[int]) -> int:
    steps = [int(s) for s in shown]
    if len(steps) < 2:
        return 0
    return max(steps[i + 1] - steps[i] for i in range(len(steps) - 1))


def _sample_class4_frames(
    pool: Sequence[int],
    n: int,
    required: Sequence[int],
    *,
    max_gap: int,
    straight_pool: Optional[Sequence[int]] = None,
) -> Optional[list[int]]:
    """Class-4 frame pick: lock required, close gaps, fill straight parts evenly.

    Returns None when required steps are missing, exceed ``n``, or the max gap
    between consecutive shown frames cannot be met within the budget.
    """
    ordered = sorted({int(s) for s in pool})
    need = sorted({int(s) for s in required})
    gap_limit = max(1, int(max_gap))
    if n < 1 or not ordered or any(step not in ordered for step in need):
        return None
    if len(need) > n:
        return None
    chosen: set[int] = set(need)
    straight = {
        int(s)
        for s in (straight_pool if straight_pool is not None else ordered)
        if int(s) in set(ordered)
    }

    def _insert_into_largest_gap(prefer_straight: bool) -> bool:
        sorted_chosen = sorted(chosen)
        best: Optional[tuple[int, int, int]] = None  # (gap, lo, hi)
        for lo, hi in zip(sorted_chosen, sorted_chosen[1:]):
            gap = hi - lo
            if gap <= 1:
                continue
            mid_candidates = [s for s in ordered if lo < s < hi]
            if prefer_straight:
                mid_candidates = [s for s in mid_candidates if s in straight] or mid_candidates
            if not mid_candidates:
                continue
            key = (gap, lo, hi)
            if best is None or key > best:
                best = key
        if best is None:
            return False
        _gap, lo, hi = best
        mid_candidates = [s for s in ordered if lo < s < hi]
        if prefer_straight:
            mid_candidates = [s for s in mid_candidates if s in straight] or mid_candidates
        mid = min(mid_candidates, key=lambda s: (abs(s - (lo + hi) / 2.0), s))
        chosen.add(mid)
        return True

    # Prefer closing gaps that exceed the limit, then fill remaining budget.
    while len(chosen) < n:
        sorted_chosen = sorted(chosen)
        oversized = any(
            sorted_chosen[i + 1] - sorted_chosen[i] > gap_limit
            for i in range(len(sorted_chosen) - 1)
        )
        if oversized:
            if not _insert_into_largest_gap(prefer_straight=False):
                break
            continue
        # Remaining budget: even fill on straight segments (else any unused).
        unused_straight = [s for s in ordered if s not in chosen and s in straight]
        unused = unused_straight or [s for s in ordered if s not in chosen]
        if not unused:
            break
        # Pick the unused step farthest from its nearest chosen neighbor.
        def _spread_key(step: int) -> tuple:
            nearest = min(abs(step - c) for c in chosen)
            return (nearest, -step)

        chosen.add(max(unused, key=_spread_key))

    shown = sorted(chosen)
    if any(shown[i + 1] - shown[i] > gap_limit for i in range(len(shown) - 1)):
        return None
    return shown


def _class4_frame_label(index_1based: int, n: int, step: int, role: str) -> str:
    """Human/model label: ``frame i of n, step s`` plus an optional role tag."""
    base = f'frame {int(index_1based)} of {int(n)}, step {int(step)}'
    return f'{base} · {role}' if role else base


def _class4_role_images(
    episode: dict,
    steps: Sequence[int],
    source: str,
    goal: str,
    t_src: int,
    t_goal: int,
) -> tuple[list[str], list[str]]:
    """Frame paths for the sampled steps, labeled ``frame i of n, step s``."""
    pairs: list[tuple[list[str], str]] = []
    n = len(steps)
    for i, step_idx in enumerate(steps, start=1):
        if step_idx == t_src and step_idx == t_goal:
            role = f'source/goal · {source} → {goal}'
        elif step_idx == t_src:
            role = f'source · {source}'
        elif step_idx == t_goal:
            role = f'goal · {goal}'
        else:
            role = 'walk'
        label = _class4_frame_label(i, n, int(step_idx), role)
        pairs.append((_img(step_by_index(episode, int(step_idx))), label))
    return merge_role_images(pairs)


def _drop_repeated_poses(
    episode: dict, steps: Sequence[int], keep: Sequence[int] = ()
) -> list[int]:
    """``steps`` without frames whose agent pose repeats the previous kept frame.

    A failed move or turn leaves position, heading and pitch unchanged, so its
    frame shows the same view again. A step in ``keep`` is never dropped; it
    replaces the frame it repeats unless that frame is kept too.
    """
    poses = {
        int(st['step']): repr(((st.get('agent') or {}).get('position'),
                               (st.get('agent') or {}).get('rotation')))
        for st in episode.get('steps') or []
        if (st.get('agent') or {}).get('position') is not None
    }
    must = {int(s) for s in keep}
    out: list[int] = []
    for step in sorted({int(s) for s in steps}):
        pose = poses.get(step)
        if out and pose is not None and poses.get(out[-1]) == pose:
            if step not in must:
                continue
            if out[-1] not in must:
                out[-1] = step
                continue
        out.append(step)
    return out


def _fits_whole(episode: dict, start_step: int, end_step: int) -> bool:
    """True when every non-repeated frame of the window fits the largest budget."""
    steps = _drop_repeated_poses(
        episode, _fov_step_indices(episode, start_step, end_step), keep=[start_step, end_step]
    )
    return len(steps) <= max(_cfg().frames.budgets)


def _budget_frame_lists(
    pool: Sequence[int],
    required: Sequence[int],
    *,
    straight_pool: Optional[Sequence[int]] = None,
    sample: bool = True,
) -> list[tuple[list[int], list[int]]]:
    """``(shown_steps, budgets)`` for each distinct frame list over ``frames.budgets``.

    A pool that fits a budget is shown whole. With ``sample`` false, a longer
    pool is not offered at that budget. Otherwise it is sampled with every
    required step kept and consecutive shown frames at most
    ``frames.max_gap_steps`` pool frames apart; a budget that cannot meet that
    is not offered. Budgets that give the same frame list share one entry.
    Ordered by smallest budget.
    """
    frames_cfg = _cfg().frames
    ordered = sorted({int(s) for s in pool})
    # Sample over pool positions, so frames dropped as repeats are not a gap.
    pos = {step: i for i, step in enumerate(ordered)}
    straight = None if straight_pool is None else [pos[int(s)] for s in straight_pool if int(s) in pos]
    need = [pos.get(int(s), -1) for s in required]
    groups: dict[tuple[int, ...], list[int]] = {}
    for budget in frames_cfg.budgets:
        if len(ordered) <= budget:
            shown = ordered
        elif not sample or -1 in need:
            shown = None
        else:
            picked = _sample_class4_frames(
                list(range(len(ordered))),
                int(budget),
                need,
                max_gap=int(frames_cfg.max_gap_steps),
                straight_pool=straight,
            )
            shown = [ordered[i] for i in picked] if picked else None
        if shown:
            groups.setdefault(tuple(shown), []).append(int(budget))
    return [(list(steps), budgets) for steps, budgets in groups.items()]


def _class4_frame_variants(
    episode: dict,
    pool: Sequence[int],
    required: Sequence[int],
    straight: Sequence[int],
    source: str,
    goal: str,
    t_src: int,
    t_goal: int,
) -> list[dict]:
    """One class-4 frame list per image budget, with frame numbers and roles.

    Repeated-pose frames leave the pool first; required frames (source, goal,
    path covers, rotation neighbors) always stay.
    """
    pool = _drop_repeated_poses(episode, pool, keep=required)
    kept = set(pool)
    straight = [s for s in straight if int(s) in kept]
    variants: list[dict] = []
    for shown, budgets in _budget_frame_lists(pool, required, straight_pool=straight):
        frame_nums = _shown_frame_numbers(shown, t_src, t_goal)
        if frame_nums is None:
            continue
        images, roles = _class4_role_images(episode, shown, source, goal, t_src, t_goal)
        if len(images) != len(shown):
            continue
        variants.append(
            {
                'budgets': budgets,
                'shown_frame_steps': shown,
                'image_paths': images,
                'image_roles': roles,
                'source_frame': frame_nums[0],
                'goal_frame': frame_nums[1],
                'max_shown_gap_steps': _max_gap_steps(shown),
            }
        )
    return variants


# Constructs whose shown frames are each needed (curated sightings): never sampled.
_ALL_FRAMES_REQUIRED = frozenset({'invisible_displacement', 'perspective_taking'})
# The question counts the frames from encoding to query, so every frame is shown
# (repeated poses aside); an item is offered only at budgets that hold it whole.
_CONTIGUOUS_SEQUENCE = frozenset({'spatial_working_memory', 'spatial_updating'})


def _frame_variants_for_fact(episode: dict, fact: PlannedFact) -> list[dict]:
    """Frame lists per image budget for an ok fact (class 4 brings its own)."""
    extra = fact.extra or {}
    if 'frame_variants' in extra:
        return list(extra['frame_variants'] or [])
    paths = list(fact.image_paths or [])
    steps = [int(s) for s in (extra.get('shown_frame_steps') or [])]
    if len(steps) != len(paths):
        steps = [si for p in paths if (si := _step_for_image_path(episode, p)) is not None]
    if not paths or len(steps) != len(paths):
        # Frames we cannot map to steps are never sampled: offer budgets they fit.
        budgets = [b for b in _cfg().frames.budgets if len(paths) <= b]
        return [{'budgets': budgets, 'image_paths': paths}] if budgets else []
    by_step = dict(zip(steps, paths))
    if fact.construct in _ALL_FRAMES_REQUIRED:
        required = steps
        rot_frames: list[int] = []
    else:
        ends = [steps[0], steps[-1]]
        for key in ('encoding_step', 'query_step'):
            if getattr(fact, key, None) is not None:
                ends.append(int(getattr(fact, key)))
        steps = _drop_repeated_poses(episode, steps, keep=ends)
        rot_frames = _rotation_neighbor_frames(
            steps, _rotation_action_steps(episode, steps[0], steps[-1])
        )
        required = [steps[0], steps[-1], *rot_frames]
    rot_set = set(rot_frames)
    straight = [s for s in steps if s not in rot_set]
    return [
        {
            'budgets': budgets,
            'shown_frame_steps': shown,
            'image_paths': [by_step[s] for s in shown],
        }
        for shown, budgets in _budget_frame_lists(
            steps,
            required,
            straight_pool=straight,
            sample=not (
                fact.construct in _CONTIGUOUS_SEQUENCE
                or extra.get('condition') == 'in_sequence'
            ),
        )
    ]


def _expand_frame_budgets(episode: dict, facts: list[PlannedFact]) -> list[PlannedFact]:
    """One fact per distinct frame list over the image budgets.

    Each fact records ``frame_budgets``; when a fact has more than one frame list,
    ``frame_variant`` (``f<smallest budget>``) keeps item ids distinct. A fact
    that fits no budget is dropped.
    """
    import copy

    out: list[PlannedFact] = []
    had_ok: dict[str, bool] = {}
    kept_ok: dict[str, bool] = {}
    for fact in facts:
        if fact.status != 'ok':
            out.append(fact)
            continue
        had_ok[fact.construct] = True
        variants = _frame_variants_for_fact(episode, fact)
        for variant in variants:
            new = copy.copy(fact)
            new.extra = dict(fact.extra or {})
            new.extra.pop('frame_variants', None)
            new.image_paths = list(variant['image_paths'])
            for key in ('shown_frame_steps', 'image_roles', 'source_frame', 'goal_frame', 'max_shown_gap_steps'):
                if key in variant:
                    new.extra[key] = variant[key]
            new.extra['frame_budgets'] = list(variant['budgets'])
            if len(variants) > 1:
                new.extra['frame_variant'] = f"f{min(variant['budgets'])}"
            out.append(new)
            kept_ok[fact.construct] = True
    for construct in had_ok:
        if not kept_ok.get(construct):
            out.append(
                PlannedFact(construct=construct, status='unsupported', reason='frames_exceed_budgets')
            )
    return out


def _shown_frame_numbers(
    shown: Sequence[int], source_step: int, goal_step: int
) -> Optional[tuple[int, int]]:
    """1-based indices of source/goal sightings in ``shown`` (image order).

    None when a required sighting is missing from the sampled frame list.
    """
    steps = [int(s) for s in shown]
    try:
        i = steps.index(int(source_step)) + 1
        j = steps.index(int(goal_step)) + 1
    except ValueError:
        return None
    return i, j


def _node_xyz(graph: nx.Graph, node_id: str) -> Optional[tuple[float, float, float]]:
    if node_id not in graph:
        return None
    return _xyz_tuple((graph.nodes[node_id] or {}).get('pos'))


def _steps_covering_path(
    episode: dict,
    graph: nx.Graph,
    path: Sequence[str],
    radius: float,
    query_step: int,
) -> Optional[list[int]]:
    """One FOV step per planned edge, at or before the query.

    A step covers an edge when both endpoints are within ``radius`` of the
    agent. None when any edge has no such step.
    """
    poses: list[tuple[int, tuple[float, float, float]]] = []
    for step in episode.get('steps') or []:
        step_idx = int(step['step'])
        if step_idx > int(query_step):
            continue
        if not step.get('image_path') or not is_fov_step(episode, step_idx):
            continue
        pos, _rot = agent_pose_at_step(episode, step_idx)
        xyz = _xyz_tuple(pos)
        if xyz is None:
            continue
        poses.append((step_idx, xyz))
    covers: list[int] = []
    r = float(radius)
    nodes = list(path or [])
    for a, b in zip(nodes, nodes[1:]):
        pa = _node_xyz(graph, a)
        pb = _node_xyz(graph, b)
        if pa is None or pb is None:
            return None
        mid_x = (pa[0] + pb[0]) / 2.0
        mid_z = (pa[2] + pb[2]) / 2.0
        best: Optional[int] = None
        best_d: Optional[float] = None
        for step_idx, xyz in poses:
            da = math.hypot(xyz[0] - pa[0], xyz[2] - pa[2])
            db = math.hypot(xyz[0] - pb[0], xyz[2] - pb[2])
            if da > r or db > r:
                continue
            dist = math.hypot(xyz[0] - mid_x, xyz[2] - mid_z)
            if best_d is None or dist < best_d or (dist == best_d and step_idx < best):
                best = step_idx
                best_d = dist
        if best is None:
            return None
        covers.append(best)
    return covers


def validate_delay_window(name: str, min_delay: int, max_delay: Optional[int]) -> None:
    """Raise ValueError unless ``1 <= min_delay <= max_delay`` (max may be None).

    Shared by the planners and the CLI so both reject the same windows.
    """
    if min_delay < 1:
        raise ValueError(f'{name} min_delay must be at least 1')
    if max_delay is not None and max_delay < min_delay:
        raise ValueError(f'{name} max_delay must be greater than or equal to min_delay')


def max_frame_span_steps() -> int:
    """Longest encode-to-query span (steps) any image budget can show.

    ``n`` frames at most ``frames.max_gap_steps`` apart cover at most
    ``(n - 1) * max_gap_steps`` steps, so a longer span gets no frame list.
    """
    frames_cfg = _cfg().frames
    return (max(frames_cfg.budgets) - 1) * int(frames_cfg.max_gap_steps)


def _span_limited_delay(max_delay: Optional[int]) -> int:
    """``max_delay`` capped at :func:`max_frame_span_steps` (null means the cap)."""
    span = max_frame_span_steps()
    return span if max_delay is None else min(int(max_delay), span)


def _delay_is_allowed(k: int, min_delay: int, max_delay: Optional[int]) -> bool:
    """True if a delay of ``k`` steps lies in ``[min_delay, max_delay]``."""
    return k >= min_delay and (max_delay is None or k <= max_delay)


def _spread_by_delay(facts: list[PlannedFact], steps: Sequence[int]) -> list[PlannedFact]:
    """Round-robin facts whose ``k`` is in ``steps``.

    When none of those delays occur, the original list is kept.
    """
    buckets: dict[int, list[PlannedFact]] = {int(k): [] for k in steps}
    for fact in facts:
        k = (fact.extra or {}).get('k')
        if k in buckets:
            buckets[int(k)].append(fact)
    if not any(buckets.values()):
        return facts
    ordered: list[PlannedFact] = []
    while any(buckets.values()):
        for k in steps:
            bucket = buckets[int(k)]
            if bucket:
                ordered.append(bucket.pop(0))
    return ordered


def _displaced_ids(episode: dict) -> set[str]:
    """Object ids moved by any displacement event (excluded from static-object items)."""
    return {e.get('obj_id') for e in (episode.get('displacement_events') or []) if e.get('obj_id')}


def _mode_seed(mode: str, label: str) -> str:
    """Encode failure-mode + concrete label for templates._shuffle_options."""
    return f'{mode}::{label}'


def _ego_pool_with_diagnostics(
    correct: str, *extra_labels: str, visible_only: bool = False
) -> tuple[list[str], list[str]]:
    """Build an ego direction pool from real labels + opposite/orthogonal.

    ``visible_only``: the object is in the shown frame, so "behind you" is
    never offered and the pool has ``options.n_options_visible`` labels.
    """
    allowed = [lab for lab in EGO_DIRECTION_OPTIONS if not (visible_only and lab == 'behind you')]
    pool: list[str] = []
    seeds: list[str] = []
    for lab in (correct, *extra_labels):
        if lab and lab in allowed and lab not in pool:
            pool.append(lab)
    if correct in OPPOSITE and OPPOSITE[correct] in allowed:
        opp = OPPOSITE[correct]
        if opp not in pool:
            pool.append(opp)
        seeds.append('opposite_direction')
        seeds.append(_mode_seed('opposite_direction', opp))
    if correct in ORTHOGONAL and ORTHOGONAL[correct] in allowed:
        orth = ORTHOGONAL[correct]
        if orth not in pool:
            pool.append(orth)
        seeds.append('orthogonal_direction')
        seeds.append(_mode_seed('orthogonal_direction', orth))
    n = _cfg().options.n_options_visible if visible_only else _n_options()
    for filler in allowed:
        if len(pool) >= n:
            break
        if filler not in pool:
            pool.append(filler)
    return pool[:n], seeds


def _agent_horizontal_pos(
    episode: dict, step_idx: int
) -> Optional[tuple[float, float]]:
    """Agent (x, z) at step — floor-plane position; y is height."""
    pos, _rot = agent_pose_at_step(episode, step_idx)
    if pos is None or len(pos) < 3:
        return None
    try:
        return (float(pos[0]), float(pos[2]))
    except (TypeError, ValueError):
        return None


def _horizontal_pos_differs(
    a: Optional[tuple[float, float]],
    b: Optional[tuple[float, float]],
    *,
    eps: Optional[float] = None,
) -> bool:
    """True if two (x, z) positions differ by more than ``eps``; False if either is missing."""
    if eps is None:
        eps = _cfg().motion.position_eps_m
    return a is not None and b is not None and (abs(a[0] - b[0]) > eps or abs(a[1] - b[1]) > eps)


def _has_real_move_between(
    episode: dict, t0: int, t1: int, *, eps: Optional[float] = None
) -> bool:
    """True if the agent translates on the floor plane between t0 and t1 (inclusive end).

    Action names alone are not enough: rotate/look/turn in place leave position
    unchanged and are not treated as navigation for this benchmark.
    """
    t0, t1 = int(t0), int(t1)
    start = _agent_horizontal_pos(episode, t0) if t1 > t0 else None
    if start is None:
        return False
    later = [t1] + [
        int(s['step']) for s in episode.get('steps') or [] if t0 < int(s['step']) <= t1
    ]
    return any(
        _horizontal_pos_differs(start, _agent_horizontal_pos(episode, si), eps=eps)
        for si in later
    )


def _referring_disambiguator(
    episode: dict, step_idx: int, obj_id: str
) -> Optional[str]:
    """'' if unique; phrase if duplicate+landmark; None to skip candidate."""
    step = step_by_index(episode, int(step_idx))
    if step is None:
        return None
    return resolve_referring_disambiguator(
        step,
        obj_id,
        _agent_pose_dict(episode, int(step_idx)),
        model=visibility_model_from_episode(episode),
        episode=episode,
    )


def _display_name_parts(
    episode: dict, step_idx: int, obj_id: str, **fov
) -> Optional[tuple[str, str]]:
    """``(object_type, disambiguator)`` for an object seen clearly at ``step_idx``.

    None when the sighting is not distinguishable (``fov`` overrides the
    QUERY floors) or when a duplicate category has no unique referring phrase.
    """
    if not _distinguishable_encoding_sighting(episode, step_idx, obj_id, **fov):
        return None
    phrase = _referring_disambiguator(episode, step_idx, obj_id)
    if phrase is None:
        return None
    step = step_by_index(episode, int(step_idx))
    return object_type_from_id(obj_id, (step or {}).get('visible_objects') or {}), phrase


def _episode_name_pool(episode: dict) -> list[str]:
    """Catalog ids plus layout landmarks, for endpoint disambiguation."""
    ids = {oid for oid in (episode.get('object_catalog') or {}) if oid}
    for lm in (episode.get('world_layout') or {}).get('landmarks') or []:
        if not isinstance(lm, dict):
            continue
        oid = lm.get('landmark_id') or lm.get('obj_id')
        if oid:
            ids.add(str(oid))
    return list(ids)


def _endpoint_sibling_ids(episode: dict, fact: PlannedFact) -> list[str]:
    """Confusable instances of a route or survey source/goal, anywhere in the episode.

    The two shown frames often contain only one of a duplicated type, so a
    frame-local pool would leave both items named ``Dining Table``.
    """
    if fact.construct not in ('route_knowledge', 'survey_based_route_planning'):
        return []
    extra = fact.extra or {}
    pool = _episode_name_pool(episode)
    out: list[str] = []
    for key in ('source_landmark_id', 'goal_landmark_id'):
        oid = extra.get(key)
        if not oid:
            continue
        for sib in confusable_group_of(episode, str(oid), pool):
            if sib != oid and sib not in out:
                out.append(sib)
    return out


def _endpoint_display_name(episode: dict, step_idx: int, obj_id: str) -> Optional[str]:
    """Type name at a distinguishable sighting. Proximity or a mark is applied later."""
    named = _referring_display_name(episode, step_idx, obj_id)
    if named:
        return named
    if not _distinguishable_encoding_sighting(episode, step_idx, obj_id):
        return None
    step = step_by_index(episode, step_idx)
    vis = (step or {}).get('visible_objects') or {}
    return object_type_from_id(obj_id, {obj_id: vis.get(obj_id) or {}}) or _landmark_display_name(
        obj_id, episode
    )


def _referring_display_name(
    episode: dict,
    step_idx: int,
    obj_id: str,
    *,
    min_bbox_area: Optional[float] = None,
    min_side: Optional[float] = None,
    min_visible_pixels: Optional[float] = None,
) -> Optional[str]:
    """Human name for questions: ``Chair`` or ``Chair close to the Table``.

    Requires a distinguishable FOV sighting at ``step_idx``. Returns None when the
    object is weak/missing or a duplicate category cannot be uniquely referred.
    """
    parts = _display_name_parts(
        episode,
        step_idx,
        obj_id,
        min_bbox_area=min_bbox_area,
        min_side=min_side,
        min_visible_pixels=min_visible_pixels,
    )
    return None if parts is None else ''.join(parts)


def _distinguishable_encoding_sighting(
    episode: dict,
    step_idx: int,
    obj_id: str,
    *,
    min_bbox_area: Optional[float] = None,
    min_side: Optional[float] = None,
    min_visible_pixels: Optional[float] = None,
) -> bool:
    """Object must be clearly visible at encode (metrics + ego edge), not just listed.

    When a DecisionTree visibility model is attached on the episode, that model
    decides distinguishability (static ``min_*`` floors are ignored). Otherwise
    the static floors apply. Thin border-clipped scrapes are always rejected
    when ``episode_meta.camera`` size is available. Composite sub-parts are
    never named.
    """
    if never_named(episode, obj_id) or not is_fov_step(episode, step_idx):
        return False
    step = step_by_index(episode, int(step_idx))
    if step is None:
        return False
    return fov_metrics_ok(
        (step.get('visible_objects') or {}).get(obj_id),
        min_bbox_area=min_bbox_area,
        min_side=min_side,
        min_visible_pixels=min_visible_pixels,
        image_wh=camera_size_wh(episode),
        model=visibility_model_from_episode(episode),
    ) and find_ego_edge(step, obj_id) is not None




def _finite_xyz(value):
    """``(x, y, z)`` floats if all three are finite, else None."""
    if value is None:
        return None
    try:
        xyz = (float(value[0]), float(value[1]), float(value[2]))
    except (TypeError, ValueError, IndexError):
        return None
    if any(v != v or v in (float('inf'), float('-inf')) for v in xyz):
        return None
    return xyz


def _ego_label_at(
    episode: dict,
    step_idx: int,
    obj_id: str,
    *,
    obj_pos=None,
    ahead_half_width: Optional[float] = None,
    count_straddle_drop: Optional[str] = None,
) -> Optional[str]:
    """Ego MC label from yaw-only bearing of the object center.

    Prefer the catalog AABB center (``bbox_center``) over the mesh pivot when
    the object is in view. Sector straddling refuses the label: visible objects
    use 2D bbox edge angles; hidden objects use the eight AABB corners. An
    explicit ``obj_pos`` is the fallback for hidden / displaced poses that have
    no current center. Pass ``count_straddle_drop`` (construct id) for answer
    locking so drops appear in the per-construct report.
    """
    ag_pos, ag_rot = agent_pose_at_step(episode, int(step_idx))
    step = step_by_index(episode, int(step_idx))
    odata: dict = {}
    visible = False
    if step is not None:
        vis = step.get('visible_objects') or {}
        if obj_id in vis:
            visible = True
            odata = vis.get(obj_id) or {}
    pos = _finite_xyz(odata.get('bbox_center'))
    if pos is None:
        pos = obj_pos if obj_pos is not None else odata.get('position')
    if pos is None and step is not None:
        mem = (step.get('non_visible_objects') or {}).get(obj_id) or {}
        pos = mem.get('position') or (mem.get('last_known') or {}).get('position')
        if not visible and not odata:
            odata = mem
    if pos is None:
        pos = _object_world_pos(episode, obj_id)
    ang_width = odata.get('ang_width_deg')
    bbox = odata.get('bbox') if visible else None
    amin, amax = _aabb_minmax(episode, obj_id, odata or {})
    return ego_label_from_world_pose(
        ag_pos,
        ag_rot,
        pos,
        episode,
        ahead_half_width=ahead_half_width,
        ang_width_deg=ang_width,
        bbox=bbox,
        aabb_min=amin,
        aabb_max=amax,
        visible=visible,
        count_straddle_drop=count_straddle_drop,
    )


def plan_egocentric_encoding(episode: dict, max_items: int = 3) -> list[PlannedFact]:
    """Egocentric encoding in two conditions, each capped at ``max_items``.

    ``single_frame``: one frame, "where is X right now?"; ``in_sequence``: all
    frames from frame i to the last, "where was X in frame i?" (the former SWM
    relation variant). The condition is stored on each fact (``condition``).
    """
    swm = _cfg().spatial_working_memory
    single = _plan_ee_single_frame(episode, max_items)
    for f in single:
        f.extra = {**(f.extra or {}), 'condition': 'single_frame'}
    seq = _plan_ee_in_sequence(
        episode, max_items, min_delay=swm.min_delay, max_delay=swm.max_delay
    )
    return single + seq


def _plan_ee_single_frame(episode: dict, max_items: int = 3) -> list[PlannedFact]:
    """Class 1: bearing of an object visible in the current frame.

    Walks steps in order and emits the first ``max_items`` (step, object) pairs
    whose object is distinguishable, has an ego edge, gets a 20° FOV-wedge label
    and can be named uniquely. Answer = ego label at that pose.
    """
    out = []
    for step in episode.get('steps') or []:
        step_idx = int(step['step'])
        visible = step.get('visible_objects') or {}
        for obj_id in visible:
            if not _distinguishable_encoding_sighting(episode, step_idx, obj_id):
                continue
            edge = find_ego_edge(step, obj_id)
            if not edge:
                continue
            label = _ego_label_at(
                episode,
                step_idx,
                obj_id,
                obj_pos=visible[obj_id].get('position'),
                ahead_half_width=_cfg().directions.ahead_half_width_fov_deg,
                count_straddle_drop='egocentric_encoding',
            )
            if not label or label not in EGO_DIRECTION_OPTIONS:
                continue
            if label == 'behind you':
                continue  # in the shown frame, so never behind (e.g. standing in a doorway)
            disambiguator = _referring_disambiguator(episode, step_idx, obj_id)
            if disambiguator is None:
                continue
            pool, seeds = _ego_pool_with_diagnostics(label, visible_only=True)
            out.append(
                PlannedFact(
                    construct='egocentric_encoding',
                    status='ok',
                    query_step=step_idx,
                    encoding_step=step_idx,
                    queried_object_id=obj_id,
                    answer_label=label,
                    answer_source=[
                        f"agent_pose@[{step_idx}] + visible_objects[{obj_id}].position "
                        f"(equal-wedge bearing)"
                    ],
                    image_paths=_img(step),
                    options_pool=pool,
                    distractor_seeds=seeds,
                    extra={
                        'object_type': object_type_from_id(obj_id, visible),
                        'angle_relation': edge.get('angle_relation'),
                        'frame_of_reference': 'egocentric',
                        'disambiguator': disambiguator,
                    },
                )
            )
            if len(out) >= max_items:
                return out
    return out


def _ids_seen_distinguishable(episode: dict, up_to_step: int) -> set[str]:
    """Distinct ids with a distinguishable FOV sighting ≤ ``up_to_step``."""
    first = _first_distinguishable_steps(episode)
    return {oid for oid, si in first.items() if si <= int(up_to_step)}


def _first_distinguishable_steps(episode: dict) -> dict[str, int]:
    """Earliest distinguishable FOV sighting step per object id.

    Computed once per episode and cached on ``episode['_first_distinguishable']``
    (keyed to the steps list, so a changed list is recomputed).
    """
    steps = episode.get('steps') or []
    key = (id(steps), len(steps))
    cached = episode.get('_first_distinguishable')
    if cached is not None and cached[0] == key:
        return cached[1]
    first: dict[str, int] = {}
    for step in steps:
        si = int(step['step'])
        for oid in step.get('visible_objects') or {}:
            if (oid not in first or si < first[oid]) and _distinguishable_encoding_sighting(
                episode, si, oid
            ):
                first[oid] = si
    episode['_first_distinguishable'] = (key, first)
    return first


def _count_category_seen(episode: dict, category: str, up_to_step: int) -> int:
    """Count distinct ids confusable with ``category`` seen ≤ up_to_step."""
    seen = _ids_seen_distinguishable(episode, up_to_step)
    seed = next((oid for oid in seen if type_of(episode, oid) == category), None)
    if seed is None:
        return 0
    return len([oid for oid in seen if objects_are_confusable(episode, seed, oid)])


def _count_category_on_screen(episode: dict, category: str, from_step: int, to_step: int) -> int:
    """Distinct ids confusable with ``category`` with any pixels on frames ``from..to``.

    Counts every exported detection (``present_objects``) plus ``visible_objects``,
    before any visibility filter: what a viewer may count on screen. A count item
    whose answer differs from this is ambiguous (user decision 2026-11-25).
    """
    ids: set[str] = set()
    for step in episode.get('steps') or []:
        si = int(step['step'])
        if si < int(from_step) or si > int(to_step):
            continue
        ids.update(str(o) for o in (step.get('visible_objects') or {}))
        for oid, pix in (step.get('present_objects') or {}).items():
            if pix is None or pix > 0:
                ids.add(str(oid))
    seed = next((oid for oid in ids if type_of(episode, oid) == category), None)
    if seed is None:
        return 0
    return len([oid for oid in ids if objects_are_confusable(episode, seed, oid)])


def _first_step_with_category(episode: dict, category: str) -> int:
    """First FOV step listing any object confusable with ``category`` (0 if none)."""
    for step in episode.get('steps') or []:
        if not is_fov_step(episode, step.get('step')):
            continue
        for oid, odata in (step.get('visible_objects') or {}).items():
            if type_of(episode, oid, odata) == category:
                return int(step['step'])
    return 0


def _clearly_seen(step: dict, oid: str) -> bool:
    """The object passed the visibility filter on this step."""
    return oid in (step.get('visible_objects') or {})


def _absent(step: dict, oid: str) -> bool:
    """No pixels of the object on this step (not just below the visibility floor)."""
    if oid in (step.get('visible_objects') or {}):
        return False
    present = step.get('present_objects') or {}
    if oid not in present:
        return True
    pix = present[oid]
    return pix is not None and pix <= 0


def _swm_shown_steps(episode: dict, start_step: int, end_step: int) -> list[int]:
    """Shown frames of a whole-window SWM item: FOV steps, repeated poses dropped."""
    return _drop_repeated_poses(
        episode, _fov_step_indices(episode, start_step, end_step), keep=[start_step, end_step]
    )


def _count_sighting_runs(episode: dict, category: str, from_step: int, to_step: int) -> dict[str, int]:
    """Sighting runs per counted instance over the shown frames ``from..to``.

    A run starts on a frame where the instance is clearly seen after the start or
    after a frame where it has no pixels at all; a frame with only a few pixels
    neither starts nor ends a run. ``runs >= 2`` means the instance left view and
    came back (re-identification). The sum over instances is the count a viewer
    gets by counting every return as a new object (``double_counted``).
    """
    seen = _ids_seen_distinguishable(episode, to_step)
    seed = next((oid for oid in seen if type_of(episode, oid) == category), None)
    if seed is None:
        return {}
    ids = [oid for oid in seen if objects_are_confusable(episode, seed, oid)]
    shown = [step_by_index(episode, si) for si in _swm_shown_steps(episode, from_step, to_step)]
    out: dict[str, int] = {}
    for oid in ids:
        runs, armed = 0, True
        for step in shown:
            if step is None:
                continue
            if _clearly_seen(step, oid):
                if armed:
                    runs += 1
                    armed = False
            elif _absent(step, oid):
                armed = True
        out[oid] = max(1, runs)
    return out


def _count_options(n: int, double_counted: int) -> tuple[list[str], list[str]]:
    """Count option pool and tags: double_counted first, then off-by-one, then off-by-two.

    ``double_counted`` (every return counted again) is offered unless it equals
    the answer; the rest are ``n - 1``, ``n + 1`` and ``n + 2``. Each distractor
    has exactly one tag.
    """
    n_opts = int(_cfg().options.n_options)
    pool, seeds = [str(n)], []
    candidates = []
    if double_counted != n:
        candidates.append(('double_counted', double_counted))
    candidates += [('off_by_one_count', n - 1), ('off_by_one_count', n + 1), ('off_by_two_count', n + 2)]
    for tag, value in candidates:
        if len(pool) >= n_opts:
            break
        if value < 0 or str(value) in pool:
            continue
        pool.append(str(value))
        seeds.append(_mode_seed(tag, str(value)))
    return pool, seeds


def _wrap180(deg: float) -> float:
    """Angle wrapped to (-180, 180]."""
    out = (float(deg) + 180.0) % 360.0 - 180.0
    return 180.0 if abs(out + 180.0) < 1e-9 else out


_HEADING_TARGETS = (('same', 0.0), ('right', 90.0), ('left', -90.0), ('around', 180.0))


def heading_label(net_deg: Optional[float]) -> Optional[str]:
    """``same`` / ``left`` / ``right`` / ``around`` for a net yaw change (right positive).

    The net must lie within ``directions.near_cardinal_max_deg`` of 0, -90, +90 or
    180; anything outside the cones (e.g. 45 or 135 deg) has no label.
    """
    if net_deg is None:
        return None
    limit = _cfg().directions.near_cardinal_max_deg
    best = min(_HEADING_TARGETS, key=lambda t: abs(_wrap180(net_deg - t[1])))
    if limit is not None and abs(_wrap180(net_deg - best[1])) > float(limit) + 1e-9:
        return None
    return best[0]


def _yaw_at(episode: dict, step_idx: int) -> Optional[float]:
    """Agent yaw at a step (degrees), or None."""
    _pos, rot = agent_pose_at_step(episode, step_idx)
    if rot is None:
        return None
    try:
        return float(rot['y'] if isinstance(rot, dict) else rot[1])
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def heading_turn_events(rows: Sequence[tuple[int, float, Optional[float], Optional[float]]]) -> tuple[float, float, list[dict]]:
    """``(net_deg, total_deg, events)`` for ``rows`` of ``(step, yaw, x, z)`` in time order.

    Each step's rotation is its wrapped yaw change (right positive); glance and
    done-override steps count like any other. Rotations less than
    ``class4.mc.turn_merge_m`` of travel apart are summed into one cluster, as for
    route items; a cluster whose net is at least
    ``spatial_working_memory.heading_event_min_deg`` is a turn event (a 45 deg
    correction or a glance that returns to net 0 is not). Each event has
    ``net_deg`` and ``start_step`` (the step its first rotation starts from).
    """
    merge_m = float(_cfg().class4.mc.turn_merge_m)
    min_event = float(_cfg().spatial_working_memory.heading_event_min_deg)
    net = total = 0.0
    clusters: list[dict] = []
    travel_since = None  # travel since the last rotation, None before any
    for (s0, y0, x0, z0), (_s1, y1, x1, z1) in zip(rows, rows[1:]):
        d = _wrap180(y1 - y0)
        if abs(d) > 1e-6:
            net += d
            total += abs(d)
            if clusters and travel_since is not None and travel_since < merge_m:
                clusters[-1]['net_deg'] += d
            else:
                clusters.append({'net_deg': d, 'start_step': s0})
            travel_since = 0.0
        elif travel_since is not None and None not in (x0, z0, x1, z1):
            travel_since += math.hypot(x1 - x0, z1 - z0)
    events = [c for c in clusters if abs(c['net_deg']) >= min_event - 1e-6]
    return net, total, events


def _heading_rows(episode: dict, start_step: int, end_step: int) -> list[tuple[int, float, Optional[float], Optional[float]]]:
    """``(step, yaw, x, z)`` for every step with a pose in ``start..end``."""
    rows = []
    for step in episode.get('steps') or []:
        si = int(step['step'])
        if si < int(start_step) or si > int(end_step):
            continue
        yaw = _yaw_at(episode, si)
        if yaw is None:
            continue
        pos, _rot = agent_pose_at_step(episode, si)
        x = z = None
        if pos is not None:
            x, z = (float(pos['x']), float(pos['z'])) if isinstance(pos, dict) else (float(pos[0]), float(pos[2]))
        rows.append((si, yaw, x, z))
    rows.sort(key=lambda r: r[0])
    return rows


def _displacement_m(rows) -> Optional[float]:
    """Straight-line distance (m) between the first and last ``(step, yaw, x, z)`` rows."""
    if not rows or None in (rows[0][2], rows[0][3], rows[-1][2], rows[-1][3]):
        return None
    return round(math.hypot(rows[-1][2] - rows[0][2], rows[-1][3] - rows[0][3]), 2)


_HEADING_MIRROR = {'left': 'right', 'right': 'left'}


def heading_distractors(gold: str, rows, events: list[dict]) -> list[tuple[str, str]]:
    """``(tag, label)`` distractors for a heading-change item, one tag each.

    ``partial_sum``: the net heading just before the last turn event starts (later
    turns forgotten); ``mirrored``: left/right flipped; ``last_turn_only``: the
    last event alone; any free slot gets a ``remaining_label``.
    """
    out: list[tuple[str, str]] = []
    used = {gold}

    def add(tag: str, label: Optional[str]) -> None:
        if label and label not in used:
            out.append((tag, label))
            used.add(label)

    if events:
        cut = events[-1]['start_step']
        partial, _t, _e = heading_turn_events([r for r in rows if r[0] <= cut])
        add('partial_sum', heading_label(partial))
    add('mirrored', _HEADING_MIRROR.get(gold))
    if events:
        add('last_turn_only', heading_label(events[-1]['net_deg']))
    for label, _deg in _HEADING_TARGETS:
        add('remaining_label', label)
    return out


def _plan_heading_change(
    episode: dict,
    max_items: int,
    *,
    min_delay: int = 2,
    max_delay: Optional[int] = None,
) -> list[PlannedFact]:
    """SWM heading change: "Compared with frame i, which way are you facing in frame n?"

    Gold is the net yaw change from frame i to frame n over every step (corrections
    and glances included), labelled by ``heading_label``. The span needs at least
    ``spatial_working_memory.heading_min_turn_events`` separate turn events, so one
    visible turn is never enough, and every non-repeated frame from i to n is shown
    (it must fit the largest ``frames.budgets``). Frames i and n share no clearly
    seen object, so the answer cannot come from matching the two views. For each
    last frame, the shortest span per (answer label, turn-event group 2 / 3 / 4+)
    is a candidate; candidates are drawn round-robin over those groups, rarest
    first, each frame used once as i and once as n, up to
    ``spatial_working_memory.heading_max_per_house`` items per house.
    """
    swm = _cfg().spatial_working_memory
    if swm.heading_max_per_house is not None:
        max_items = min(max_items, int(swm.heading_max_per_house))
    if max_items <= 0:
        return []
    fov = [
        int(st['step'])
        for st in episode.get('steps') or []
        if st.get('image_path') and is_fov_step(episode, st['step'])
    ]
    fov.sort()
    cands: list[PlannedFact] = []
    for qi, n in enumerate(fov):
        best: dict[tuple, PlannedFact] = {}
        step_n = step_by_index(episode, n) or {}
        seen_n = set(step_n.get('visible_objects') or {})
        for i in reversed(fov[:qi]):
            k = n - i
            if max_delay is not None and k > max_delay:
                break
            if not _fits_whole(episode, i, n):
                break
            if k < min_delay:
                continue
            rows = _heading_rows(episode, i, n)
            net, total, events = heading_turn_events(rows)
            if len(events) < int(swm.heading_min_turn_events):
                continue
            gold = heading_label(net)
            group = min(len(events), 4)
            if gold is None or (gold, group) in best:
                continue
            # Same view in frames i and n: answerable by matching the two images.
            step_i = step_by_index(episode, i) or {}
            if seen_n & set(step_i.get('visible_objects') or {}):
                continue
            dists = heading_distractors(gold, rows, events)
            pool = [HEADING_OPTIONS[gold]] + [HEADING_OPTIONS[lab] for _t, lab in dists]
            seeds = [_mode_seed(tag, HEADING_OPTIONS[lab]) for tag, lab in dists]
            best[(gold, group)] = PlannedFact(
                construct='spatial_working_memory',
                status='ok',
                query_step=n,
                encoding_step=i,
                queried_object_id=None,
                answer_label=HEADING_OPTIONS[gold],
                answer_source=[f'agent_trajectory[{i}..{n}].rotation.y (net yaw change)'],
                image_paths=_images_between(episode, i, n),
                options_pool=pool,
                distractor_seeds=seeds,
                extra={
                    'template_mode': 'heading_change',
                    'frame_of_reference': 'egocentric',
                    'k': k,
                    'net_yaw_deg': round(_wrap180(net), 1),
                    'total_rotation_deg': round(total, 1),
                    'n_turn_events': len(events),
                    'turn_events_deg': [round(e['net_deg'], 1) for e in events],
                    'displacement_m': _displacement_m(rows),
                },
            )
        cands.extend(best.values())
    groups: dict[tuple, list[PlannedFact]] = {}
    for f in cands:
        key = (f.answer_label, min(int(f.extra['n_turn_events']), 4))
        groups.setdefault(key, []).append(f)
    out: list[PlannedFact] = []
    used_i: set[int] = set()
    used_n: set[int] = set()
    while len(out) < max_items and any(groups.values()):
        for key in sorted(groups, key=lambda g: (len(groups[g]), g)):
            if len(out) >= max_items:
                break
            bucket = groups[key]
            while bucket:
                f = bucket.pop(0)
                if f.encoding_step in used_i or f.query_step in used_n:
                    continue
                out.append(f)
                used_i.add(int(f.encoding_step))
                used_n.add(int(f.query_step))
                break
    return out


def _plan_ee_in_sequence(
    episode: dict,
    max_items: int = 3,
    *,
    min_delay: int = 2,
    max_delay: Optional[int] = None,
) -> list[PlannedFact]:
    """Egocentric encoding, condition ``in_sequence``: "where was X in frame i?".

    The former SWM relation variant, unchanged except for its construct label:
    every frame from the encoding frame to the last is shown, but the answer can
    be read from frame i alone, so it tests encoding, not memory (user decision
    2026-11-25). Delays come from ``spatial_working_memory.min_delay/max_delay``.
    Encoding step is the latest *distinguishable* prior sighting (metrics + ego
    edge), not ``last_seen_step`` alone (which may be a weak FOV scrape).
    """
    validate_delay_window('EE in_sequence', min_delay, max_delay)
    max_delay = _span_limited_delay(max_delay)
    displaced = _displaced_ids(episode)
    out: list[PlannedFact] = []
    pool_cap = max(max_items, _cfg().budget.candidate_pool)

    for step in episode.get('steps') or []:
        if len(out) >= pool_cap:
            break
        step_idx = int(step['step'])
        if not is_fov_step(episode, step_idx):
            continue
        non_vis = step.get('non_visible_objects') or {}
        for obj_id, mem in non_vis.items():
            if len(out) >= pool_cap:
                break
            if obj_id in displaced:
                continue
            # Encode at last distinguishable sighting, not last FOV scrape.
            enc_idx = _last_distinguishable_sighting(
                episode, obj_id, step_idx, max_span=max_delay
            )
            if enc_idx is None or step_idx <= enc_idx:
                continue
            k = step_idx - enc_idx
            if not _delay_is_allowed(k, min_delay, max_delay):
                continue
            # Rotate-in-place delay is not navigation for this benchmark.
            if not _has_real_move_between(episode, enc_idx, step_idx):
                continue
            if not _fits_whole(episode, enc_idx, step_idx):
                continue
            enc = step_by_index(episode, enc_idx)
            if enc is None:
                continue
            # Answer from equal-wedge bearing at encoding pose (not stored triple)
            edge = find_ego_edge(enc, obj_id)
            if not edge:
                continue
            enc_vis = (enc.get('visible_objects') or {}).get(obj_id) or {}
            label = _ego_label_at(
                episode,
                enc_idx,
                obj_id,
                obj_pos=enc_vis.get('position'),
                ahead_half_width=_cfg().directions.ahead_half_width_fov_deg,
                count_straddle_drop='egocentric_encoding',
            )
            if not label or label not in EGO_DIRECTION_OPTIONS:
                continue
            if label == 'behind you':
                continue  # in the shown frame, so never behind (e.g. standing in a doorway)

            # Diagnostic: current-view answer if something else is at that bearing now
            current_view_lab = None
            for oid, odata in (step.get('visible_objects') or {}).items():
                if not find_ego_edge(step, oid):
                    continue
                lab = _ego_label_at(
                    episode,
                    step_idx,
                    oid,
                    obj_pos=odata.get('position'),
                    ahead_half_width=_cfg().directions.ahead_half_width_fov_deg,
                )
                if lab and lab != label:
                    current_view_lab = lab
                    break

            pool, seeds = _ego_pool_with_diagnostics(
                label, current_view_lab or '', visible_only=True
            )
            if current_view_lab:
                seeds.append(_mode_seed('current_view_answer', current_view_lab))
                seeds.append('current_view_answer')

            disambiguator = _referring_disambiguator(episode, enc_idx, obj_id)
            if disambiguator is None:
                continue

            out.append(
                PlannedFact(
                    construct='egocentric_encoding',
                    status='ok',
                    query_step=step_idx,
                    encoding_step=enc_idx,
                    queried_object_id=obj_id,
                    answer_label=label,
                    answer_source=[
                        f"agent_pose@[{enc_idx}] + object_position "
                        f"(equal-wedge bearing; recalled)"
                    ],
                    image_paths=_images_between(episode, enc_idx, step_idx),
                    options_pool=pool,
                    distractor_seeds=seeds,
                    extra={
                        'object_type': object_type_from_id(obj_id, {obj_id: mem}),
                        'angle_relation': edge.get('angle_relation'),
                        'k': k,
                        'template_mode': 'recall_relation',
                        'condition': 'in_sequence',
                        'frame_of_reference': 'egocentric',
                        'disambiguator': disambiguator,
                    },
                )
            )

    return _spread_by_delay(out, _cfg().spatial_working_memory.delay_steps)[:max_items]


def plan_spatial_working_memory(
    episode: dict,
    max_items: int = 3,
    *,
    min_delay: int = 2,
    max_delay: Optional[int] = None,
) -> list[PlannedFact]:
    """Integration across frames, not retention over a delay: count and heading change.

    With every frame given at once, an item tests memory only if no single frame
    holds the answer. Count items need an instance that leaves view and comes
    back (re-identification, after VSI-Bench object counting); heading-change
    items need two or more separate turns summed (inspired by OST-Bench "Agent State").
    The former relation variant ("where was X in frame i?") is egocentric
    encoding, condition ``in_sequence`` (``_plan_ee_in_sequence``).
    """
    validate_delay_window('SWM', min_delay, max_delay)
    max_delay = _span_limited_delay(max_delay)
    final_n = min(max_items, _cfg().budget.max_per_construct)
    count_budget = (
        0
        if final_n < 2
        else max(1, final_n // _cfg().spatial_working_memory.count_divisor)
    )
    counts: list[PlannedFact] = []
    if count_budget:
        seen_cats: set[str] = set()
        for step in episode.get('steps') or []:
            if len(counts) >= count_budget:
                break
            step_idx = int(step['step'])
            if step_idx < min_delay or not is_fov_step(episode, step_idx):
                continue
            seen_ids = _ids_seen_distinguishable(episode, step_idx)
            categories = {type_of(episode, oid) for oid in seen_ids}
            # Prefer multi-instance categories (load); skip trivial n=1.
            ranked = sorted(
                (
                    (_count_category_seen(episode, cat, step_idx), cat)
                    for cat in categories
                ),
                key=lambda pair: (-pair[0], pair[1]),
            )
            for n, cat in ranked:
                if len(counts) >= count_budget:
                    break
                if n < _cfg().spatial_working_memory.count_min_instances or cat in seen_cats:
                    continue
                enc_idx = _first_step_with_category(episode, cat)
                k = step_idx - enc_idx
                if not _delay_is_allowed(k, min_delay, max_delay):
                    continue
                if not _has_real_move_between(episode, enc_idx, step_idx):
                    continue
                if not _fits_whole(episode, enc_idx, step_idx):
                    continue
                # Every instance on screen must be one the answer counts, else
                # the answer hinges on a visibility threshold the viewer cannot see.
                if _count_category_on_screen(episode, cat, enc_idx, step_idx) != n:
                    continue
                # Re-identification: some counted instance leaves view and returns,
                # so no single frame holds the answer (user decision 2026-11-25).
                runs = _count_sighting_runs(episode, cat, enc_idx, step_idx)
                n_reseen = sum(1 for r in runs.values() if r >= 2)
                if n_reseen < _cfg().spatial_working_memory.count_min_reseen_instances:
                    continue
                pool, seeds = _count_options(n, sum(runs.values()))
                answer = str(n)
                counts.append(
                    PlannedFact(
                        construct='spatial_working_memory',
                        status='ok',
                        query_step=step_idx,
                        encoding_step=enc_idx,
                        queried_object_id=None,
                        answer_label=answer,
                        answer_source=[
                            f'count[{cat}] over steps[0..{step_idx}].visible_objects'
                        ],
                        image_paths=_images_between(episode, enc_idx, step_idx),
                        options_pool=pool,
                        distractor_seeds=seeds,
                        extra={
                            'object_type': cat,
                            'object_category': cat,
                            'k': k,
                            'template_mode': 'recall_count',
                            'frame_of_reference': 'allocentric',
                            'load_n_objects': n,
                            'n_reseen_instances': n_reseen,
                            'double_counted': sum(runs.values()),
                        },
                    )
                )
                seen_cats.add(cat)
                break  # one count item per query step
    headings = _plan_heading_change(
        episode, max(0, max_items - len(counts[:count_budget])),
        min_delay=min_delay, max_delay=max_delay,
    )
    return (counts[:count_budget] + headings)[:max_items]


# SPOC ALL_PICKUP_TYPES_THOR. The objects CSV has no pickupable column.
_PICKUPABLE_TYPES = frozenset({
    'AlarmClock', 'AluminumFoil', 'Apple', 'AppleSliced', 'Book', 'Boots',
    'Bottle', 'Bowl', 'Box', 'Bread', 'BreadSliced', 'ButterKnife', 'Candle',
    'CD', 'CellPhone', 'Cloth', 'CreditCard', 'Cup', 'DishSponge', 'Dumbbell',
    'Egg', 'EggCracked', 'Fork', 'HandTowel', 'Kettle', 'KeyChain', 'Knife',
    'Ladle', 'Laptop', 'Lettuce', 'LettuceSliced', 'Mug', 'Newspaper', 'Pan',
    'PaperTowelRoll', 'Pen', 'Pencil', 'PepperShaker', 'Pillow', 'Plate',
    'Plunger', 'Pot', 'Potato', 'PotatoSliced', 'RemoteControl', 'SaltShaker',
    'ScrubBrush', 'SoapBar', 'SoapBottle', 'Spatula', 'Spoon', 'SprayBottle',
    'Statue', 'TableTopDecor', 'TeddyBear', 'TennisRacket', 'TissueBox',
    'ToiletPaper', 'Tomato', 'TomatoSliced', 'Towel', 'Vase', 'Watch',
    'WateringCan', 'WineBottle',
})


def _type_stem(obj_id: Optional[str]) -> str:
    """Simulator type at the front of an object id (``CounterTop|1`` → ``CounterTop``)."""
    return str(obj_id or '').split('|')[0]


def _is_pickupable_id(obj_id: Optional[str]) -> bool:
    """True when the id's type is a SPOC pickupable."""
    return _type_stem(obj_id) in _PICKUPABLE_TYPES


def _is_floor_receptacle(receptacle_id: Optional[str]) -> bool:
    """True for a missing receptacle or a structural one (floor/wall/ceiling/room)."""
    return not receptacle_id or str(receptacle_id).split('|')[0].strip().lower() in (
        'floor', 'wall', 'ceiling', 'room'
    )


def _agent_near_landmark(
    episode: dict,
    landmark_pos,
    steps: Sequence[Optional[int]],
    *,
    min_dist_m: Optional[float] = None,
) -> bool:
    """True if agent XZ is within ``min_dist_m`` of the landmark at any step."""
    if min_dist_m is None:
        min_dist_m = _cfg().class4.survey.min_agent_source_dist_m
    sp = xyz_as_dict(landmark_pos)
    if sp is None:
        return False
    for t in steps:
        if t is None:
            continue
        pos, _ = agent_pose_at_step(episode, int(t))
        ap = xyz_as_dict(pos)
        if ap is None:
            continue
        if math.hypot(sp['x'] - ap['x'], sp['z'] - ap['z']) < float(min_dist_m):
            return True
    return False


def _xz_from_any(pos) -> Optional[tuple[float, float]]:
    """Floor-plane ``(x, z)`` of a list/tuple/dict position, else None."""
    d = xyz_as_dict(pos)
    return None if d is None else (d['x'], d['z'])


def _nearest_floor_anchor(
    episode: dict,
    final_pos,
    frame_steps: list[int],
    *,
    radius_m: Optional[float] = None,
) -> Optional[tuple[str, str]]:
    """Nearest distinguishable landmark within radius of a Floor destination.

    Nearest by AABB-gap, uniquely so by the active proximity margin. Naming
    uses ``resolve_named_objects`` (proximity, then mark); confusable
    landmarks are not skipped. ``radius_m`` comes from the placement CSV
    when present.
    """
    if radius_m is None:
        radius_m = _cfg().invisible_displacement.floor_anchor_radius_m
    target = _xz_from_any(final_pos)
    if target is None:
        return None
    dest_data = {'aabb_min': (target[0], 0.0, target[1]), 'aabb_max': (target[0], 0.0, target[1])}
    scored: list[tuple[float, str, str]] = []
    seen: set[str] = set()
    for si in frame_steps:
        step = step_by_index(episode, si)
        if not step:
            continue
        for oid, odata in (step.get('visible_objects') or {}).items():
            if oid in seen or _is_floor_receptacle(oid):
                continue
            if not _distinguishable_encoding_sighting(episode, si, oid):
                continue
            gap = object_aabb_gap_m(episode, oid, odata, '_dest', dest_data)
            if gap is None or gap > float(radius_m):
                continue
            seen.add(oid)
            scored.append((gap, oid, object_type_from_id(oid)))
    if not scored:
        return None
    scored.sort(key=lambda row: (row[0], row[1]))
    best_gap, best_id, _best_name = scored[0]
    margin_m, ratio = active_margin_m(episode)
    if len(scored) > 1:
        next_gap = scored[1][0]
        if next_gap - best_gap < float(margin_m):
            return None
        if ratio is not None and next_gap < best_gap * float(ratio):
            return None
    names = resolve_named_objects(episode, frame_steps, [best_id])
    if names is None or best_id not in names:
        return None
    return best_id, names[best_id].display_name


def _landmark_matches(visible_id: str, landmark_id: str) -> bool:
    """Exact ``obj-id`` equality. Type-stem prefixes are not a match."""
    return bool(visible_id) and visible_id == landmark_id


def _visible_oid_matching(step: dict, landmark_id: str) -> Optional[str]:
    """``landmark_id`` when that exact id is on the step, else None."""
    if not landmark_id:
        return None
    vis = step.get('visible_objects') or {}
    return landmark_id if landmark_id in vis else None


def _object_mark_at(
    episode: dict, step_idx: int, obj_id: Optional[str]
) -> Optional[dict]:
    """Slide overlay cue from episode GT at ``step_idx``.

    Overlay draws the 2D ``bbox`` center ``(cmin, rmin, cmax, rmax)`` only
    (camera pixels, origin top-left). ``local_point`` is stored for traceability
    but is the projected Unity pivot, not the marker position.
    """
    if not obj_id:
        return None
    step = step_by_index(episode, step_idx)
    if not step:
        return None
    vis = step.get('visible_objects') or {}
    odata = vis.get(obj_id)
    if odata is None:
        matches = [oid for oid in vis if _landmark_matches(oid, obj_id)]
        if len(matches) == 1:
            odata = vis.get(matches[0])
    if not isinstance(odata, dict):
        return None
    mark: dict = {}
    bbox = odata.get('bbox')
    if bbox and len(bbox) >= 4:
        mark['bbox'] = [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]
    lp = odata.get('local_point')
    if lp and len(lp) >= 2 and lp[0] is not None and lp[1] is not None:
        mark['local_point'] = [float(lp[0]), float(lp[1])]
    size = camera_size_wh(episode)
    if size:
        mark['frame_wh'] = [int(size[0]), int(size[1])]
    img = step.get('image_path')
    if img:
        mark['image_path'] = img
    return mark or None


def _rot3(rot) -> Optional[tuple[float, float, float]]:
    """``(x, y, z)`` Euler degrees from a dict or 3-sequence, else None."""
    if rot is None:
        return None
    if isinstance(rot, dict):
        return (
            float(rot.get('x') or 0.0),
            float(rot.get('y') or 0.0),
            float(rot.get('z') or 0.0),
        )
    if isinstance(rot, (list, tuple)) and len(rot) >= 3:
        return (float(rot[0]), float(rot[1]), float(rot[2]))
    return None


def _landmark_display_in_frames(
    episode: dict, landmark_id: Optional[str], frame_steps: list[int]
) -> Optional[str]:
    """Referring display name for the destination identified by exact ``obj-id``."""
    if not landmark_id or _is_floor_receptacle(landmark_id):
        return None
    names = resolve_named_objects(episode, frame_steps, [landmark_id])
    if names is None or landmark_id not in names:
        return None
    return names[landmark_id].display_name


def _object_distinguishable_in_frames(
    episode: dict,
    obj_id: str,
    frame_steps: list[int],
    *,
    min_bbox_area: Optional[float] = None,
    min_side: Optional[float] = None,
    min_visible_pixels: Optional[float] = None,
) -> bool:
    """True if ``obj_id`` is distinguishable in at least one of ``frame_steps``."""
    return any(
        _distinguishable_encoding_sighting(
            episode,
            si,
            obj_id,
            min_bbox_area=min_bbox_area,
            min_side=min_side,
            min_visible_pixels=min_visible_pixels,
        )
        for si in frame_steps
    )


def _relation_shift_magnitude(
    episode: dict, from_pos, to_pos, query_step: int
) -> Optional[str]:
    """``same_side`` / ``flipped_side``: did the move change the 45°-wedge bearing?

    Compares the pre-move and post-move positions from the query pose. Stored
    as an ID difficulty axis only; it does not gate items.
    """
    ag_pos, ag_rot = agent_pose_at_step(episode, query_step)
    if ag_pos is None or ag_rot is None:
        return None
    pre = ego_label_from_world_pose(
        ag_pos, ag_rot, from_pos, episode, ahead_half_width=_cfg().directions.ahead_half_width_full_deg
    )
    post = ego_label_from_world_pose(
        ag_pos, ag_rot, to_pos, episode, ahead_half_width=_cfg().directions.ahead_half_width_full_deg
    )
    if not pre or not post:
        return None
    return 'same_side' if pre == post else 'flipped_side'


def _id_raw_frames(step: dict) -> dict:
    """Per-frame detections before the question-visibility filter, if stored."""
    from cm_benchmark.generation.step_derived import raw_visible_frames

    frames = raw_visible_frames(step)
    return frames if frames else {}


def _id_raw_odata(episode: dict, step: dict, obj_id: str) -> Optional[dict]:
    """Detection for ``obj_id`` on the raw FOV, else the step's visible map."""
    frames = _id_raw_frames(step)
    if obj_id in frames:
        from cm_benchmark.generation.step_derived import hydrate_visible_object

        return hydrate_visible_object(episode, step, obj_id, frames[obj_id])
    odata = (step.get('visible_objects') or {}).get(obj_id)
    return odata if isinstance(odata, dict) else None


def _id_from_position(episode: dict, obj_id: str, at_step: int):
    """Pre-move pose: object-state at ``at_step``, else the raw encode detection."""
    from cm_benchmark.generator.ai2thor_nav_generator import state_at_step

    track = (episode.get('object_state_track') or {}).get(obj_id) or {}
    st = state_at_step(track.get('entries') or [], int(at_step))
    if st and st.get('position') is not None:
        pos = st.get('position')
        if isinstance(pos, (list, tuple)) and len(pos) >= 3:
            return (float(pos[0]), float(pos[1]), float(pos[2]))
    step = step_by_index(episode, int(at_step))
    if step is not None:
        odata = _id_raw_odata(episode, step, obj_id)
        if isinstance(odata, dict) and odata.get('position') is not None:
            pos = odata.get('position')
            if isinstance(pos, (list, tuple)) and len(pos) >= 3:
                return (float(pos[0]), float(pos[1]), float(pos[2]))
    return _object_world_pos(episode, obj_id)


def _id_in_raw_fov(episode: dict, obj_id: str, step_idx: int) -> bool:
    """True when ``obj_id`` is in the camera on this FOV step, before Q&A filtering."""
    if not is_fov_step(episode, step_idx):
        return False
    step = step_by_index(episode, step_idx)
    if step is None:
        return False
    from cm_benchmark.generation.step_derived import present_pixels

    # Any exported mask pixel counts as in view, even below the question filter.
    pix = present_pixels(step, obj_id)
    if pix is not None:
        return pix > 0
    frames = _id_raw_frames(step)
    if frames:
        return obj_id in frames
    return obj_id in (step.get('visible_objects') or {})


def _id_encode_sighting(episode: dict, step_idx: int, obj_id: str) -> bool:
    """Soft ``id_encode`` floors on the raw detection, plus an egocentric edge.

    The question-visibility DecisionTree drops small props (ambiguo) from
    ``visible_objects``. Encode still uses the raw frame and the soft floors,
    so a later hide can open a window.
    """
    if never_named(episode, obj_id) or not is_fov_step(episode, step_idx):
        return False
    step = step_by_index(episode, step_idx)
    if step is None:
        return False
    odata = _id_raw_odata(episode, step, obj_id)
    if not isinstance(odata, dict):
        return False
    if not fov_metrics_ok(
        odata,
        image_wh=camera_size_wh(episode),
        model=None,
        **_id_encode_fov(),
    ):
        return False
    return find_ego_edge(step, obj_id) is not None


def _id_displaced_object_name(
    episode: dict, step_idx: int, obj_id: str
) -> Optional[tuple[str, str]]:
    """``(object_type, disambiguator)`` for a displaced prop at its encode step.

    Sighting uses the raw FOV and soft ``id_encode`` floors. Naming still goes
    through ``resolve_named_objects``; a prop the question filter removed is
    put back on that one step so the name is not lost with the filter.
    """
    if not _id_encode_sighting(episode, int(step_idx), obj_id):
        return None
    step = step_by_index(episode, int(step_idx))
    if step is None:
        return None
    odata = _id_raw_odata(episode, step, obj_id)
    vis = dict(step.get('visible_objects') or {})
    if isinstance(odata, dict) and obj_id not in vis:
        vis[obj_id] = odata
    patched = {
        'step': int(step_idx),
        'visible_objects': vis,
        'agent': step.get('agent'),
        'edges_egocentric': step.get('edges_egocentric') or [],
        'image_path': step.get('image_path'),
    }
    named_ep = dict(episode)
    named_ep['steps'] = [patched]
    names = resolve_named_objects(named_ep, [int(step_idx)], [obj_id])
    if names is None or obj_id not in names:
        return None
    return names[obj_id].object_type, names[obj_id].phrase


def _object_hidden_through(
    episode: dict, obj_id: str, start_step: int, end_step: int
) -> bool:
    """True if ``obj_id`` is never in view (FOV list or track) in ``[start, end]``."""
    for step in episode.get('steps') or []:
        si = int(step['step'])
        if (
            start_step <= si <= end_step
            and is_fov_step(episode, si)
            and obj_id in (step.get('visible_objects') or {})
        ):
            return False
    track = (episode.get('object_state_track') or {}).get(obj_id) or {}
    for entry in track.get('entries') or []:
        t = entry.get('step', entry.get('timestep'))
        if t is None:
            continue
        if start_step <= int(t) <= end_step and (
            entry.get('in_camera_fov') or entry.get('visible')
        ):
            return False
    return True


def _last_distinguishable_sighting(
    episode: dict,
    obj_id: str,
    before_step: int,
    *,
    min_bbox_area: Optional[float] = None,
    min_side: Optional[float] = None,
    min_visible_pixels: Optional[float] = None,
    max_span: Optional[int] = None,
) -> Optional[int]:
    """Latest step < before_step where the object is FOV-distinguishable.

    Uses ``_distinguishable_encoding_sighting`` (size metrics + ego edge), not
    merely membership in ``visible_objects`` / ``last_seen_step`` (which can be
    a weak scrape of a large mesh). Pass softer thresholds for ID props.
    Searches backwards and stops ``max_span`` steps before ``before_step``
    (None searches the whole walk). Steps are ordered by ``step``.
    """
    steps = episode.get('steps') or []
    before = int(before_step)
    floor = None if max_span is None else before - int(max_span)
    end = bisect.bisect_left(steps, before, key=lambda st: int(st['step']))
    for i in range(end - 1, -1, -1):
        si = int(steps[i]['step'])
        if floor is not None and si < floor:
            break
        if _distinguishable_encoding_sighting(
            episode,
            si,
            obj_id,
            min_bbox_area=min_bbox_area,
            min_side=min_side,
            min_visible_pixels=min_visible_pixels,
        ):
            return si
    return None


def _candidates_for_event(episode: dict, event_id, obj_id: str) -> list[dict]:
    """``displacement_candidates`` rows (chosen / nearby / decoy) for one event + object."""
    return [
        row
        for row in episode.get('displacement_candidates') or []
        if row.get('event_id') == event_id and row.get('obj_id') == obj_id
    ]


def _option_specs_for_event(ev: dict, candidates: list[dict]) -> list[dict]:
    """Build diagnostic option specs: chosen + A-not-B + nearby + decoy."""
    by_role = {c.get('candidate_role'): c for c in candidates if c.get('candidate_role')}
    specs = []
    chosen = by_role.get('chosen')
    chosen_pos = (
        chosen.get('candidate_position')
        if chosen and chosen.get('candidate_position') is not None
        else ev.get('to_position')
    )
    chosen_rec = (
        (chosen.get('candidate_receptacle') if chosen else None)
        or ev.get('to_receptacle')
    )
    specs.append(
        {
            'role': 'chosen',
            'receptacle': chosen_rec,
            'position': chosen_pos,
            'is_answer': True,
        }
    )
    from_r = ev.get('from_receptacle')
    from_pos = ev.get('from_position')
    if from_pos is not None or (from_r and from_r != chosen_rec):
        specs.append(
            {
                'role': 'original_location',
                'receptacle': from_r,
                'position': from_pos,
                'is_answer': False,
            }
        )
    for role in ('nearby_receptacle', 'salient_decoy_location'):
        row = by_role.get(role)
        if not row:
            continue
        specs.append(
            {
                'role': role,
                'receptacle': row.get('candidate_receptacle'),
                'position': row.get('candidate_position'),
                'is_answer': False,
            }
        )
    return specs


def _hidden_query_candidates(episode: dict, obj_id: str, at_t: int) -> list[int]:
    """All steps ≥ at_t where object stays hidden from at_t through that step."""
    out: list[int] = []
    for step in episode.get('steps') or []:
        si = int(step['step'])
        if si < int(at_t) or not is_fov_step(episode, si):
            continue
        if _object_hidden_through(episode, obj_id, int(at_t), si):
            out.append(si)
    return out


def _unused_ego_label(used: set[str]) -> Optional[str]:
    """First ego-bank direction not already in ``used``, or None if none remain."""
    for lab in EGO_DIRECTION_OPTIONS:
        if lab not in used:
            return lab
    return None


def _aabb_around_world_pos(episode: dict, obj_id: str, pos) -> tuple:
    """Catalog extents centered on ``pos`` — for displaced objects at a new pose."""
    if pos is None or not obj_id:
        return None, None
    try:
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    except (TypeError, ValueError, IndexError):
        return None, None
    catalog = (episode.get('object_catalog') or {}).get(obj_id) or {}
    size = catalog.get('size')
    if size is not None:
        try:
            hx = abs(float(size[0])) / 2.0
            hy = abs(float(size[1])) / 2.0
            hz = abs(float(size[2])) / 2.0
            return (px - hx, py - hy, pz - hz), (px + hx, py + hy, pz + hz)
        except (TypeError, ValueError, IndexError):
            pass
    amin = catalog.get('aabb_min')
    amax = catalog.get('aabb_max')
    if amin is not None and amax is not None:
        try:
            cx = (float(amin[0]) + float(amax[0])) / 2.0
            cy = (float(amin[1]) + float(amax[1])) / 2.0
            cz = (float(amin[2]) + float(amax[2])) / 2.0
            dx, dy, dz = px - cx, py - cy, pz - cz
            return (
                (float(amin[0]) + dx, float(amin[1]) + dy, float(amin[2]) + dz),
                (float(amax[0]) + dx, float(amax[1]) + dy, float(amax[2]) + dz),
            )
        except (TypeError, ValueError, IndexError):
            return None, None
    return None, None


def _ego_pool_from_specs(
    episode: dict,
    specs: list[dict],
    query_step: int,
    *,
    obj_id: Optional[str] = None,
) -> tuple[Optional[str], list[str], list[str]]:
    """Map option specs to unique ego labels at query_step.

    Answer is kept first and is never duplicated. A distractor that lands on
    the answer's label is replaced with an unused ego-bank direction (tagged
    ``ego_bank_filler``, so the new label is not claimed as that pose). When
    no unused label remains, that distractor is omitted; the caller drops the
    item if the pool is still shorter than ``min_diagnostic_labels``.
    Answer bearings refuse sector-straddling AABB extents when ``obj_id`` is set.
    """
    ag_pos, ag_rot = agent_pose_at_step(episode, query_step)
    answer_dir: Optional[str] = None
    dir_pool: list[str] = []
    dir_seeds: list[str] = []
    labels_seen: set[str] = set()

    # Process answer first so it wins collisions with distractors.
    ordered = sorted(specs, key=lambda s: (0 if s.get('is_answer') else 1))
    for spec in ordered:
        if spec.get('position') is None:
            continue
        amin = amax = None
        count_drop = None
        if spec.get('is_answer') and obj_id:
            amin, amax = _aabb_around_world_pos(episode, obj_id, spec['position'])
            count_drop = 'invisible_displacement'
        lab = ego_label_from_world_pose(
            ag_pos,
            ag_rot,
            spec['position'],
            episode,
            ahead_half_width=_cfg().directions.ahead_half_width_full_deg,
            aabb_min=amin,
            aabb_max=amax,
            visible=False,
            count_straddle_drop=count_drop,
        )
        if not lab:
            continue
        if spec.get('is_answer'):
            if answer_dir is None:
                answer_dir = lab
                labels_seen.add(lab)
                dir_pool.append(lab)
            continue
        replaced = False
        if lab in labels_seen:
            if answer_dir is not None and lab == answer_dir:
                repaired = _unused_ego_label(labels_seen)
                if repaired is None:
                    continue
                lab = repaired
                replaced = True
            else:
                continue
        labels_seen.add(lab)
        dir_pool.append(lab)
        if replaced:
            dir_seeds.append('ego_bank_filler')
            dir_seeds.append(_mode_seed('ego_bank_filler', lab))
        else:
            dir_seeds.append(spec['role'])
            dir_seeds.append(_mode_seed(spec['role'], lab))
    return answer_dir, dir_pool, dir_seeds


def _id_label_changes_with_move(
    episode: dict,
    specs: list[dict],
    query_step: int,
    *,
    obj_id: str,
    answer_dir: str,
) -> bool:
    """True when the old position's ego label at ``query_step`` differs from the answer.

    The old label uses the object's box moved to its old position and the same
    sector-edge refusal as the answer (``directions.label_margin_deg``), so both
    labels are clear of every edge. No old position or no clear old label is False:
    the item could then be answered without the move. When True, the old location
    is always an option (``original_location`` in the rationale), which is what
    the A-not-B (perseveration) rate counts.
    """
    old = next((s for s in specs if s.get('role') == 'original_location'), None)
    if old is None or old.get('position') is None:
        return False
    ag_pos, ag_rot = agent_pose_at_step(episode, query_step)
    amin, amax = _aabb_around_world_pos(episode, obj_id, old['position'])
    old_dir = ego_label_from_world_pose(
        ag_pos,
        ag_rot,
        old['position'],
        episode,
        ahead_half_width=_cfg().directions.ahead_half_width_full_deg,
        aabb_min=amin,
        aabb_max=amax,
        visible=False,
    )
    return bool(old_dir) and old_dir != answer_dir


def _pad_id_ego_options(
    answer: str, pool: list[str], seeds: list[str]
) -> tuple[list[str], list[str]]:
    """Pad diagnostic ego labels to four with opposite / orthogonal / bank fillers.

    Diagnostic candidate bearings stay first. Fillers are tagged so rationale
    does not pretend they came from receptacle teleports.
    """
    out = [lab for lab in pool if lab]
    seeds_out = list(seeds)
    if answer and answer not in out:
        out.insert(0, answer)

    def _add(lab: str, mode: str) -> None:
        if lab and lab not in out and len(out) < _n_options():
            out.append(lab)
            seeds_out.append(mode)
            seeds_out.append(_mode_seed(mode, lab))

    _add(OPPOSITE.get(answer) or '', 'opposite_direction')
    _add(ORTHOGONAL.get(answer) or '', 'orthogonal_direction')
    for lab in EGO_DIRECTION_OPTIONS:
        if len(out) >= _n_options():
            break
        _add(lab, 'ego_bank_filler')
    return out[: _n_options()], seeds_out


def _pick_best_id_query_step(
    episode: dict, obj_id: str, at_t: int, specs: list[dict]
) -> Optional[int]:
    """Prefer a hidden query step where candidate poses yield ≥2 unique ego labels.

    Score: more unique diagnostic labels first, then later step among ties.
    Options are padded to four later in ``_try_ego_direction_fact``.
    """
    best: Optional[int] = None
    best_key = (-1, -1)
    for si in _hidden_query_candidates(episode, obj_id, at_t):
        answer, pool, _seeds = _ego_pool_from_specs(
            episode, specs, si, obj_id=obj_id
        )
        if not answer or answer not in pool or len(pool) < _cfg().invisible_displacement.min_diagnostic_labels:
            continue
        key = (len(pool), si)
        if key > best_key:
            best_key = key
            best = si
    return best


def _is_swap_event(ev: dict) -> bool:
    """True if the collector logged this move as a two-object swap."""
    return (
        str(ev.get('moved_via') or '').lower() == 'swap'
        or 'object_swap' in str(ev.get('notes') or '').lower()
        or bool(ev.get('swap_partner_id'))
    )


def _partner_event(episode: dict, ev: dict) -> Optional[dict]:
    """The partner's row of the same swap event, or None if it was not logged."""
    partner_id = ev.get('swap_partner_id')
    event_id = ev.get('event_id')
    if not partner_id or not event_id:
        return None
    for row in episode.get('displacement_events') or []:
        if row.get('event_id') == event_id and row.get('obj_id') == partner_id:
            return row
    return None


def _dest_clearly_visible(episode: dict, obj_id: str, step_idx: int) -> bool:
    """True when the destination passes the question-visibility floors on this step.

    A border sliver or a detection below the query floors does not count.
    """
    if never_named(episode, obj_id):
        return False
    step = step_by_index(episode, step_idx)
    if step is None:
        return False
    odata = _id_raw_odata(episode, step, obj_id)
    if not isinstance(odata, dict) or _mask_pixel_count(odata) <= 0:
        return False
    return fov_metrics_ok(
        odata,
        image_wh=camera_size_wh(episode),
        model=visibility_model_from_episode(episode),
    )


def _last_mask_step_before(episode: dict, obj_id: Optional[str], query_step: int) -> Optional[int]:
    """Latest FOV step before ``query_step`` where ``obj_id`` is clearly visible."""
    if not obj_id:
        return None
    last = None
    for step in episode.get('steps') or []:
        si = int(step.get('step'))
        if si >= int(query_step) or not is_fov_step(episode, si):
            continue
        if _dest_clearly_visible(episode, obj_id, si):
            last = si
    return last


def _build_id_frame_steps(
    episode: dict,
    enc_idx: int,
    query_step: int,
    *,
    also_from: Optional[list[int]] = None,
) -> list[int]:
    """FOV steps from the earliest sighting through the query, in time order.

    Repeated poses are dropped (same view again); encode and query are kept.
    """
    start = int(enc_idx)
    for si in also_from or []:
        if si is not None:
            start = min(start, int(si))
    steps = [
        int(step['step'])
        for step in episode.get('steps') or []
        if step.get('image_path')
        and is_fov_step(episode, step.get('step'))
        and start <= int(step['step']) <= int(query_step)
    ]
    return _drop_repeated_poses(episode, steps, keep=[enc_idx, query_step])


def _id_shown_frames(
    episode: dict,
    enc_idx: int,
    query_step: int,
    *,
    anchor_id: Optional[str] = None,
    dest_pos=None,
    radius_m: Optional[float] = None,
    partner_id: Optional[str] = None,
) -> Optional[list[int]]:
    """Frames that show the destination cue, then the walk to the query.

    The receptacle, the floor landmark, and a swap partner each need a
    clear sighting (question-visibility floors, not a border sliver) before
    the query. None means the item cannot be answered and must be dropped.
    ``k`` stays query minus the object encode.
    """
    also: list[int] = []
    if partner_id:
        seen = _last_mask_step_before(episode, partner_id, query_step)
        if seen is None:
            return None
        also.append(seen)
    if anchor_id and _is_floor_receptacle(anchor_id):
        prior = [
            int(step['step'])
            for step in episode.get('steps') or []
            if is_fov_step(episode, step.get('step')) and int(step['step']) < int(query_step)
        ]
        hit = _nearest_floor_anchor(
            episode, dest_pos, prior, radius_m=radius_m
        )
        if hit is None:
            return None
        seen = _last_mask_step_before(episode, hit[0], query_step)
        if seen is None:
            return None
        also.append(seen)
    elif anchor_id:
        seen = _last_mask_step_before(episode, anchor_id, query_step)
        if seen is None:
            return None
        also.append(seen)
    return _build_id_frame_steps(episode, enc_idx, query_step, also_from=also)


def _images_for_steps(episode: dict, frame_steps: list[int]) -> list[str]:
    """Frame paths for FOV-aligned ``frame_steps`` (steps without an image are skipped)."""
    return [
        p
        for si in frame_steps
        if is_fov_step(episode, si)
        for p in _img(step_by_index(episode, si))
    ]


def _total_turn_deg(episode: dict, from_step: int, to_step: int) -> Optional[float]:
    """Total agent turning (sum of |yaw change|, degrees) from ``from_step`` to ``to_step``.

    Left and right turns both add, so turning 90 deg left then back counts 180.
    Stored as ``rotation_since_last_seen``: how far the viewer must track a
    cue that is out of view (user decision 2026-11-25: measured, not capped).
    """
    total = 0.0
    prev = None
    for si in range(int(from_step), int(to_step) + 1):
        _pos, rot = agent_pose_at_step(episode, si)
        if rot is None:
            continue
        yaw = float(rot['y'] if isinstance(rot, dict) else rot[1])
        if prev is not None:
            total += abs((yaw - prev + 180.0) % 360.0 - 180.0)
        prev = yaw
    return None if prev is None else round(total, 1)


def _landmark_ego_label(episode: dict, landmark_id: Optional[str], query_step: int) -> Optional[str]:
    """Clear ego label of a landmark's whole floor box at ``query_step``, or None."""
    if not landmark_id or _is_floor_receptacle(landmark_id):
        return None
    rec = (episode.get('object_catalog') or {}).get(landmark_id) or {}
    amin, amax = rec.get('aabb_min'), rec.get('aabb_max')
    if amin and amax:
        pos = [(float(amin[i]) + float(amax[i])) / 2.0 for i in range(3)]
    else:
        pos = _object_world_pos(episode, landmark_id)
        amin = amax = None
    if pos is None:
        return None
    ag_pos, ag_rot = agent_pose_at_step(episode, query_step)
    return ego_label_from_world_pose(
        ag_pos,
        ag_rot,
        list(pos),
        episode,
        ahead_half_width=_cfg().directions.ahead_half_width_full_deg,
        aabb_min=amin,
        aabb_max=amax,
        visible=False,
    )


def _try_ego_direction_fact(
    episode: dict,
    ev: dict,
    *,
    obj_id: str,
    object_type: str,
    enc_idx: int,
    query_step: int,
    at_t: int,
    images: list[str],
    specs: list[dict],
    template_mode: str,
    answer_source: list[str],
    extra_fields: dict,
    disambiguator: str = '',
) -> Optional[PlannedFact]:
    """Invisible-displacement fact whose answer is the moved object's bearing now.

    None unless the option specs give the answer plus at least one distinct
    diagnostic bearing at ``query_step``; the pool is then padded to four.
    """
    answer_dir, dir_pool, dir_seeds = _ego_pool_from_specs(
        episode, specs, query_step, obj_id=obj_id
    )
    if not answer_dir or len(dir_pool) < _cfg().invisible_displacement.min_diagnostic_labels:
        return None
    if _cfg().invisible_displacement.require_label_change and not _id_label_changes_with_move(
        episode, specs, query_step, obj_id=obj_id, answer_dir=answer_dir
    ):
        return None
    ag_pos, ag_rot = agent_pose_at_step(episode, query_step)
    if not near_cardinal(ego_bearing_deg(ag_pos, ag_rot, ev.get('to_position'))):
        return None
    partner_id = extra_fields.get('swap_partner_id')
    landmark_id = (
        extra_fields.get('floor_anchor_id')
        or extra_fields.get('destination_landmark_id')
        or (
            None
            if _is_floor_receptacle(extra_fields.get('to_receptacle'))
            else extra_fields.get('to_receptacle')
        )
    )
    # "Moved onto / near the Y" must lead to the answer: Y's box gets the same
    # clear label as the object (a swap puts the object at the partner's old spot).
    if (
        template_mode != 'swap'
        and _cfg().invisible_displacement.anchor_same_sector
        and _landmark_ego_label(episode, landmark_id, query_step) != answer_dir
    ):
        return None
    cue_id = partner_id if template_mode == 'swap' else landmark_id
    cue_seen = _last_mask_step_before(episode, cue_id, query_step)
    dir_pool, dir_seeds = _pad_id_ego_options(answer_dir, dir_pool, dir_seeds)
    return PlannedFact(
        construct='invisible_displacement',
        status='ok',
        query_step=query_step,
        encoding_step=enc_idx,
        queried_object_id=obj_id,
        answer_label=answer_dir,
        answer_source=answer_source,
        image_paths=images,
        options_pool=dir_pool,
        distractor_seeds=dir_seeds,
        displacement_event=ev,
        extra={
            'object_type': object_type,
            'template_mode': template_mode,
            'frame_of_reference': 'egocentric',
            'k': max(1, int(query_step) - int(enc_idx)),
            'disambiguator': disambiguator,
            'rotation_since_last_seen': _total_turn_deg(
                episode, enc_idx if cue_seen is None else cue_seen, query_step
            ),
            **extra_fields,
        },
    )


def plan_invisible_displacement(episode: dict, max_items: int = 3) -> list[PlannedFact]:
    """Placement-candidate events when present; else ``displacement_events`` rows."""
    if episode.get('placement_candidates'):
        return _plan_id_from_placements(episode, max_items)
    return _plan_id_from_events(episode, max_items)


def _plan_id_from_events(episode: dict, max_items: int = 3) -> list[PlannedFact]:
    """One item per displacement_events row; direct (recall_direction) or swap modes.

    Displaced objects (and swap partners) must be **distinguishable** at an encode
    step before the move (DecisionTree if attached, else soft ``ID_ENCODE_FOV_*``),
    and **invisible** from the move through the query step. Destination landmarks
    for direct moves still must be nameable in shown frames. Ego MC options are
    diagnostic candidate bearings first, then padded to four from the ego bank.
    """
    events = episode.get('displacement_events') or []
    if not events:
        return []

    enc_kw = _id_encode_fov()
    out: list[PlannedFact] = []
    for ev in events:
        if len(out) >= max_items:
            break
        if not ev.get('hidden_during', False):
            continue
        obj_id = ev.get('obj_id')
        to_r = ev.get('to_receptacle')
        if not obj_id:
            continue
        from_pos = ev.get('from_position')
        if from_pos is None:
            enc_guess = _id_encode_step(episode, obj_id)
            if enc_guess is not None:
                from_pos = _id_from_position(episode, obj_id, enc_guess)
        window = _id_earliest_query_window(
            episode,
            obj_id,
            dest_pos=ev.get('to_position'),
            from_pos=from_pos,
            dest_anchor_id=to_r,
        )
        if window is None:
            continue
        enc_idx, at_t, query_step = window
        named = _id_displaced_object_name(episode, enc_idx, obj_id)
        if named is None:
            continue
        object_type, disambiguator = named

        candidates = _candidates_for_event(episode, ev.get('event_id'), obj_id)
        specs = _option_specs_for_event(ev, candidates)
        ev = dict(ev)
        ev['at_timestep'] = int(at_t)
        if not _object_hidden_through(episode, obj_id, int(at_t), int(query_step)):
            continue
        if not _has_real_move_between(episode, enc_idx, int(query_step)):
            continue

        partner_id = ev.get('swap_partner_id')
        dest_is_fixed = not _is_floor_receptacle(to_r) and not _is_pickupable_id(to_r)
        if _is_swap_event(ev) and partner_id and _is_pickupable_id(partner_id) and not dest_is_fixed:
            if not _partner_event(episode, ev):
                continue
            partner_enc = _last_distinguishable_sighting(
                episode, partner_id, int(at_t), **enc_kw
            )
            if partner_enc is None:
                continue
            if not _object_hidden_through(
                episode, partner_id, int(at_t), int(query_step)
            ):
                continue
            frame_steps = _id_shown_frames(
                episode, enc_idx, int(query_step), partner_id=partner_id
            )
            if not frame_steps:
                continue
            if not _object_distinguishable_in_frames(
                episode, partner_id, frame_steps, **enc_kw
            ):
                continue
            images = _images_for_steps(episode, frame_steps)
            if not images:
                continue
            partner_named = _id_displaced_object_name(episode, partner_enc, partner_id)
            if partner_named is None:
                continue
            partner_type, _partner_disamb = partner_named
            fact = _try_ego_direction_fact(
                episode,
                ev,
                obj_id=obj_id,
                object_type=object_type,
                enc_idx=enc_idx,
                query_step=query_step,
                at_t=int(at_t),
                images=images,
                specs=specs,
                template_mode='swap',
                answer_source=[
                    f"displacement_events[obj_id={obj_id}].to_position",
                    f"displacement_events[swap_partner_id={partner_id}].from_position",
                    f"agent_trajectory[{query_step}]",
                ],
                extra_fields={
                    'other_object_type': partner_type,
                    'swap_partner_id': partner_id,
                    'from_receptacle': ev.get('from_receptacle'),
                    'to_receptacle': to_r,
                },
                disambiguator=disambiguator,
            )
            if fact is not None and not _named_ids_confusable(
                episode, [obj_id, partner_id]
            ):
                out.append(fact)
            continue

        # Direct hidden place onto a receptacle landmark (or Floor + nearby anchor)
        frame_steps = _id_shown_frames(
            episode,
            enc_idx,
            int(query_step),
            anchor_id=to_r,
            dest_pos=ev.get('to_position'),
        )
        if not frame_steps:
            continue
        floor_anchor_name = None
        floor_anchor_id = None
        if _is_floor_receptacle(to_r):
            anchor = _nearest_floor_anchor(
                episode, ev.get('to_position'), frame_steps
            )
            if anchor is None:
                continue
            floor_anchor_id, floor_anchor_name = anchor
            loc = humanize_receptacle(to_r, floor_anchor_landmark=floor_anchor_name)
            if loc is None:
                continue
            new_location = loc
        else:
            dest_name = _landmark_display_in_frames(episode, to_r, frame_steps)
            if dest_name is None:
                continue
            new_location = dest_name
        images = _images_for_steps(episode, frame_steps)
        if not images:
            continue

        shift = _relation_shift_magnitude(
            episode, ev.get('from_position'), ev.get('to_position'), int(query_step)
        )

        # Direct moves: name the destination cue, ask ego bearing.
        fact = _try_ego_direction_fact(
            episode,
            ev,
            obj_id=obj_id,
            object_type=object_type,
            enc_idx=enc_idx,
            query_step=query_step,
            at_t=int(at_t),
            images=images,
            specs=specs,
            template_mode='recall_direction',
            answer_source=[
                f"displacement_events[obj_id={obj_id}].to_position",
                f"displacement_candidates[event_id={ev.get('event_id')}].chosen",
                f"agent_trajectory[{query_step}]",
            ],
            extra_fields={
                'new_location': new_location,
                'to_receptacle': to_r,
                'from_receptacle': ev.get('from_receptacle'),
                'destination_landmark_id': None if _is_floor_receptacle(to_r) else to_r,
                'floor_anchor_id': floor_anchor_id,
                'floor_anchor_landmark': floor_anchor_name,
                'relation_shift_magnitude': shift,
            },
            disambiguator=disambiguator,
        )
        if fact is not None:
            extra = fact.extra or {}
            named_ids = [
                obj_id,
                extra.get('floor_anchor_id'),
                extra.get('destination_landmark_id'),
            ]
            if not _named_ids_confusable(episode, named_ids):
                out.append(fact)

    if not out and events:
        return [
            PlannedFact(
                construct='invisible_displacement',
                status='unsupported',
                reason=(
                    'no_event_with_distinguishable_encode_hidden_query_and_unique_options'
                ),
            )
        ]
    return out


def _object_current_receptacle(episode: dict, obj_id: str, at_step: int) -> Optional[str]:
    """Parent receptacle from object_state at ``at_step``, else the catalog."""
    from cm_benchmark.generator.ai2thor_nav_generator import state_at_step

    track = (episode.get('object_state_track') or {}).get(obj_id) or {}
    st = state_at_step(track.get('entries') or [], int(at_step))
    if st and st.get('parent_receptacle'):
        return st['parent_receptacle']
    rec = (episode.get('object_catalog') or {}).get(obj_id) or {}
    return rec.get('parent_receptacle') or rec.get('receptacle')


def _xz_distance(a, b) -> Optional[float]:
    pa, pb = _xz_from_any(a), _xz_from_any(b)
    if pa is None or pb is None:
        return None
    return math.hypot(pa[0] - pb[0], pa[1] - pb[1])


def _dest_outside_frustum_through(episode: dict, dest_pos, start_step: int, end_step: int) -> bool:
    """True when ``dest_pos`` is outside the camera in every step of the window."""
    hits: list[Optional[bool]] = []
    for step in episode.get('steps') or []:
        si = int(step['step'])
        if si < int(start_step) or si > int(end_step):
            continue
        agent = step.get('agent') or {}
        hits.append(
            point_in_camera_frustum(
                agent.get('position'), agent.get('rotation'), dest_pos, episode
            )
        )
    if not hits or any(h is True for h in hits) or any(h is None for h in hits):
        return False
    return True


def _partner_occupying(episode: dict, dest_pos, exclude_id: str) -> Optional[str]:
    """Object whose AABB contains ``dest_pos`` (swap partner), else None."""
    dest_xz = _xz_from_any(dest_pos)
    if dest_xz is None:
        return None
    dest_data = {
        'aabb_min': (dest_xz[0], 0.0, dest_xz[1]),
        'aabb_max': (dest_xz[0], 0.0, dest_xz[1]),
    }
    for oid, rec in (episode.get('object_catalog') or {}).items():
        if oid == exclude_id or _is_floor_receptacle(oid):
            continue
        gap = object_aabb_gap_m(episode, oid, rec, '_dest', dest_data)
        if gap is not None and gap <= 0.0:
            return oid
    return None


def _anchor_in_frames(
    episode: dict,
    anchor_id: Optional[str],
    dest_pos,
    frame_steps: list[int],
    *,
    radius_m: Optional[float],
) -> Optional[tuple[str, str, bool]]:
    """``(anchor_id, display_name, is_floor)`` when the anchor is nameable.

    Confusable anchors are disambiguated like any named object (proximity,
    then mark) via ``resolve_named_objects``; they are not skipped.
    """
    if _is_floor_receptacle(anchor_id):
        hit = _nearest_floor_anchor(episode, dest_pos, frame_steps, radius_m=radius_m)
        if hit is None:
            return None
        return hit[0], hit[1], True
    oid = anchor_id if anchor_id else None
    if oid is None:
        return None
    names = resolve_named_objects(episode, frame_steps, [oid])
    if names is None or oid not in names:
        return None
    return oid, names[oid].display_name, False


def _receptacle_parent_is_anchor(cand: dict) -> bool:
    """Receptacle dests require ``parent_receptacle == anchor_id`` (floor always ok)."""
    if _is_floor_receptacle(cand.get('anchor_id')):
        return True
    anchor = cand.get('anchor_id')
    if not anchor:
        return False
    parent = cand.get('parent_receptacle')
    if parent is None:
        return True
    return str(parent) == str(anchor)


def _id_object_not_visible(episode: dict, obj_id: str, step_idx: int) -> bool:
    """True when ``obj_id`` is absent from the raw camera list at ``step_idx``."""
    step = step_by_index(episode, step_idx)
    return step is not None and not _id_in_raw_fov(episode, obj_id, step_idx)


def _id_hidden_through(episode: dict, obj_id: str, start_step: int, end_step: int) -> bool:
    """True if ``obj_id`` stays out of the raw camera on every FOV step in ``[start, end]``.

    ``start == end`` is the query itself (latest hide is that frame). An inverted
    range is not a window. The object-state track is checked on the same
    inclusive range so a logged in-camera sighting still rejects the window.
    """
    start_step, end_step = int(start_step), int(end_step)
    if end_step < start_step:
        return False
    saw = False
    for step in episode.get('steps') or []:
        si = int(step['step'])
        if si < start_step or si > end_step or not is_fov_step(episode, si):
            continue
        saw = True
        if _id_in_raw_fov(episode, obj_id, si):
            return False
    if not saw:
        return False
    track = (episode.get('object_state_track') or {}).get(obj_id) or {}
    for entry in track.get('entries') or []:
        t = entry.get('step', entry.get('timestep'))
        if t is None:
            continue
        if start_step <= int(t) <= end_step and (
            entry.get('in_camera_fov') or entry.get('visible')
        ):
            return False
    return True


def _mask_pixel_count(odata: Optional[dict]) -> float:
    """Mask pixels on a detection. Listed without a count still counts as visible."""
    if not isinstance(odata, dict):
        return 0.0
    pix = odata.get('visible_pixels')
    if pix is None:
        return 1.0
    try:
        return float(pix)
    except (TypeError, ValueError):
        return 0.0


def _object_mask_pixels(episode: dict, obj_id: Optional[str], step_idx: int) -> float:
    """Mask pixels of ``obj_id`` on ``step_idx`` (raw frame, then visible map)."""
    if not obj_id or not is_fov_step(episode, step_idx):
        return 0.0
    step = step_by_index(episode, step_idx)
    if step is None:
        return 0.0
    raw = _id_raw_frames(step)
    if obj_id in raw:
        return _mask_pixel_count(raw[obj_id])
    return _mask_pixel_count((step.get('visible_objects') or {}).get(obj_id))


def _id_encode_steps(episode: dict, obj_id: str) -> list[int]:
    """Every distinguishable raw-FOV sighting of ``obj_id``, latest first."""
    steps = [
        int(step.get('step'))
        for step in episode.get('steps') or []
        if is_fov_step(episode, step.get('step'))
        and _id_encode_sighting(episode, int(step.get('step')), obj_id)
    ]
    return sorted(steps, reverse=True)


def _id_encode_step(episode: dict, obj_id: str) -> Optional[int]:
    """Latest distinguishable raw-FOV sighting of ``obj_id``."""
    steps = _id_encode_steps(episode, obj_id)
    return steps[0] if steps else None


def _id_earliest_query_window(
    episode: dict,
    obj_id: str,
    *,
    dest_pos=None,
    from_pos=None,
    dest_anchor_id: Optional[str] = None,
) -> Optional[tuple[int, int, int]]:
    """Earliest ``(encode, move, query)`` within ``max_delay``, or None.

    Query is the first later FOV step where the destination anchor has no
    mask pixels, while the displaced object, its old position, and the
    destination point stay out of view from the hide through that step.
    Every distinguishable sighting is tried as the encode, latest first, so a
    later re-sighting of the object does not discard an earlier clear one
    (e.g. a scripted glance). ``max_delay`` bounds each encode→query span.
    """
    fov = [
        int(step['step'])
        for step in episode.get('steps') or []
        if is_fov_step(episode, step.get('step'))
    ]
    for enc in _id_encode_steps(episode, obj_id):
        window = _id_query_window_from(
            episode,
            obj_id,
            enc,
            fov,
            dest_pos=dest_pos,
            from_pos=from_pos,
            dest_anchor_id=dest_anchor_id,
        )
        if window is not None:
            return window
    return None


def _id_query_window_from(
    episode: dict,
    obj_id: str,
    enc: int,
    fov: list[int],
    *,
    dest_pos=None,
    from_pos=None,
    dest_anchor_id: Optional[str] = None,
) -> Optional[tuple[int, int, int]]:
    """Earliest valid ``(encode, move, query)`` for one encode sighting, or None."""
    max_delay = _cfg().invisible_displacement.max_delay
    later = [
        si
        for si in fov
        if si > enc and (max_delay is None or si - enc <= int(max_delay))
    ]
    if not later:
        return None
    first_later = later[0]
    for q in later:
        if not _id_hidden_through(episode, obj_id, first_later, q):
            continue
        if not _has_real_move_between(episode, enc, q):
            continue
        if dest_pos is not None and not _dest_outside_frustum_through(
            episode, dest_pos, first_later, q
        ):
            continue
        if from_pos is not None and not _dest_outside_frustum_through(
            episode, from_pos, first_later, q
        ):
            continue
        if dest_anchor_id and not _is_floor_receptacle(dest_anchor_id):
            if _object_mask_pixels(episode, dest_anchor_id, q) > 0:
                continue
        return (enc, q, q)
    return None


def _id_windows_for_object(
    episode: dict,
    obj_id: str,
    *,
    dest_pos=None,
    from_pos=None,
    dest_anchor_id: Optional[str] = None,
) -> list[tuple[int, int, int]]:
    """Zero or one window: the earliest query that satisfies the dest-hide rule."""
    window = _id_earliest_query_window(
        episode,
        obj_id,
        dest_pos=dest_pos,
        from_pos=from_pos,
        dest_anchor_id=dest_anchor_id,
    )
    return [window] if window is not None else []


def _placement_is_receptacle_or_floor(cand: dict) -> bool:
    """Receptacle and floor trials are place/recall items, not required swaps."""
    kind = str(cand.get('anchor_kind') or '').lower()
    if kind in ('receptacle', 'floor'):
        return True
    return _is_floor_receptacle(cand.get('anchor_id'))


def _swap_partner_ready(
    episode: dict, partner_id: str, move: int, query: int
) -> Optional[tuple[int, tuple[str, str]]]:
    """``(partner_encode, (type, phrase))`` when the occupying object can be a swap."""
    enc_kw = _id_encode_fov()
    partner_enc = _last_distinguishable_sighting(episode, partner_id, move, **enc_kw)
    if partner_enc is None:
        return None
    if not _object_hidden_through(episode, partner_id, move, query):
        return None
    named = _id_displaced_object_name(episode, partner_enc, partner_id)
    if named is None:
        return None
    return partner_enc, named


def _anchor_forces_recall(cand: dict) -> bool:
    """Non-pickupable receptacle anchors are place/recall items, never swaps."""
    kind = str(cand.get('anchor_kind') or '').lower()
    if kind != 'receptacle':
        return False
    anchor = cand.get('anchor_id')
    if _is_floor_receptacle(anchor):
        return False
    return not _is_pickupable_id(anchor)


def _placement_swap_decision(
    episode: dict, cand: dict, obj_id: str, move: int, query: int
) -> tuple[str, Optional[str], Optional[int], Optional[tuple[str, str]]]:
    """``(recall|swap|drop, partner_id, partner_encode, partner_name)``.

    A non-pickupable receptacle anchor is always recall ("moved onto the
    anchor"). A swap partner must be pickupable and encodable. Receptacle and
    floor placements whose partner fails stay recall items. Any other
    placement that would have been a swap is dropped when the partner fails.
    """
    if _anchor_forces_recall(cand):
        return 'recall', None, None, None
    partner_id = _partner_occupying(episode, cand.get('position'), obj_id)
    if not partner_id:
        return 'recall', None, None, None
    if not _is_pickupable_id(partner_id):
        if _placement_is_receptacle_or_floor(cand):
            return 'recall', None, None, None
        return 'drop', None, None, None
    ready = _swap_partner_ready(episode, partner_id, move, query)
    if ready is not None:
        partner_enc, named = ready
        return 'swap', partner_id, partner_enc, named
    if _placement_is_receptacle_or_floor(cand):
        return 'recall', None, None, None
    return 'drop', None, None, None


def _specs_from_placement(chosen: dict, siblings: list[dict], ev: dict) -> list[dict]:
    """Chosen dest + original location + other successful candidates as distractors."""
    specs = [
        {
            'role': 'chosen',
            'receptacle': chosen.get('anchor_id'),
            'position': chosen.get('position'),
            'is_answer': True,
        }
    ]
    if ev.get('from_position') is not None or ev.get('from_receptacle'):
        specs.append(
            {
                'role': 'original_location',
                'receptacle': ev.get('from_receptacle'),
                'position': ev.get('from_position'),
                'is_answer': False,
            }
        )
    for row in siblings:
        if row is chosen:
            continue
        if row.get('position') == chosen.get('position') and row.get('anchor_id') == chosen.get(
            'anchor_id'
        ):
            continue
        specs.append(
            {
                'role': 'nearby_receptacle',
                'receptacle': row.get('anchor_id'),
                'position': row.get('position'),
                'is_answer': False,
            }
        )
    return specs


def _successful_placements(episode: dict) -> list[dict]:
    """Successful ``placement_candidates`` rows, with floor rows as floor destinations.

    The collector writes a floor trial with ``anchor_kind == 'floor'`` and the
    nearby landmark as ``anchor_id``: the object lies on the floor beside that
    landmark, not on it. Such a row gets ``anchor_id`` ``'Floor'`` (the landmark
    id is kept in ``floor_landmark_id``), so the question reads "the floor near
    the X" and the landmark is the one nearest to the destination point.
    """
    rows: list[dict] = []
    for row in episode.get('placement_candidates') or []:
        if not (row.get('success') and row.get('obj_id') and row.get('position') is not None):
            continue
        kind = str(row.get('anchor_kind') or '').lower()
        if kind == 'floor' and not _is_floor_receptacle(row.get('anchor_id')):
            row = {**row, 'floor_landmark_id': row.get('anchor_id'), 'anchor_id': 'Floor'}
        rows.append(row)
    return rows


def id_placement_funnel(episode: dict) -> list[tuple[str, int]]:
    """Count remaining ``(obj, candidate, window)`` triples after each ID gate."""
    successful = _successful_placements(episode)
    counts: list[tuple[str, int]] = [('successful_candidates', len(successful))]
    min_disp = _cfg().invisible_displacement.min_displacement_m
    by_obj: dict[str, list[dict]] = {}
    for row in successful:
        by_obj.setdefault(row['obj_id'], []).append(row)

    triples: list[tuple[str, dict, tuple[int, int, int]]] = []
    for obj_id, rows in by_obj.items():
        enc = _id_encode_step(episode, obj_id)
        if enc is None:
            continue
        from_pos = _id_from_position(episode, obj_id, enc)
        for cand in rows:
            window = _id_earliest_query_window(
                episode,
                obj_id,
                dest_pos=cand.get('position'),
                from_pos=from_pos,
                dest_anchor_id=cand.get('anchor_id'),
            )
            if window is not None:
                triples.append((obj_id, cand, window))
    counts.append(('encode_hidden_query_window', len(triples)))

    named: list[tuple[str, dict, tuple[int, int, int], tuple[str, str]]] = []
    for obj_id, cand, window in triples:
        named_obj = _id_displaced_object_name(episode, window[0], obj_id)
        if named_obj is not None:
            named.append((obj_id, cand, window, named_obj))
    counts.append(('displaced_object_nameable', len(named)))

    after_disp = []
    for obj_id, cand, window, named_obj in named:
        from_pos = _id_from_position(episode, obj_id, window[0])
        disp = _xz_distance(from_pos, cand['position'])
        if disp is not None and disp >= min_disp:
            after_disp.append((obj_id, cand, window, named_obj, from_pos, disp))
    counts.append(('min_displacement', len(after_disp)))

    after_rec = []
    for obj_id, cand, window, named_obj, from_pos, disp in after_disp:
        from_rec = _object_current_receptacle(episode, obj_id, window[0])
        if from_rec and cand.get('anchor_id') and _landmark_matches(cand['anchor_id'], from_rec):
            continue
        after_rec.append((obj_id, cand, window, named_obj, from_pos, disp, from_rec))
    counts.append(('dest_not_current_receptacle', len(after_rec)))

    after_parent = []
    for row in after_rec:
        if _receptacle_parent_is_anchor(row[1]):
            after_parent.append(row)
    counts.append(('receptacle_parent_eq_anchor', len(after_parent)))

    after_frustum = []
    for obj_id, cand, window, named_obj, from_pos, disp, from_rec in after_parent:
        _enc, move, query = window
        if _dest_outside_frustum_through(episode, cand['position'], move, query):
            after_frustum.append((obj_id, cand, window, named_obj, from_pos, disp, from_rec))
    counts.append(('dest_outside_frustum', len(after_frustum)))

    after_anchor = []
    for obj_id, cand, window, named_obj, from_pos, disp, from_rec in after_frustum:
        enc, move, query = window
        radius = cand.get('radius_m')
        if radius is None:
            radius = _cfg().invisible_displacement.floor_anchor_radius_m
        frame_steps = _id_shown_frames(
            episode,
            enc,
            query,
            anchor_id=cand.get('anchor_id'),
            dest_pos=cand.get('position'),
            radius_m=float(radius),
        )
        anchor = None
        if frame_steps:
            anchor = _anchor_in_frames(
                episode, cand.get('anchor_id'), cand['position'], frame_steps, radius_m=float(radius)
            )
        if anchor is not None:
            after_anchor.append(
                (obj_id, cand, window, named_obj, from_pos, disp, from_rec, anchor, radius)
            )
    counts.append(('anchor_nameable', len(after_anchor)))

    after_partner = []
    for obj_id, cand, window, named_obj, from_pos, disp, from_rec, anchor, radius in after_anchor:
        _enc, move, query = window
        decision, _partner, _penc, _pnamed = _placement_swap_decision(
            episode, cand, obj_id, move, query
        )
        if decision == 'drop':
            continue
        after_partner.append(
            (obj_id, cand, window, named_obj, from_pos, disp, from_rec, anchor, radius)
        )
    counts.append(('swap_partner_ok', len(after_partner)))

    n_changed = 0
    n_options = 0
    for obj_id, cand, window, named_obj, from_pos, disp, from_rec, anchor, radius in after_partner:
        enc, move, query = window
        object_type, disambiguator = named_obj
        anchor_id, new_location, is_floor = anchor
        decision, partner_id, _penc, _pnamed = _placement_swap_decision(
            episode, cand, obj_id, move, query
        )
        if decision == 'drop':
            continue
        extra_fields: dict = {
            'new_location': new_location,
            'to_receptacle': cand.get('anchor_id'),
            'from_receptacle': from_rec,
            'floor_anchor_id': anchor_id if is_floor else None,
            'floor_anchor_landmark': new_location if is_floor else None,
        }
        ev = {
            'obj_id': obj_id,
            'at_timestep': move,
            'from_receptacle': from_rec,
            'to_receptacle': cand.get('anchor_id'),
            'from_position': from_pos,
            'to_position': cand['position'],
            'hidden_during': True,
        }
        images = _images_for_steps(
            episode,
            _id_shown_frames(
                episode,
                enc,
                query,
                anchor_id=cand.get('anchor_id'),
                dest_pos=cand.get('position'),
                radius_m=float(radius),
                partner_id=partner_id if decision == 'swap' else None,
            )
            or [],
        )
        if not images:
            continue
        specs = _specs_from_placement(cand, by_obj[obj_id], ev)
        if _cfg().invisible_displacement.require_label_change:
            answer_dir = _ego_pool_from_specs(episode, specs, query, obj_id=obj_id)[0]
            if not answer_dir or not _id_label_changes_with_move(
                episode, specs, query, obj_id=obj_id, answer_dir=answer_dir
            ):
                continue
        n_changed += 1
        fact = _try_ego_direction_fact(
            episode,
            ev,
            obj_id=obj_id,
            object_type=object_type,
            enc_idx=enc,
            query_step=query,
            at_t=move,
            images=images,
            specs=specs,
            template_mode='swap' if decision == 'swap' else 'recall_direction',
            answer_source=['funnel'],
            extra_fields=extra_fields,
            disambiguator=disambiguator,
        )
        if fact is not None:
            n_options += 1
    counts.append(('label_changes_with_move', n_changed))
    counts.append(('diagnostic_options', n_options))
    return counts


def _id_landmark_far_from_object(episode: dict, landmark_id: Optional[str], obj_id: str) -> bool:
    """The landmark naming the destination is ``min_landmark_gap_m`` from the object's old box.

    Rejects "moved onto the Countertop" when the object was already on that
    countertop, and "the floor near the Countertop" when it sat on or beside it.
    """
    if not landmark_id or _is_floor_receptacle(landmark_id):
        return True
    catalog = episode.get('object_catalog') or {}
    gap = object_aabb_gap_m(
        episode, landmark_id, catalog.get(landmark_id) or {}, obj_id, catalog.get(obj_id) or {}
    )
    if gap is None:
        return False
    return gap >= float(_cfg().invisible_displacement.min_landmark_gap_m)


def _plan_id_from_placements(episode: dict, max_items: int = 3) -> list[PlannedFact]:
    """Build ID items from successful ``placement_candidates`` + hidden walk windows."""
    successful = _successful_placements(episode)
    if not successful:
        return [
            PlannedFact(
                construct='invisible_displacement',
                status='unsupported',
                reason='no_successful_placement_candidates',
            )
        ]

    min_disp = _cfg().invisible_displacement.min_displacement_m
    by_obj: dict[str, list[dict]] = {}
    for row in successful:
        by_obj.setdefault(row['obj_id'], []).append(row)

    ranked: list[tuple[tuple, PlannedFact]] = []
    for obj_id, rows in by_obj.items():
        enc = _id_encode_step(episode, obj_id)
        if enc is None:
            continue
        # The object does not move before the hide, so any sighting gives its pose
        from_pos = _id_from_position(episode, obj_id, enc)
        for cand in rows:
            dest = cand['position']
            window = _id_earliest_query_window(
                episode,
                obj_id,
                dest_pos=dest,
                from_pos=from_pos,
                dest_anchor_id=cand.get('anchor_id'),
            )
            if window is None:
                continue
            enc, move, query = window
            # Name and receptacle at the encode this window uses
            named = _id_displaced_object_name(episode, enc, obj_id)
            if named is None:
                continue
            object_type, disambiguator = named
            from_rec = _object_current_receptacle(episode, obj_id, enc)
            radius = cand.get('radius_m')
            if radius is None:
                radius = _cfg().invisible_displacement.floor_anchor_radius_m
            frame_steps = _id_shown_frames(
                episode,
                enc,
                query,
                anchor_id=cand.get('anchor_id'),
                dest_pos=dest,
                radius_m=float(radius),
            )
            if not frame_steps:
                continue
            disp = _xz_distance(from_pos, dest)
            if disp is None or disp < min_disp:
                continue
            if from_rec and cand.get('anchor_id') and _landmark_matches(
                cand['anchor_id'], from_rec
            ):
                continue
            if not _receptacle_parent_is_anchor(cand):
                continue
            if not _dest_outside_frustum_through(episode, dest, move, query):
                continue
            anchor = _anchor_in_frames(
                episode,
                cand.get('anchor_id'),
                dest,
                frame_steps,
                radius_m=float(radius),
            )
            if anchor is None:
                continue
            anchor_id, new_location, is_floor = anchor
            if not _id_landmark_far_from_object(episode, anchor_id, obj_id):
                continue
            decision, partner_id, _partner_enc, partner_named = _placement_swap_decision(
                episode, cand, obj_id, move, query
            )
            if decision == 'drop':
                continue
            extra_fields: dict = {
                'new_location': new_location,
                'to_receptacle': cand.get('anchor_id'),
                'from_receptacle': from_rec,
                'destination_landmark_id': None if is_floor else anchor_id,
                'floor_anchor_id': anchor_id if is_floor else None,
                'floor_anchor_landmark': new_location if is_floor else None,
                'floor_anchor_radius_m': float(radius) if is_floor else None,
                'relation_shift_magnitude': _relation_shift_magnitude(
                    episode, from_pos, dest, query
                ),
            }
            template_mode = 'recall_direction'
            answer_source = [
                f'placement_candidates[obj_id={obj_id},anchor_id={cand.get("anchor_id")}].position',
                f'object_state_track[{obj_id}]',
                f'agent_trajectory[{query}]',
            ]
            if decision == 'swap' and partner_id and partner_named is not None:
                extra_fields['other_object_type'] = partner_named[0]
                extra_fields['swap_partner_id'] = partner_id
                template_mode = 'swap'
                answer_source.append(
                    f'placement_candidates[obj_id={obj_id}].swap_partner={partner_id}'
                )
            ev = {
                'obj_id': obj_id,
                'at_timestep': move,
                'from_receptacle': from_rec,
                'to_receptacle': cand.get('anchor_id'),
                'from_position': from_pos,
                'to_position': dest,
                'hidden_during': True,
                'swap_partner_id': partner_id if decision == 'swap' else None,
                'moved_via': 'swap' if decision == 'swap' else 'place',
                'radius_m': radius,
            }
            if decision == 'swap' and partner_id:
                frame_steps = _id_shown_frames(
                    episode,
                    enc,
                    query,
                    anchor_id=cand.get('anchor_id'),
                    dest_pos=dest,
                    radius_m=float(radius),
                    partner_id=partner_id,
                )
                if not frame_steps:
                    continue
            images = _images_for_steps(episode, frame_steps)
            if not images:
                continue
            specs = _specs_from_placement(cand, rows, ev)
            fact = _try_ego_direction_fact(
                episode,
                ev,
                obj_id=obj_id,
                object_type=object_type,
                enc_idx=enc,
                query_step=query,
                at_t=move,
                images=images,
                specs=specs,
                template_mode=template_mode,
                answer_source=answer_source,
                extra_fields=extra_fields,
                disambiguator=disambiguator,
            )
            if fact is None:
                continue
            n_diag = len(fact.options_pool or [])
            ranked.append(((-int(query), -n_diag, -float(disp), obj_id), fact))

    if not ranked:
        return [
            PlannedFact(
                construct='invisible_displacement',
                status='unsupported',
                reason=(
                    'no_placement_with_distinguishable_encode_hidden_query_and_unique_options'
                ),
            )
        ]
    ranked.sort(key=lambda row: row[0])
    return [fact for _key, fact in ranked[: max(0, int(max_items))]]


def _agent_pose_dict(episode: dict, step_idx: int) -> Optional[dict]:
    """``{x, y, z, heading}`` of the agent at a step (heading = yaw), or None."""
    pos, rot = agent_pose_at_step(episode, step_idx)
    if pos is None or rot is None:
        return None
    d = xyz_as_dict(pos)
    if d is None:
        return None
    try:
        heading = float(rot[1] if len(rot) > 1 else rot[0])
    except (TypeError, ValueError, IndexError):
        return None
    return {'x': d['x'], 'y': d['y'], 'z': d['z'], 'heading': heading}


def _object_static_between(
    episode: dict, obj_id: str, t0: int, t1: int, *, eps: Optional[float] = None
) -> bool:
    """Confirm object position unchanged via object_state_track (when present)."""
    if eps is None:
        eps = _cfg().spatial_updating.object_static_eps_m
    track = (episode.get('object_state_track') or {}).get(obj_id) or {}
    entries = track.get('entries') or []
    if not entries:
        # No track and not in displacement_events → treat as static
        return obj_id not in _displaced_ids(episode)
    positions = []
    for entry in entries:
        t = entry.get('step', entry.get('timestep'))
        if t is None:
            continue
        if int(t0) <= int(t) <= int(t1):
            xz = _xz_from_any(entry.get('position'))
            if xz is not None:
                positions.append(xz)
    if len(positions) < 2:
        return True
    x0, z0 = positions[0]
    for x, z in positions[1:]:
        if abs(x - x0) > eps or abs(z - z0) > eps:
            return False
    return True


def _net_pose_changed_between(
    episode: dict,
    t0: int,
    t1: int,
    *,
    pos_tol: Optional[float] = None,
    heading_tol_deg: Optional[float] = None,
) -> bool:
    """True if encode→query has real position OR heading change (not action count)."""
    su = _cfg().spatial_updating
    if pos_tol is None:
        pos_tol = su.min_pos_change_m
    if heading_tol_deg is None:
        heading_tol_deg = su.min_heading_change_deg
    a = _agent_pose_dict(episode, int(t0))
    b = _agent_pose_dict(episode, int(t1))
    if a is None or b is None:
        return False
    return net_pose_changed(a, b, pos_tol=pos_tol, heading_tol_deg=heading_tol_deg)


def plan_spatial_updating(
    episode: dict,
    max_items: int = 2,
    *,
    min_delay: int = 2,
    max_delay: Optional[int] = None,
) -> list[PlannedFact]:
    """Bearing at NEW pose after real agent motion; object static and not visible now.

    Encoding step is the latest distinguishable prior sighting (not raw
    ``last_seen_step``). Net pose change is verified from agent_trajectory
    (position OR heading), never from action count alone. Duplicate
    (object, encode) pairs with identical answers across query steps are dropped.
    """
    validate_delay_window('spatial_updating', min_delay, max_delay)
    max_delay = _span_limited_delay(max_delay)

    displaced = _displaced_ids(episode)
    out: list[PlannedFact] = []
    pool_cap = max(max_items, _cfg().budget.candidate_pool)
    # (obj_id, encode_step) -> answer_label of first emitted item
    seen_answers: dict[tuple[str, int], str] = {}
    for step in episode.get('steps') or []:
        if len(out) >= pool_cap:
            break
        step_idx = int(step['step'])
        if not is_fov_step(episode, step_idx):
            continue
        for obj_id, mem in (step.get('non_visible_objects') or {}).items():
            if obj_id in displaced:
                continue
            # Encode at last distinguishable sighting, not last FOV scrape.
            enc_idx = _last_distinguishable_sighting(
                episode, obj_id, step_idx, max_span=max_delay
            )
            if enc_idx is None or step_idx <= enc_idx:
                continue
            k = step_idx - enc_idx
            if not _delay_is_allowed(k, min_delay, max_delay):
                continue
            enc = step_by_index(episode, enc_idx)
            if enc is None:
                continue
            if not _net_pose_changed_between(episode, enc_idx, step_idx):
                continue
            if not _fits_whole(episode, enc_idx, step_idx):
                continue
            if not _object_static_between(episode, obj_id, enc_idx, step_idx):
                continue
            # Queried object must NOT be visible at final pose (no mask pixel at all)
            if obj_id in (step.get('visible_objects') or {}):
                continue
            if _id_in_raw_fov(episode, obj_id, step_idx):
                continue
            # Recompute bearing from poses (equal wedges); no stored-triple fallback
            ag_pos, ag_rot = agent_pose_at_step(episode, step_idx)
            obj_pos = mem.get('position') or (mem.get('last_known') or {}).get('position')
            if obj_pos is None:
                obj_pos = _object_world_pos(episode, obj_id)
            mem_box = mem if isinstance(mem, dict) else {}
            amin, amax = _aabb_minmax(episode, obj_id, mem_box)
            label = ego_label_from_world_pose(
                ag_pos,
                ag_rot,
                obj_pos,
                episode,
                ahead_half_width=_cfg().directions.ahead_half_width_full_deg,
                aabb_min=amin,
                aabb_max=amax,
                visible=False,
                count_straddle_drop='spatial_updating',
            )
            key = (obj_id, enc_idx)
            if not label or seen_answers.get(key) == label:
                continue  # no label, or same encode/answer already emitted
            bearing = ego_bearing_deg(ag_pos, ag_rot, obj_pos)
            if not near_cardinal(bearing):
                continue
            enc_vis = (enc.get('visible_objects') or {}).get(obj_id) or {}
            pre = _ego_label_at(
                episode,
                enc_idx,
                obj_id,
                obj_pos=enc_vis.get('position'),
                ahead_half_width=_cfg().directions.ahead_half_width_fov_deg,
            )
            if pre and pre not in EGO_DIRECTION_OPTIONS:
                pre = None
            pool, seeds = _ego_pool_with_diagnostics(label, pre or '')
            if pre and pre != label:
                seeds.append('pre_move_bearing')
                seeds.append(_mode_seed('pre_move_bearing', pre))
            disambiguator = _referring_disambiguator(episode, enc_idx, obj_id)
            if disambiguator is None:
                continue
            seen_answers[key] = label
            out.append(
                PlannedFact(
                    construct='spatial_updating',
                    status='ok',
                    query_step=step_idx,
                    encoding_step=enc_idx,
                    queried_object_id=obj_id,
                    answer_label=label,
                    answer_source=[
                        f"agent_trajectory[{enc_idx}→{step_idx}] (net pose change)",
                        f"object_state_track[{obj_id}] (static)",
                        f"agent_pose@[{step_idx}] + object_position (equal-wedge bearing)",
                    ],
                    image_paths=_images_between(episode, enc_idx, step_idx),
                    options_pool=pool,
                    distractor_seeds=seeds,
                    extra={
                        'object_type': object_type_from_id(obj_id, {obj_id: mem}),
                        'pre_move_label': pre,
                        'axis_offset_deg': (
                            None if bearing is None else round(off_axis_deg(bearing), 1)
                        ),
                        'rotation_since_last_seen': _total_turn_deg(episode, enc_idx, step_idx),
                        'k': k,
                        'frame_of_reference': 'egocentric',
                        'disambiguator': disambiguator,
                    },
                )
            )
    objects = _spread_by_delay(out, _cfg().spatial_updating.delay_steps)[:max_items]
    return objects + _plan_homing(episode, max_items, min_delay=min_delay, max_delay=max_delay)


_HOMING_MIRROR = {'to your left': 'to your right', 'to your right': 'to your left'}


def _plan_homing(
    episode: dict,
    max_items: int,
    *,
    min_delay: int = 2,
    max_delay: Optional[int] = None,
) -> list[PlannedFact]:
    """Spatial updating, pointing back to the start (``template_mode`` homing).

    "Where is the spot where you stood in frame i, relative to you in the last
    frame?" The answer is the ego label of the agent's frame-i position from its
    frame-n pose (path integration: no object marks the spot). Every non-repeated
    frame from i to n is shown, the span has at least
    ``spatial_working_memory.heading_min_turn_events`` turn events, frames i and n
    share no clearly seen object, the spot is at least
    ``spatial_updating.homing_min_displacement_m`` away, and its bearing is
    near-cardinal and clear of the label margin. For each last frame the shortest
    span per (answer, difficulty tier) is a candidate, so long spans reach the hard
    tier; candidates are drawn round-robin over those groups, rarest first, each
    frame used once as i and once as n.
    """
    if max_items <= 0:
        return []
    swm = _cfg().spatial_working_memory
    min_disp = float(_cfg().spatial_updating.homing_min_displacement_m)
    fov = sorted(
        int(st['step'])
        for st in episode.get('steps') or []
        if st.get('image_path') and is_fov_step(episode, st['step'])
    )
    cands: list[PlannedFact] = []
    for qi, n in enumerate(fov):
        pos_n, rot_n = agent_pose_at_step(episode, n)
        if pos_n is None or rot_n is None:
            continue
        seen_n = set((step_by_index(episode, n) or {}).get('visible_objects') or {})
        best: dict[tuple, PlannedFact] = {}
        for i in reversed(fov[:qi]):
            k = n - i
            if max_delay is not None and k > max_delay:
                break
            if not _fits_whole(episode, i, n):
                break
            if k < min_delay:
                continue
            rows = _heading_rows(episode, i, n)
            _net, total, events = heading_turn_events(rows)
            if len(events) < int(swm.heading_min_turn_events):
                continue
            disp = _displacement_m(rows)
            if disp is None or disp < min_disp:
                continue
            pos_i, rot_i = agent_pose_at_step(episode, i)
            if pos_i is None or rot_i is None:
                continue
            bearing = ego_bearing_deg(pos_n, rot_n, pos_i)
            if not near_cardinal(bearing):
                continue
            label = ego_label_from_world_pose(pos_n, rot_n, pos_i, episode)
            if label not in EGO_DIRECTION_OPTIONS:
                continue
            tier = difficulty_tier(
                'spatial_updating', {'rotation_since_last_seen': round(total, 1)}
            )
            if (label, tier) in best:
                continue
            if seen_n & set((step_by_index(episode, i) or {}).get('visible_objects') or {}):
                continue
            # Distractors: turns ignored (bearing with the frame-i heading),
            # left/right mirrored, and "behind you" (the start is where you came from).
            ignored = ego_label_from_world_pose(pos_n, rot_i, pos_i, episode)
            pool = [label]
            seeds: list[str] = []
            for tag, lab in (
                ('rotation_ignored', ignored),
                ('mirrored', _HOMING_MIRROR.get(label)),
                ('straight_back', 'behind you'),
            ):
                if lab in EGO_DIRECTION_OPTIONS and lab not in pool:
                    pool.append(lab)
                    seeds.append(_mode_seed(tag, lab))
            for lab in EGO_DIRECTION_OPTIONS:
                if len(pool) >= _n_options():
                    break
                if lab not in pool:
                    pool.append(lab)
            best[(label, tier)] = PlannedFact(
                construct='spatial_updating',
                status='ok',
                query_step=n,
                encoding_step=i,
                queried_object_id=None,
                answer_label=label,
                answer_source=[
                    f'agent_trajectory[{i}].position (start spot)',
                    f'agent_trajectory[{n}] (final pose; equal-wedge bearing)',
                ],
                image_paths=_images_between(episode, i, n),
                options_pool=pool,
                distractor_seeds=seeds,
                extra={
                    'template_mode': 'homing',
                    'frame_of_reference': 'egocentric',
                    'k': k,
                    'axis_offset_deg': round(off_axis_deg(bearing), 1),
                    'rotation_since_last_seen': round(total, 1),
                    'total_rotation_deg': round(total, 1),
                    'n_turn_events': len(events),
                    'displacement_m': disp,
                },
            )
        cands.extend(best.values())
    groups: dict[tuple, list[PlannedFact]] = {}
    for f in cands:
        tier = difficulty_tier('spatial_updating', f.extra)
        groups.setdefault((f.answer_label, str(tier)), []).append(f)
    out: list[PlannedFact] = []
    used_i: set[int] = set()
    used_n: set[int] = set()
    while len(out) < max_items and any(groups.values()):
        for key in sorted(groups, key=lambda g: (len(groups[g]), g)):
            if len(out) >= max_items:
                break
            bucket = groups[key]
            while bucket:
                f = bucket.pop(0)
                if f.encoding_step in used_i or f.query_step in used_n:
                    continue
                out.append(f)
                used_i.add(int(f.encoding_step))
                used_n.add(int(f.query_step))
                break
    return out


def plan_allocentric_encoding(episode: dict, max_items: int = 1) -> list[PlannedFact]:
    """Unsupported until trusted reference facing / edges_object_frame exists."""
    return [
        PlannedFact(
            construct='allocentric_encoding',
            status='unsupported',
            reason='no_trusted_reference_facing_edges_object_frame_empty',
        )
    ][:max_items]



def _rotation_deg(episode: dict, graph=None) -> float:
    """Agent rotation step from ``episode_meta.motion``, else agent/config/graph."""
    _move, rot = episode_motion(episode, graph)
    return float(rot)


def _agent_yaw_at_step(episode: dict, step_idx: int) -> Optional[float]:
    """Agent yaw (AI2-THOR, +Z = 0) at ``step_idx``, else None."""
    _pos, rot = agent_pose_at_step(episode, int(step_idx))
    r = _rot3(rot)
    if r is None:
        return None
    return float(r[1]) % 360.0


def _xyz_tuple(pos) -> Optional[tuple[float, float, float]]:
    """``(x, y, z)`` from a dict or sequence, else None."""
    d = xyz_as_dict(pos)
    if d is None:
        return None
    return (float(d['x']), float(d['y']), float(d['z']))


def _start_pose_at_step(episode: dict, step_idx: int):
    """``([x, y, z], heading_deg)`` of the agent at ``step_idx``, else ``(None, None)``."""
    rec = _agent_pose_dict(episode, int(step_idx))
    if rec is None:
        return None, None
    return [rec['x'], rec['y'], rec['z']], rec['heading']


def _recorded_route_reference(
    episode: dict,
    graph,
    *,
    t0: int,
    t1: int,
    source_node: str,
    goal_pos,
    start_pos,
    start_heading_deg: Optional[float],
):
    """Recorded actions between source and goal, verified by continuous replay."""
    # Net turn per run of turns: done-override spins and turn-backs are not a plan.
    actions = collapse_rotations(
        recorded_actions_between(episode, t0, t1, skip_glances=True),
        rotation_deg=float(
            graph.graph.get('agent_rotation_deg') or _cfg().class4.fallback.agent_rotation_deg
        ),
    )
    if not actions:
        return None
    heading = 0.0 if start_heading_deg is None else float(start_heading_deg)
    sim = simulate_nav_action_sequence(
        graph,
        source_node,
        actions,
        start_heading_deg=heading,
        start_pos=start_pos,
    )
    if not sim.get('ok') or sim.get('blocked_moves'):
        return None
    goal_xyz = _xyz_tuple(goal_pos)
    if not xz_reaches_goal(sim.get('end_xz'), goal_xyz, sim['goal_tolerance']):
        return None
    return {
        'actions': actions,
        'answer_label': format_nav_actions(actions),
        'start_heading_deg': heading,
        'turn_count': count_direction_changes(actions),
        'travel_m': float(sim.get('simulated_length_m') or 0.0),
        'poses_xz': list(sim.get('poses_xz') or []),
    }


def _survey_bfs_reference(
    graph,
    *,
    source_node: str,
    start_pos,
    start_heading_deg: Optional[float],
    goal_pos,
    allowed_nodes,
    allowed_edges=None,
    actions=None,
):
    """Continuous reference from the source pose to the goal.

    Callers must already have passed the graph geodesic gates. ``actions`` is
    the sequence from a shared source flood; when omitted, one goal is searched
    on its own. The search does not apply the geodesic gates itself.
    """
    heading = 0.0 if start_heading_deg is None else float(start_heading_deg)
    if actions is None:
        actions = continuous_bfs_actions(
            graph,
            start_pos,
            heading,
            goal_pos,
            allowed_nodes=allowed_nodes,
            allowed_edges=allowed_edges,
        )
    if not actions:
        return None
    sim = simulate_nav_action_sequence(
        graph,
        source_node,
        actions,
        start_heading_deg=heading,
        start_pos=start_pos,
        allowed_nodes=allowed_nodes,
        allowed_edges=allowed_edges,
    )
    if not sim.get('ok'):
        return None
    if not xz_reaches_goal(sim.get('end_xz'), _xyz_tuple(goal_pos), sim['goal_tolerance']):
        return None
    return {
        'actions': actions,
        'answer_label': format_nav_actions(actions),
        'start_heading_deg': heading,
        'turn_count': count_direction_changes(actions),
        'poses_xz': list(sim.get('poses_xz') or []),
    }


def _turn_landmark_pool(episode: dict, exclude_ids: Sequence[str], shown: Sequence[int]) -> list[dict]:
    """Objects that can name a class-4 turn: they never move and are clearly seen.

    Any object in the shown frames whose catalog row says it is neither
    ``pickupable`` nor ``moveable`` (counters, tables, shelves, beds, wardrobes),
    so it stays at the turn point for the whole walk. Composite sub-parts,
    never-named types and passages (doors open and close) are left out, and so
    are the source and goal (named in the question). Duplicates stay in: the
    whole-item naming pass gives them a proximity phrase or a numbered mark.
    Each row has ``obj_id``, the floor box (``amin`` / ``amax``) and
    ``clear_steps`` (shown steps where the object passes the question floors).
    """
    catalog = episode.get('object_catalog') or {}
    skip = set(exclude_ids)
    seen: list[str] = []
    for si in shown:
        for oid in (step_by_index(episode, int(si)) or {}).get('visible_objects') or {}:
            if oid not in seen and oid not in skip:
                seen.append(oid)
    pool = []
    for oid in seen:
        rec = catalog.get(oid)
        if not rec or rec.get('pickupable') is not False or rec.get('moveable') is not False:
            continue
        if never_named(episode, oid) or _is_passage_landmark(oid, rec.get('category')):
            continue
        amin, amax = rec.get('aabb_min'), rec.get('aabb_max')
        if not amin or not amax:
            pos = _xyz_tuple(rec.get('position'))
            if pos is None:
                continue
            amin = amax = pos
        clear = [int(si) for si in shown if _dest_clearly_visible(episode, oid, int(si))]
        if clear:
            pool.append({'obj_id': oid, 'amin': amin, 'amax': amax, 'clear_steps': clear})
    return pool


def _route_options(route_steps: dict, key: str) -> Optional[dict]:
    """2x2 option texts for stored route steps, or None without two independent changes."""
    correct, wrong = route_distractors(
        route_steps['start_turn'],
        route_steps['turns'],
        route_steps['landmark_names'],
        key=key,
    )
    if not wrong:
        return None
    texts = [correct, *(t for _tag, t in wrong)]
    pick = consensus_pick(texts, key)
    return {
        'answer_label': correct,
        'options_pool': texts,
        'distractor_seeds': [f'{tag}::{text}' for tag, text in wrong],
        'consensus_heuristic_agrees': None if pick is None else pick == 0,
    }


def _return_start_turn(actions: Sequence[str], rotation_deg: float, labels_deg) -> Optional[str]:
    """First turn of the return route: from the end heading onto the last leg reversed.

    The end heading is the last leg's heading plus any turns after the last move,
    so the turn back is 180 degrees minus those turns. None unless it has an exact
    label (``straight`` only when it is exactly 0).
    """
    acts = list(actions)
    moves = [i for i, a in enumerate(acts) if a not in TURN_SIGN]
    if not moves:
        return None
    trailing = sum(TURN_SIGN[a] for a in acts[moves[-1] + 1 :] if a in TURN_SIGN) * float(rotation_deg)
    need = _wrap180(180.0 - trailing)
    label = turn_label(need, labels_deg)
    if label == 'straight' and abs(need) > 1e-6:
        return None
    return label


def _class4_route_mc(
    episode: dict,
    graph,
    ref: dict,
    variants: list[dict],
    *,
    source_id: str,
    goal_id: str,
    key: str,
    reverse: bool = False,
):
    """Landmark-and-turn options for a class-4 reference, or a reject reason (str).

    ``reverse`` builds the return route (template_mode ``return_route``): from the
    end pose back to the start, the same turn landmarks in reverse order with
    every turn mirrored (a right turn walked forward is a left turn walked back),
    after a first turn from the end heading onto the last leg reversed. That
    first turn must have an exact label too.

    Mid turns come from ``route_mc.turn_clusters`` and ``turn_label``
    (``class4.mc.turn_labels_deg``: exact 90 / 135 / 180 degree labels). Each labelled turn is named
    by the nearest object from ``_turn_landmark_pool`` whose box is within
    ``class4.mc.turn_landmark_max_m`` of where the agent turned, is not
    confusable with the source, the goal or another turn landmark, and can be
    named over the shown frames; otherwise the turn stays unnamed
    (``walk ahead``). A route has ``class4.mc.min_turns`` to ``max_turns``
    labelled turns (start turn included) and names at least one of them.
    Frame variants in which a named turn landmark is never clearly visible
    are dropped.
    """
    mc = _cfg().class4.mc
    rot = float(graph.graph.get('agent_rotation_deg') or _cfg().class4.fallback.agent_rotation_deg)
    poses = ref.get('poses_xz') or []
    if len(poses) < len(ref['actions']) + 1:
        return 'route_poses_missing'
    start_deg, mids = turn_clusters(
        ref['actions'], poses, rotation_deg=rot, merge_m=float(mc.turn_merge_m)
    )
    start_turn = turn_label(start_deg, mc.turn_labels_deg)
    labels = [turn_label(m['net_deg'], mc.turn_labels_deg) for m in mids]
    if start_turn is None or any(lab is None for lab in labels):
        return 'turn_label_ambiguous'
    if reverse:
        start_turn = _return_start_turn(ref['actions'], rot, mc.turn_labels_deg)
        if start_turn is None:
            return 'return_start_ambiguous'
    turn_points = [(m, lab) for m, lab in zip(mids, labels) if lab != 'straight']
    n_steps = len(turn_points) + 1
    n_turns = len(turn_points) + (start_turn != 'straight')
    if n_turns < int(mc.min_turns):
        return f'route_turns_lt_{int(mc.min_turns)}'
    if n_turns > int(mc.max_turns):
        return f'route_turns_gt_{int(mc.max_turns)}'

    shown = [int(s) for s in variants[-1]['shown_frame_steps']]
    pool = _turn_landmark_pool(episode, [source_id, goal_id], shown)
    ids: list[Optional[str]] = []
    names: list[Optional[str]] = []
    gaps: list[Optional[float]] = []
    for mid, _lab in turn_points:
        ranked = sorted(
            (min(point_box_gap_xz(p, lm['amin'], lm['amax']) for p in mid['points']), lm['obj_id'])
            for lm in pool
        )
        pick = None
        for gap, oid in ranked:
            if gap > float(mc.turn_landmark_max_m):
                break
            if oid in ids or _named_ids_confusable(
                episode, [source_id, goal_id, *(i for i in ids if i), oid]
            ):
                continue
            resolved = resolve_named_objects(episode, shown, [oid])
            name = resolved[oid].display_name if resolved else None
            if not name or name in names:
                continue
            pick = (gap, oid, name)
            break
        ids.append(pick[1] if pick else None)
        names.append(pick[2] if pick else None)
        gaps.append(round(pick[0], 3) if pick else None)
    named_ids = [oid for oid in ids if oid]
    if not named_ids:
        return 'no_named_turn'

    clear = {lm['obj_id']: set(lm['clear_steps']) for lm in pool}
    kept = [
        v for v in variants
        if all(clear[oid] & {int(s) for s in v['shown_frame_steps']} for oid in named_ids)
    ]
    if not kept:
        return 'turn_landmark_not_in_frames'

    turns = [lab for _m, lab in turn_points]
    if reverse:
        turns = [FLIP[lab] for lab in reversed(turns)]
        ids, names, gaps = ids[::-1], names[::-1], gaps[::-1]
    route_steps = {
        'start_turn': start_turn,
        'turns': turns,
        'landmark_ids': ids,
        'landmark_names': names,
        'landmark_gaps_m': gaps,
        'named_turns': len(named_ids),
        'total_turns': len(turn_points),
    }
    if reverse:
        route_steps['direction'] = 'return'
    options = _route_options(route_steps, key)
    if options is None:
        return 'no_2x2_option_set'
    return {
        **options,
        'frame_variants': kept,
        'route_steps': route_steps,
        'route_options_key': key,
        'turn_landmark_ids': named_ids,
        'n_route_steps': n_steps,
    }


def _reference_nav_actions(
    graph,
    path_nodes: Sequence[str],
    rotation_deg: float,
    *,
    start_heading_deg: Optional[float] = None,
    verify_edges=None,
):
    """Reference collected-format actions for a node path (not exclusive gold).

    Uses the greedy follower, not one ``move_ahead`` per lattice hop: the
    exported grid is axis-aligned while the agent walks on 15°-offset headings,
    so a per-hop conversion emits a rotation at every staircase step.

    ``start_heading_deg`` should be the agent's real yaw at the source step.
    Rotations are quantized, so the reachable headings are
    ``start + 45k``; seeding from a lattice hop bearing instead puts that set
    15° off the corridors the agent actually walked and the follower oscillates.

    The sequence is replayed through the shared scorer simulator and rejected
    unless it lands on the goal and — when ``verify_edges`` is given — crosses
    only those edges. A stored reference must score as a valid success [CODE].
    """

    heading = start_heading_deg
    if heading is None:
        heading = path_start_heading_deg(graph, path_nodes)
    if heading is None:
        return None

    fb = _cfg().class4.fallback
    grid = float(graph.graph.get('grid_size') or fb.grid_size_m)
    move = float(graph.graph.get('agent_move_m') or grid)
    # Smoothest first. A wide tolerance cuts staircase corners and can leave the
    # walked edge set, so fall back to tighter ones and finally to the exact
    # per-hop conversion, which stays on the chain by construction.
    s = max(grid, move)
    mults = _cfg().class4.follower.ladder_multipliers
    ladder = [s * mults[0], s * mults[1], grid * mults[2], grid * mults[3]]

    def _verify(actions):
        if not actions:
            return None
        sim = simulate_nav_action_sequence(
            graph,
            path_nodes[0],
            actions,
            start_heading_deg=heading,
            rotation_deg=rotation_deg,
        )
        if not sim.get('ok'):
            return None
        if not node_within_goal_tolerance(
            graph, sim.get('end_node'), path_nodes[-1], trajectory_snap_tolerance(graph)
        ):
            return None
        if verify_edges is not None:
            legal = {tuple(sorted(e)) for e in verify_edges}
            crossed = sim.get('snapped') or []
            for a, b in zip(crossed, crossed[1:]):
                if a != b and tuple(sorted((a, b))) not in legal:
                    return None
        return actions

    chosen = None
    for tol in ladder:
        followed = follow_path_actions(
            graph,
            path_nodes,
            start_heading_deg=heading,
            rotation_deg=rotation_deg,
            simplify_tolerance_m=tol,
        )
        if followed and _verify(followed['actions']):
            chosen = followed['actions']
            break
    if chosen is None:
        chosen = _verify(
            path_to_nav_actions(
                path_nodes,
                graph,
                start_heading_deg=heading,
                rotation_deg=rotation_deg,
            )
        )
    if not chosen:
        return None
    return {
        'actions': chosen,
        'answer_label': format_nav_actions(chosen),
        'start_heading_deg': heading,
        'turn_count': count_direction_changes(chosen),
    }


def _landmark_display_name(obj_id: str, episode: dict) -> str:
    """Category name from the ``world_layout`` landmark row, else from the id stem."""
    layout = episode.get('world_layout') or {}
    for lm in layout.get('landmarks') or []:
        if lm.get('landmark_id') == obj_id or lm.get('obj_id') == obj_id:
            return object_type_from_id(
                obj_id, {obj_id: {'category': lm.get('obj-type') or lm.get('category')}}
            )
    return object_type_from_id(obj_id)


def _object_world_pos(episode: dict, obj_id: str) -> Optional[tuple]:
    """Prefer layout landmark pose, else first distinguishable sighting pose."""
    layout = episode.get('world_layout') or {}
    for lm in layout.get('landmarks') or []:
        lid = lm.get('landmark_id') or lm.get('obj_id')
        if lid == obj_id:
            pos = lm.get('position')
            if isinstance(pos, dict):
                return (float(pos['x']), float(pos.get('y', 0.0)), float(pos['z']))
            if isinstance(pos, (list, tuple)) and len(pos) >= 3:
                return (float(pos[0]), float(pos[1]), float(pos[2]))
    for step in episode.get('steps') or []:
        vis = step.get('visible_objects') or {}
        if obj_id in vis:
            pos = vis[obj_id].get('position')
            if pos is not None:
                return tuple(pos)
    return None


def _distinguishable_landmark_candidates(episode: dict) -> list[dict]:
    """Landmarks with a QUERY-FOV distinguishable sighting (metrics + ego edge).

    ``first_seen_step`` is the earliest such sighting, not a weak FOV scrape.
    Prefer world_layout landmarks when they are also distinguishable.
    """
    seen: dict[str, dict] = {}
    sighting_count: dict[str, int] = {}
    for step in episode.get('steps') or []:
        si = int(step['step'])
        for oid, odata in (step.get('visible_objects') or {}).items():
            if not _distinguishable_encoding_sighting(episode, si, oid):
                continue
            sighting_count[oid] = sighting_count.get(oid, 0) + 1
            if oid in seen:
                continue
            pos = odata.get('position')
            if pos is None:
                continue
            # Must be uniquely nameable at this sighting (or category-unique).
            if _referring_display_name(episode, si, oid) is None:
                continue
            seen[oid] = {
                'obj_id': oid,
                'name': object_type_from_id(oid, {oid: odata}),
                'position': tuple(pos) if not isinstance(pos, tuple) else pos,
                'first_seen_step': si,
                'from_layout': False,
                'region_id': None,
                'salience': 1.0,
            }
    for lm in (episode.get('world_layout') or {}).get('landmarks') or []:
        lid = lm.get('landmark_id') or lm.get('obj_id')
        if not lid:
            continue
        if lid in seen:
            seen[lid]['from_layout'] = True
            seen[lid]['name'] = _landmark_display_name(lid, episode)
            seen[lid]['region_id'] = lm.get('region_id')
            wp = _object_world_pos(episode, lid)
            if wp is not None:
                seen[lid]['position'] = wp
            lm_cfg = _cfg().landmarks
            seen[lid]['salience'] = lm_cfg.layout_base + lm_cfg.layout_per_sighting * sighting_count.get(lid, 1)
        # Layout-only (never distinguishable in FOV) — skip
    for oid, row in seen.items():
        if not row['from_layout']:
            lm_cfg = _cfg().landmarks
            row['salience'] = lm_cfg.other_base + lm_cfg.other_per_sighting * sighting_count.get(oid, 1)
    items = list(seen.values())
    items.sort(key=lambda r: (-r['salience'], r['first_seen_step'], r['obj_id']))
    return items


def select_landmark_candidates(
    episode: dict,
    *,
    top_n_per_region: Optional[int] = None,
    max_total: Optional[int] = None,
    unique_category: bool = True,
    floor_standing: bool = False,
) -> list[dict]:
    """Salience-filtered landmarks: visibility first, then top-N weighted per region.

    Never nearest-distance-only and never uniform-random. Class-4 endpoints
    pass ``unique_category=False`` and uniquely name duplicates via
    ``_referring_display_name`` (GOAT-Bench 2024 instance language; shared
    taxonomy referring-expression exception). Route and survey also pass
    ``floor_standing=True`` so endpoints are the collector's floor-standing
    landmarks (SPOC ``salient_landmarks``), not every visible object.
    Other callers keep the default True so source/goal names stay category-unique.
    """
    lm_cfg = _cfg().landmarks
    if top_n_per_region is None:
        top_n_per_region = lm_cfg.top_n_per_region
    if max_total is None:
        max_total = lm_cfg.max_total
    candidates = _distinguishable_landmark_candidates(episode)
    if not candidates:
        return []
    if floor_standing:
        allowed = _salient_floor_landmark_ids(episode)
        if allowed is not None:
            candidates = [lm for lm in candidates if lm.get('obj_id') in allowed]
        else:
            candidates = [
                lm
                for lm in candidates
                if lm.get('obj_id') and not _is_passage_landmark(lm['obj_id'], lm.get('name'))
            ]
        if not candidates:
            return []
    if unique_category:
        ids = [lm['obj_id'] for lm in candidates if lm.get('obj_id')]
        candidates = [
            lm for lm in candidates if lm.get('obj_id') and group_is_unique(episode, lm['obj_id'], ids)
        ]
        if not candidates:
            return []
    by_region: dict[str, list[dict]] = {}
    for lm in candidates:
        rid = lm.get('region_id') or '_unknown'
        by_region.setdefault(rid, []).append(lm)
    selected: list[dict] = []
    for _rid, rows in by_region.items():
        rows = sorted(rows, key=lambda r: (-r['salience'], r['first_seen_step']))
        selected.extend(rows[:top_n_per_region])
    selected.sort(key=lambda r: (-r['salience'], r['first_seen_step'], r['obj_id']))
    return selected[:max_total]


def _full_graph_geodesic_m(graph, n0: str, n1: str) -> Optional[float]:
    """Weighted shortest-path length on the full nav_graph, or None."""

    if n0 not in graph or n1 not in graph:
        return None
    try:
        return float(nx.shortest_path_length(graph, n0, n1, weight='weight'))
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


def _percentile_of(values: Sequence[float], percentile: float) -> float:
    """Nearest-rank percentile (index ``int(p * (n - 1))``) of a non-empty list."""
    ordered = sorted(float(v) for v in values)
    idx = max(0, int(float(percentile) * (len(ordered) - 1)))
    return ordered[idx]


def _pair_component_ids(pair_graph, node_ids: Sequence[str]) -> dict[str, int]:
    """Connected-component id on ``pair_graph`` for nodes that appear in it."""
    component_of: dict[str, int] = {}
    cid = 0
    seen: set[str] = set()
    for nid in node_ids:
        if nid in seen or nid not in pair_graph:
            continue
        for member in nx.node_connected_component(pair_graph, nid):
            if member not in component_of:
                component_of[member] = cid
            seen.add(member)
        cid += 1
    return component_of


def _scene_pair_geodesics_and_ratios(
    graph,
    node_ids: Sequence[str],
    *,
    pair_graph=None,
) -> tuple[list[float], list[float]]:
    """Full-graph geodesic metres and geo/eucl ratios for unique node pairs.

    One Dijkstra per source. Pairs with no path or zero Euclidean are skipped
    (same filters ``_class4_pair_reject_reason`` applies before the ratio gate).
    When ``pair_graph`` is set (route: the traversed_edges subgraph), a pair
    is included only if both nodes share a connected component there. Lengths
    stay on ``graph`` so the floor matches the full-graph pair gate.
    """

    uniq = [n for n in dict.fromkeys(node_ids) if n in graph]
    if len(uniq) < 2:
        return [], []
    component_of = _pair_component_ids(pair_graph, uniq) if pair_graph is not None else None
    geos: list[float] = []
    ratios: list[float] = []
    xz: dict[str, Optional[tuple[float, float]]] = {}
    for nid in uniq:
        d = xyz_as_dict(graph.nodes[nid].get('pos'))
        xz[nid] = None if d is None else (d['x'], d['z'])
    for i, src in enumerate(uniq):
        try:
            lengths = nx.single_source_dijkstra_path_length(graph, src, weight='weight')
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
        p0 = xz[src]
        src_comp = None if component_of is None else component_of.get(src)
        for dst in uniq[i + 1 :]:
            if component_of is not None and (
                src_comp is None or component_of.get(dst) != src_comp
            ):
                continue
            d = lengths.get(dst)
            if d is None or d <= 1e-9:
                continue
            geo = float(d)
            geos.append(geo)
            p1 = xz[dst]
            if p0 is None or p1 is None:
                continue
            eucl = math.hypot(p0[0] - p1[0], p0[1] - p1[1])
            if eucl > 1e-9:
                ratios.append(geo / eucl)
    return geos, ratios


def calibrate_scene_geodesic_floor_m(
    graph,
    node_ids: Sequence[str],
    *,
    percentile: Optional[float] = None,
    pair_graph=None,
) -> Optional[float]:
    """Scene-relative pair-length floor: a percentile of this scene's own spread.

    Same shape as ``calibrate_view_radius_m``. Computed once per episode.
    Returns None when there is no usable distribution (absolute band only).
    ``pair_graph`` limits the pool (route passes the traversed subgraph).
    """
    if percentile is None:
        percentile = _cfg().class4.scene_geodesic_percentile
    return _scene_class4_floors(
        graph,
        node_ids,
        ratio_cap=math.inf,
        percentile=percentile,
        pair_graph=pair_graph,
    )[0]


def calibrate_scene_ratio_floor(
    graph,
    node_ids: Sequence[str],
    *,
    percentile: Optional[float] = None,
    cap: Optional[float] = None,
    pair_graph=None,
) -> float:
    """Scene-relative geo/eucl floor, never above ``cap``.

    Same pairs and percentile as ``calibrate_scene_geodesic_floor_m``. An
    open-plan scene whose median detour sits below the Habitat 1.1 cap gets
    that lower, achievable bar instead of zero items. ``pair_graph`` limits
    the pool the same way as the geodesic floor.
    """
    if percentile is None:
        percentile = _cfg().class4.scene_geodesic_percentile
    if cap is None:
        cap = _cfg().class4.route.max_ratio_floor
    return _scene_class4_floors(
        graph,
        node_ids,
        ratio_cap=cap,
        percentile=percentile,
        pair_graph=pair_graph,
    )[1]


def _scene_class4_floors(
    graph,
    node_ids: Sequence[str],
    *,
    ratio_cap: float,
    percentile: Optional[float] = None,
    pair_graph=None,
) -> tuple[Optional[float], float]:
    """Both scene-relative class-4 floors from one Dijkstra pass.

    Returns ``(geodesic floor or None, min(ratio_cap, ratio percentile))``;
    the ratio floor is ``ratio_cap`` when the scene has no usable pair.
    ``pair_graph`` restricts both floors to the same pair list (route:
    walked landmark pairs). Survey leaves it unset and keeps every pair.
    """
    if percentile is None:
        percentile = _cfg().class4.scene_geodesic_percentile
    geos, ratios = _scene_pair_geodesics_and_ratios(
        graph, node_ids, pair_graph=pair_graph
    )
    geo_floor = _percentile_of(geos, percentile) if geos else None
    if not ratios:
        return geo_floor, float(ratio_cap)
    return geo_floor, min(float(ratio_cap), _percentile_of(ratios, percentile))


def _class4_pair_reject_reason(
    graph,
    src_pos,
    goal_pos,
    n0: str,
    n1: str,
    *,
    min_ratio: Optional[float] = None,
    min_scene_geodesic_m: Optional[float] = None,
) -> Optional[str]:
    """None if the pair passes the 2024 object-goal geodesic band.

    Hard gate: full-graph geodesic in ``[MIN_PAIR_GEODESIC_M, MAX_PAIR_GEODESIC_M]``
    (HM3D-OVON / GOAT-Bench / HSSD-200). ``min_scene_geodesic_m`` adds the
    scene-relative half of that gate (see
    ``calibrate_scene_geodesic_floor_m``); both must pass. ``min_ratio`` is the
    scene-calibrated geo/eucl floor from ``calibrate_scene_ratio_floor``
    (capped at 1.1 for route, 1.05 for survey).
    """
    geo = _full_graph_geodesic_m(graph, n0, n1)
    if geo is None:
        return 'no_full_graph_path'
    if geo < float(_cfg().class4.min_pair_geodesic_m):
        return 'geodesic_below_min'
    if geo > float(_cfg().class4.max_pair_geodesic_m):
        return 'geodesic_gt_30m'
    if min_scene_geodesic_m is not None and geo < float(min_scene_geodesic_m):
        return 'geodesic_below_scene_median'
    if min_ratio is None:
        return None
    a = xyz_as_dict(src_pos)
    b = xyz_as_dict(goal_pos)
    if a is None or b is None:
        return 'missing_landmark_pos'
    eucl = math.hypot(a['x'] - b['x'], a['z'] - b['z'])
    if eucl < 1e-9:
        return 'euclidean_zero'
    if (geo / eucl) < float(min_ratio):
        return f'geodesic_euclidean_ratio_lt_{float(min_ratio):g}'
    return None


def _format_pair_rejects(rejects: Counter, fallback: str) -> str:
    """Unsupported reason string: ``fallback:reason=count,...`` (most common first)."""
    if not rejects:
        return fallback
    parts = ','.join(f'{k}={v}' for k, v in rejects.most_common())
    return f'{fallback}:{parts}'


def _scene_spacing_positions(episode: dict, landmarks: Sequence[dict]) -> list:
    """Landmark and region poses for view-radius calibration."""
    out: list = []
    for lm in landmarks or []:
        if isinstance(lm, dict) and lm.get('position') is not None:
            out.append(lm['position'])
    layout = episode.get('world_layout') or {}
    for region in layout.get('regions') or []:
        if not isinstance(region, dict):
            continue
        pos = region.get('position') or region.get('centroid') or region.get('center')
        if pos is not None:
            out.append(pos)
    return out


def _serialize_traversed_edges(edges) -> list[list[str]]:
    """Edges as sorted ``[a, b]`` lists in sorted order (stable JSON)."""
    out: list[list[str]] = []
    for edge in edges or []:
        if not edge or len(edge) != 2:
            continue
        a, b = edge[0], edge[1]
        out.append([a, b] if a <= b else [b, a])
    out.sort()
    return out


def _build_landmark_node_map(
    graph,
    landmarks: list[dict],
    *,
    candidate_nodes: Optional[Sequence[str]] = None,
    max_distance_m: Optional[float] = None,
) -> tuple[dict[str, str], dict[str, str], dict[str, dict]]:
    """Map landmark_id -> snapped graph node (naming vs math stay separate).

    If ``candidate_nodes`` is set (e.g. traversed walk for route_knowledge),
    snap each landmark to the nearest *visited* node within landmark radius.
    Otherwise snap to the nearest navigable graph node (survey endpoints).
    """

    id_to_node: dict[str, str] = {}
    node_to_name: dict[str, str] = {}
    meta: dict[str, dict] = {}
    for lm in landmarks:
        oid = lm['obj_id']
        if candidate_nodes is not None:
            nid = snap_to_nearest_of(
                graph, lm['position'], candidate_nodes, max_distance_m=max_distance_m
            )
        else:
            nid = snap_landmark_to_graph(
                graph, lm['position'], max_distance_m=max_distance_m
            )
        if nid is None:
            continue
        id_to_node[oid] = nid
        # Prefer first landmark name if several share a node
        node_to_name.setdefault(nid, lm['name'])
        meta[oid] = {**lm, 'node_id': nid}
    return id_to_node, node_to_name, meta


def _load_nav_graph_or_none(episode: dict):
    """The ``episode_start`` nav graph, or None if missing or unparsable.

    Fat episodes may still embed ``nav_graph``. Slim episodes store
    ``nav_graph_path`` and the graph is read from that SPOC file.
    """
    from cm_benchmark.generation.nav_graph import load_episode_nav_graph

    return load_episode_nav_graph(episode)


def _episode_traversed_subgraph(episode: dict, graph):
    """Snap trajectory once; return (snapped, traversed_nodes, traversed_sub)."""

    snapped = snap_trajectory_to_graph(graph, episode.get('agent_trajectory') or [])
    traversed = traversed_node_ids(snapped)
    edges = traversed_edges_from_snapped(snapped)
    sub = subgraph_from_traversed_edges(graph, edges)
    return snapped, traversed, edges, sub


def _episode_confusable_pool(episode: dict, extra_ids: Sequence[str]) -> list[str]:
    """Catalog ids plus the endpoints being named (episode-wide confusable pool)."""
    ids = {oid for oid in extra_ids if oid}
    ids.update(oid for oid in (episode.get('object_catalog') or {}) if oid)
    return list(ids)


def _unique_endpoint_ids(episode: dict, obj_ids: Sequence[str]) -> set[str]:
    """Endpoints with no confusable sibling in the episode pool."""
    pool = _episode_confusable_pool(episode, obj_ids)
    return {oid for oid in obj_ids if oid and group_is_unique(episode, oid, pool)}


def _class4_emit_key(
    unique_pair: bool, turn_count: int, geodesic_m: float, hops: int
) -> tuple:
    """Unique endpoint pairs sort ahead of confusable ones, then harder routes.

    Colour marks stay the naming fallback when a confusable landmark is needed
    to fill the item. A unique pair that passed the other gates is emitted first.
    """
    return (1 if unique_pair else 0, int(turn_count), float(geodesic_m), int(hops))


def _walk_turn_boundaries(episode: dict, rotation_deg: float) -> list[dict]:
    """Turns of the whole recorded walk that split it into route stretches.

    Same rules as ``route_mc``: complete glances dropped, consecutive turns
    summed, turns within ``class4.mc.turn_merge_m`` of travel merged, then
    labelled. Each row has ``first`` / ``last`` (action steps) and ``label``
    (a ``turn_label`` value, None when no exact label fits); straight
    clusters are not boundaries. Positions come from the recorded trajectory.
    """
    mc = _cfg().class4.mc
    traj = sorted(
        (int(e['step']), _xyz_tuple(e.get('position')))
        for e in episode.get('agent_trajectory') or []
        if e.get('step') is not None and _xyz_tuple(e.get('position')) is not None
    )
    if len(traj) < 2:
        return []
    travel: dict[int, float] = {traj[0][0]: 0.0}
    for (s0, p0), (s1, p1) in zip(traj, traj[1:]):
        travel[s1] = travel[s0] + math.hypot(p1[0] - p0[0], p1[2] - p0[2])
    steps = sorted(travel)

    def travel_before(step: int) -> float:
        i = bisect.bisect_left(steps, step) - 1
        return travel[steps[max(i, 0)]]

    sign = {'rotate_left': -1, 'rotate_right': 1}
    acts = recorded_steps_between(episode, steps[0], steps[-1], skip_glances=True)
    runs: list[dict] = []
    for step, act in acts:
        if act in sign:
            if runs and runs[-1]['open']:
                runs[-1]['last'] = step
                runs[-1]['net'] += sign[act]
            else:
                runs.append({'first': step, 'last': step, 'net': sign[act], 'open': True})
        elif runs:
            runs[-1]['open'] = False
    clusters: list[dict] = []
    for run in runs:
        t = travel_before(run['first'])
        if clusters and t - clusters[-1]['travel'] < float(mc.turn_merge_m):
            clusters[-1]['last'] = run['last']
            clusters[-1]['net'] += run['net']
            clusters[-1]['travel'] = t
            continue
        clusters.append({'first': run['first'], 'last': run['last'], 'net': run['net'], 'travel': t})
    out = []
    for c in clusters:
        label = turn_label(c['net'] * float(rotation_deg), mc.turn_labels_deg)
        if label != 'straight':
            out.append({'first': c['first'], 'last': c['last'], 'label': label})
    return out


def _route_stretch_fact(
    mc_route: dict, *, mode: str, t0: int, t1: int, ref: dict, node,
    start_pos, end_pos,
) -> PlannedFact:
    """Route-knowledge MC fact for one walk stretch (``route_mc`` or ``return_route``)."""
    steps_info = mc_route['route_steps']
    largest = mc_route['frame_variants'][-1]
    shown, images, roles = (
        largest['shown_frame_steps'], largest['image_paths'], largest['image_roles']
    )
    return PlannedFact(
        construct='route_knowledge',
        status='ok',
        query_step=t1,
        encoding_step=t0,
        answer_label=mc_route['answer_label'],
        answer_source=[
            f'agent_actions[{t0}<step<={t1}]',
            f'agent_trajectory[{t0}→{t1}]',
            *(f'object_catalog[{oid}].aabb' for oid in mc_route['turn_landmark_ids']),
        ],
        options_pool=mc_route['options_pool'],
        distractor_seeds=mc_route['distractor_seeds'],
        image_paths=images,
        extra={
            'template_mode': mode,
            'template_index': 0,
            'route_steps': steps_info,
            'n_route_steps': mc_route['n_route_steps'],
            'named_turns': steps_info['named_turns'],
            'total_turns': steps_info['total_turns'],
            'consensus_heuristic_agrees': mc_route['consensus_heuristic_agrees'],
            'route_options_key': mc_route['route_options_key'],
            'turn_landmark_ids': mc_route['turn_landmark_ids'],
            'source_frame': largest['source_frame'],
            'goal_frame': largest['goal_frame'],
            'shown_frame_steps': shown,
            'max_shown_gap_steps': _max_gap_steps(shown),
            'image_roles': roles,
            'frame_variants': mc_route['frame_variants'],
            'source_node': node,
            'turn_count': int(ref['turn_count']),
            'action_sequence': ref['actions'],
            'start_heading_deg': ref['start_heading_deg'],
            'start_pos': start_pos,
            'goal_pos': list(_xyz_tuple(end_pos) or []),
            'answer_format': 'route_mc',
            'scoring': 'mcq',
            'graph_scope': 'traversed',
            'frame_of_reference': 'egocentric',
        },
    )


def _plan_route_stretches(episode: dict, graph, max_items) -> tuple[list[PlannedFact], Counter]:
    """Multiple-choice route items from stretches of the recorded walk.

    For each run of 2 to ``class4.mc.max_turns`` consecutive labelled turns,
    the stretch starts after the previous turn and ends before the next one.
    Its frames are sampled like the other class-4 items: the frame before and
    after every labelled turn stays (corrections and glances do not pin
    frames), the rest is thinned to ``frames.max_gap_steps``, one
    frame list per budget in ``frames.budgets``; the first and last legs are
    halved until some budget fits. A route depends on its turns and landmarks,
    not on continuous motion, so unlike spatial updating not every frame is
    shown. The recorded actions are replayed from the start pose and must
    end within ``goal_success_m`` of the end pose; ``_class4_route_mc`` then
    names the turns and builds the 2x2 options. No landmark-pair gates apply.
    """
    mc = _cfg().class4.mc
    rejects: Counter = Counter()
    rot = float(graph.graph.get('agent_rotation_deg') or _cfg().class4.fallback.agent_rotation_deg)
    turns = _walk_turn_boundaries(episode, rot)
    fov = _fov_step_indices(episode, 0, sys.maxsize)
    if not fov or len(turns) < int(mc.min_turns):
        rejects['walk_turns_lt_min'] += 1
        return [], rejects
    scored: list[tuple[tuple, PlannedFact]] = []
    for a in range(len(turns)):
        for b in range(a + int(mc.min_turns) - 1, min(len(turns), a + int(mc.max_turns))):
            group = turns[a : b + 1]
            if any(t['label'] is None for t in group):
                rejects['stretch_turn_ambiguous'] += 1
                continue
            lo = turns[a - 1]['last'] if a > 0 else fov[0]
            hi = turns[b + 1]['first'] - 1 if b + 1 < len(turns) else fov[-1]
            pool = [s for s in fov if lo <= s <= hi]
            core_lo, core_hi = group[0]['first'] - 1, group[-1]['last']
            lead = [s for s in pool if s < core_lo]
            core = [s for s in pool if core_lo <= s <= core_hi]
            tail = [s for s in pool if s > core_hi]
            if not lead or not tail or not core:
                rejects['stretch_no_leg'] += 1
                continue
            # Sampled like the other class-4 items: frames around each turn
            # stay, straight legs are thinned to frames.max_gap_steps. Legs
            # too long for any budget are halved (from the far ends) until
            # the stretch fits.
            n_lead, n_tail = len(lead), len(tail)
            while True:
                window = lead[len(lead) - n_lead :] + core + tail[:n_tail]
                t0, t1 = window[0], window[-1]
                # The frame before and after each labelled turn; 45-degree
                # corrections and glances are thinned like straight legs.
                rot_frames = sorted(
                    {max(s for s in window if s <= t['first'] - 1) for t in group}
                    | {min(s for s in window if s >= t['last']) for t in group}
                )
                straight = [s for s in window if s not in set(rot_frames)]
                variants = _class4_frame_variants(
                    episode, window, [t0, t1, *rot_frames], straight, 'start', 'end', t0, t1
                )
                if variants or (n_lead == 1 and n_tail == 1):
                    break
                n_lead, n_tail = max(1, n_lead // 2), max(1, n_tail // 2)
            if not variants:
                rejects['frames_exceed_budgets_or_gap'] += 1
                continue
            start_pos, start_heading = _start_pose_at_step(episode, t0)
            end_pos, _h = _start_pose_at_step(episode, t1)
            if start_pos is None or end_pos is None:
                rejects['stretch_pose_missing'] += 1
                continue
            node, _d = nearest_node_xz(graph, float(start_pos[0]), float(start_pos[2]))
            if node is None:
                rejects['stretch_off_graph'] += 1
                continue
            ref = _recorded_route_reference(
                episode, graph, t0=t0, t1=t1, source_node=node,
                goal_pos=end_pos, start_pos=start_pos, start_heading_deg=start_heading,
            )
            if ref is None:
                rejects['actions_unusable'] += 1
                continue
            key = f'route_knowledge|stretch|{t0}|{t1}'
            for mode, reverse in (('route_mc', False), ('return_route', True)):
                mc_route = _class4_route_mc(
                    episode, graph, ref, variants, source_id='', goal_id='',
                    key=key if not reverse else f'{key}|return', reverse=reverse,
                )
                if isinstance(mc_route, str):
                    rejects[mc_route if not reverse else f'return_{mc_route}'] += 1
                    continue
                fact = _route_stretch_fact(
                    mc_route, mode=mode, t0=t0, t1=t1, ref=ref, node=node,
                    start_pos=start_pos, end_pos=end_pos,
                )
                steps_info = mc_route['route_steps']
                rank = (
                    steps_info['named_turns'] / max(1, steps_info['total_turns']),
                    steps_info['total_turns'],
                    -t0,
                    not reverse,
                )
                scored.append((rank, fact))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [fact for _rank, fact in scored[:max_items]], rejects


def plan_route_knowledge(episode: dict, max_items: int = 2) -> list[PlannedFact]:
    """Route knowledge: multiple-choice walk stretches, plus the free-action pairs.

    Multiple choice comes from ``_plan_route_stretches``. The landmark pairs
    (2-30 m, detour ratio, floor-standing endpoints) keep the replay-scored
    free action sequence as a small diagnostic subset
    (``diagnostic_subset: free_action``).
    """

    graph = _load_nav_graph_or_none(episode)
    if graph is None:
        return [
            PlannedFact(
                construct='route_knowledge',
                status='unsupported',
                reason='missing_or_invalid_nav_graph',
            )
        ]

    _snapped, traversed, edges, walked = _episode_traversed_subgraph(episode, graph)
    if len(traversed) < 3 or walked.number_of_edges() < 1:
        return [
            PlannedFact(
                construct='route_knowledge',
                status='unsupported',
                reason='trajectory_too_short_after_snap',
            )
        ]

    landmarks = select_landmark_candidates(
        episode, unique_category=False, floor_standing=True
    )
    id_to_node, _node_to_name, meta = _build_landmark_node_map(
        graph,
        landmarks,
        candidate_nodes=traversed,
        max_distance_m=_cfg().class4.landmark_snap_m,
    )
    if len(id_to_node) < 2:
        return [
            PlannedFact(
                construct='route_knowledge',
                status='unsupported',
                reason='need_ge2_distinguishable_landmarks_snapped',
            )
        ]

    min_hops = _cfg().class4.route.min_hop_count
    traversed_edge_list = _serialize_traversed_edges(edges)
    rejects: Counter = Counter()

    def _walk_index(oid: str) -> int:
        try:
            return traversed.index(id_to_node[oid])
        except ValueError:
            return 1_000_000_000

    ordered_ids = sorted(
        [lm['obj_id'] for lm in landmarks if lm['obj_id'] in id_to_node],
        key=lambda oid: (
            _walk_index(oid),
            int(meta[oid].get('first_seen_step') or 0),
            oid,
        ),
    )
    unique_ids = _unique_endpoint_ids(episode, ordered_ids)
    route_nodes = [id_to_node[oid] for oid in ordered_ids]
    # Detour floor only. Route length is min_pair_geodesic_m, not the scene percentile.
    _geo_floor, scene_ratio_floor = _scene_class4_floors(
        graph,
        route_nodes,
        ratio_cap=_cfg().class4.route.max_ratio_floor,
        pair_graph=walked,
    )
    del _geo_floor
    # Walk order enumerates pairs; the emitted subset is ranked by difficulty
    # below. Taking the first passing pairs in walk order yields the walk's
    # nearest neighbours, which are the easiest pairs in the scene.
    candidates: list[tuple[tuple, PlannedFact]] = []
    for i, src_id in enumerate(ordered_ids):
        for goal_id in ordered_ids[i + 1 :]:
            if src_id == goal_id:
                continue
            n0, n1 = id_to_node[src_id], id_to_node[goal_id]
            if n0 == n1:
                rejects['same_snapped_node'] += 1
                continue
            pair_reason = _class4_pair_reject_reason(
                graph,
                meta[src_id]['position'],
                meta[goal_id]['position'],
                n0,
                n1,
                min_ratio=scene_ratio_floor,
            )
            if pair_reason:
                rejects[pair_reason] += 1
                continue
            source = _endpoint_display_name(
                episode, int(meta[src_id]['first_seen_step']), src_id
            )
            goal = _endpoint_display_name(
                episode, int(meta[goal_id]['first_seen_step']), goal_id
            )
            if not source or not goal:
                rejects['unnamed_endpoint'] += 1
                continue
            if _named_ids_confusable(episode, [src_id, goal_id]):
                rejects['confusable_endpoints'] += 1
                continue
            try:
                path = shortest_path(walked, n0, n1)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                rejects['no_walked_path'] += 1
                continue
            if len(path) < 2:
                rejects['empty_path'] += 1
                continue
            hops = len(path) - 1
            if hops < min_hops:
                rejects['hops_lt_2'] += 1
                continue
            if len(path) > _cfg().class4.route.max_subpath_nodes:
                rejects['path_too_long'] += 1
                continue
            if not _has_real_move_between(
                episode,
                int(meta[src_id]['first_seen_step']),
                max(
                    int(meta[goal_id]['first_seen_step']),
                    int(meta[src_id]['first_seen_step']) + 1,
                ),
            ):
                if len(path) < 3:
                    rejects['no_real_move'] += 1
                    continue

            t_src = int(meta[src_id]['first_seen_step'])
            t_goal = int(meta[goal_id]['first_seen_step'])
            if t_goal <= t_src:
                rejects['goal_not_after_source'] += 1
                continue
            start_pos, start_heading = _start_pose_at_step(episode, t_src)
            arrival_pos, _arrival_heading = _start_pose_at_step(episode, t_goal)
            # The recorded actions end at the agent's pose when the goal was
            # sighted. That pose is the success target. Ideal 0.2 m steps snap
            # onto the neighboring grid cell of the THOR poses, so an exported
            # edge check rejects the true log even when the replay is within
            # a few centimetres of the recorded arrival.
            ref = _recorded_route_reference(
                episode,
                graph,
                t0=t_src,
                t1=t_goal,
                source_node=n0,
                goal_pos=arrival_pos,
                start_pos=start_pos,
                start_heading_deg=start_heading,
            )
            if ref is None:
                rejects['actions_unusable'] += 1
                continue
            if float(ref['travel_m']) < float(_cfg().class4.min_pair_geodesic_m):
                rejects['recorded_shorter_than_min'] += 1
                continue
            turn_count = int(ref['turn_count'])
            if turn_count < _cfg().class4.route.min_turns:
                # A straight walk is answerable from a language prior alone.
                rejects[f'turns_lt_{_cfg().class4.route.min_turns}'] += 1
                continue
            if turn_count > _cfg().class4.route.max_turns:
                rejects[f'turns_gt_{_cfg().class4.route.max_turns}'] += 1
                continue

            margin = int(_cfg().class4.route.context_margin_steps)
            pool = _fov_step_indices(episode, t_src - margin, t_goal + margin)
            rot_steps = _rotation_action_steps(episode, t_src, t_goal)
            rot_frames = _rotation_neighbor_frames(pool, rot_steps)
            required = [t_src, t_goal, *rot_frames]
            straight = [s for s in pool if s not in set(rot_frames)]
            variants = _class4_frame_variants(
                episode, pool, required, straight, source, goal, t_src, t_goal
            )
            if not variants:
                rejects['frames_exceed_budgets_or_gap'] += 1
                continue
            # The fact carries the largest frame list; _expand_frame_budgets splits it.
            largest = variants[-1]
            shown = largest['shown_frame_steps']
            source_frame, goal_frame = largest['source_frame'], largest['goal_frame']
            images, image_roles = largest['image_paths'], largest['image_roles']
            geodesic_m = _full_graph_geodesic_m(graph, n0, n1) or 0.0
            fact = (
                PlannedFact(
                    construct='route_knowledge',
                    status='ok',
                    query_step=t_goal,
                    encoding_step=t_src,
                    answer_label=ref['answer_label'],
                    answer_source=[
                        f'agent_actions[{t_src}<step<={t_goal}]',
                        f'agent_trajectory[{t_src}→{t_goal}]',
                    ],
                    image_paths=images,
                    extra={
                        'template_mode': 'action_sequence',
                        'diagnostic_subset': 'free_action',
                        'source': source,
                        'goal': goal,
                        'A': source,
                        'B': goal,
                        'source_frame': source_frame,
                        'goal_frame': goal_frame,
                        'source_landmark_id': src_id,
                        'goal_landmark_id': goal_id,
                        'shown_frame_steps': shown,
                        'max_shown_gap_steps': _max_gap_steps(shown),
                        'rotation_neighbor_steps': rot_frames,
                        'turns_covered': len(rot_steps),
                        'source_mark': _object_mark_at(
                            episode,
                            int(meta[src_id]['first_seen_step']),
                            src_id,
                        ),
                        'goal_mark': _object_mark_at(
                            episode,
                            int(meta[goal_id]['first_seen_step']),
                            goal_id,
                        ),
                        'source_node': n0,
                        'goal_node': n1,
                        'path_nodes': path,
                        'min_hop_count': min_hops,
                        'hop_count': hops,
                        'turn_count': turn_count,
                        'geodesic_m': round(geodesic_m, 3),
                        'action_sequence': ref['actions'],
                        'start_heading_deg': ref['start_heading_deg'],
                        'start_pos': start_pos,
                        'goal_pos': list(_xyz_tuple(arrival_pos) or _xyz_tuple(meta[goal_id]['position']) or []),
                        'traversed_edges': traversed_edge_list,
                        'answer_format': 'action_sequence',
                        'scoring': 'success_spl_sdtw',
                        'graph_scope': 'traversed',
                        'object_type': goal,
                        'frame_of_reference': 'egocentric',
                        'image_roles': image_roles,
                        'frame_variants': variants,
                        'template_index': pick_template_index(
                            'route_knowledge', None, src_id, goal_id
                        ),
                    },
                )
            )
            # Unique names first, then harder: more real turns, then longer geodesic.
            candidates.append(
                (
                    _class4_emit_key(
                        src_id in unique_ids and goal_id in unique_ids,
                        turn_count,
                        geodesic_m,
                        hops,
                    ),
                    fact,
                )
            )

    # Multiple choice: stretches of the walk, not landmark pairs. The pairs
    # above are the free-action diagnostic subset.
    stretch_facts, stretch_rejects = _plan_route_stretches(episode, graph, max_items)
    rejects.update(stretch_rejects)
    if not candidates and not stretch_facts:
        return [
            PlannedFact(
                construct='route_knowledge',
                status='unsupported',
                reason=_format_pair_rejects(
                    rejects, 'no_experienced_landmark_to_landmark_walk'
                ),
                extra={'pair_reject_counts': dict(rejects)},
            )
        ]
    candidates.sort(key=lambda item: item[0], reverse=True)
    return stretch_facts + [fact for _rank, fact in candidates[:max_items]]


_ROUTE_PAIR_GATES = (
    'landmark_pairs_on_walked_nodes',
    'same_node',
    'min_path',
    'detour_ratio',
    'names',
    'walked_path',
    'hops',
    'real_move',
    'recorded_actions_replay',
    'turn_band',
)


def route_pair_funnel(episode: dict) -> dict:
    """Pairs left after each ``plan_route_knowledge`` gate, plus percentile pools.

    Route's length percentile uses walked landmark pairs only
    (``pair_graph`` = traversed subgraph). Survey's floor, reported alongside,
    uses the full-scene landmark pool and does not pass ``pair_graph``.
    """
    zeros = [(name, 0) for name in _ROUTE_PAIR_GATES]
    info = {
        'gates': zeros,
        'walked_pair_count': 0,
        'full_scene_pair_count': 0,
        'survey_pair_count': 0,
        'route_geodesic_floor': None,
        'full_scene_geodesic_floor': None,
        'survey_geodesic_floor': None,
        'route_percentile_pair_graph': 'traversed',
        'survey_percentile_pair_graph': 'full',
    }
    graph = _load_nav_graph_or_none(episode)
    if graph is None:
        return info
    _snapped, traversed, edges, walked = _episode_traversed_subgraph(episode, graph)
    landmarks = select_landmark_candidates(
        episode, unique_category=False, floor_standing=True
    )
    id_to_node, _names, meta = _build_landmark_node_map(
        graph,
        landmarks,
        candidate_nodes=traversed,
        max_distance_m=_cfg().class4.landmark_snap_m,
    )
    ordered_ids = sorted(
        [lm['obj_id'] for lm in landmarks if lm['obj_id'] in id_to_node],
        key=lambda oid: (
            traversed.index(id_to_node[oid]) if id_to_node[oid] in traversed else 1_000_000_000,
            int(meta[oid].get('first_seen_step') or 0),
            oid,
        ),
    )
    route_nodes = [id_to_node[oid] for oid in ordered_ids]
    percentile = _cfg().class4.scene_geodesic_percentile
    walked_geos, _walked_ratios = _scene_pair_geodesics_and_ratios(
        graph, route_nodes, pair_graph=walked
    )
    full_geos, _full_ratios = _scene_pair_geodesics_and_ratios(graph, route_nodes)
    route_floor, _route_ratio = _scene_class4_floors(
        graph,
        route_nodes,
        ratio_cap=_cfg().class4.route.max_ratio_floor,
        pair_graph=walked,
    )
    full_floor, _full_ratio_floor = _scene_class4_floors(
        graph, route_nodes, ratio_cap=_cfg().class4.route.max_ratio_floor
    )
    if walked_geos:
        assert route_floor == _percentile_of(walked_geos, percentile)
    assert len(walked_geos) <= len(full_geos)
    survey_map, _survey_names, _survey_meta = _build_landmark_node_map(
        graph, landmarks, max_distance_m=_cfg().class4.landmark_snap_m
    )
    survey_ids = [lm['obj_id'] for lm in landmarks if lm['obj_id'] in survey_map]
    survey_nodes = [survey_map[oid] for oid in survey_ids]
    survey_geos, _survey_ratios = _scene_pair_geodesics_and_ratios(graph, survey_nodes)
    survey_floor, _survey_ratio_floor = _scene_class4_floors(
        graph, survey_nodes, ratio_cap=_cfg().class4.survey.max_ratio_floor
    )
    info.update(
        {
            'walked_pair_count': len(walked_geos),
            'full_scene_pair_count': len(full_geos),
            'survey_pair_count': len(survey_geos),
            'route_geodesic_floor': route_floor,
            'full_scene_geodesic_floor': full_floor,
            'survey_geodesic_floor': survey_floor,
        }
    )
    print(
        f"route percentile pairs: walked={len(walked_geos)} "
        f"same_walked_nodes_without_component_filter={len(full_geos)} "
        f"floor_walked={route_floor} floor_same_nodes={full_floor}"
    )
    print(
        f"survey percentile pairs: full_scene={len(survey_geos)} "
        f"floor={survey_floor} (no traversed filter)"
    )
    if survey_geos:
        assert survey_floor == _percentile_of(survey_geos, percentile)
    if len(traversed) < 3 or walked.number_of_edges() < 1 or len(ordered_ids) < 2:
        return info

    min_hops = _cfg().class4.route.min_hop_count
    max_nodes = _cfg().class4.route.max_subpath_nodes
    min_turns = _cfg().class4.route.min_turns
    max_turns = _cfg().class4.route.max_turns
    pairs = [(src, goal) for i, src in enumerate(ordered_ids) for goal in ordered_ids[i + 1 :]]
    gates: list[tuple[str, int]] = [('landmark_pairs_on_walked_nodes', len(pairs))]

    pairs = [(s, g) for s, g in pairs if id_to_node[s] != id_to_node[g]]
    gates.append(('same_node', len(pairs)))

    kept = []
    for src, goal in pairs:
        reason = _class4_pair_reject_reason(
            graph,
            meta[src]['position'],
            meta[goal]['position'],
            id_to_node[src],
            id_to_node[goal],
        )
        if reason is None:
            kept.append((src, goal))
    pairs = kept
    gates.append(('min_path', len(pairs)))

    kept = []
    for src, goal in pairs:
        reason = _class4_pair_reject_reason(
            graph,
            meta[src]['position'],
            meta[goal]['position'],
            id_to_node[src],
            id_to_node[goal],
            min_ratio=_route_ratio,
        )
        if reason is None:
            kept.append((src, goal))
    pairs = kept
    gates.append(('detour_ratio', len(pairs)))

    kept = []
    for src, goal in pairs:
        source = _endpoint_display_name(episode, int(meta[src]['first_seen_step']), src)
        goal_name = _endpoint_display_name(episode, int(meta[goal]['first_seen_step']), goal)
        if (
            source
            and goal_name
            and not _named_ids_confusable(episode, [src, goal])
        ):
            kept.append((src, goal))
    pairs = kept
    gates.append(('names', len(pairs)))

    kept_paths = []
    for src, goal in pairs:
        n0, n1 = id_to_node[src], id_to_node[goal]
        try:
            path = shortest_path(walked, n0, n1)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
        if len(path) < 2:
            continue
        kept_paths.append((src, goal, path))
    gates.append(('walked_path', len(kept_paths)))

    kept_paths = [
        row
        for row in kept_paths
        if (len(row[2]) - 1) >= min_hops and len(row[2]) <= max_nodes
    ]
    gates.append(('hops', len(kept_paths)))

    moved = []
    for src, goal, path in kept_paths:
        t_src = int(meta[src]['first_seen_step'])
        t_goal = int(meta[goal]['first_seen_step'])
        if not _has_real_move_between(episode, t_src, max(t_goal, t_src + 1)) and len(path) < 3:
            continue
        moved.append((src, goal, path, t_src, t_goal))
    gates.append(('real_move', len(moved)))

    replayed = []
    for src, goal, path, t_src, t_goal in moved:
        if t_goal <= t_src:
            continue
        n0, n1 = id_to_node[src], id_to_node[goal]
        start_pos, start_heading = _start_pose_at_step(episode, t_src)
        arrival_pos, _arrival_heading = _start_pose_at_step(episode, t_goal)
        ref = _recorded_route_reference(
            episode,
            graph,
            t0=t_src,
            t1=t_goal,
            source_node=n0,
            goal_pos=arrival_pos,
            start_pos=start_pos,
            start_heading_deg=start_heading,
        )
        if ref is None:
            continue
        if float(ref['travel_m']) < float(_cfg().class4.min_pair_geodesic_m):
            continue
        replayed.append((src, goal, ref))
    gates.append(('recorded_actions_replay', len(replayed)))

    turned = [
        row
        for row in replayed
        if min_turns <= int(row[2]['turn_count']) <= max_turns
    ]
    gates.append(('turn_band', len(turned)))
    info['gates'] = gates
    return info


def plan_survey_based_route_planning(episode: dict, max_items: int = 2) -> list[PlannedFact]:
    """Plan a never-walked source→goal as collected-format actions on viewed_edges.

    Pair gates use full-nav_graph geodesic, but the reference path and its
    actions live on the viewed subgraph, because that is what validity scores.
    """

    if episode.get('world_layout'):
        episode = dict(episode)
        episode['world_layout'] = sanitize_world_layout(episode['world_layout'])

    graph = _load_nav_graph_or_none(episode)
    if graph is None:
        return [
            PlannedFact(
                construct='survey_based_route_planning',
                status='unsupported',
                reason='missing_or_invalid_nav_graph',
            )
        ]

    _snapped, _traversed, edges, walked = _episode_traversed_subgraph(episode, graph)
    landmarks = select_landmark_candidates(
        episode, unique_category=False, floor_standing=True
    )
    id_to_node, _node_to_name, meta = _build_landmark_node_map(
        graph, landmarks, max_distance_m=_cfg().class4.landmark_snap_m
    )
    ids = [lm['obj_id'] for lm in landmarks if lm['obj_id'] in id_to_node]
    unique_ids = _unique_endpoint_ids(episode, ids)
    if len(ids) < 2:
        return [
            PlannedFact(
                construct='survey_based_route_planning',
                status='unsupported',
                reason='need_ge2_distinguishable_landmarks_snapped',
            )
        ]

    view_radius = calibrate_view_radius_m(
        graph, _scene_spacing_positions(episode, [meta[oid] for oid in ids])
    )
    viewed_edges, _viewed_nodes = viewed_edges_from_trajectory(
        graph,
        episode.get('agent_trajectory') or [],
        view_radius,
        traversed_edges=edges,
    )
    # Validity is scored on viewed_edges, so the reference must be planned there
    # too: a full-graph shortest path can leave the viewed corridor and would be
    # stored as an answer that the [CODE] scorer marks invalid.
    viewed_sub = subgraph_from_traversed_edges(graph, viewed_edges)
    viewed_edge_list = _serialize_traversed_edges(viewed_edges)
    traversed_edge_list = _serialize_traversed_edges(edges)
    survey_nodes = [id_to_node[oid] for oid in ids]
    scene_geodesic_floor, scene_ratio_floor = _scene_class4_floors(
        graph, survey_nodes, ratio_cap=_cfg().class4.survey.max_ratio_floor
    )
    # Same as route: collect every valid pair, then emit the hardest. Returning
    # at the first max_items hits takes them in `ids` order, which is salience,
    # not difficulty. Continuous search runs only after the geodesic gate, and
    # one flood covers every goal that shares a source pose.
    candidates: list[tuple[tuple, PlannedFact]] = []
    mc_candidates: list[tuple[tuple, PlannedFact]] = []
    rejects: Counter = Counter()
    pending: list[dict] = []
    allowed_nodes = set(viewed_sub.nodes)
    allowed_edges = {(a, b) if a <= b else (b, a) for a, b in viewed_edges}

    for i, src_id in enumerate(ids):
        for goal_id in ids[i + 1 :]:
            n0, n1 = id_to_node[src_id], id_to_node[goal_id]
            if n0 == n1:
                rejects['same_snapped_node'] += 1
                continue
            # Never-traversed: no path on the walked-edge subgraph.
            if path_exists(walked, n0, n1):
                rejects['path_on_traversed'] += 1
                continue
            # Visual grounding: a path on the same viewed_edges subgraph scoring uses.
            if not path_exists(viewed_sub, n0, n1):
                rejects['no_viewed_path'] += 1
                continue
            pair_reason = _class4_pair_reject_reason(
                graph,
                meta[src_id]['position'],
                meta[goal_id]['position'],
                n0,
                n1,
                min_ratio=scene_ratio_floor,
                min_scene_geodesic_m=scene_geodesic_floor,
            )
            if pair_reason:
                rejects[pair_reason] += 1
                continue
            path = shortest_path(viewed_sub, n0, n1)
            if len(path) < 2:
                rejects['empty_path'] += 1
                continue
            source = _endpoint_display_name(
                episode, int(meta[src_id]['first_seen_step']), src_id
            )
            goal = _endpoint_display_name(
                episode, int(meta[goal_id]['first_seen_step']), goal_id
            )
            if not source or not goal:
                rejects['unnamed_endpoint'] += 1
                continue
            if _named_ids_confusable(episode, [src_id, goal_id]):
                rejects['confusable_endpoints'] += 1
                continue
            t0 = int(meta[src_id]['first_seen_step'])
            t1 = int(meta[goal_id]['first_seen_step'])
            start_pos, start_heading = _start_pose_at_step(episode, t0)
            arrival_pos, _arrival_heading = _start_pose_at_step(episode, t1)
            pending.append(
                {
                    'src_id': src_id,
                    'goal_id': goal_id,
                    'n0': n0,
                    'n1': n1,
                    'source': source,
                    'goal': goal,
                    'path': path,
                    't0': t0,
                    't1': t1,
                    'start_pos': start_pos,
                    'start_heading': start_heading,
                    'goal_pos': arrival_pos
                    if arrival_pos is not None
                    else meta[goal_id]['position'],
                    'src_pos': meta[src_id]['position'],
                }
            )

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for job in pending:
        start_pos = job['start_pos']
        heading = job['start_heading']
        if start_pos is None:
            pose_key = (None, None)
        else:
            pose_key = (
                tuple(float(v) for v in start_pos),
                None if heading is None else float(heading),
            )
        groups[pose_key].append(job)
    for pose_key, group in groups.items():
        start_tuple, heading = pose_key
        actions_for = continuous_bfs_to_goals(
            graph,
            None if start_tuple is None else list(start_tuple),
            0.0 if heading is None else heading,
            [job['goal_pos'] for job in group],
            allowed_nodes=allowed_nodes,
            allowed_edges=allowed_edges,
        )
        for job, actions in zip(group, actions_for):
            job['actions'] = actions

    for job in pending:
        src_id = job['src_id']
        goal_id = job['goal_id']
        n0 = job['n0']
        n1 = job['n1']
        source = job['source']
        goal = job['goal']
        path = job['path']
        t0 = job['t0']
        t1 = job['t1']
        start_pos = job['start_pos']
        ref = _survey_bfs_reference(
            graph,
            source_node=n0,
            start_pos=start_pos,
            start_heading_deg=job['start_heading'],
            goal_pos=job['goal_pos'],
            allowed_nodes=allowed_nodes,
            allowed_edges=allowed_edges,
            actions=job.get('actions'),
        )
        if ref is None:
            rejects['actions_unusable'] += 1
            continue
        scored = score_survey_action_sequence(
            graph,
            n0,
            n1,
            ref['actions'],
            viewed_edges,
            edges,
            start_heading_deg=ref['start_heading_deg'],
            start_pos=start_pos,
            goal_pos=job['goal_pos'],
        )
        if scored.get('outcome') != 'valid_success':
            rejects['actions_unusable'] += 1
            continue
        if _agent_near_landmark(episode, meta[src_id]['position'], [t0]):
            rejects['agent_near_source'] += 1
            continue
        query = max(t0, t1)
        walk = _fov_step_indices(episode, 0, query)
        covers = _steps_covering_path(episode, graph, path, view_radius, query)
        if covers is None:
            rejects['path_not_in_frames'] += 1
            continue
        rot_steps = _rotation_action_steps(episode, min(t0, t1), max(t0, t1))
        rot_frames = _rotation_neighbor_frames(walk, rot_steps)
        required = [t0, t1, *covers, *rot_frames]
        straight = [s for s in walk if s not in set(rot_frames) and s not in set(covers)]
        variants = _class4_frame_variants(
            episode, walk, required, straight, source, goal, t0, t1
        )
        if not variants:
            # Covers / rotation neighbors did not fit any budget, or max gap unmet.
            rejects['frames_exceed_budgets_or_gap'] += 1
            continue
        mc_route = _class4_route_mc(
            episode, graph, ref, variants,
            source_id=src_id, goal_id=goal_id, key=f'survey_based_route_planning|{src_id}|{goal_id}',
        )
        if isinstance(mc_route, str):
            rejects[mc_route] += 1
            mc_route = None
        largest = variants[-1]
        shown = largest['shown_frame_steps']
        source_frame, goal_frame = largest['source_frame'], largest['goal_frame']
        images, image_roles = largest['image_paths'], largest['image_roles']
        hops = len(path) - 1
        turn_count = int(ref['turn_count'])
        if turn_count < _cfg().class4.survey.min_turns:
            rejects[f'turns_lt_{_cfg().class4.survey.min_turns}'] += 1
            continue
        geodesic_m = _full_graph_geodesic_m(graph, n0, n1) or 0.0
        fact = (
            PlannedFact(
                construct='survey_based_route_planning',
                status='ok',
                query_step=max(t0, t1),
                encoding_step=min(t0, t1),
                answer_label=ref['answer_label'],
                answer_source=[
                    f'nav_graph.viewed_edges.continuous_bfs[{n0}→{n1}]',
                    'continuous_bfs_actions(source_pose)',
                    f'nav_graph.traversed_edges.no_path[{n0}→{n1}]',
                    f'nav_graph.viewed_edges.radius={view_radius:.3f}',
                ],
                image_paths=images,
                extra={
                    'template_mode': 'action_sequence',
                    'diagnostic_subset': 'free_action',
                    'source': source,
                    'goal': goal,
                    'A': source,
                    'B': goal,
                    'source_frame': source_frame,
                    'goal_frame': goal_frame,
                    'template_index': pick_template_index(
                        'survey_based_route_planning', None, src_id, goal_id
                    ),
                    'source_landmark_id': src_id,
                    'goal_landmark_id': goal_id,
                    'shown_frame_steps': shown,
                    'max_shown_gap_steps': _max_gap_steps(shown),
                    'rotation_neighbor_steps': rot_frames,
                    'path_cover_steps': list(covers),
                    'turns_covered': len(rot_steps),
                    'source_mark': _object_mark_at(episode, t0, src_id),
                    'goal_mark': _object_mark_at(episode, t1, goal_id),
                    'source_node': n0,
                    'goal_node': n1,
                    'path_nodes': path,
                    'hop_count': hops,
                    'turn_count': turn_count,
                    'geodesic_m': round(geodesic_m, 3),
                    'action_sequence': ref['actions'],
                    'start_heading_deg': ref['start_heading_deg'],
                    'start_pos': start_pos,
                    'goal_pos': list(_xyz_tuple(job['goal_pos']) or []),
                    'traversed_edges': traversed_edge_list,
                    'viewed_edges': viewed_edge_list,
                    'view_radius_m': view_radius,
                    'answer_format': 'action_sequence',
                    'scoring': 'success_spl',
                    'graph_scope': 'viewed',
                    'object_type': goal,
                    'frame_of_reference': 'allocentric',
                    'image_roles': image_roles,
                    'frame_variants': variants,
                },
            )
        )
        # Unique names first, then harder: more real turns, then longer geodesic.
        rank = _class4_emit_key(
            src_id in unique_ids and goal_id in unique_ids,
            turn_count,
            geodesic_m,
            hops,
        )
        candidates.append((rank, fact))
        if mc_route is not None:
            mc_candidates.append((rank, _survey_mc_fact(fact, mc_route)))

    if not candidates and not mc_candidates:
        return [
            PlannedFact(
                construct='survey_based_route_planning',
                status='unsupported',
                reason=_format_pair_rejects(
                    rejects, 'no_untraversed_viewed_landmark_pair'
                ),
                extra={'pair_reject_counts': dict(rejects)},
            )
        ]
    candidates.sort(key=lambda item: item[0], reverse=True)
    mc_candidates.sort(key=lambda item: item[0], reverse=True)
    return [fact for _rank, fact in mc_candidates[:max_items]] + [
        fact for _rank, fact in candidates[:max_items]
    ]


def _survey_mc_fact(free: PlannedFact, mc_route: dict) -> PlannedFact:
    """Multiple-choice twin of a free-action survey fact (same pair and reference)."""
    import copy

    fact = copy.copy(free)
    extra = dict(free.extra)
    extra.pop('diagnostic_subset', None)
    extra.update(
        {
            'template_mode': 'route_mc',
            'answer_format': 'route_mc',
            'scoring': 'mcq',
            'route_steps': mc_route['route_steps'],
            'n_route_steps': mc_route['n_route_steps'],
            'named_turns': mc_route['route_steps']['named_turns'],
            'total_turns': mc_route['route_steps']['total_turns'],
            'consensus_heuristic_agrees': mc_route['consensus_heuristic_agrees'],
            'route_options_key': mc_route['route_options_key'],
            'turn_landmark_ids': mc_route['turn_landmark_ids'],
            'frame_variants': mc_route['frame_variants'],
        }
    )
    fact.extra = extra
    fact.answer_label = mc_route['answer_label']
    fact.answer_source = [
        *free.answer_source,
        *(f'object_catalog[{oid}].aabb' for oid in mc_route['turn_landmark_ids']),
    ]
    fact.options_pool = mc_route['options_pool']
    fact.distractor_seeds = mc_route['distractor_seeds']
    return fact


def _co_visible_distinguishable_step(
    episode: dict, obj_ids: Sequence[str]
) -> Optional[int]:
    """Latest step where every object is distinguishable and has mask pixels."""
    best = None
    for step in episode.get('steps') or []:
        si = int(step['step'])
        if all(
            _distinguishable_encoding_sighting(episode, si, oid)
            and _object_mask_pixels(episode, oid, si) > 0
            for oid in obj_ids
        ):
            best = si
    return best


def _asset_group(obj_id: str) -> Optional[str]:
    """Combined-asset group of a 4-part id (``television|7|1|0`` → ``television|7|1``)."""
    parts = str(obj_id or '').split('___')[0].split('|')
    return '|'.join(parts[:3]) if len(parts) == 4 else None


def _pt_objects_entangled(episode: dict, obj_ids: Sequence[str]) -> bool:
    """True if two of A/B/C are parts of one combined asset or one rests on another."""
    catalog = episode.get('object_catalog') or {}
    ids = [str(o) for o in obj_ids]
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            group = _asset_group(a)
            if group is not None and group == _asset_group(b):
                return True
            on_a = (catalog.get(a) or {}).get('receptacle_object_ids') or []
            on_b = (catalog.get(b) or {}).get('receptacle_object_ids') or []
            if b in on_a or a in on_b:
                return True
    return False


def _pt_pairs_well_spaced(episode: dict, objects: Sequence[dict]) -> bool:
    """Every pair of A/B/C is ``min_pair_gap_m``..``max_pair_gap_m`` apart.

    The gap is between AABBs (XZ), or between centres when a box is missing.
    Nearly touching objects make "standing at A, facing B" or "where is C"
    almost the same place (VSI-Bench uses 0.30-5.0 m).
    """
    pt = _cfg().perspective_taking
    catalog = episode.get('object_catalog') or {}
    items = [(str(o['obj_id']), {**(catalog.get(o['obj_id']) or {}), **o}) for o in objects]
    for i, (a, da) in enumerate(items):
        for b, db in items[i + 1 :]:
            gap = object_aabb_gap_m(episode, a, da, b, db)
            if gap is None:
                gap = _xz_distance(da.get('position'), db.get('position'))
            if gap is None or gap < float(pt.min_pair_gap_m):
                return False
            if pt.max_pair_gap_m is not None and gap > float(pt.max_pair_gap_m):
                return False
    return True


def _footprint_points(
    episode: dict, obj_id: str, fallback: dict, n: int, pad: float = 0.0
) -> list[dict]:
    """``n`` × ``n`` floor points over the object's AABB grown by ``pad`` m, or ``[fallback]``."""
    rec = (episode.get('object_catalog') or {}).get(obj_id) or {}
    amin, amax = rec.get('aabb_min'), rec.get('aabb_max')
    if not amin or not amax or n < 2:
        return [fallback]
    x0, x1 = amin[0] - pad, amax[0] + pad
    z0, z1 = amin[2] - pad, amax[2] + pad
    xs = [x0 + (x1 - x0) * i / (n - 1) for i in range(n)]
    zs = [z0 + (z1 - z0) * i / (n - 1) for i in range(n)]
    return [{'x': x, 'y': fallback.get('y', 0.0), 'z': z} for x in xs for z in zs]


def _pt_label_stable(
    episode: dict, ids: Sequence[str], pos_a: dict, pos_b: dict, pos_c: dict, label: str
) -> bool:
    """No combination of A, B and C floor points gives a different label.

    A's points are its centre plus a ring ``perspective_taking.a_standoff_m``
    wide on the half of A facing B ("standing next to A", facing B); B's and C's boxes are used as they are, so a long B
    cannot swing the heading into another sector. A flip to another label
    rejects; a point inside the boundary margin (no label) rejects too when
    ``perspective_taking.stand_point_margin_rejects`` is true, else it is
    ignored. See ``perspective_taking.footprint_grid``.
    """
    pt = _cfg().perspective_taking
    n = int(pt.footprint_grid)
    pts_a = _a_standpoints(episode, ids[0], pos_a, pos_b, n, float(pt.a_standoff_m))
    pts_b = _footprint_points(episode, ids[1], pos_b, n)
    pts_c = _footprint_points(episode, ids[2], pos_c, n)
    for pa in pts_a:
        for pb in pts_b:
            for pc in pts_c:
                other = imagined_perspective_label(pa, pb, pc)
                if other is None and pt.stand_point_margin_rejects:
                    return False
                if other is not None and other != label:
                    return False
    return True


def _xz_footprint_m(episode: dict, obj_id: str) -> Optional[float]:
    """Longer XZ side of the object's AABB (m), or None without a box."""
    rec = (episode.get('object_catalog') or {}).get(obj_id) or {}
    amin, amax = rec.get('aabb_min'), rec.get('aabb_max')
    if not amin or not amax:
        return None
    return round(max(float(amax[0]) - float(amin[0]), float(amax[2]) - float(amin[2])), 3)


def _a_standpoints(
    episode: dict, obj_id: str, pos_a: dict, pos_b: dict, n: int, pad: float
) -> list[dict]:
    """Where one may stand "next to A, facing B": A's centre plus the grown-box
    grid points on the side of A facing B (A→B half-plane through A's centre)."""
    pts = _footprint_points(episode, obj_id, pos_a, n, pad=pad)
    fx, fz = pos_b['x'] - pos_a['x'], pos_b['z'] - pos_a['z']
    out = [pos_a]
    for p in pts:
        if (p['x'] - pos_a['x']) * fx + (p['z'] - pos_a['z']) * fz > 0:
            out.append(p)
    return out


def _pt_frames_continuous(episode: dict, steps: Sequence[int]) -> bool:
    """Consecutive shown frames overlap: heading change and move within one step.

    Limits: ``perspective_taking.continuity_max_turn_deg`` and
    ``continuity_max_move_m``.
    """
    pt = _cfg().perspective_taking
    poses = [_agent_pose_dict(episode, int(st)) for st in steps]
    for pa, pb in zip(poses, poses[1:]):
        if pa is None or pb is None:
            return False
        turn = abs((pb['heading'] - pa['heading'] + 180) % 360 - 180)
        move = math.hypot(pb['x'] - pa['x'], pb['z'] - pa['z'])
        if turn > float(pt.continuity_max_turn_deg) + 1e-6:
            return False
        if move > float(pt.continuity_max_move_m) + 1e-6:
            return False
    return True


def _image_x(episode: dict, step_idx: int, obj_id: str) -> Optional[float]:
    """Horizontal image position of ``obj_id`` on a step (mark, else 2D box centre)."""
    step = step_by_index(episode, step_idx)
    odata = _id_raw_odata(episode, step, obj_id) if step is not None else None
    if not odata:
        return None
    mark = odata.get('mark_xy')
    if mark:
        return float(mark[0])
    bbox = odata.get('bbox')
    if bbox:
        return (float(bbox[0]) + float(bbox[2])) / 2.0
    return None


def _pt_image_heuristic(episode: dict, step_idx: int, id_a: str, id_c: str) -> Optional[str]:
    """Shortcut answer "C is right / left of A in the picture", or None if unknown."""
    xa, xc = _image_x(episode, step_idx, id_a), _image_x(episode, step_idx, id_c)
    if xa is None or xc is None or xa == xc:
        return None
    return 'to your right' if xc > xa else 'to your left'


def _pt_sighting_steps(episode: dict, obj_id: str) -> list[int]:
    """Steps where ``obj_id`` is distinguishable and has mask pixels, in order."""
    return sorted(
        int(step['step'])
        for step in episode.get('steps') or []
        if _distinguishable_encoding_sighting(episode, int(step['step']), obj_id)
        and _object_mask_pixels(episode, obj_id, int(step['step'])) > 0
    )


def _pt_best_window(
    episode: dict, sightings: Sequence[Sequence[int]], max_frames: int
) -> Optional[tuple[int, int, bool]]:
    """Window of at most ``max_frames`` FOV frames holding a sighting of each object.

    Returns ``(start, end, pair_together)``. Preference: a window with a frame
    where two of the objects are seen together, then the fewest frames, then
    the latest. ``(s, s, True)`` means all are seen together on step ``s``.
    """
    import bisect

    if any(not seq for seq in sightings):
        return None
    sets = [set(int(x) for x in seq) for seq in sightings]
    fov = _fov_step_indices(episode, min(min(x) for x in sets), max(max(x) for x in sets))
    if not fov:
        return None
    steps = sorted(set().union(*sets))
    together = sorted(st for st in steps if sum(st in x for x in sets) >= 2)
    best = None
    for si, start in enumerate(steps):
        lo = bisect.bisect_left(fov, start)
        for end in steps[si:]:
            n_frames = bisect.bisect_right(fov, end) - lo
            if n_frames > max_frames:
                break
            if not all(any(start <= x <= end for x in xs) for xs in sets):
                continue
            k = bisect.bisect_left(together, start)
            pair = k < len(together) and together[k] <= end
            key = (not pair, n_frames, -end)
            if best is None or key < best[0]:
                best = (key, (start, end, pair))
    return None if best is None else best[1]


def _pt_window_fits(episode: dict, start: int, end: int) -> bool:
    """Every FOV frame of the window fits the largest image budget."""
    return len(_fov_step_indices(episode, start, end)) <= max(_cfg().frames.budgets)


def _pt_disparity_bin(shift: Optional[float]) -> Optional[int]:
    """Bin index of the A→B vs camera heading angle (``disparity_bin_edges_deg``)."""
    if shift is None:
        return None
    return sum(1 for e in _cfg().perspective_taking.disparity_bin_edges_deg if shift >= e)


def _pt_spread(facts: list[PlannedFact], max_items: int) -> list[PlannedFact]:
    """Take facts round-robin over (answer label, disparity bin, image shortcut agrees).

    Each round visits groups of the rarest answer label first, then smaller
    groups, so rare cells ("behind", high disparity) are kept when the cap is
    small; the control bin (disparity bin 0) goes last. Order inside a group is the planner's
    (landmark salience). No object is A in more than
    ``perspective_taking.max_uses_as_a`` of the returned facts, and the same A
    with B and C swapped is taken once.
    """
    max_a = int(_cfg().perspective_taking.max_uses_as_a)
    groups: dict[tuple, list[PlannedFact]] = {}
    for f in facts:
        extra = f.extra or {}
        key = (f.answer_label, extra.get('disparity_bin'), extra.get('image_heuristic_agrees'))
        groups.setdefault(key, []).append(f)
    for g in groups.values():
        # A frame showing two of A/B/C together is preferred (stable sort).
        g.sort(key=lambda f: not (f.extra or {}).get('abc_pair_together', True))
    per_label: dict = {}
    for f in facts:
        per_label[f.answer_label] = per_label.get(f.answer_label, 0) + 1
    queues = sorted(
        groups.values(),
        key=lambda g: (
            (g[0].extra or {}).get('disparity_bin') == 0,
            per_label[g[0].answer_label],
            len(g),
            str(g[0].answer_label),
        ),
    )
    out: list[PlannedFact] = []
    uses_a: dict = {}
    triples: set = set()
    while len(out) < max_items and any(queues):
        for q in queues:
            while q and len(out) < max_items:
                f = q.pop(0)
                extra = f.extra or {}
                a_id = extra.get('landmark_a_id')
                if uses_a.get(a_id, 0) >= max_a:
                    continue
                # Same A with B and C swapped is the same three objects: one item.
                key = (a_id, frozenset((extra.get('landmark_b_id'), extra.get('landmark_c_id'))))
                if key in triples:
                    continue
                triples.add(key)
                uses_a[a_id] = uses_a.get(a_id, 0) + 1
                out.append(f)
                break
    return out


def plan_perspective_taking(episode: dict, max_items: int = 2) -> list[PlannedFact]:
    """Object Perspective / Spatial Orientation Test: stand at A facing B, locate C.

    A, B, and C must be distinguishable together in one frame, with mask
    pixels on that frame. A triple that is never co-visible is dropped.
    A must stand on the floor (SPOC ``salient_landmarks``). No two of A/B/C
    may be parts of one combined asset or rest on each other, and the label
    must not flip across A's (grown), B's or C's floor box (``_pt_label_stable``).
    ``select_landmark_candidates`` keeps unique-category landmarks here
    (default). Every valid triple is collected in landmark salience order, then
    ``max_items`` are drawn spread over (answer label, disparity bin, image
    shortcut agrees) (``_pt_spread``); the bin is the item's difficulty.
    """
    pt = _cfg().perspective_taking
    landmarks = select_landmark_candidates(
        episode, top_n_per_region=pt.top_n_per_region, max_total=pt.max_total
    )
    if len(landmarks) < 3:
        return [
            PlannedFact(
                construct='perspective_taking',
                status='unsupported',
                reason='need_ge3_distinguishable_landmarks',
            )
        ]

    floor_ids = _salient_floor_landmark_ids(episode)
    sightings = {lm['obj_id']: _pt_sighting_steps(episode, lm['obj_id']) for lm in landmarks}
    out: list[PlannedFact] = []
    for i, a in enumerate(landmarks):
        if floor_ids is not None and a['obj_id'] not in floor_ids:
            continue
        for j, b in enumerate(landmarks):
            if i == j:
                continue
            for k, c in enumerate(landmarks):
                if k in (i, j):
                    continue
                pos_a = xyz_as_dict(a['position'])
                pos_b = xyz_as_dict(b['position'])
                pos_c = xyz_as_dict(c['position'])
                # Names are already distinct: candidates are category-unique.
                if not pos_a or not pos_b or not pos_c:
                    continue

                ids3 = [a['obj_id'], b['obj_id'], c['obj_id']]
                if pt.multi_frame:
                    window = _pt_best_window(
                        episode, [sightings[o] for o in ids3], int(pt.max_window_frames)
                    )
                else:
                    co = _co_visible_distinguishable_step(episode, ids3)
                    window = None if co is None else (co, co, True)
                if window is None or not _pt_window_fits(episode, window[0], window[1]):
                    continue
                win_start, win_end, pair_together = window
                # Each object's latest sighting inside the window names it.
                seen_at = [
                    max(st for st in sightings[o] if win_start <= st <= win_end)
                    if pt.multi_frame
                    else win_end
                    for o in ids3
                ]
                name_a = _referring_display_name(episode, seen_at[0], a['obj_id'])
                name_b = _referring_display_name(episode, seen_at[1], b['obj_id'])
                name_c = _referring_display_name(episode, seen_at[2], c['obj_id'])
                if name_a is None or name_b is None or name_c is None:
                    continue
                if _named_ids_confusable(
                    episode, [a['obj_id'], b['obj_id'], c['obj_id']]
                ):
                    continue

                label = imagined_perspective_label(pos_a, pos_b, pos_c)
                if not label or label not in PT_DIRECTION_OPTIONS:
                    continue
                dist_a_c = math.hypot(pos_c['x'] - pos_a['x'], pos_c['z'] - pos_a['z'])
                if pt.min_dist_a_c_m is not None and dist_a_c < float(pt.min_dist_a_c_m):
                    continue
                centre_deg = signed_rel_bearing_deg_xz(
                    pos_b['x'] - pos_a['x'],
                    pos_b['z'] - pos_a['z'],
                    pos_c['x'] - pos_a['x'],
                    pos_c['z'] - pos_a['z'],
                )
                if not near_cardinal(centre_deg):
                    continue
                triple = [a['obj_id'], b['obj_id'], c['obj_id']]
                if _pt_objects_entangled(episode, triple):
                    continue
                if not _pt_pairs_well_spaced(episode, [a, b, c]):
                    continue
                if not _pt_label_stable(episode, triple, pos_a, pos_b, pos_c, label):
                    continue

                query_step = win_end
                encoding_step = win_start
                co_visible = win_start == win_end
                if co_visible:
                    shown_steps = [win_end]
                    images, image_roles = merge_role_images(
                        [
                            (
                                _img(step_by_index(episode, win_end)),
                                f'A/B/C co-visible · stand next to {name_a}, face {name_b}, locate {name_c}',
                            )
                        ]
                    )
                else:
                    shown_steps = _drop_repeated_poses(
                        episode,
                        _fov_step_indices(episode, win_start, win_end),
                        keep=[win_start, win_end, *seen_at],
                    )
                    if not _pt_frames_continuous(episode, shown_steps):
                        continue
                    tags = {}
                    for tag, st in zip(
                        (f'A · {name_a}', f'B · {name_b}', f'C · {name_c}'), seen_at
                    ):
                        tags.setdefault(st, []).append(tag)
                    images, image_roles = merge_role_images(
                        [
                            (
                                _img(step_by_index(episode, st)),
                                ' + '.join(tags[st]) if st in tags else 'between sightings',
                            )
                            for st in shown_steps
                        ]
                    )
                if not images or len(images) != len(shown_steps):
                    continue

                # Camera-frame distractor: C relative to actual agent pose (FOV)
                ag_pos, ag_rot = agent_pose_at_step(episode, query_step)
                cam = (
                    ego_label_from_world_pose(
                        ag_pos,
                        ag_rot,
                        c['position'],
                        episode,
                        ahead_half_width=_cfg().directions.ahead_half_width_fov_deg,
                    )
                    if ag_pos is not None
                    else None
                )
                mirrored = MIRRORED_LR.get(label)
                wrong_b = {
                    'x': pos_a['x'] - (pos_b['x'] - pos_a['x']),
                    'y': pos_a['y'],
                    'z': pos_a['z'] - (pos_b['z'] - pos_a['z']),
                }
                wrong = imagined_perspective_label(pos_a, wrong_b, pos_c)
                pool = [label]
                seeds: list[str] = []
                if cam and cam in PT_DIRECTION_OPTIONS and cam not in pool:
                    pool.append(cam)
                    seeds += ['camera_frame_answer', _mode_seed('camera_frame_answer', cam)]
                if mirrored and mirrored not in pool:
                    pool.append(mirrored)
                    seeds += ['mirrored_left_right', _mode_seed('mirrored_left_right', mirrored)]
                if wrong and wrong not in pool:
                    pool.append(wrong)
                    seeds += [
                        'wrong_facing_assumption',
                        _mode_seed('wrong_facing_assumption', wrong),
                    ]
                pool += [f for f in PT_DIRECTION_OPTIONS if f not in pool]
                # How far the imagined heading (A→B) is from the camera heading.
                shift = None
                pose = _agent_pose_dict(episode, query_step)
                if pose is not None:
                    imag_h = math.degrees(
                        math.atan2(pos_b['x'] - pos_a['x'], pos_b['z'] - pos_a['z'])
                    )
                    shift = abs((imag_h - pose['heading'] + 180) % 360 - 180)
                # Shortcut needs A and C in one frame: the latest shown frame with both.
                both = [
                    st
                    for st in shown_steps
                    if st in set(sightings[a['obj_id']]) and st in set(sightings[c['obj_id']])
                ]
                heuristic = (
                    _pt_image_heuristic(episode, both[-1], a['obj_id'], c['obj_id'])
                    if both
                    else None
                )
                out.append(
                    PlannedFact(
                        construct='perspective_taking',
                        status='ok',
                        query_step=query_step,
                        encoding_step=encoding_step,
                        queried_object_id=c['obj_id'],
                        reference_object_id=a['obj_id'],
                        answer_label=label,
                        answer_source=[
                            f'landmarks[{a["obj_id"]}].position (A)',
                            f'landmarks[{b["obj_id"]}].position (B)',
                            f'landmarks[{c["obj_id"]}].position (C)',
                            'imagined_perspective_label(A, A→B, C; signed angle)',
                        ],
                        image_paths=images,
                        options_pool=pool[: _n_options()],
                        distractor_seeds=seeds,
                        extra={
                            'A': name_a,
                            'B': name_b,
                            'C': name_c,
                            'source': name_a,
                            'goal': name_b,
                            'object_type': name_c,
                            'landmark_a_id': a['obj_id'],
                            'landmark_b_id': b['obj_id'],
                            'landmark_c_id': c['obj_id'],
                            'perspective_shift_magnitude': shift,
                            'disparity_bin': _pt_disparity_bin(shift),
                            'image_heuristic_label': heuristic,
                            'image_heuristic_agrees': (
                                None if heuristic is None else heuristic == label
                            ),
                            'dist_a_c_m': round(dist_a_c, 3),
                            'a_footprint_m': _xz_footprint_m(episode, a['obj_id']),
                            'axis_offset_deg': round(off_axis_deg(centre_deg), 1),
                            'frame_of_reference': 'allocentric',
                            'image_roles': image_roles,
                            'shown_frame_steps': shown_steps,
                            'abc_co_visible': co_visible,
                            'abc_window_steps': [win_start, win_end],
                            'abc_pair_together': pair_together,
                        },
                    )
                )
    if not out:
        return [
            PlannedFact(
                construct='perspective_taking',
                status='unsupported',
                reason='no_valid_ABC_landmark_triple',
            )
        ]
    return _pt_spread(out, max_items)


PLANNERS = {
    'egocentric_encoding': plan_egocentric_encoding,
    'spatial_working_memory': plan_spatial_working_memory,
    'invisible_displacement': plan_invisible_displacement,
    'spatial_updating': plan_spatial_updating,
    'allocentric_encoding': plan_allocentric_encoding,
    'route_knowledge': plan_route_knowledge,
    'survey_based_route_planning': plan_survey_based_route_planning,
    'perspective_taking': plan_perspective_taking,
}


def plan_episode(
    episode: dict,
    constructs: Optional[list[str]] = None,
    max_per_construct: Optional[int] = None,
    *,
    swm_min_delay: Optional[int] = None,
    swm_max_delay: Optional[int] = None,
    su_min_delay: Optional[int] = None,
    su_max_delay: Optional[int] = None,
    visibility_model_path: Optional[str] = None,
    cfg=None,
) -> list[PlannedFact]:
    """Run every requested construct planner on one episode, in ``constructs`` order.

    First filters each step's ``visible_objects`` through the visibility model
    (DecisionTree joblib if found, else static ``question_visibility``) and
    attaches the model so the distinguishability gates use it. Unknown
    construct names are ignored. Returns all facts, including unsupported ones.
    """
    from cm_benchmark.generation.config import set_generation_config, reset_generation_config

    token = None
    if cfg is not None:
        token = set_generation_config(cfg)
    try:
        active = cfg or get_generation_config()
        if max_per_construct is None:
            max_per_construct = active.budget.max_per_construct
        if swm_min_delay is None:
            swm_min_delay = active.spatial_working_memory.min_delay
        if swm_max_delay is None:
            swm_max_delay = active.spatial_working_memory.max_delay
        if su_min_delay is None:
            su_min_delay = active.spatial_updating.min_delay
        if su_max_delay is None:
            su_max_delay = active.spatial_updating.max_delay
        model_path = visibility_model_path or active.visibility.model_path
        from cm_benchmark.generation.step_derived import prepare_episode

        episode = prepare_episode(episode)
        episode = apply_question_visibility_to_episode(
            episode,
            inplace=False,
            model_path=model_path,
        )
        delay_kwargs = {
            'spatial_working_memory': {'min_delay': swm_min_delay, 'max_delay': swm_max_delay},
            'spatial_updating': {'min_delay': su_min_delay, 'max_delay': su_max_delay},
        }
        facts: list[PlannedFact] = []
        for key in constructs or list(PLANNERS):
            fn = PLANNERS.get(key)
            if fn is not None:
                facts.extend(
                    fn(episode, max_items=max_per_construct, **delay_kwargs.get(key, {}))
                )
        return _apply_whole_item_names(episode, _expand_frame_budgets(episode, facts))
    finally:
        if token is not None:
            reset_generation_config(token)


def __getattr__(name: str):
    """Former module-level quality constants, read from the active config."""
    return legacy_constant(name)
