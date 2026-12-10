"""CLI: generate taxonomy-aligned Q&A items from episode GT."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator, Optional, Union

from cm_benchmark.generation.config import NO_CAP, load_generation_config
from cm_benchmark.generation.episode_io import (
    items_output_file,
    list_nav_episode_jsons,
    load_episode,
    scene_id_from_nav_json,
    scene_id_of,
    write_items,
)
from cm_benchmark.generation.geometry import (
    reset_straddle_drop_counts,
    straddle_drop_counts,
)
from cm_benchmark.generation.pipeline import ALL_CONSTRUCTS, generate_items_for_episode
from cm_benchmark.generation.planner import validate_delay_window
from cm_benchmark.generator.visibility_filters import resolve_visibility_model_path


def _dedupe_items(items: list[dict]) -> list[dict]:
    """Keep the first item for each id. A repeated id is the same question."""
    seen: set[str] = set()
    out: list[dict] = []
    for item in items:
        iid = item.get('item_id')
        if iid and iid in seen:
            continue
        if iid:
            seen.add(iid)
        out.append(item)
    return out


def _answer_label_and_letter(item: dict) -> tuple[str, Optional[str]]:
    """``(answer text, MC letter)``. Free-form items have no letter."""
    options = item.get('options') or {}
    answer = item.get('answer')
    if isinstance(options, dict) and answer in options:
        return str(options[answer]), str(answer)
    if answer is None:
        return '', None
    return str(answer), None


def _is_selection_unit(item: dict, scene_ids: set[str]) -> bool:
    """Concise item, or a verbose item that has no concise partner in the scene."""
    if item.get('question_style') != 'verbose':
        return True
    return item.get('paired_item_id') not in scene_ids


def _trim_label_share(chosen: list[tuple[str, dict]], share: float) -> None:
    """Drop extra copies so no label exceeds ``share`` of the final set.

    A label that appears once is always kept, so a free-form action
    sequence is not removed for being unique.
    """
    while len(chosen) > 1:
        labels = Counter(_answer_label_and_letter(item)[0] for _name, item in chosen)
        n = len(chosen)
        limit = max(1, int(float(share) * n))
        over = [label for label, count in labels.items() if count > limit]
        if not over:
            break
        worst = max(over, key=lambda label: (labels[label], label))
        letters = Counter(
            _answer_label_and_letter(item)[1] or ''
            for _name, item in chosen
            if _answer_label_and_letter(item)[0] == worst
        )
        drop_at = max(
            (
                index
                for index, (_name, item) in enumerate(chosen)
                if _answer_label_and_letter(item)[0] == worst
            ),
            key=lambda index: (
                letters[_answer_label_and_letter(chosen[index][1])[1] or ''],
                index,
            ),
        )
        chosen.pop(drop_at)


def _trim_control_share(chosen: list[tuple[str, dict]], share: float) -> None:
    """Drop perspective-taking control items (disparity bin 0) above ``share`` of the set.

    At least one control item is always kept. The latest-drawn ones go first.
    """
    def is_control(item: dict) -> bool:
        return (item.get('context') or {}).get('disparity_bin') == 0

    while chosen:
        n = len(chosen)
        limit = max(1, int(float(share) * n))
        control = [i for i, (_name, item) in enumerate(chosen) if is_control(item)]
        if len(control) <= limit:
            break
        chosen.pop(control[-1])


def _round_robin(
    pool: list[tuple[str, dict]],
    *,
    per_scene: int,
    slots: int,
    rng: random.Random,
) -> list[tuple[str, dict]]:
    """Keep at most ``per_scene`` items from each scene, then alternate scenes."""
    by_scene: dict[str, list[dict]] = {}
    scene_order: list[str] = []
    for name, item in pool:
        if name not in by_scene:
            by_scene[name] = []
            scene_order.append(name)
        by_scene[name].append(item)
    queues: dict[str, list[dict]] = {}
    for name in scene_order:
        items = list(by_scene[name])
        rng.shuffle(items)
        queues[name] = items[:per_scene]
    order = list(scene_order)
    rng.shuffle(order)
    chosen: list[tuple[str, dict]] = []
    while len(chosen) < slots and any(queues.values()):
        for name in order:
            if len(chosen) >= slots or not queues[name]:
                continue
            chosen.append((name, queues[name].pop(0)))
    return chosen


def balance_scene_items(
    scenes: list[tuple[str, list[dict]]],
    *,
    max_per_construct: int,
    max_per_scene: int,
    max_label_share: float,
    seed: int,
    max_control_share: float = 1.0,
) -> list[tuple[str, list[dict]]]:
    """Pick a whole-set sample, then cap answer labels.

    Each scene contributes at most ``max_per_scene`` concise facts per
    construct (per construct and ``context.condition`` when an item has one). Those lists are shuffled with ``seed`` and drawn round-robin
    up to ``max_per_construct`` times the number of scenes. The label cap
    runs after that draw, after the perspective-taking control-bin cap
    (``max_control_share``). Verbose partners of a kept concise item are kept.
    A scene that produced no ok fact for a construct keeps its placeholder.
    """
    scenes = [(name, _dedupe_items(items)) for name, items in scenes]
    n_scenes = max(1, len(scenes))
    target = max(1, min(max_per_construct * n_scenes, NO_CAP))
    by_id = {
        item['item_id']: item
        for _name, items in scenes
        for item in items
        if item.get('item_id')
    }
    units: dict[str, list[tuple[str, dict]]] = {}
    order: list[str] = []
    unsupported: dict[tuple[str, str], dict] = {}
    had_ok: set[tuple[str, str]] = set()
    for name, items in scenes:
        scene_ids = {item.get('item_id') for item in items}
        for item in items:
            construct = item.get('construct') or ''
            # Each condition (egocentric encoding: single_frame / in_sequence) gets
            # its own cap, so one condition never crowds out the other.
            condition = (item.get('context') or {}).get('condition')
            unit = f'{construct}::{condition}' if condition else construct
            if unit not in units:
                units[unit] = []
                order.append(unit)
            if item.get('status') != 'ok':
                unsupported.setdefault((name, construct), item)
                continue
            had_ok.add((name, construct))
            if _is_selection_unit(item, scene_ids):
                units[unit].append((name, item))

    rng = random.Random(seed)
    keep: dict[str, set[str]] = {name: set() for name, _items in scenes}
    for construct in order:
        chosen = _round_robin(
            units.get(construct) or [],
            per_scene=max_per_scene,
            slots=target,
            rng=rng,
        )
        if construct == 'perspective_taking':
            _trim_control_share(chosen, max_control_share)
        _trim_label_share(chosen, max_label_share)
        for name, item in chosen:
            keep[name].add(item['item_id'])
            partner = item.get('paired_item_id')
            if partner in by_id:
                keep[name].add(partner)
    for (name, construct), placeholder in unsupported.items():
        if (name, construct) in had_ok:
            continue
        pid = placeholder.get('item_id')
        if pid:
            keep[name].add(pid)
    return [
        (name, [item for item in items if item.get('item_id') in keep[name]])
        for name, items in scenes
    ]


def _balance_generated(
    scenes: list[tuple[str, list[dict]]], cfg
) -> list[tuple[str, list[dict]]]:
    """Balance every scene together, then write."""
    if not scenes:
        return []
    return balance_scene_items(
        scenes,
        max_per_construct=cfg.budget.max_per_construct,
        max_per_scene=cfg.budget.max_per_scene,
        max_label_share=cfg.options.max_label_share,
        seed=cfg.options.shuffle_seed,
        max_control_share=cfg.perspective_taking.max_control_share,
    )


def _generate_one(
    args, episode, constructs, styles, marked_root: Optional[Union[str, Path]] = None
) -> list[dict]:
    """Items for one episode with the CLI's construct, delay and style settings."""
    return generate_items_for_episode(
        episode,
        constructs=constructs,
        max_per_construct=args._plan_cap,
        swm_min_delay=args.swm_min_delay,
        swm_max_delay=args.swm_max_delay,
        su_min_delay=args.su_min_delay,
        su_max_delay=args.su_max_delay,
        styles=styles,
        paraphrase=args.paraphrase,
        visibility_model_path=args.visibility_model_path,
        cfg=args._generation_cfg,
        marked_root=Path(marked_root) if marked_root is not None else None,
    )


def _report(scene_name: str, items: list[dict], path: Path) -> None:
    """Print the item count per status for one written scene."""
    n_ok = sum(1 for i in items if i.get('status') == 'ok')
    n_thin = sum(1 for i in items if i.get('status') == 'thin')
    n_un = sum(1 for i in items if i.get('status') == 'unsupported')
    print(
        f'Wrote {len(items)} item(s) for {scene_name} → {path} '
        f'(ok={n_ok}, thin={n_thin}, unsupported={n_un})'
    )


def _run_key(args, cfg, constructs, styles) -> str:
    """Hash of everything but the scene file that changes a scene's candidates."""
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            [
                cfg.content_hash(),
                constructs,
                styles,
                bool(args.paraphrase),
                str(args.output_path),
            ]
        ).encode('utf-8')
    )
    model = resolve_visibility_model_path(args.visibility_model_path)
    if model is not None:
        digest.update(Path(model).read_bytes())
    package = Path(__file__).resolve().parents[1]
    for path in sorted(package.rglob('*.py')):
        digest.update(str(path.relative_to(package)).encode('utf-8'))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _checkpoint_root(output_path: Path) -> Path:
    """Sibling of the items root, so checkpoints are never read as items."""
    output_path = Path(output_path)
    return output_path.with_name(f'{output_path.name}_checkpoints')


def _load_checkpoint(path: Path, key: str, marked_root: Path) -> Optional[dict]:
    """Saved scene candidates, or None when missing, stale or without marked frames."""
    try:
        saved = json.loads(path.read_text())
        if saved['key'] != key:
            return None
        for item in saved['items']:
            for frame in item.get('image_paths') or []:
                if Path(frame).is_relative_to(marked_root) and not Path(frame).is_file():
                    return None
        saved['drops'].items()
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return saved


def _scene_job(job) -> tuple[str, list[dict], dict[str, int], bool]:
    """One scene: ``(scene, items, straddle drops, reused)``.

    Candidates are saved before balancing, so a rerun with the same inputs
    reuses them. Fresh and reused items both pass through JSON.
    """
    args, source, constructs, styles = job
    scene_name = scene_id_from_nav_json(source)
    marked_root = args.output_path / scene_name / 'marked'
    stat = Path(source).stat()
    key = f'{args._run_key}:{source}:{stat.st_size}:{stat.st_mtime_ns}'
    path = _checkpoint_root(args.output_path) / f'{scene_name}.json'
    saved = _load_checkpoint(path, key, marked_root)
    if saved is not None:
        return scene_name, saved['items'], saved['drops'], True
    reset_straddle_drop_counts()
    episode = load_episode(episode_json=source)
    items = _generate_one(args, episode, constructs, styles, marked_root=marked_root)
    blob = json.dumps(
        {'key': key, 'drops': straddle_drop_counts(), 'items': items}, default=str
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(blob)
    os.replace(tmp, path)
    saved = json.loads(blob)
    return scene_name, saved['items'], saved['drops'], False


def _iter_scene_results(jobs: list, workers: int) -> Iterator[tuple]:
    """Yield ``(source, result, error)`` in scene order."""
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [(job[1], pool.submit(_scene_job, job)) for job in jobs]
            for source, future in futures:
                try:
                    result = future.result()
                except Exception as exc:
                    yield source, None, exc
                else:
                    yield source, result, None
        return
    for job in jobs:
        try:
            result = _scene_job(job)
        except Exception as exc:
            yield job[1], None, exc
        else:
            yield job[1], result, None


def _scene_sources(roots: list[Path]) -> list[Path]:
    """Every ``nav_<scene>.json`` under ``roots``, sorted by scene id.

    Raises when two roots hold the same scene id, because their item files
    would overwrite each other.
    """
    by_scene: dict[str, Path] = {}
    clashes = []
    for root in roots:
        for source in list_nav_episode_jsons(root):
            scene = scene_id_from_nav_json(source)
            if scene in by_scene and by_scene[scene] != source:
                clashes.append(f'{scene}: {by_scene[scene]} and {source}')
            by_scene.setdefault(scene, source)
    if clashes:
        raise ValueError('Scene id found in more than one path: ' + '; '.join(clashes))
    return [by_scene[scene] for scene in sorted(by_scene)]


def _sample_sources(sources: list[Path], n: int, seed: int) -> list[Path]:
    """``n`` scenes drawn with ``seed``, kept in scene order. All when ``n`` covers them."""
    if n >= len(sources):
        return list(sources)
    picked = set(random.Random(seed).sample(range(len(sources)), n))
    return [source for i, source in enumerate(sources) if i in picked]


def _report_straddle_drops(drops: Optional[dict[str, int]] = None) -> None:
    """Print answer labels refused because the object straddled a direction sector."""
    if drops is None:
        drops = straddle_drop_counts()
    if not drops:
        print('Straddle drops: none')
        return
    print('Straddle drops (answer labels refused per construct):')
    for construct in sorted(drops):
        print(f'  {construct}: {drops[construct]}')


def main(argv: Optional[list[str]] = None) -> None:
    """CLI entry: one DB episode, or every ``nav_<scene>.json`` under ``--episode_json``."""
    parser = argparse.ArgumentParser(
        description=(
            'Generate taxonomy Q&A items from nav-generator JSON. '
            '--episode_json is that command\'s --output_path '
            '(nav_data/<scene_id>/nav_<scene_id>.json).'
        )
    )
    parser.add_argument('--db_path', type=Path, default=None)
    parser.add_argument('--episode_id', type=str, default=None)
    parser.add_argument(
        '--episode_json',
        type=Path,
        nargs='+',
        default=None,
        help=(
            'One or more nav generator JSON roots, scene folders or nav_<scene>.json '
            'files (ai2thor_nav_generator --output_path). Scene ids must be unique '
            'across them.'
        ),
    )
    parser.add_argument(
        '--sample_scenes',
        type=int,
        default=None,
        help=(
            'Generate only N scenes drawn at random (seeded) from all the paths, '
            'for quick iterations. The chosen scenes are listed in '
            '<output_path>/sample_scenes.json.'
        ),
    )
    parser.add_argument(
        '--sample_seed',
        type=int,
        default=0,
        help='Seed for --sample_scenes (default 0)',
    )
    parser.add_argument(
        '--output_path',
        type=Path,
        default=Path('src/cm_benchmark/storage/ai2thor/items'),
        help=(
            'Root directory. Each scene is written to '
            '<output_path>/<scene_id>/items_<scene_id>.json.'
        ),
    )
    parser.add_argument(
        '--constructs',
        type=str,
        default=','.join(ALL_CONSTRUCTS),
        help='Comma-separated construct ids',
    )
    parser.add_argument(
        '--config',
        type=Path,
        default=None,
        help=(
            'Path to generation.yaml (quality parameters). Default: '
            'configs/generation.yaml. CLI flags below override this file.'
        ),
    )
    parser.add_argument(
        '--max_per_construct',
        type=int,
        default=None,
        help='Override budget.max_per_construct from --config (default in generation.yaml: 3)',
    )
    parser.add_argument(
        '--frame_budgets',
        type=int,
        nargs='+',
        default=None,
        help=(
            'Override frames.budgets from --config (e.g. 16 24 32). Omit to keep '
            'the yaml value. Each item gets one frame list per budget it fits.'
        ),
    )
    parser.add_argument(
        '--swm_min_delay',
        type=int,
        default=None,
        help='Override spatial_working_memory.min_delay from --config',
    )
    parser.add_argument(
        '--swm_max_delay',
        type=int,
        default=None,
        help='Override spatial_working_memory.max_delay; omit to use the config (null = no cap)',
    )
    parser.add_argument(
        '--su_min_delay',
        type=int,
        default=None,
        help='Override spatial_updating.min_delay from --config',
    )
    parser.add_argument(
        '--su_max_delay',
        type=int,
        default=None,
        help='Override spatial_updating.max_delay; omit to use the config (null = no cap)',
    )
    parser.add_argument(
        '--styles',
        type=str,
        default='concise,verbose',
        help='Question styles: concise,verbose',
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=1,
        help='Scenes generated in parallel processes (output is the same as with 1)',
    )
    parser.add_argument(
        '--paraphrase',
        action='store_true',
        help='Optional LLM paraphrase of question text only (no-op without provider)',
    )
    parser.add_argument(
        '--visibility_model_path',
        type=str,
        default=None,
        help=(
            'Path to visibility_filter.joblib (DecisionTree). '
            'Applied to every scene under --episode_json. '
            'If omitted, searches CM_VISIBILITY_FILTER_MODEL and default '
            'analysis/dt_tune/ paths; falls back to static thresholds if none found.'
        ),
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=25,
        help=(
            'Write provisional item files every N scenes. The final files, balanced '
            'over all scenes, replace them at the end and do not depend on N.'
        ),
    )
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error('--batch_size must be positive')
    if args.sample_scenes is not None and args.sample_scenes < 1:
        parser.error('--sample_scenes must be positive')
    if args.frame_budgets is not None and min(args.frame_budgets) < 1:
        parser.error('--frame_budgets must be positive')
    if args.episode_json is None and not (args.db_path and args.episode_id):
        parser.error('Provide --episode_json (nav_data root) or both --db_path and --episode_id')
    try:
        cfg = load_generation_config(args.config)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f'invalid --config: {exc}')
    cfg = cfg.with_overrides(
        max_per_construct=args.max_per_construct,
        swm_min_delay=args.swm_min_delay,
        swm_max_delay=args.swm_max_delay,
        su_min_delay=args.su_min_delay,
        su_max_delay=args.su_max_delay,
        visibility_model_path=args.visibility_model_path,
        frame_budgets=args.frame_budgets,
    )
    args._generation_cfg = cfg
    args._plan_cap = cfg.budget.candidate_pool
    try:
        validate_delay_window(
            'SWM',
            cfg.spatial_working_memory.min_delay,
            cfg.spatial_working_memory.max_delay,
        )
        validate_delay_window(
            'spatial_updating',
            cfg.spatial_updating.min_delay,
            cfg.spatial_updating.max_delay,
        )
    except ValueError as exc:
        parser.error(str(exc))

    constructs = [c.strip() for c in args.constructs.split(',') if c.strip()]
    styles = tuple(s.strip() for s in args.styles.split(',') if s.strip())
    reset_straddle_drop_counts()

    if args.episode_json is None:
        episode = load_episode(db_path=args.db_path, episode_id=args.episode_id)
        scene_name = scene_id_of(episode)
        items = _generate_one(
            args,
            episode,
            constructs,
            styles,
            marked_root=args.output_path / scene_name / 'marked',
        )
        balanced = _balance_generated(
            [(scene_name, items)],
            cfg,
        )
        for scene_name, items in balanced:
            path = write_items(items, items_output_file(args.output_path, scene_name))
            _report(scene_name, items, path)
        _report_straddle_drops()
        return

    args._run_key = _run_key(args, cfg, constructs, styles)
    try:
        sources = _scene_sources(args.episode_json)
    except ValueError as exc:
        parser.error(str(exc))
    if args.sample_scenes is not None:
        n_all = len(sources)
        sources = _sample_sources(sources, args.sample_scenes, args.sample_seed)
        args.output_path.mkdir(parents=True, exist_ok=True)
        (args.output_path / 'sample_scenes.json').write_text(json.dumps({
            'sample_scenes': args.sample_scenes,
            'sample_seed': args.sample_seed,
            'n_available': n_all,
            'episode_json': [str(p) for p in args.episode_json],
            'scenes': {scene_id_from_nav_json(p): str(p) for p in sources},
        }, indent=2))
        print(f'Sampled {len(sources)} of {n_all} scene(s) (seed {args.sample_seed})', flush=True)
    failures = []
    gathered: list[tuple[str, list[dict]]] = []
    drops: Counter = Counter()
    jobs = [(args, source, constructs, styles) for source in sources]
    for n_done, (source, result, exc) in enumerate(
        _iter_scene_results(jobs, args.workers), start=1
    ):
        if exc is not None:
            print(f'Failed {source}: {exc}', flush=True)
            failures.append((source, exc))
        else:
            scene_name, items, scene_drops, reused = result
            gathered.append((scene_name, items))
            drops.update(scene_drops)
            state = 'reused checkpoint' if reused else 'generated'
            print(f'[{n_done}/{len(jobs)}] {scene_name}: {state}', flush=True)
        if n_done % args.batch_size == 0 and n_done < len(jobs):
            for scene_name, items in _balance_generated(gathered, cfg):
                write_items(items, items_output_file(args.output_path, scene_name))
            print(
                f'Batch written: {len(gathered)} scene(s) so far (provisional until the end)',
                flush=True,
            )
    built = []
    for scene_name, items in _balance_generated(gathered, cfg):
        path = write_items(items, items_output_file(args.output_path, scene_name))
        _report(scene_name, items, path)
        built.append(scene_name)
    print(f'Built items for {len(built)} scene(s): {", ".join(built) or "(none)"}')
    _report_straddle_drops(dict(drops))
    if failures:
        raise SystemExit(
            f'{len(failures)} scene(s) failed under '
            f'{", ".join(str(p) for p in args.episode_json)}'
        )


if __name__ == '__main__':
    main()
