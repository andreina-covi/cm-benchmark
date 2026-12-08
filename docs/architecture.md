# Architecture: from a collector folder to benchmark items

This document is for a reader who has not seen the code. It follows the data
from the files the SPOC collector writes to the multiple-choice and
action-sequence items that are evaluated. How to *run* each step is in
[`generation.md`](generation.md); what each construct *means* is in
[`configs/taxonomy.yaml`](../configs/taxonomy.yaml); every number that changes
which items are produced is in [`configs/generation.yaml`](../configs/generation.yaml)
and is explained in [`parameters_report.md`](parameters_report.md).

## The pipeline in one picture

```text
SPOC collection folder  (<timestamp>/images + annotations/*.csv|json)
        │
        │  generator/ai2thor_nav_generator.py   [CODE]   "episode GT"
        ▼
episode GT  (SQLite EpisodeStore, optional nav_data/<scene>/nav_<scene>.json)
        │
        │  generation/generate_items.py → pipeline.py
        │      planner.py      decide WHICH fact to ask and its answer   [CODE]
        │      templates.py    turn the fact into question + options     [CODE]
        │      paraphrase.py   optional rewording of the question only   [AGENT, off]
        ▼
items  (items/<scene>/items_<scene>.json)       ─── FREEZE ───►  evaluation/
```

Nothing after episode GT reads the CSVs again, and nothing in generation
calls a language model to decide an answer. Every answer is recomputed from
episode GT fields and the item records which fields in `answer_source`.

## Stage 1 — episode GT (`src/cm_benchmark/generator/`)

**`episode_paths.py`** finds the files of one episode. A collection folder
holds `navigation-<scene>.csv` and `objects-<scene>.csv` (required) plus
optional logs: object state, placement candidates, displacement events and
candidates (older collections), passage state, region trajectory, world
layout, nav graph and `episode_meta`. It also
says which object types are structural (Wall, Floor, Ceiling, Room); those
never become question targets.

**`nav_sequence_generator.py`** is the generic episode builder. For each
timestep it asks the subclass for the objects in view, keeps a memory of every
object seen so far, and writes one *step* with: the agent pose, the image
path, `visible_objects` (in view now), `non_visible_objects` (seen before, not
in view now), and edges from the agent to each object (distance bucket and a
coarse direction). It also writes the full `agent_trajectory` and
`agent_actions`. `parse_args` defines the generator CLI.

**`ai2thor_nav_generator.py`** is the AI2-THOR / SPOC subclass. It reads the
CSVs, applies the *collection-time visibility filter* (DecisionTree bundle if
`--visibility_model_path` is given, otherwise static pixel floors) so tiny
detections never enter `visible_objects`, and stores per object: world pose,
the catalog axis-aligned bounding-box (AABB) centre (`bbox_center`), the 2D
pixel box, and visibility metrics (box area, shortest side, visible pixels,
angular width). Displaced objects use the live pose from the object-state log
instead of the catalog pose. The catalog also carries the THOR properties
`pickupable`, `moveable` and `mass` when the collector exported them, and each
placement candidate carries `obj_kind` (`pickupable` or `moveable`). It then attaches the displacement events,
successful `placement_candidates` (failed trials and receptacle rows whose
`parent_receptacle` is not the `anchor_id` are dropped at CSV read),
world layout, nav graph and camera size. JSON is written with
`--export_json`. SQLite is written only with `--export_db`.

**`visibility_filters.py`** holds both visibility filters: the static
thresholds (`DEFAULT_QUESTION_VISIBILITY_THRESHOLDS`) and the DecisionTree
bundle (`VisibilityFilterModel`), which labels a detection *distinguible*,
*ambiguo* or *no_distinguible* from its predicted probability. Only
*distinguible* detections pass. The same module re-applies the filter at item
time (`apply_question_visibility_to_episode`) and attaches the model to the
episode so later gates use the same decision.

**`utils/spatial_transformer.py`, `utils/spatial_relations.py`** are the
geometry primitives: world → agent-local coordinates, projection into the
image, and the distance / direction words used on episode edges.

**`storage/episode_store.py`** is the SQLite system of record (`EpisodeStore`).

## Stage 2 — items (`src/cm_benchmark/generation/`)

**`generate_items.py`** is the CLI. It loads every `nav_<scene>.json` under
`--episode_json` (or one episode from SQLite), calls the pipeline once per
scene and writes `items_<scene>.json`.

**`pipeline.py`** runs one episode: `plan_episode` → `build_items_from_facts`
→ optional `paraphrase_question`, and returns item dicts.

**`planner.py`** is where items are *decided*. It re-applies the visibility
filter, then runs one `plan_<construct>` function per construct. Each planner
walks the episode, applies that construct's gates, and returns `PlannedFact`
objects: the query step, the encoding step, the queried object, the locked
answer label, its `answer_source`, the frames to show, the option pool, and
the failure mode behind each distractor (`distractor_seeds`). When no
candidate survives, the planner returns one `unsupported` fact with the reason
(often with per-gate reject counts). Shared helpers answer four questions:
*is this object clearly visible here?* (`_distinguishable_encoding_sighting`),
*what do we call it?* (`_referring_display_name`, which adds a disambiguating
phrase when another object of the same type is in view), *where is it from
the agent?* (`_ego_label_at`), and *did the agent really move?*
(`_has_real_move_between`, `_net_pose_changed_between`).

**`constructs.py`** holds the vocabulary and the label rules: the four
egocentric options and their opposite / orthogonal / mirrored partners, the
question templates per construct, the bearing → label rule
(`angle_to_ego_label`) and its boundary checks (`bbox_edges_cross_sector` /
AABB corners / `angular_span_crosses_sector` fallback),
the perspective-taking rule (`imagined_perspective_label`), the pixel-size
visibility gates (`fov_metrics_ok`, `bbox_not_border_scrape`), the object
naming rule (`object_type_from_id`: `naming.rename` maps rare exported types to
everyday names, e.g. `Ashcan` → Trash Can, else the type is word-split;
`never_named` blocks `___` sub-parts and `naming.unnamed` vague types at every
naming gate), and a thin referring-phrase wrapper
(`resolve_referring_disambiguator`). Whole-item duplicate detection,
AABB proximity, numbered marks, and the 2D bbox check live in
`disambiguation.py`. Landmark-relative directions are never used.

**`geometry.py`** turns an agent pose plus a world point into an ego label
(`ego_label_from_world_pose`). It uses the agent yaw only, so the camera's
downward pitch never changes a left/right answer, and refuses a label when the
object's visible extent straddles a sector edge (2D bbox edges when in view,
eight AABB corners when hidden).

**`nav_graph.py`** is the class-4 graph toolbox: build the navigability graph
from the exported nav graph, snap the trajectory and landmarks to nodes, derive
walked (`traversed_edges`) and seen (`viewed_edges`) edge sets, replay a
continuous xz + heading walk (`simulate_nav_action_sequence`,
`continuous_bfs_actions` — breadth-first on a per-scene cKDTree), and score a model's action sequence
(`score_route_action_sequence`, `score_survey_action_sequence`).

**`templates.py`** turns a fact into items. It fills the construct template
(`_core_question`), optionally prefixes a verbose scene description that must
not leak the answer and names only objects visible in the shown frames, never
the queried object again (`build_verbose_preamble`), shuffles the options
with `options.shuffle_seed` (one permutation per item) and records why each
wrong option is there (`_shuffle_options`), and copies frame poses / actions /
displacement events
onto the item. One item is written per question style (concise, verbose); the
pair shares the answer and points at each other with `paired_item_id`.

**`schema.py`** defines the item (`CandidateItem`), the construct → class map
and the default frame of reference. Verification fields (`blind_llm_correct`,
`caption_llm_correct`, `vision_necessary`) start null; later pipeline stages
fill them.

**`episode_io.py`** loads episodes and lists / writes the per-scene JSON files.
**`slide_copy.py`** draws review slides (marker overlays, action glyphs); it does
not affect items. **`paraphrase.py`** is an opt-in hook that may reword the
question but never the answer (a no-op without a provider).

## Stage 3 — evaluation (`src/cm_benchmark/evaluation/`)

`protocol.py` holds the one system instruction shared by every model (it
states the class-4 action vocabulary once) and wraps an item for a model.
MCQ items, class 4 included, are scored by exact option match (`score_mcq`).
`route_mc_metrics` reports class-4 accuracy with 95% Wilson intervals, chance,
invalid replies, accuracy by route length, question style and naming (fully
vs partly named routes), distractor-tag choice rates and the text-only
consensus shortcut. The free-action diagnostic subset is scored through the
same simulator the generator used (`score_route_knowledge`,
`score_survey_based_route_planning`) and summarised by
`free_action_descriptives`.

## Each construct, in call order

All planners are called from `plan_episode` in the order of `--constructs`.
"Named" below always means `_referring_display_name` (or the ID variant),
then a whole-item re-resolve across every shown frame
(`resolve_named_objects`): unique type, else proximity to a unique
co-visible landmark, else a numbered mark. Landmark-relative
directions are never used.

### egocentric_encoding (class 1) — "Where is the X relative to you right now?" / "Where was the X relative to you in frame 1 (k frames before the last frame)?"

`plan_egocentric_encoding` runs two conditions, each capped at `max_per_construct`
and stored as `context.condition`; the global balancer also caps them
separately (units keyed by construct and condition), so neither crowds out the
other. Every item stores `n_frames_shown`, so accuracy can be reported against
sequence length.

Condition `single_frame` (`_plan_ee_single_frame`), one frame:

1. walks steps in order; for each visible object:
2. `_distinguishable_encoding_sighting` — visibility model or QUERY pixel floors, not a border scrape, has an ego edge;
3. `find_ego_edge`;
4. `_ego_label_at` → `ego_label_from_world_pose` with the 20° FOV wedge (`AHEAD_HALF_WIDTH_FOV`) at the AABB centre; refused when the 2D bbox edges straddle a sector;
5. `_referring_disambiguator` → `resolve_referring_disambiguator`;
6. `_ego_pool_with_diagnostics` — answer + opposite + orthogonal, padded to four;
7. stops after `max_per_construct` facts (first ones in walk order).

Condition `in_sequence` (`_plan_ee_in_sequence`, template mode `recall_relation`),
the former spatial-working-memory relation variant with its rules unchanged.
Every frame from frame i to the last is shown, but the answer can be read from
frame i alone, so it measures encoding, not memory:

1. walks query steps; candidates are `non_visible_objects` that were never displaced;
2. `_last_distinguishable_sighting` picks the encoding step (latest clear sighting, not the last weak scrape);
3. `_delay_is_allowed` (`spatial_working_memory.min_delay` / `max_delay`, CLI `--swm_min_delay` / `--swm_max_delay`), with max delay capped at `max_frame_span_steps()` = `(max(frames.budgets) - 1) * frames.max_gap_steps` (a longer span fits no budget). Step 2 searches backwards only that far;
4. `_has_real_move_between` — the delay must contain a floor-plane move;
5. `_ego_label_at` at the encoding pose (20° wedge);
6. a "current view" distractor: the label of another object visible now;
7. `_ego_pool_with_diagnostics`, then `_referring_disambiguator` at the encoding step;
8. frames = `_images_between(encode, query)` — every FOV frame from the sighting through the query, in time order, including turns in place. `_fits_whole` skips a span whose non-repeated frames exceed the largest budget; frames are never sampled (`_CONTIGUOUS_SEQUENCE` or `condition == in_sequence`), and frames repeating the previous pose are dropped (`_drop_repeated_poses`).

### allocentric_encoding (class 1)

`plan_allocentric_encoding` always returns `unsupported`: the data has no
trusted object facing, so object-to-object frames would be invented.

### spatial_working_memory (class 2) — "Across frames i to n, how many different Xs have you seen?" / "Compared with frame i, which way are you facing in the last frame (frame n)?"

Spatial working memory here means integration across frames, not retention
over a delay. Every frame is given to the model at once, so an item tests
memory only if no single frame holds the answer. The old relation variant
("where was X in frame i?") can be read from frame i, so it moved to egocentric
encoding (`in_sequence`). A count needs integration only if one object is seen
in several frames; a heading change needs several turns added up.
`plan_spatial_working_memory` reserves `max(1, max_items // count_divisor)`
slots for counts and fills the rest with heading changes; heading change is the
main template, count a small secondary one (on Round 2, 82% of count items
answer 2, so scores are reported next to the always-majority baseline,
`evaluation.score.swm_metrics`, and count is model-only: never sampled for
human review, `review.model_only_templates`). Both show every
non-repeated frame of the window (`_swm_shown_steps`, at most the largest
`frames.budgets`, never sampled).

Count mode (after VSI-Bench object counting, extended with re-identification):

1. for each step, `_count_category_seen` counts distinct, distinguishable instances per category; categories with ≥ `count_min_instances` instances are candidates, encoded at `_first_step_with_category`;
2. `_count_category_on_screen` counts every same-name instance with any pixels on the shown frames (`present_objects`, before any visibility filter); the item is dropped unless both counts agree, so the answer never depends on a threshold the viewer cannot see;
3. `_count_sighting_runs` — per counted instance, the runs of clear sightings over the shown frames; a run starts at the first frame or after a frame with no pixels of it at all (a few pixels neither start nor end a run). At least `count_min_reseen_instances` instances must have two or more runs (it left view and came back); stored as `n_reseen_instances`;
4. `_count_options` — distractors `double_counted` (the sum of runs: every return counted as a new object, stored as `double_counted`, skipped if it equals the answer), then `off_by_one_count` (n − 1, n + 1), then `off_by_two_count` (n + 2). Every distractor has one tag.

Heading-change mode (`_plan_heading_change`, inspired by OST-Bench "Agent State",
which asks a two-way clockwise / counterclockwise question; here four labels):

1. every pair of FOV frames i < n within the SWM delay window whose non-repeated frames fit the largest budget (`_fits_whole`);
2. `heading_turn_events` over every step from i to n (glance and done-override steps included): each step's rotation is its wrapped yaw change (right positive); rotations less than `class4.mc.turn_merge_m` of travel apart are one cluster, as for route items; a cluster whose net turn is at least `heading_event_min_deg` (55°) is a turn event, so a 45° correction or a glance that returns to net 0 is not. At least `heading_min_turn_events` (2) events are required, so one visible turn never answers the item;
2b. frames i and n share no clearly seen object (`visible_objects`): with the same view in both, a model could answer "same way" by matching the two images without adding up turns. Stored: `displacement_m` (straight-line distance between the poses of frames i and n);
3. gold = net yaw change from frame i to frame n, wrapped to (−180°, 180°] (corrections and glances included), labelled by `heading_label`: same 0°, right +90°, left −90°, around 180°, each within `directions.near_cardinal_max_deg` (±20°); anything outside the cones (45°, 135°) is rejected;
4. `heading_distractors`, one tag each: `partial_sum` (net heading just before the last event starts: later turns forgotten), `mirrored` (left/right flipped), `last_turn_only` (the last event alone), then `remaining_label` for any free slot. All four answers are always offered (`HEADING_OPTIONS`);
5. per last frame n, the shortest span per (answer label, turn-event group 2 / 3 / 4+) is a candidate, so longer spans are kept beside the minimal one without a quota; candidates are drawn round-robin over those groups, rarest group first, each frame used at most once as i and once as n, up to `heading_max_per_house` items per house (15 in `generation.yaml`, inert under its `max_per_scene` 2; null in `generation_max.yaml`; `configs/ablations/heading_cap.yaml` = no caps plus this one);
6. stored: `net_yaw_deg`, `total_rotation_deg` (sum of |rotations|), `n_turn_events`, `turn_events_deg`, `displacement_m`, `n_frames_shown`. `swm_metrics` reports accuracy by turn-event group and by `total_rotation_deg` group. The question names the two frames only (invariant 4).

### invisible_displacement (class 2) — "While the X was out of your view, someone moved it onto the Y. Where is the X relative to you in the last frame (frame n)?"

`plan_invisible_displacement` uses the episode's `placement_candidates` when it
has any (`_plan_id_from_placements`), and the older `displacement_events`
otherwise (`_plan_id_from_events`).

**Placement path.** The collector trial-places each movable object and puts it
back, so nothing moves during the walk: the move is hypothetical and the item
asks where the object would be. Movable objects are every pickupable and light
`moveable` objects such as chairs, plants and lamps (`obj_kind`). During the
walk the collector also glances at those objects when they are close but out
of view, which gives the clear sighting the encode needs. Glance frames are
ordinary steps here. The gates, in the order `id_placement_funnel` counts them:

1. `successful_candidates`: `_successful_placements` keeps the successful rows. A row with `anchor_kind == 'floor'` becomes a floor destination (`anchor_id` `'Floor'`, the landmark kept in `floor_landmark_id`), because the object lies beside that landmark, not on it;
2. `encode_hidden_query_window`: `_id_encode_step` needs a distinguishable sighting of the object, and `_id_earliest_query_window` needs a later step within `invisible_displacement.max_delay` where the object, its old position and the destination stay out of view. "Out of view" means no mask pixel at all in any exported detection (`present_objects`), not only below the question-visibility filter: a chair whose top still shows at the bottom edge is in view. Every distinguishable sighting is tried as the encode, latest first;
3. `displaced_object_nameable`: `_id_displaced_object_name` names the object at the encode step;
4. `min_displacement`: the destination is at least `invisible_displacement.min_displacement_m` from the old position;
5. `dest_not_current_receptacle`: the destination is not the receptacle the object is already on;
6. `receptacle_parent_eq_anchor`: after a receptacle place, that receptacle is the object's parent;
7. `dest_outside_frustum`: the destination point is outside the camera view from the move through the query;
8. `anchor_nameable`: the destination can be named from the shown frames (`_id_shown_frames`, `_anchor_in_frames`). A floor destination is named by the nearest clearly seen landmark within the trial radius ("the floor near the Sofa"). `_id_landmark_far_from_object` then requires that landmark to be at least `invisible_displacement.min_landmark_gap_m` (AABB gap, XZ) from the object's old box, so the question never says "onto the Countertop" or "the floor near the Countertop" for an object that was already on that countertop;
9. `swap_partner_ok`: `_placement_swap_decision`. When another object already occupies the destination point, the item is a swap if that partner is pickupable and has a clear sighting. If the partner fails, a receptacle or floor placement stays a plain move and any other placement is dropped;
10. `label_changes_with_move` (`invisible_displacement.require_label_change`): `_id_label_changes_with_move` labels the object's box at its old position and at the destination from the query pose, each clear of `directions.label_margin_deg`, and requires the two labels to differ. Otherwise answering with where the object was (the A-not-B error) would also be right, and 0.5 m seen from 4 m away (about 7°) rarely changes the label. The old location is then always an option, tagged `original_location` in `distractor_rationale`; `evaluation/score.py` `distractor_choice_rates` reports how often wrong answers pick it (the perseveration rate) against chance. The event path applies the same check inside `_try_ego_direction_fact`;
11. `diagnostic_options`: `_try_ego_direction_fact` needs the answer plus at least `invisible_displacement.min_diagnostic_labels` distinct bearings among the object's other candidates (`_specs_from_placement`).
12. inside `_try_ego_direction_fact`: the object's new centre must be within `directions.near_cardinal_max_deg` of an axis at the query pose (`near_cardinal`, as in perspective taking and spatial updating), and, unless the item is a swap, the landmark named in "onto / near the Y" (`floor_anchor_id`, else the receptacle) must get the same clear label as the answer over its whole floor box (`_landmark_ego_label`, `invisible_displacement.anchor_same_sector`), so the answer follows from Y.
13. `rotation_since_last_seen` (`_total_turn_deg`): the agent's total turning, left and right both counted, from the last clear sighting of the cue the viewer must track (the named landmark, or the swap partner; the object's encode when neither is seen) to the query. It is stored, not capped: `evaluation/score.py` `rotation_metrics` and `analyze_review.py` report accuracy in <180 / 180–360 / >360° groups. Spatial updating stores the same field from the encode step.

**Event path (older collections).**

1. `_plan_id_from_events` iterates `displacement_events` with `hidden_during`;
2. `_last_distinguishable_sighting` with the soft `ID_ENCODE_FOV_*` floors (props are small);
3. `_id_displaced_object_name` → `_display_name_parts` names the object at that step;
4. `_candidates_for_event` + `_option_specs_for_event` — the true destination, the original location, a nearby receptacle and a salient decoy (from the collector's teleport trials);
5. `_pick_best_id_query_step` — among steps where the object stays hidden (`_hidden_query_candidates`), the one whose options give the most distinct bearings;
6. `_object_hidden_through`, `_has_real_move_between`;
7. swap events: the partner must also be distinguishable before and hidden after (`_partner_event`, `_object_distinguishable_in_frames`);
   direct moves: the destination must be named — `_landmark_display_in_frames`, or for floor destinations `_nearest_floor_anchor` + `humanize_receptacle` ("the floor near the Sofa"). A placement row with `anchor_kind == 'floor'` is a floor destination even when its `anchor_id` is the nearby landmark (`_successful_placements`): the object lies beside that landmark, not on it;
8. `_try_ego_direction_fact` → `_ego_pool_from_specs` (45° wedge at the query pose) + `_pad_id_ego_options`.
   Shown frames run from the earlier of the object encode and the latest
   pre-query sighting where the destination passes the question-visibility
   floors through the query, in time order. A partial sliver does not count.
   No clear sighting drops the item. Frames repeating the previous pose are
   dropped (`_drop_repeated_poses`; encode and query kept). ``k`` stays query minus encode.

### spatial_updating (class 3) — "The X is in view in frame 1. Where is it relative to you in the last frame (frame n)?"

1. `plan_spatial_updating` walks query steps over non-displaced `non_visible_objects`;
2. `_last_distinguishable_sighting`, `_delay_is_allowed` (`--su_*_delay`);
3. `_net_pose_changed_between` — position > 0.1 m or heading > 5°;
4. `_object_static_between` — the object did not move;
5. the object must not be visible at the query step: no mask pixel in any exported detection (`present_objects`), not only below the question-visibility filter;
6. `ego_label_from_world_pose` at the query pose with the 45° wedge (full circle); the object's centre bearing must be within `directions.near_cardinal_max_deg` of an axis (`near_cardinal`, same rule as perspective taking), stored as `axis_offset_deg`;
7. the pre-move bearing (`_ego_label_at` at encode, 20° wedge) becomes the "non-updating" distractor;
8. `_referring_disambiguator` at the encoding step; repeated (object, encode, answer) triples are dropped;
9. frames = `_images_between(encode, query)` — every FOV frame in that window, in time order. A turn in place is kept, because the question counts that step. As for SWM: `_fits_whole`, never sampled, repeated poses dropped.

Pointing back to the start (`_plan_homing`, template mode `homing`) — "Where is the spot where you stood in frame i, relative to you in the last frame (frame n)?" No object marks the spot, so the answer needs path integration over every shown frame:

1. for each last frame n, earlier FOV frames i in reverse (`_fits_whole`, `--su_*_delay`);
2. the span needs `spatial_working_memory.heading_min_turn_events` turn events (`heading_turn_events`, as for heading change), so a straight walk back is never enough;
3. the frame-i position is at least `spatial_updating.homing_min_displacement_m` from the frame-n position (`displacement_m`);
4. gold = `ego_label_from_world_pose` of the frame-i position from the frame-n pose; its bearing must be near-cardinal (`near_cardinal`) and clear of the label margin; stored `axis_offset_deg`;
5. frames i and n share no clearly seen object (the answer cannot come from matching the two views);
6. distractors: `rotation_ignored` (the same spot with the frame-i heading, as if no turn happened), `mirrored` (left↔right), `straight_back` ("behind you");
7. per last frame, the shortest span per (answer, difficulty tier) is a candidate; candidates are drawn round-robin over those groups, rarest first, each frame used once as i and once as n. `rotation_since_last_seen` = total turning over the span, so the usual spatial-updating tier applies.

### perspective_taking (class 3) — "Imagine standing next to A, facing B. Where is C?"

1. `select_landmark_candidates` (category-unique, `top_n_per_region=4`, `max_total=18`) ← `_distinguishable_landmark_candidates` (salience ranking); A must also be a floor-standing landmark (`_salient_floor_landmark_ids`, SPOC `salient_landmarks`);
2. frames: with `perspective_taking.multi_frame` false, `_co_visible_distinguishable_step` keeps a triple only when A, B, and C are distinguishable with mask pixels in one frame. With it true, `_pt_best_window` finds a window of at most `perspective_taking.max_window_frames` consecutive FOV frames holding one such sighting of each, preferring one with a frame where two of A/B/C are seen together (`abc_pair_together`), then the fewest frames, then the latest; a triple with no such window is dropped. Every FOV frame of the window is shown, minus frames repeating the previous pose (the A/B/C sightings are kept; it must fit the largest `frames.budgets`, and `_pt_frames_continuous` requires consecutive frames to differ by at most `continuity_max_turn_deg` / `continuity_max_move_m`, i.e. one SPOC step), and `abc_co_visible` / `abc_window_steps` record which kind the item is. Disparity uses the last frame's heading;
3. `_referring_display_name` for A, B, C on that frame;
4. `imagined_perspective_label` — signed A→B vs A→C angle → the four 90° sectors of spatial updating (ahead within ±`directions.ahead_half_width_full_deg`, left / right to ±`pt_back_deg`, behind beyond), refused within `pt_boundary_margin_deg` of any edge; the triple is dropped when A and C are closer than `perspective_taking.min_dist_a_c_m` (centres, XZ) or when the centre angle is more than `directions.near_cardinal_max_deg` from ahead / left / right / behind (`near_cardinal`), so a C about 30° off an axis, read as "ahead and to the left", is never asked;
4a. `_pt_objects_entangled` — drop the triple if two of A/B/C are parts of one combined asset (4-part id, same first three parts, e.g. `television|7|1|0` TV stand and `television|7|1|1` television) or one rests on another (`object_catalog[..].receptacle_object_ids`);
4a'. `_pt_pairs_well_spaced` — every pair of A, B, C must be `perspective_taking.min_pair_gap_m`..`max_pair_gap_m` apart (AABB gap, XZ; centre distance when a box is missing), so "standing at A, facing B" never uses two nearly touching objects;
4b. `_pt_label_stable` — drop it if the label flips at any combination of A's stand points (`_a_standpoints`: A's centre plus the `footprint_grid`² grid of its box grown by `a_standoff_m`, kept only on the half facing B — "next to A, facing B"), B's box (a long B swings the heading) and C's box; a point inside the boundary margin also drops it when `perspective_taking.stand_point_margin_rejects` is true (ignored when false). `dist_a_c_m`, `a_footprint_m` and `axis_offset_deg` are stored per item;
5. distractors: the camera-frame label of C, the mirrored left/right, and the answer under the reversed facing (B behind A). All four labels are offered (`PT_DIRECTION_OPTIONS`), so a distractor that equals the answer is replaced by the next unused label.
5a. image shortcut: `_pt_image_heuristic` answers "right" if C's mark is right of A's in the shown frame, else "left"; stored as `image_heuristic_label` / `image_heuristic_agrees` (with `dist_a_c_m`) so accuracy can be split by whether the shortcut works;
6. angular disparity = angle between the imagined heading (A→B) and the camera heading in the shown frame (`perspective_shift_magnitude`, 0–180°); `_pt_disparity_bin` maps it to a bin over `perspective_taking.disparity_bin_edges_deg` (45° bins), stored as `disparity_bin` and as the item's `difficulty`. The pair gap is a well-definedness check, not a difficulty variable;
7. every valid triple is collected, then `_pt_spread` draws `max_items` round-robin over (answer label, disparity bin, image shortcut agrees), emptiest group first and the control bin 0 last (inside a group, items with `abc_pair_together` first), with no object used as A more than `max_uses_as_a` times and the same A with B and C swapped taken once, so "behind" and high-disparity triples are kept on purpose;
8. whole set (`generate_items._trim_control_share`): bin-0 items (imagined heading within 45° of the camera's) are the control and are capped at `perspective_taking.max_control_share`; headline perspective-taking accuracy is reported on the other bins.

### route_knowledge (class 4, multiple choice) — "Start at your position in frame 1, facing as in frame 1. The end point is your position in frame n. Which route retraces the walk you took?"

Options are whole landmark-and-turn routes, e.g. "Walk ahead, turn sharply left, walk to the Buffet marked with the number 2, turn right, walk to the end point".

1. `_walk_turn_boundaries` — the recorded walk (complete glances dropped), runs of turns summed, turns within `class4.mc.turn_merge_m` of travel merged, labelled exactly by `route_mc.turn_label` (`class4.mc.turn_labels_deg`: net 45° is a correction, 90° turn left/right, 135° turn sharply left/right, 180° turn around);
2. `_plan_route_stretches` — for every run of `min_turns`–`max_turns` consecutive labelled turns, the stretch runs from after the previous turn to before the next one. No landmark-pair gates (length, detour, floor-standing endpoints);
3. frames — the frame before and after each labelled turn stay; the rest is thinned to `frames.max_gap_steps`, one list per `frames.budgets`; the first and last legs are halved until a budget fits. A route depends on its turns and landmarks, not on continuous motion, so unlike spatial updating not every frame is shown;
4. the recorded actions from the start pose (glances dropped, turn runs collapsed) are replayed and must end within `goal_success_m` of the end pose;
5. `_class4_route_mc` — recomputes the turns on that replay; each labelled turn is named by the nearest clearly seen object that never moves (catalog `pickupable` and `moveable` both false; no sub-parts, never-named types or doors) within `class4.mc.turn_landmark_max_m`, not confusable with another named turn; otherwise the leg is "walk ahead". At least one turn must be named. Frame variants where a named landmark is not clearly visible are dropped;
6. options — `route_mc.route_distractors`, a 2×2 design {correct, X, Y, X+Y}: X a mirrored turn (left↔right, "sharply" kept), Y a landmark swap (or a second mirrored turn), at different steps; X+Y is tagged with both. Every option is the same distance from the others, so the "most typical option" shortcut is at chance; `consensus_heuristic_agrees` stores whether it would be right;
7. naming — turn landmarks join the whole-item naming pass (proximity phrase or numbered mark for duplicates), and `_rename_route_options` rebuilds the option texts with the final names;
8. stored: `route_steps`, `named_turns` / `total_turns`, `n_route_steps`, the replayed `action_sequence`.
9. return route (template mode `return_route`, "Start at your position in frame n, facing as in frame n. The end point is your position in frame 1. Which route takes you from the start back to the end point?"): the same stretch and frames, walked back. `_class4_route_mc(reverse=True)` keeps the turn landmarks, reverses their order and mirrors every turn (a right turn forward is a left turn back); the first turn is `_return_start_turn`, from the end heading onto the last leg reversed (180° minus any turns after the last move), and must have an exact label. Options use the same 2×2 design. `route_mc_metrics` reports both under `by_template_mode`.

Free-action diagnostic subset (`diagnostic_subset: free_action`, template mode `action_sequence`): the landmark-pair walk below, answered as an action sequence and scored by continuous replay (success, SPL, SDTW). Report it descriptively only (`evaluation.score.free_action_descriptives`).

1. `_load_nav_graph_or_none` → `build_nav_graph`;
2. `_episode_traversed_subgraph` — snap the trajectory, keep walked edges;
3. `select_landmark_candidates(unique_category=False, floor_standing=True)` and `_build_landmark_node_map` snapping each landmark to a *visited* node within `ROUTE_LANDMARK_SNAP_M`;
4. `_scene_class4_floors` — detour-ratio floor over walked landmark pairs;
5. per pair in walk order: `_class4_pair_reject_reason` (2–30 m geodesic, detour ratio), names, no confusable endpoints, a walked path, hop count, real move;
6. recorded `agent_actions` between the sightings (complete glances dropped, turn runs collapsed), replayed; must end within 1.0 m of the goal sighting;
7. turn band `[ROUTE_MIN_TURN_COUNT, ROUTE_MAX_TURN_COUNT]`;
8. frames via `_class4_frame_variants` (sightings and rotation neighbours locked, `frames.max_gap_steps`);
9. ranked by (turns, geodesic, hops), hardest first.

### survey_based_route_planning (class 4) — "Start at your position in frame i … You never walked this way. Using what you have seen of the layout, which route leads from the start to the end point?" over a never-walked path

1. graph and walked subgraph as above; floor-standing landmarks snapped to any navigable node within `ROUTE_LANDMARK_SNAP_M`;
2. `calibrate_view_radius_m` + `viewed_edges_from_trajectory` — edges near the trajectory count as "seen";
3. per pair: no path on walked edges (`path_exists`), a path on viewed edges, `_class4_pair_reject_reason` with the survey ratio cap, names for both endpoints;
4. reference = one `continuous_bfs_to_goals` flood per source pose (quantised visited cells, action-count order) on viewed nodes, only after the geodesic gate;
5. `_agent_near_landmark` — the agent must be ≥ 1 m from the source at its sighting frame; the reference must contain at least `class4.survey.min_turns` real turns;
6. frames (`_class4_frame_variants`, once per budget): lock source/goal sightings, frames covering the unwalked planned-path edges, and rotation neighbors; fill straight segments; enforce `frames.max_gap_steps` (a budget is not offered if required covers/gap unmet). Labels are `frame i of n`;
7. scoring: success (headline) and SPL; no answer-level validity gate (validity remains a diagnostic);
8. ranked hardest-first like route;
9. each pair gives a free-action item (`diagnostic_subset: free_action`) and, when `_class4_route_mc` passes on the BFS reference, a multiple-choice twin (`_survey_mc_fact`) with the same 2×2 options as route knowledge.

## Where an item's fields come from

| item field | produced by |
| --- | --- |
| `answer`, `answer_source` | the construct planner (locked before wording) |
| `options`, `distractor_rationale` | planner pool + `templates._shuffle_options` |
| `question`, `question_style` | `templates.build_question` |
| `image_paths`, `image_roles` | planner frame selection; `templates.infer_image_roles` |
| `agent_trajectory`, `agent_actions` | `templates._attach_schema_hooks` (frame poses, window actions) |
| `context` | planner `extra` fields used by slides and the class-4 scorer |
| verification fields | null here; set by later pipeline stages |
