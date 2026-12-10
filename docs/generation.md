# Running generation

Operational notes for episode GT, item generation, visibility, and class-4
scoring. Construct *meaning* lives in [`configs/taxonomy.yaml`](../configs/taxonomy.yaml).
Numeric gates live in [`configs/generation.yaml`](../configs/generation.yaml)
(see [`parameters_report.md`](parameters_report.md)). Algorithms live in
`src/cm_benchmark/generation/planner.py` and `nav_graph.py`. Pass `--config`
to `generate_items` or `ai2thor_nav_generator` to point at another file;
`--swm_min_delay` / `--su_min_delay` / `--max_per_construct` / `--frame_budgets`
override that file. `--frame_budgets` replaces `frames.budgets` (image limits;
one frame list per budget for every multi-frame item). Each item records `generation_config` and `generation_config_hash`.

---

## Episode GT

SPOC collection folder:

```text
<timestamp>/
  images/img_<t>.png
  annotations/
    navigation-*.csv, objects-*.csv, object_state-*.csv,
    displacement_events-*.csv, placement_candidates-*.csv,
    passage_state-*.csv, region_trajectory-*.csv
    episode_meta-*.json, world_layout-*.json, nav_graph-*.json
```

`placement_candidates-{scene}*.csv` may also live in a sibling `placement_trials/`
folder. Objects CSV now includes `obj-synset`, `assetId`, `room-id`, `room-type`,
and AABB min/max. Collections from 2026-11 on also have the THOR properties
`pickupable`, `moveable` and `mass` there; they are copied into
`object_catalog` when present. Navigation has `action_success` and per-object
`obj-room` / `obj-room-type` (the object's room at that sighting).
Verbose questions name that object room, not the agent's
`current-room-type`. `episode_meta.fov_stride` (or
`config.fov_stride`) > 1 means only steps with `step % fov_stride == 0` have
object rows; those are the only shown frames and visibility evidence.
`world_layout.regions[].area` is the VSI room-area input. Invisible
displacement prefers successful placement candidates over `displacement_events`.
The nav generator keeps only `success==true` placement rows (if the `success`
column is absent, every row is kept — legacy CSVs). Receptacle dests also
require `parent_receptacle == anchor_id` (missing parent is dropped); floor
dests (`anchor-kind==floor` or Floor/Wall/Ceiling/Room `anchor-id`) skip that
parent check. Failed and rejected rows are not written to episode GT / nav JSON.
A per-scene kept / dropped count prints on stdout during ingest.

Placement trials cover every pickupable and light `moveable` objects (chairs,
plants, lamps, bins). Each kept row carries `obj_kind` (`pickupable` or
`moveable`; null in older CSVs). A row with `anchor-kind` `floor` means the
object lies on the floor beside the landmark in `anchor-id`, not on it; the
planner words it as "the floor near the X". Objaverse assets report a mass of
1.0, so `mass` does not tell how large they are; use the AABB.

During the walk the collector glances at nearby movable objects that are out
of view (a few 45° turns toward the object, then back). Those frames have
`scripted-glance` true in `navigation-*.csv`, and every row has `step-source`
(`policy`, `glance`, or `done_override` for a turn that replaced an early
`done`). Stage 1 stores both on `agent_actions`. Glance frames are ordinary
shown frames; route-knowledge references drop complete glances and collapse
each run of consecutive turns to its net turn, so override spins vanish.

Before a full export, collect 2–3 houses and run
`scripts/check_collection.py --collection DIR --reference-items OLD_ITEMS`. It
fails when a navigation row lacks a pose, action or `step-source`, a row with
mask pixels lacks `in-frame-fraction`, glance rows disagree with
`episode_meta.glances`, timeouts exceed 20% of episodes, or a construct gives
0 items in a scene where the reference had some. It also reports how many
placement anchors and objects the walk saw.

```bash
python -m cm_benchmark.generator.ai2thor_nav_generator \
  --csv_path_folder /path/to/generated/navigation \
  --export_json \
  --output_path     src/cm_benchmark/storage/ai2thor/nav_data
```

`--csv_path_folder` may be one episode (`<timestamp>/` or `annotations/`) or a
root whose children are those episode folders. `scene_id` is read from
filenames such as `navigation-house_007514.csv` (and from `episode_meta` when
that file is present). One `visibility_model_path` applies to every episode.

`--output_path` is a root. One subfolder per scene. SQLite is off unless
you pass `--export_db` (then `--db_path`, default
`src/cm_benchmark/storage/ai2thor/episodes`):

```text
nav_data/house_007514/nav_house_007514.json
episodes/house_007514/episodes.db   # only with --export_db
```

Question generation reads the JSON. `--export_db` writes the same episode
through `EpisodeStore`.

Sparse tracks (`object_state_track`, `region_trajectory`, `passage_state`)
store the first observation plus later change points. At step `t`, take the
latest entry with `step <= t` (`state_at_step` / `series_at_step`).

`distance_label` (how far) and `angle_relation` front/behind (local +Z) are
independent: `beyond` + `front` means ahead of the agent, but far.

---

## Visibility

Q&A drops tiny or barely-shown FOV detections. Defaults (override as needed):
`min_bbox_area=100`, `min_side=8`, `min_visible_pixels=40`. A trained
DecisionTree (`visibility_filter.joblib`) is preferred when labels exist.

Label a scene:

```bash
python -m cm_benchmark.utils.build_labeling_set \
  --nav_csv     /path/to/annotations/navigation-house_XXXXXX.csv \
  --images_dir  /path/to/episode/images \
  --scene_id    house_XXXXXX \
  --output_path src/cm_benchmark/storage/ai2thor/output/labeling
```

Fit across scenes (put `{scene}_calibration_manifest.csv` + `{scene}_labels.json`
in one folder):

```bash
python -m cm_benchmark.utils.fit_thresholds --folder path/to/calibration_scenes
python -m cm_benchmark.utils.fit_thresholds --folder path/to/calibration_scenes --tune
```

Then pass `visibility_model_path=...` into `Ai2ThorNavGenerator`.

Every **named** object (target, landmark, PT A/B/C, receptacle, displaced prop)
must also pass two hard floors in the frame where it is named, with or without
the DecisionTree (`fov_metrics_ok`):

- `visibility.named_min_frame_fraction` (0.01): mask pixels cover at least 1%
  of the frame.
- `visibility.named_min_in_frame_fraction` (0.45): at least 45% of the object's
  unoccluded projected box lies inside the frame (SPOC `in-frame-fraction`).
  The target is 50%; 0.45–0.50 is a tolerance band. A plant with only a few
  leaves at the border fails. Collections without the column skip this check.

Stage 1 keeps every exported detection per step in `present_objects`
(`obj → mask pixels`), before the question-visibility filter. "Hidden" (invisible
displacement, spatial updating) means no mask pixel there, and a same-name
object listed there in a shown frame makes a name confusable, even when it is
too small or dim to be named itself.

---

## Generate items

The input is the nav generator's `--output_path`. One visibility model applies
to every scene. `--output_path` is a root, one subfolder per scene:

```bash
python -m cm_benchmark.generation.generate_items \
  --episode_json src/cm_benchmark/storage/ai2thor/nav_data \
  --output_path  src/cm_benchmark/storage/ai2thor/items \
  --max_per_construct 2
```

```text
items/house_007514/items_house_007514.json
```

After generation, summarize question counts (text, JSON, CSV tables) and plot. The
report also gives, per construct, frames shown and steps spanned (first to last shown
frame) as min/median/max plus frame-count bins; `lengths.csv` has the count for each
(construct, frames, steps):

```bash
python scripts/report_items.py \
  src/cm_benchmark/storage/ai2thor/items \
  -o reports/items_summary.txt \
  --json-out reports/items_summary.json \
  --tables-dir reports/items_tables

python scripts/plot_review_report.py reports/items_summary.json \
  -o reports/items_plots
```

Optional flags:

| Flag | Effect |
|------|--------|
| `--episode_json DIR [DIR ...]` | several nav roots (e.g. one per server export folder) are read as one set; a scene id found in two of them stops the run |
| `--sample_scenes N`, `--sample_seed S` | generate only N scenes drawn with seed S (default 0) from all the paths, for quick iterations; the chosen scenes go to `<output_path>/sample_scenes.json`. Balancing runs over the sample only |
| `--constructs a,b` | generate only these constructs |
| `--config FILE` | partial or full config merged onto `configs/generation.yaml` (e.g. `configs/generation_max.yaml`) |
| `--max_per_construct N` | overrides `budget.max_per_construct` |
| `--frame_budgets 16 24 32` | overrides `frames.budgets` |
| `--swm_min_delay`, `--swm_max_delay` | override the `spatial_working_memory` delays (also the span of egocentric-encoding `in_sequence` items) |
| `--su_min_delay`, `--su_max_delay` | override the `spatial_updating` delays |
| `--styles concise,verbose` | question styles to write (default both) |
| `--workers N` | scenes generated in parallel processes; the output is the same as with 1 |
| `--batch_size N` | provisional item files are written every N scenes (default 25); the final files replace them and do not depend on N |
| `--visibility_model_path FILE` | DecisionTree bundle applied to every scene |
| `--paraphrase` | optional LLM rewording of the question text only; off by default |

Each finished scene is saved, before balancing, to `<output_path>_checkpoints/<scene>.json`. After an interruption, run the same command again: scenes with a valid checkpoint are reused. A checkpoint is ignored when the config, constructs, styles, output path, visibility model, episode JSON or `src/cm_benchmark` code changed, or when its marked frames are gone. Item files are final only after `Built items for N scene(s)` is printed. Do not run two jobs on one `--output_path`.

A single scene database is `--db_path episodes/house_XXXXXX/episodes.db` plus `--episode_id`.

- **concise** / **verbose** share the same answer. Verbose must not leak it.
- Sequence questions name their reference frames by number, matching the `frame i of n` labels: `in frame {enc_frame} ({k} frames before the last frame)` and `in the last frame (frame {last_frame})`. k counts shown frames. No question says “now” about a sequence.
- The verbose preamble adds the queried object's room, and for SWM, ID and in-sequence egocentric encoding the objects visible in the encoding or last shown frame, without relations. It never restates the queried object, repeats the question, or tells the model how to answer.
- Direction MC answers that straddle a sector are dropped (`directions.refuse_straddling_objects`): visible objects use 2D bbox edge angles; hidden objects use the eight AABB corners. Generation prints per-construct straddle drop counts at the end of the run.
- `unsupported` is the correct outcome when a scene cannot prove a construct
  (e.g. a straight one-room walk for route knowledge).
- Names come from the exported `obj-type`, with `naming.rename` replacing rare
  WordNet words (`Placard` → Poster, `Fireplug` → Fire Hydrant). Types in
  `naming.unnamed` (Machine, Container, Toy …) are never named. Two types
  with the same display name count as duplicates.
- Same-type objects are named across **every shown frame** (not only the
  encode step). Unique type → no extra phrase. Else proximity
  (`the Chair close to the Bread`) when the floor-plane AABB gap and the
  2D pixel-bbox gap are obvious, else a numbered badge (white digit on a black
  disc) on the exported mask point (`mark-x` / `mark-y`; `the Chair marked
  with the number 2`). Numbers are a seeded permutation per confusable group.
  A required mark with no point drops the item. Questions never contain
  landmark-relative directions. When marks are used, `image_paths` point
  at copies under `<output_path>/<scene>/marked/<item_id>/` — evaluate
  those frames, not the unmarked originals. `item_id` is stable across
  proximity settings (`sr3d` / `vsi` / `current` / `strict` / `all_marks`).
  VSI’s small-room margin is unused: collector regions have no area, so
  VSI always uses 0.30 m.

Class 4 is multiple choice over whole landmark-and-turn routes (see
`docs/architecture.md`): route knowledge samples stretches of the walk with
2–4 labelled turns, survey keeps its never-walked pairs, and the four options
are a 2×2 of a mirrored turn and a landmark swap. The rest of this section is
about the replay that verifies every class-4 reference and scores the
free-action diagnostic subset (`diagnostic_subset: free_action`, the landmark
pairs answered as an action sequence, reported descriptively). Its action
vocabulary is stated once in
`cm_benchmark.evaluation.protocol.SYSTEM_INSTRUCTION`. Scoring replays
continuous xz + heading (`x += m·sin(h)`, `z += m·cos(h)` from
`episode_meta.motion`); a move whose landing point is farther than a
calibrated radius from every nav-graph node is a no-op. Success is ObjectNav
1.0 m. Route's stored reference is the recorded actions between source and
goal, minus each SPOC glance (`scripted-glance` turns out and back) that lies
wholly inside that span; a glance cut by the source or goal frame keeps its
turns. Survey's is one breadth-first flood per source pose under the same
kinematics, nearest node from a per-scene cKDTree, and only for pairs that
already pass the geodesic gates. Visited cells are quantised
(`class4.search_state_quant_m`); expansions stay in action-count order so the
stored sequence is the same one a solo search would return.
Validity: route stays on `traversed_edges`; survey stays on `viewed_edges`
and uses at least one unwalked edge. SPL is unchanged. Stored `answer` is a
reference sequence for analysis, not exclusive gold.

Pair selection (survey, and the route free-action subset): geodesic in 1–30 m **and** at least
the scene’s own typical landmark-pair length; a detour ratio of at least this
scene’s typical geo/eucl (capped at 1.1 for route, 1.05 for survey); emit the
hardest surviving pairs. Route also requires real turns. Constants: `planner.py`.

Frames, all multi-frame constructs: one frame list per budget in
`frames.budgets` (default 16, 32, 64, 128; `--frame_budgets` overrides for one run).
A frame whose agent pose (position, heading, pitch) repeats the previous kept
frame, as after a failed move or turn, is dropped first. A span that fits a
budget is shown whole. SWM, SU and in-sequence EE are never sampled: their question counts the
frames from encoding to query, so a span longer than a budget is not offered
at that budget, and the planner skips spans longer than the largest budget.
Otherwise required frames are kept (ID and PT: every frame) and the rest fill
the gaps. Each list becomes its own item with
`frame_budgets` and a shared `frame_group_id`; ids carry `f<budget>` when a
fact has more than one list. Class-4 frames per budget: route stretches lock
the FOV frames just before and after each labelled turn; survey and the
free-action pairs lock source/goal sightings and the frames around every
rotation between them, and survey also locks frames covering the unwalked
planned-path edges. Fill remaining budget evenly on straight segments.
Consecutive shown frames must be at most `frames.max_gap_steps` pool frames
apart (default 5; repeated-pose frames do not count); a budget that cannot meet it is not offered, and the item is dropped
when no budget can. Every shown frame is labeled
`frame i of n` for models and reviewers. Letter markers on source/goal
still apply when those frames need them. Evaluation uses the item’s
`image_paths`: unmarked originals when `disambiguation` is `none` or
`proximity`, and the numbered-badge copies when it is `mark`.

Spatial updating, spatial working memory and in-sequence egocentric encoding
show every FOV frame from the first frame the question names through the query, in time order (including a turn in place), minus
repeated-pose frames.
Perspective taking shows the one frame where A, B, and C are all visible.
Invisible displacement shows the walk from the earlier of the object encode
and a clear destination sighting through the query.

**Difficulty tier.** Every item stores `difficulty_tier` (`easy` / `medium` /
`hard`, or null when its construct or template has no rule). Each construct has
one factor, already in the item `context`, binned by `difficulty` in
`configs/generation.yaml`: value below the first edge is easy, up to the second
edge (inclusive) medium, above it hard, the same rule as the rotation groups in
`score.rotation_metrics`.

| Construct | Factor | Easy / medium / hard |
|---|---|---|
| egocentric_encoding | `n_frames_shown` | 1 / 2–8 / >8 |
| spatial_working_memory (heading change only) | `total_rotation_deg` | <360 / 360–540 / >540 |
| invisible_displacement, spatial_updating | `rotation_since_last_seen` | <180 / 180–360 / >360 |
| perspective_taking | `disparity_bin` | 0–1 / 2 / 3 |
| route_knowledge (multiple choice) | `total_turns` | 2 / 3 / 4 |

The tier does not change which items are generated; evaluation splits are drawn
per (construct, tier). `cm_benchmark.generation.difficulty.item_difficulty_tier`
computes it for items generated before the field existed, and
`score.tier_metrics` reports accuracy per construct and tier.

---

## Human review package

Build zip-ready reviewer folders from generated items. Reviewers see exactly
the frames in each item’s `image_paths`, with the question beside them, and
pick an option or Can't tell; the CSV `answer` column stores the letter.
Class 4 is reviewed like every other construct: each option is a route. The
class-4 free-action diagnostic subset has no options and is never sampled.
Templates listed in `review.model_only_templates` (default: SWM count,
`recall_count`) are scored on models only and never sampled either; the VLM
chat kit, which mirrors the human sample, skips them too.
The manifest carries each item's `template_mode`, `condition`,
`n_frames_shown`, `n_turn_events`, `total_rotation_deg` and `displacement_m`,
so `analyze_review.py` reports accuracy by subgroup (heading change vs count,
single_frame vs in_sequence, turn events, rotation, frames shown).
Class-4 study load is capped at `review.class4_per_reviewer` in
`configs/generation.yaml` (default 5; those items carry up to 32 frames), and
can be overridden per run with `--class4-per-reviewer N`.

```bash
python scripts/build_review_package.py \
  --items  src/cm_benchmark/storage/ai2thor/items \
  --output /path/to/review_package \
  --per-construct 25 \
  --class4-per-reviewer 5 \
  --reviewers 10 \
  --reviews-per-item 2 \
  --seed 0
```

Raise the class-4 cap when you have more route/survey items, e.g.
`--class4-per-reviewer 20`, or change the default in
`configs/generation.yaml` under `review.class4_per_reviewer`.

```bash
python scripts/analyze_review.py \
  --package /path/to/review_package \
  --json-out reports/review_analysis.json \
  --txt-out  reports/review_analysis.txt
```

Pass reviewer CSVs as positional args when they live outside the package:

```bash
python scripts/analyze_review.py \
  --package /path/to/review_package \
  /path/to/csvs/*.csv \
  --json-out reports/review_analysis.json
```

Plot the JSON for a short report (PNGs under ``reports/review_analysis_plots/`` by default):

```bash
python scripts/plot_review_report.py reports/review_analysis.json \
  -o reports/review_analysis_plots
```

Process and checklist: [`Evaluation_process_manual.md`](../Evaluation_process_manual.md).

---

## VLM kit (chat apps or API runs)

Same study items as the human review package (same `--seed` /
`--per-construct` / `--class4-per-reviewer`, or `--review-package` to reuse
that manifest). Default `--items-per-construct 2` so each construct has two
chat examples (`construct_batches/<construct>.txt` lists their vision
folders). Prefer `--review-package` when a human package already exists so
class-4 caps and sampling stay aligned. For a full model run pass a large
`--items-per-construct` (e.g. 1000) so every study item is kept.

The kit also adds every item of a `review.model_only_templates` template (SWM
count), which reviewers never see (`role` `model_only` in `answers.csv`; turn
off with `--no-model-only`). `answers.csv` stores `n_frames`, the number of
images attached (1–32), so accuracy is reported by frame count. For an API
run, send each item's frames in name order plus the text of `prompt.txt`, and
write one results row per model, item and condition.

Each item has `vision/` (ordered `frame_01.png` … + `prompt.txt`) and
`blind/` (prompt only). `prompt.txt` holds the task instruction, question,
and answer format (MC may use A–D or **Can't tell**, plus an optional
comment). Every kit item is multiple choice, class 4 included; frames are
named `frame_01` … in time order, as the upload message says.
Gold is only in `answers.csv` / `private/`. Final cm-evaluation still uses
forced A–D via `protocol.SYSTEM_INSTRUCTION`.

```bash
# Smoke test with 2 items total
python scripts/build_vlm_chat_kit.py \
  --items  src/cm_benchmark/storage/ai2thor/items \
  --output /path/to/vlm_kit \
  --seed 0 \
  --per-construct 25 \
  --class4-per-reviewer 5 \
  --max-items 2

# Default pilot: 2 items per construct, aligned with a human package
python scripts/build_vlm_chat_kit.py \
  --items  src/cm_benchmark/storage/ai2thor/items \
  --output /path/to/vlm_kit \
  --review-package /path/to/review_package
```

### Running one item in a chat or tool

For each vision folder: attach every `frame_*.png` and `prompt.txt`, then
paste the kit’s `chat_upload_message.txt` as the message body (also in
`README.txt`). For blind: attach only that folder’s `prompt.txt` and the
same upload message. Do not attach gold, answers, or other kit files; turn
off web search if the tool offers it.

Upload message (also written to `chat_upload_message.txt`):

```text
The attached file prompt.txt contains your instructions and the question.
The attached images are the only visual information: they are frames from a camera,
named frame_01, frame_02, … in chronological order (frame_01 is the earliest; the
highest number is the current view). prompt.txt labels each as
"frame i of n".

Read prompt.txt and answer the question it contains, following its answer format
exactly. Base your answer only on these images and the text in prompt.txt, plus
your general knowledge of everyday objects and spaces. Do not use information from
other conversations, memory, projects, files not attached here, or web search.
```

Fill `results_template.csv` (or copy to `results.csv`): set `model`,
`raw_reply`, and optional `comment`. Score:

```bash
python scripts/analyze_review.py \
  --vlm-kit /path/to/vlm_kit \
  --human-package /path/to/review_package
```

Reports per model × construct × vision/blind accuracy, Can't tell rate, MC
chance (0.25), human accuracy on the same items, and flags when blind is well
above chance or vision is near ceiling; per model and condition, accuracy by
subgroup (`n_frames` 1–8 / 9–16 / 17–24 / 25+, template, condition, turn
events, total rotation); and the always-majority baseline for SWM count.
`plot_review_report.py` draws one vision/blind chart per model.

---

## Review slides

Example slides do not need a PowerPoint template. Omit `--template` to write a
standalone deck. Pass `--template` only to copy an existing avance deck (intro
slides stay; the progress slide is refreshed) and append examples.

```bash
python scripts/build_avance_presentation.py \
  --items-json src/cm_benchmark/storage/ai2thor/items \
  --output /path/to/examples.pptx
```

```bash
python scripts/build_avance_presentation.py \
  --template /path/to/template.pptx \
  --items-json src/cm_benchmark/storage/ai2thor/items \
  --output /path/to/examples.pptx
```

`--items-json` is `generate_items --output_path`: a root of scene folders, one
scene folder, or one `items_<scene>.json`. Repeat the flag to combine roots.

Proximity-setting ablations (reuse existing nav JSON; do not rebuild it):

```bash
scripts/run_ablation.sh analysis/baseline/nav_data analysis/ablations
python scripts/ablation_report.py analysis/ablations
```

`configs/ablations/*.yaml` are overlays on `generation.yaml`. `item_id` is
the same across settings so the report can pair items for McNemar and
Kendall's tau.

Annotate frames for visibility calibration (not the human item-review UI):

```bash
python -m cm_benchmark.utils.annotate_frames \
  --episode_json src/cm_benchmark/storage/ai2thor/nav_data/house_XXXXXX/nav_house_XXXXXX.json \
  --output_dir   src/cm_benchmark/storage/ai2thor/annotated/house_XXXXXX
```
