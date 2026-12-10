# Running generation

How to turn SPOC exports into benchmark items, and how to review them.
This page shows **what each step does and how to run it**. For the details:

- what each construct asks: [`configs/taxonomy.yaml`](../configs/taxonomy.yaml)
- every gate, step by step: [`architecture.md`](architecture.md)
- every number and why: [`configs/generation.yaml`](../configs/generation.yaml), [`parameters_report.md`](parameters_report.md)

## The pipeline in one picture

```text
SPOC export folder(s)  ──stage 1──▶  nav_data/  ──stage 2──▶  items/  ──▶  review package / VLM kit
(CSVs + images)          episode GT   one JSON      questions   one JSON
                                      per scene                 per scene
```

| Stage | Command | Reads | Writes |
|---|---|---|---|
| 1. Episode GT | `ai2thor_nav_generator` | a SPOC collection folder | `nav_data/<scene>/nav_<scene>.json` |
| 2. Items | `generate_items` | one or more `nav_data/` folders | `items/<scene>/items_<scene>.json` |
| 3. Check | `scripts/report_items.py` | `items/` | counts per scene and construct |
| 4. Review | `scripts/build_review_package.py` | `items/` | HTML pages for human reviewers |

You only rerun stage 1 when the SPOC export or the stage-1 code changes. Most
iterations rerun stage 2 only.

All commands run from the repo root with `PYTHONPATH=src` and the
`cm-benchmark` Python environment.

---

## Stage 1: episode GT

Reads the SPOC CSVs once and writes one JSON per scene. Nothing after this
stage reads the CSVs.

```bash
python -m cm_benchmark.generator.ai2thor_nav_generator \
  --csv_path_folder /data/spoc_export \
  --export_json \
  --output_path nav_data \
  --visibility_model_path analysis/dt_tune/visibility_filter.joblib
```

- `--csv_path_folder` can be one episode folder or a folder that holds many.
- It takes **one** folder. With exports in several folders, run it once per
  folder with the same `--output_path` (each scene gets its own subfolder):

  ```bash
  for d in /data/export_a /data/export_b /data/export_c; do
    python -m cm_benchmark.generator.ai2thor_nav_generator \
      --csv_path_folder "$d" --export_json --output_path nav_data \
      --visibility_model_path analysis/dt_tune/visibility_filter.joblib
  done
  ```

  Careful: a scene id that exists in two folders is overwritten silently here.
- `--export_db --db_path DIR` also writes a SQLite copy (off by default).

**Before a big export**, collect 2–3 houses and run the gate below. It fails
on missing columns, glance mismatches, too many timeouts, or a construct that
dropped to 0 items compared with older items:

```bash
python scripts/check_collection.py --collection /data/new_export --reference-items old_items/
```

---

## Stage 2: items

Plans questions per scene, writes one item per question style (concise and
verbose), then balances the whole set.

### Basic run

```bash
python -m cm_benchmark.generation.generate_items \
  --episode_json nav_data \
  --output_path items \
  --max_per_construct 2
```

### Several nav folders at once

Give every folder after `--episode_json`. They are read as one set and
balanced together. If two folders contain the same scene id, the run stops and
names both paths.

```bash
python -m cm_benchmark.generation.generate_items \
  --episode_json /data/export_a/nav_data /data/export_b/nav_data /data/export_c/nav_data \
  --output_path items_full \
  --config configs/generation_max.yaml \
  --workers 4
```

### A sample of scenes (for quick iterations)

With ~1000 scenes, a full run is slow. `--sample_scenes N` builds items for
only N scenes drawn at random from all the folders. The same `--sample_seed`
always gives the same scenes, so you can change the code or config and rerun
on exactly the same sample.

```bash
python -m cm_benchmark.generation.generate_items \
  --episode_json /data/export_a/nav_data /data/export_b/nav_data \
  --output_path items_pilot50 \
  --config configs/generation_max.yaml \
  --sample_scenes 50 --sample_seed 0 \
  --batch_size 10 \
  --workers 4
```

What happens:

1. 50 scenes are picked from both folders; the list is saved in
   `items_pilot50/sample_scenes.json`.
2. Every 10 scenes (`--batch_size 10`) the item files written so far are
   refreshed, so you can open `items_pilot50/` and look at results while the
   run continues. These files are **provisional**.
3. At the end, all 50 scenes are balanced together and the final files
   replace the provisional ones. The run is done when it prints
   `Built items for N scene(s)`.

`--batch_size` only controls how often you can peek; the final files are the
same for any value. Use a different seed (`--sample_seed 1`) for a fresh
sample, e.g. to check that a fix holds on new scenes.

### Interrupted runs resume

Each finished scene is saved to `<output_path>_checkpoints/<scene>.json`
(e.g. `items_pilot50_checkpoints/`). Run the **same command** again and
finished scenes are reused (`reused checkpoint` in the log). Checkpoints are
ignored automatically when the code, config, constructs, styles or
visibility model change. Never run two jobs on the same `--output_path`.

### Useful options

| Option | What it does |
|---|---|
| `--config FILE` | settings file merged onto `configs/generation.yaml`. `configs/generation_max.yaml` = no balancing caps (keep everything) |
| `--constructs a,b` | only these constructs (names in `configs/taxonomy.yaml`) |
| `--styles concise` | only concise questions (default writes concise and verbose) |
| `--max_per_construct N` | cap per construct and scene |
| `--frame_budgets 16 32 64 128` | image limits; an item gets one version per budget it fits |
| `--swm_min_delay`, `--swm_max_delay`, `--su_min_delay`, `--su_max_delay` | frame span limits for working memory and spatial updating |
| `--workers N` | scenes in parallel; same output as 1 worker |
| `--batch_size N` | refresh provisional files every N scenes (default 25) |
| `--sample_scenes N`, `--sample_seed S` | build only N seeded random scenes |
| `--visibility_model_path FILE` | visibility DecisionTree (else the default under `analysis/dt_tune/`) |
| `--paraphrase` | reword question text with an LLM; off by default, never changes answers |

### Check what you got

```bash
python scripts/report_items.py items_pilot50 \
  -o reports/pilot50.txt --json-out reports/pilot50.json --tables-dir reports/pilot50_tables
python scripts/plot_review_report.py reports/pilot50.json -o reports/pilot50_plots
```

The report gives item counts per scene, construct and status, plus frames
shown per construct. An `unsupported` status is normal: it means the scene
cannot support that construct (e.g. a straight one-room walk has no route).

---

## Key ideas behind the items

Short version; [`architecture.md`](architecture.md) has the full rules.

- **Answers come only from simulator data.** No model judges answers.
- **Frames are numbered.** Questions say "in frame 3 (5 frames before the last
  frame)", never "now". Images are labelled `frame i of n`.
- **Visible means clearly visible.** A named object must pass the visibility
  filter and cover at least 1% of the frame, with at least 45% of it inside
  the frame (`visibility.*` in the config).
- **Look-alike objects** are told apart by a nearby unique landmark ("the Chair
  close to the Bread") or a numbered badge drawn on the frames ("the Chair
  marked with the number 2"), never by a direction. Items with badges point
  `image_paths` to marked copies under `items/<scene>/marked/`.
- **Ambiguous directions are dropped**: an object that sits on the border
  between two direction labels gives no item.
- **Frame budgets.** Multi-frame items get one version per budget in
  `frames.budgets` (16, 32, 64, 128). Memory and updating questions show the
  whole span, never a subsample.
- **Routes (class 4)** are multiple choice: each option is a full route of
  turns and landmarks; wrong options mirror a turn or swap a landmark.
- **Difficulty tier.** Each item stores `difficulty_tier` (easy / medium /
  hard) from one factor per construct:

  | Construct | Factor | Easy / medium / hard |
  |---|---|---|
  | egocentric_encoding | frames shown | 1 / 2–8 / >8 |
  | spatial_working_memory (heading) | total rotation | <360° / 360–540° / >540° |
  | invisible_displacement, spatial_updating | rotation since last seen | <180° / 180–360° / >360° |
  | perspective_taking | disparity bin | 0–1 / 2 / 3 |
  | route_knowledge | labelled turns | 2 / 3 / 4 |

  The tier does not change generation; evaluation samples per (construct, tier).

---

## Human review package

Picks N items per construct and builds one folder per reviewer with an HTML
page (frames + question + options).

```bash
python scripts/build_review_package.py \
  --items items_pilot50 \
  --output review_pilot50 \
  --per-construct 25 \
  --class4-per-reviewer 5 \
  --reviewers 10 \
  --reviews-per-item 3 \
  --seed 0
```

- `--per-construct 25`: 25 concise items per construct.
- `--reviewers 10 --reviews-per-item 3`: each item is seen by 3 of the 10 reviewers.
- `--class4-per-reviewer 5`: route items are long, so each reviewer gets at most 5.
- For a quick self-review use `--reviewers 1 --reviews-per-item 1`.
- SWM count questions are model-only and never shown to reviewers.

Score the answers (CSV files go in the package or are passed as arguments):

```bash
python scripts/analyze_review.py --package review_pilot50 \
  --json-out reports/review.json --txt-out reports/review.txt
python scripts/plot_review_report.py reports/review.json -o reports/review_plots
```

Accuracy is reported per construct and by subgroup (frames shown, rotation,
turn events, template). Process and checklist:
[`Evaluation_process_manual.md`](../Evaluation_process_manual.md).

---

## VLM kit (same items, for models)

Builds the same items as a review package in a model-friendly layout: per item
a `vision/` folder (`frame_01.png` … + `prompt.txt`) and a `blind/` folder
(prompt only). The gold answers are only in `answers.csv` / `private/`.

```bash
# Same items as an existing review package (recommended)
python scripts/build_vlm_chat_kit.py \
  --items items_pilot50 --output vlm_kit_pilot50 \
  --review-package review_pilot50

# Smoke test: 2 items in total
python scripts/build_vlm_chat_kit.py \
  --items items_pilot50 --output vlm_kit_smoke --seed 0 --max-items 2
```

For a chat app: attach the `frame_*.png` files and `prompt.txt` of one item and
paste `chat_upload_message.txt` as the message. For the blind condition, attach
only `prompt.txt`. Put the replies in `results.csv` (copy of
`results_template.csv`) and score them against humans:

```bash
python scripts/analyze_review.py --vlm-kit vlm_kit_pilot50 --human-package review_pilot50
```

---

## Other tools

**Visibility filter training.** Label frames, then fit the DecisionTree that
decides which detections count as visible:

```bash
python -m cm_benchmark.utils.build_labeling_set \
  --nav_csv /path/annotations/navigation-house_XXXXXX.csv \
  --images_dir /path/images --scene_id house_XXXXXX \
  --output_path labeling/
python -m cm_benchmark.utils.fit_thresholds --folder calibration_scenes/ --tune
```

**Example slides.**

```bash
python scripts/build_avance_presentation.py --items-json items_pilot50 --output examples.pptx
```

**Proximity ablations** (reuse existing nav JSON):

```bash
scripts/run_ablation.sh analysis/baseline/nav_data analysis/ablations
python scripts/ablation_report.py analysis/ablations
```

**Regression check** against `analysis/baseline`: `scripts/check_baseline.sh`.
