# Finding recordings with the dataset inventory

> **Who this is for:** anyone who wants recorded car data for a study, a calibration or a model, and does not want to open dozens of bags to find it.
> **Read first:** [data/README.md](../README.md), which says where runs are saved.
> **You'll be able to:** pick the recordings that are good for what you're doing, in a spreadsheet, in a few minutes.
> **Time:** 5 minutes.

`dataset_inventory.csv`, in this folder, has one row for every recorded run of both cars. Each row says what the run was, how far and how fast the car drove, and whether the run is good data for five kinds of study. Nothing here ever moves the car. It is just a spreadsheet.

## Highlights

- **One row per run, both cars.** Car, time, how long, which code drove, distance, moving time, top speed and how long the driver held LB (the controller's left bumper, which autonomy needs held to drive).
- **Five grades per run,** each with a one-line reason: localization, velocity estimation, steering response, lateral acceleration and algorithm accuracy.
- **Each grade is `usable`, `conditional` or `unusable`.** `conditional` means "works, with a catch". The `<use>_why` column says what the catch is.
- **Generated, never hand-edited.** A command rebuilds it from the runs themselves, so it cannot drift from the data.

**Why it exists.** Most run folders are named only by a timestamp, like `20261116-095242`. Without this file, the only way to know which runs hold real cornering or a map pose is to open every bag.

## Using it

### 1. Open it

Open `dataset_inventory.csv` in any spreadsheet (LibreOffice, Excel, Google Sheets) and turn on filters.

### 2. Filter the column for your study

| You want to study... | Filter this column to `usable` |
|---|---|
| where the car thinks it is ([localization](../../docs/glossary.md)) | `localization` |
| how well speed is measured | `velocity_estimation` |
| how the steering responds to commands | `steering_response` |
| cornering grip | `lateral_acceleration` |
| how well the driving code did its job | `algorithm_accuracy` |

Also keep `recording` at `usable`. That column grades the recording itself: no long gaps, nothing broken.

A `conditional` run is often fine. Read its `<use>_why` column before you use it. For example, `conditional: reference map_pose missing` means the car drove well but there was no map running, so there is nothing to check its position against.

`unclassified` means the run has not been graded yet. See [Updating it](#updating-it).

### 3. Find the run

The `path` column is the run's folder, relative to `data/`. For example, `rb1/racerbot_runs/20261116-095242` is `data/rb1/racerbot_runs/20261116-095242/`. The recording is in its `bag/` folder. Play it back with `ros2 bag play` (see [run diagnostics](../../docs/run-diagnostics.md)).

### From Python instead

**Terminal: any, from the workspace root.** Plain Python, no ROS needed:

```bash
python3 - <<'EOF'
import csv
rows = csv.DictReader(open('data/dataset_lookup/dataset_inventory.csv'))
for r in rows:
    if r['steering_response'] == 'usable' and r['recording'] == 'usable':
        print(r['path'], r['algorithms'], r['distance_m'], 'm')
EOF
```

**Working when:** it prints one line per matching run, such as `rb1/racerbot_runs/20261116-095242 gap_follow/gap_follow_node 176.7 m`.

**If it doesn't:** `FileNotFoundError` means you're not in the workspace root, the top folder of this repo (`~/racerbot-ws`).

## Updating it

New runs show up as `unclassified` until someone grades them. Grading only reads the bags. It changes no recording, publishes nothing and never moves the car.

**Terminal: any, from the workspace root**, with ROS sourced (`source /opt/ros/jazzy/setup.bash`) or the `rosbags` Python package installed (`pip install rosbags==0.10.11`):

```bash
# Grade one new run (updates that car's rows here)
python3 tools/run_analysis/run_triage.py --qualify data/rb1/racerbot_runs/<time>

# Or grade every run and rebuild the whole file
python3 tools/run_analysis/run_triage.py --qualify --all --jobs 4
```

**Working when:** each run prints one line with its five grades, such as `rb1/20261116-095242: localization=conditional velocity=conditional ...`. The run's row in the CSV now shows grades in place of `unclassified`.

**If a line ends in `ERROR ...`:** that run's bag could not be read, so it is graded `unusable` with the error as its reason.

**Then commit the CSV yourself.** `tools/save_runs.sh` does not commit it yet:

```bash
git add data/dataset_lookup/dataset_inventory.csv data/<id>/racerbot_runs/*/qualification.yaml
git commit -m "regrade runs"
```

**If git reports a conflict in the CSV** (both cars graded at once): run `python3 tools/run_analysis/run_triage.py --inventory` and commit the result. That rebuilds the file from the grades already saved in each run folder.

## Rules

- **Never edit the CSV by hand.** The next regrade overwrites it. To change what counts as `usable`, edit the thresholds in [`classification_rules.yaml`](../../src/race_diagnostics/config/classification_rules.yaml) and regrade.
- **Don't move or rename it.** The grader writes to exactly `data/dataset_lookup/dataset_inventory.csv`.

<details>
<summary>Every column, and how each grade is decided (skip unless you need the details)</summary>

The full reference is in [run diagnostics: dataset qualification](../../docs/run-diagnostics.md#dataset-qualification). It covers every column and each grade's thresholds. It also explains how the grader tells our code from team A's when both run a node with the same name. Worked analyses for each of the five uses are in [dataset-examples.md](../../docs/dataset-examples.md).

</details>
