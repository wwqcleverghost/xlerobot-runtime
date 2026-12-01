# Stage labels

中文：[README.zh.md](README.zh.md)

Labels every frame of a handover episode with its task stage, as an extra model input (`observation.environment_state`) so the model knows
how far the task has got and stops confusing the start with the end. Code: [`examples/xlerobot/stage_labels.py`](../../../examples/xlerobot/stage_labels.py);
the "阶段" select in the dataset viewer's top bar shows them ([`../dataset-viewer/README.md`](../dataset-viewer/README.md)).
Eval scoring uses these 9 stages too (since 2026-11-14, see [`../eval-scoring/README.md`](../eval-scoring/README.md)): after changing a rule here or
a hand-set stage start, run `eval-scoring/mark_end.py` again so the scores follow.

**In short**: label a training set → train on `<name>-stagelabel` → in real-robot eval the scripts compute the stage live and feed it to the
model **automatically** (see "Eval"). When the rules change, label already-labelled datasets again (see "Writing them into a dataset"), or
the training labels will not match what eval computes.

## Conventions

- **A** = the first arm that holds the tape, **B** = the other arm.
- Every stage boundary is one event. Each event is defined once and needs only the current and past frames; it has two frames:
  **confirmed** (enough evidence) and **onset** (the first frame of that evidence, found by looking back).
- Frame t uses the follower state of frame t and the **command of frame t−1** (the state at frame 0): the recorded action of frame t is
  decided after observing frame t, and live the robot only knows the command it sent last.
- Gripper values: ~1 = closed on nothing, ~30 = open; holding the tape it reads ~7–12.
  "Closing / letting go" use the leader command (`action`), "holding / fully open" the follower state (`observation.state`).
- Tape diameter = the larger of the horizontal and vertical extent (2nd–98th percentile) of the yellow-green tape pixels in the
  wrist camera (PIL HSV: hue 28–80 of 255, saturation > 70, value > 60; computed at 160×120), as a fraction of the frame width.
  The gripper fingers hide the middle of the tape but rarely its edges, so this is steadier than the area.
- Gripper tip positions come from forward kinematics of the joint readings ([`examples/xlerobot/xlerobot_fk.py`](../../../examples/xlerobot/xlerobot_fk.py), see "Forward kinematics" below).

## 9 stages

| # | Stage | Starts at event | Onset / confirmed | How it looks in the video |
|---|---|---|---|---|
| 0 | A前往 (A reaches) | start | | the arm moves toward the tape, the tape is still small in its wrist camera |
| 1 | A对位 (A aligns) | **E0**: tape diameter >= 0.18 (half the grasp-time diameter) in an arm's wrist camera with that gripper **fully open** (reading > 10 and still, change < 1) | first of 5 frames in a row / the 5th | the gripper is open and the tape close, lining up |
| 2 | A抓住 (A grasps) | **E1**: an arm starts closing **and its tip has nearly stopped** (< 2 cm/s over the last 5 frames **along the gripper axis** (wrist → tip, about the wrist z axis); sliding along the table does not count, e.g. v8 ep32), whichever is later; the first to do so is A. Closing while still moving down to align does not count. **Confirmed only once the jaws touched the tape for 5 frames** (touch, below) | the later of the closing onset (more than 2 below the peak of this opening) and the frame the tip stopped / touched for 5 frames | the tip stops, the gripper closes |
| 3 | A抓着 (A holds) | **E2**: A holds = the gripper reading averaged over 5 frames sits at a tape width (4–20), changes by < 0.5 within 5 frames (small jitter averages out), and the command is not opening it (command < reading + 2), **and A touched for 15 frames in this closing**; the first arm to do so is A | the frame the reading settled / the frame it is confirmed (about 10 later) | A holds the tape |
| 4 | AB对位 (B aligns) | **E3**: B enters A's wrist-camera view = angle between B's gripper tip and A's gripper axis (wrist → tip) < 35° | first of 5 frames in a row / the 5th | B shows up in A's wrist camera |
| 5 | B抓住 (B grasps) | **E4**: B starts closing (the closing of E1, **no stillness required**: B moves in to meet A), after B had opened (command peak >= 15; a close from half open does not count, e.g. v8 ep26 f234 peaked at 11). **B touched for 5 frames in this closing**. A letting go while B is closing also counts (the hand-off is under way) | onset of this closing / touched for 5 frames | B is closing |
| 6 | B抓着 (B holds) | **E5**: **B holds** (as E2, with the reading more than 2 below where the closing started, and B touched for 5 frames). Does not wait for A: A lets go within B抓着 (A lets go = A's command more than 4 above its tightest grip reading and > 10; **loosening a little does not count**) | the frame the reading settled / the frame it is confirmed | B holds the tape, A opens, moving to the drop place |
| 7 | B放下 (B puts down) | **E6**: B lets go (as A letting go, for B) | first frame of the run of commands above (let-go threshold − 2) (an earlier loosening does not count) / the frame it passes the threshold | B releases the tape |
| 8 | 复位 (reset) | **E7**: after letting go B's arm **heads back to its start pose** = B's joint distance to the start pose (the episode's first frame) falls every frame for 5 frames, by at least 2 (recorded units) in all. Lifting / moving away right after letting go does not count; the gripper is not looked at | first frame of that falling run / the 5th | the arms head back |

Holding tight does not require "command well below the reading": once the tape is held the operator often eases the leader to about the
reading (~10). A reading <= 4 is closed on nothing, ~30 is a motor that has not started moving; 4–20 excludes both.

**Touch** (2026-11-17): in the current closing, the gripper reading stayed more than 2 above the command at a tape width (4–20) for a run
of frames: the jaws stopped on the tape. A抓住 and B抓住 / B抓着 need 5 frames, A抓着 15 (0.5 s). A half-closed gripper hovering above the
tape reads steady at a tape width too, but its reading follows the command, so it never touches. Why: the user reviewed 6 v6 evals
(first30, progdelta, progdelta_rabc, progself, progself_s2head, progself_s2mix35; `_reviewed` in `examples/xlerobot/dataset_labels.json`)
and marked a model that closes a few degrees and hovers or closes on nothing as **failed at A对位** (AB对位 for B), not at A抓住. Real A
holds stall for 30 frames to over 1000, nibbles at the tape for 5–11, so A抓着 needs 15. A抓住 needed 15 at first too (55 of the 60
reviewed failures matched), but then A抓着 followed at once and A抓住 shrank to 1–2 frames per human episode, so the user chose 5 for it
(48 of 60 match: a nibble now fails at A抓住, the user had A对位). B needs only 5: the operator eases B's leader as soon as it holds, and
with 10 or 15 some human hand-offs never reached B抓着. While in A抓住, whichever arm holds first (A抓着) is A: a brief touch by one arm
must not make it A when the other one grasps (v6 stagepred ep20). Results in "Thresholds and accuracy".

## Failures (no failure labels; stages only go up)

Within an episode the stage number **never goes down**, except when the tape is confirmed dropped: live, the robot has to know it
must pick it up again, or the tape lies on the table while the stage still says "A holds".

| Case | Rule | Stage |
|---|---|---|
| A closes on nothing / closes a little and hovers (touch < 5 frames) | | stays in A对位 (never A抓住) |
| A nibbles (touch 5–14 frames) / touched, then reopens halfway and retries | | stays in A抓住 until it holds tight |
| B closes without touching | | stays in AB对位 |
| B touched, then misses / retries | | stays in B抓住 until B holds |
| A drops it / lets go without a handover | A closed all the way (reading <= 4 for 5 frames), or A lets go before B started closing | back to A前往 (A and B decided again) |
| dropped during the hand-off | A has let go and B is closed all the way | back to A前往 |
| B drops it after the handover | B closed all the way | back to A前往 |
| episode trimmed before the end | no later event | stays in the last stage |

After going back to A前往, only closings that start afterwards count (the earlier closing cannot immediately count as a new grasp).
A letting go after B started closing but before B holds tight is still a hand-off: it stays in B抓住 until B holds tight.

## Two rules, one set of events

- **`fine9`**: switches stages when events are **confirmed**; the robot computes exactly the same live (`StageTracker.step`, `LiveStage` in eval).
  **Training inputs use it**: the robot can only compute `fine9` at test time and training inputs must match test time; trained on
  `std9`, the model would learn stages that come a few frames earlier than it will see. The viewer's select only offers it.
- **`std9`**: the same events, switched at their **onsets**. Used for checking (against the videos, `--compare`) and, if stages ever become a
  **training target** (e.g. SARM or a stage classifier), for that. Both rules have exactly the same stage order; they only differ by a few
  frames at each boundary.

## Forward kinematics

[`examples/xlerobot/xlerobot_fk.py`](../../../examples/xlerobot/xlerobot_fk.py) computes the wrist and gripper-tip positions of both arms
from the joint readings (right-arm base frame, x forward, y left, z up):

- Arm chain: `so101_new_calib.urdf` of TheRobotStudio/SO-ARM100 (commit 385e8d7c68, 2025-07-02); joint zero = middle of each joint's
  range, as in LeRobot's calibration.
- Readings: recorded with `use_degrees=False`, so values are -100…100 (0 = middle of the calibrated range);
  angle = value / 100 × half the range in ticks × 360° / 4096. The ranges come from the calibration file `xlr26009.json` on the lab PC
  (2026-08-20).
- Left arm base: fitted on frames where both grippers hold the tape (the 10 frames before A lets go): (-1.9, 24.3, 0.3) cm, same
  heading; the XLeRobot model `xlerobot.urdf` says 26.6 cm apart, same height and heading. The two tips are then a median 4.9 cm
  apart (the two grippers hold opposite sides of the tape); flipping shoulder_lift / elbow_flex / wrist_flex gives 18 cm, so the signs
  are right.
- View: A's wrist camera is approximated as a cone from the wrist along the gripper axis (about 4.6° off the end-effector z axis); only
  B's gripper tip is tested. In the wrist videos of v7 ep3, ep20 and ep33 B appears at 25–32°; it was 30° first, but in v8 ep26 and ep38
  B only came to 33.5–34° before closing and AB对位 was skipped, so 35° (AB对位 starts a median 0.2 s earlier elsewhere, 90% within 1 s).
  The camera sits above the gripper and looks down at an angle, so this is narrower than its real field of view.

## Thresholds and accuracy

**2026-11-17, touch rule** (git 1efc5efc + uncommitted changes). Top stage per episode, old rule → new:

| | episodes | top stage changed |
|---|---|---|
| human demos v6-handover-curated / v7-handover-clean / v8-handover2-stagelabel | 58 / 53 / 45 | 0 / 0 / 0 |
| eval successes (all 18 local v6 / v8 evals) | 190 | 1 (stagepred ep20: B抓住 → 复位) |
| failures in the 6 reviewed evals: matches the user's stage (note, else the rule's stage the user accepted) | 60 | old 32 → new 48 (55 with 15 frames for A抓住 too) |
| other eval failures | 70 | 24, all down (mostly A抓着 → A抓住 / A对位; v8 stagelabel T4 复位 → A对位 is right, the tape was never touched) |

Still wrong: 7 nibbles that the user marked A对位 failed and the rule reads as A抓住 (first30 T23 / T28, progdelta T21, progdelta_rabc
T20, progself T6, progself_s2head T14, progself_s2mix35 T3); progdelta T30, progdelta_rabc T1 / T28, progself T16 (the user: AB对位
failed; B stalled on something for 5+ frames, the rule reads B抓住 / B抓着 / 复位); first30 T19 (A前往 failed, the rule says A抓住). The
joint readings cannot tell what B is holding.

Human labels (v6): `fine9` frames changed 8% on average (max 44%). A抓住 now starts a median 15 frames later (0.5 s, up to 161: the
closing before the jaws touch is A对位 now), B抓住 12 later; A抓着 1 later; std9 onsets do not move. Some changes fix old errors: in v6
ep48 B closed to 16 and reopened (old rule: B抓住 449 and B抓着 477), the real hand-off at 723, which agrees with the hand corrections
below. `fine9` against `std9` now: frame agreement median 87% (v8) / 88% (v7), enters A抓住 15 / 17 frames late (max 98), A抓着 10,
B抓住 12 / 13; the other stages as in the table below. The tables below are from 2026-11-03 (before the touch rule).
Datasets labelled before 2026-11-17 (`*-stagelabel`) carry the old labels: relabel them (`add_stage_labels.py`) before training again.

2026-11-03, git commit 12ec265d + uncommitted changes.

**Tape diameter in A's wrist camera when A starts closing (E1 onset)** (fraction of the frame width): `v8-handover2` 45 episodes, median
0.362, p10 0.306, p90 0.398; `v7-handover-clean` 53 episodes, median 0.350, p10 0.281, p90 0.388. Threshold = 0.5 × the v8 median = 0.18
(set by the user on 2026-11-03; it was 2/3 × the v7 median = 0.23, which made alignment too short in episodes with a small grasp-time
diameter, e.g. v8 ep30 only 7 frames).

**A stillness threshold**: only the speed along the gripper axis, 2 cm/s (the user asked for a strict one for A, axial only: in v8 ep32 A
moves < 1 cm/s along the axis while closing but slides 3–5 cm/s along the table; total speed would start A抓住 at 156, axial at 139). **B opening threshold**: before a real grasp B's command peaks
at 17.7 or more (v7, v8); 15 is used.

**`fine9` against `std9`** (`--compare`):

| | v8-handover2-stagelabel | v7-handover-clean |
|---|---|---|
| episodes | 45 | 53 |
| frame agreement median / mean / lowest | 93% / 93% / 82% | 93% / 93% / 82% |
| reach 复位 | 44 (ep22 trimmed) | 52 (ep38 trimmed) |
| going down | none | none |
| `std9` A对位 duration median / longest | 2.40 / 8.07 s (ep31) | 2.30 / 8.07 s |
| `std9` A抓住 duration median / longest | 0.50 / 5.40 s (ep29) | 0.53 / 5.40 s |
| `std9` B抓住 duration median / shortest / longest | 0.57 / 0.23 / 2.43 s | 0.67 / 0.23 / 8.70 s (ep45, B retries) |
| `std9` B放下 duration median / shortest / longest | 1.00 / 0.20 / 2.37 s | 1.07 / 0.47 / 3.23 s |
| skip A对位 (the gripper closes right after opening, never "fully open") | ep29 (both rules), ep25 (`std9` only) | ep23 (both rules), ep21 (`std9` only) |
| `std9` also squeezes A抓住 to 0 frames (already holding when the tip stops) | ep12 | ep9, ep48, ep51 |

Frames `fine9` enters each stage after `std9` (median / largest, 30 frames = 1 s):

| Stage | v8 | v7 |
|---|---|---|
| A前往 | 0 / 0 | 0 / 0 |
| A对位 | 4 / 4 | 4 / 4 |
| A抓住 | 2 / 68 | 2 / 68 |
| A抓着 | 9 / 9 | 9 / 9 |
| AB对位 | 4 / 4 | 4 / 4 |
| B抓住 | 1 / 6 | 1 / 6 |
| B抓着 | 9 / 9 | 9 / 9 |
| B放下 | 1 / 3 | 1 / 41 |
| 复位 | 4 / 11 | 4 / 11 |

Holding (A抓着, B抓着) is 9 frames late: the reading is averaged over 5 frames, then checked for 5 frames. A抓住's occasional large lag
comes from slow closing (confirmed 5 below the peak).

## Hand corrections

Where the rule gets a boundary wrong, drag the stage start by hand in the dataset viewer (top bar "改阶段", see
[`../dataset-viewer/README.md`](../dataset-viewer/README.md)); saved in `examples/xlerobot/stage_edits.json`. `apply_edits` moves only the start
of that stage's first run, kept inside the runs before and after it (no stage vanishes; to move a start past the next stage's start, move the later stage first); `add_stage_labels.py` applies the edits,
`--compare` and `std9` do not.
Cost: in real-robot eval `LiveStage` computes the rule live and judges the same situation the rule's way, so where a label was edited
by hand the training label and the eval input differ. Fix the rule when it can be fixed; hand edits are for single episodes.

2026-11-03: `v6-handover-curated` ep49 (from handover1 ep19): with B half open, the leader command dips to 11 at f364 and opens back to 23
0.5 s later; the rule takes it as B starting to close, so B抓住 lasts from f365 to f626 (9 s) while the real close is around f610. In v6, v7
and v8 only two episodes have a B closing that reopens without a hold: this one (= v7 ep45) and v6 ep41 / v7 ep38 (B closes fully, misses
and retries; staying in B抓住 is the rule and is right there).

Same day, the hand-off of the 13 handover1 episodes in v6 (v6 ep41–53 = handover1 ep 0 1 5 9 11 12 14 17 19 20 22 25 29):
- ep48 (h1 ep17), ep50 (h1 ep20): B's first grip (reading 16.8 / 12.6) opens again at once while A never lets go, and the rule takes
  that opening as B放下; the real hand-off is around f710 (ep48) / f600 (ep50), so B抓住, B抓着, B放下 and 复位 after it are all wrong.
  v8 has no such case.
- ep41, 42, 45, 46, 50: AB对位 lasts 4.9–6.9 s (v8 median about 1.4 s): B stays in A's view long; the labels themselves are right.
- No other problem found in the hand-off of the rest.

Where to put a hand-set start (user, 2026-11-03): at the frame where `fine9` would confirm that event, so edited episodes keep the
same timing as the rest. Closing / letting go (A抓住, B抓住, B放下) go by the leader command: the confirm frame of the right command event
(command 5 below the opening's peak; for B放下 above the let-go threshold), not where the follower gripper moves in the video — in
handover1 the follower gripper sometimes trails the command by 1–2 s (v6 ep51 about 1 s, ep53 about 2 s). AB对位, B抓着 and 复位 are
judged from the follower state, so they are set from the video. Do not hand-edit a start the rule already gets right.
Same day, all v6 edits were moved to this convention and `v6-handover-curated-stagelabel` relabelled: ep48 B抓住 728→711, B放下 788→777;
ep49 B抓住 585→613; ep50 B抓住 583→601, B放下 669→668; the edits that only moved a rule-correct command event off its command frame were
removed (ep14 B抓住, ep20 A抓住, ep22 B放下, ep33 B抓住, ep51 B抓住 / B放下, ep53 B抓住 / B放下); ep41 is back to the rule (B's first close
at f425 closes empty and retries, which stays in B抓住; AB对位 from f247).

## Writing them into a dataset

Training reads only the dataset's own files, so the stage has to be a column there:
[`examples/xlerobot/add_stage_labels.py`](../../../examples/xlerobot/add_stage_labels.py) writes the 9-float one-hot of `fine9` as
`observation.environment_state` (**in place**: only `data/*.parquet`, `meta/info.json` and `meta/stats.json` change, videos are untouched;
`data/` and `meta/` are backed up to `<owner>/_trash_<date>/` first), then renames the dataset `<name>-stagelabel`. Running it again on a
dataset that has the column recomputes it with the current rules (no rename). Diffusion does not normalise ENV inputs, so the one-hot
reaches the model as is; with the column in the dataset, diffusion training uses it as an input automatically.

```bash
PYTHONPATH=src python examples/xlerobot/add_stage_labels.py --dataset v8-handover2              # add the column, rename to v8-handover2-stagelabel
PYTHONPATH=src python examples/xlerobot/add_stage_labels.py --dataset v8-handover2-stagelabel   # recompute after a rule change
```

2026-11-03: `v8-handover2` (45 episodes, 23328 frames, built locally, not on HF) → `v8-handover2-stagelabel`, recomputed the same day with
the rules in this document (last after 对位 required a fully open gripper and 复位 became B's arm heading back to its start pose, the view widened to 35°, A抓住 required a still tip and B抓着 started at B's hold, judged on a 5-frame average). Frames per stage: A前往 3813, A对位 3352, A抓住 1447, A抓着 3539, AB对位 2276, B抓住 1274, B抓着 2304,
B放下 1572, 复位 3751.

2026-11-17: both relabelled with the touch rule (git 1efc5efc + the A抓住 change above; backups in `_trash_20261117/`). Frames per stage:
- `v8-handover2-stagelabel` (45 episodes, 23328 frames): A前往 3816, A对位 4356, A抓住 493, A抓着 3486, AB对位 2821, B抓住 744, B抓着 2289,
  B放下 1572, 复位 3751.
- `v6-handover-curated-stagelabel` (58 episodes, 34209 frames; local, not on HF): A前往 5214, A对位 5495, A抓住 640, A抓着 4312,
  AB对位 5400, B抓住 1020, B抓着 3241, B放下 2363, 复位 6524.
A抓住 is a third of its old size (v8 1447 → 493): the closing before the jaws touch is A对位 now.

## Training weights (RA-BC)

The stage column can also weight training instead of (or besides) being an input: Reward-Aligned Behavior Cloning from SARM
(arXiv 2509.25358, `src/lerobot/utils/rabc.py`). Instead of a SARM model, the progress comes from the stages
([`examples/xlerobot/stage_progress.py`](../../../examples/xlerobot/stage_progress.py), written to `<dataset>/sarm_progress.parquet`):

- Stage k takes a share of 0..1 equal to its average fraction of an episode (SARM's temporal proportions); progress rises linearly
  through each run of the stage. A drop back to A前往 makes progress go backwards.
- RA-BC weight of a frame from r = progress(t + horizon) − progress(t): 1 when r > κ, else clip((r − (μ − 2σ)) / 4σ, 0, 1)
  (μ, σ over all frames), 0 when r < 0. κ = the average-pace r (horizon / mean episode frames, printed by the script), so every chunk
  slower than average learns less. The last horizon frames of an episode get low weights too (their future is clamped to the end).
- The stage input is dropped in the weighted run, so it compares with the plain baseline on weighting alone.

2026-11-03, git commit a46bd3d9 + uncommitted changes, local `v6-handover-curated-stagelabel` (58 episodes, 34209 frames, labels with the
hand-set starts of the same day), horizon 16: average-pace r = 0.0271, μ = 0.0265, σ = 0.0127, κ = 0.027.
Share per stage: A前往 0.154, A对位 0.119, A抓住 0.058, A抓着 0.130, AB对位 0.126, B抓住 0.053, B抓着 0.096, B放下 0.070, 复位 0.194.
Weights: mean 0.63, 42.8% at 1, 0.2% at 0. Mean per stage: A前往 0.72, A对位 0.69, A抓住 0.61, A抓着 0.67, AB对位 0.52, B抓住 0.69,
B抓着 0.67, B放下 0.64, 复位 0.52. Per episode median 0.64; the lowest are ep45, 48 (0.37), 42, 41 (0.40), 49 (0.41), all from handover1
(long AB对位 or a messy handover, see "Hand corrections"). With the default κ = 0.01 the mean would be 0.94 (93% at 1).
Queue job: `flow:v6rabc` (`v6-flow_h16_s8_rabc`, [`../lab-training-queue/README.md`](../lab-training-queue/README.md)).

## Stage as a prediction target

[`examples/xlerobot/add_stage_target.py`](../../../examples/xlerobot/add_stage_target.py) copies a `*-stagelabel` dataset with the stage
appended to the action, so the policy predicts it along with the joints over its horizon (no model change):
`--kind stage` adds the fine9 one-hot (9 dims, `<name>-stagepred`), `--kind progress` the RA-BC progress 0..1 (1 dim, `<name>-progpred`).
The extra dims come last: live eval maps the action to the robot by the robot's own names, so only the 12 joints are sent
(checked 2026-11-03 on 3-step smoke checkpoints: 21 / 13 outputs, 12 sent). The stage input is dropped in these runs, so the stage is
only a target; feeding the prediction back as an input is a later step, after its offline accuracy is known.
With 9 dims the stage takes 9 / 21 of the loss, with progress 1 / 13.

Four v6 comparisons against the baseline `v6_flow_h16_s8` (all 140K steps, the same recipe):

| Job | Model | Stage |
|---|---|---|
| `flow:v6stage` | `v6-flow_h16_s8_stagelabel` | fine9 one-hot as input (rule, computed live in eval) |
| `flow:v6stagepred` | `v6-flow_h16_s8_stagepred` | fine9 one-hot predicted, not an input |
| `flow:v6progpred` | `v6-flow_h16_s8_progpred` | progress 0..1 predicted, not an input |
| `flow:v6rabc` | `v6-flow_h16_s8_rabc` | progress only as RA-BC weights |

2026-11-03: built locally from `v6-handover-curated-stagelabel` (58 episodes, 34209 frames, labels of 19:00 with that day's hand-set starts):
`v6-handover-curated-stagepred`, `v6-handover-curated-progpred` (not on HF).

## Stage progress fed back (memory)

Goal: the stage progress is the policy's memory, both an input and an output, kept by the policy itself at eval.

**Progress array s** ([`examples/xlerobot/stage_progress_cum.py`](../../../examples/xlerobot/stage_progress_cum.py)): 9 elements,
stages done = 1, the current stage = its within-stage progress, later ones = 0 (stage 4 at 40% = `[1,1,1,0.4,0,0,0,0,0]`). Stage
boundaries are fine9 (hand-set starts included). Within-stage progress is a "road" distance: 12 joints (A arm first, then B, divided
by the dataset std, 5-frame smoothed); all episodes' frames of that stage form a road network (each frame linked to its 10 nearest
frames plus its own neighbouring frames); progress = 1 − shortest road distance to the run's last frame ÷ that distance at the run's
first frame. Exactly 0 at the start, 1 at the end; flat while still, down when stepping back (re-grasp, re-align). Compared with:
straight-line distance (dips on curved paths) and expected time left (steps and jumps, not used). `--plot` draws curves
(2026-11-07, `outputs/stage_progress_20261107/`: ep43 A grasps three times, ep41 B misses once; road progress drops and rises again).
A post-hoc label, for training only; at eval s comes from the policy itself.

**Dataset**: `add_stage_target.py --kind cumprog` → `<name>-cumprog`: `observation.environment_state` = s and s (9 dims) appended to
the action. The action stats of those 9 dims are min −1 / max 1, so normalization leaves them as they are (s in 0..1, changes in
−1..1); also writes `sarm_progress.parquet` (`progress_sparse` = sum(s) / 9) for RA-BC.

**Policy** (`--policy.progress_mode`, diffusion / flow policy):

| mode | target of the last 9 action dims | eval: s update every 8 executed steps |
|---|---|---|
| `self` | s itself | s ← ŝ of step 9 (8 frames on, when the next plan is made) |
| `delta` | true s − the noisy input s (pull back to the truth) | s ← s + Δs of step 9, clipped to 0..1 |
| `deltainc` | true s − true current s (pure increments) | v ← v + the sum of the 9 dims of Δs of step 9 (v = sum(s), clipped to 0..9), s rebuilt from v as a cumulative array |

- Training gives the policy a deliberately wrong s, like the errors it makes when s is its own. The error is added to v = sum(s)
  (stage units): N(0, 0.12) on every sample, plus on 25% of samples a jump (exponential, mean 1 stage, capped at 3), early 40% /
  late 60%. From the offline proxy below: with nearest neighbours on joints feeding back their own s, 73% of frames are off by < 0.3
  (std ~0.12) and 27% by 1.2 stages on average.
- Each of the 9 dims weighs 1/9 in the loss: together one joint.
- **Check head** (`--policy.progress_check_weight`): a small network from the latest joints + image features and two guesses s and
  s1 to the current s. In training each guess is badly wrong with probability `progress_check_mix` (default 35%); the target is
  always the true s. `--policy.progress_check_only=true` trains the head alone (a separate estimator). Eval: `policy.progress_check(obs, s, s1)`.

**Offline proxy** (2026-11-08, no training: nearest neighbours instead of a model, joints only, leave one episode out, 58 episodes):

| input | start judged reset | stage agreement | A grasp | B grasp | progress error (stages) |
|---|---|---|---|---|---|
| joints only | 31% | 65% | 45% | 60% | 0.98 |
| joints + own s (closed loop) | 0% | 76% | 52% | 57% | 0.40 |
| joints + true s | 0% | 84% | 77% | 70% | 0.18 |
| joints + true s, s weighted ×3 | 0% | 90% | 86% | 84% | 0.11 |
| joints + own s, s weighted ×3 | 0% | 72% | 52% | 51% | 0.57 |

Memory removes the
start / end confusion; feeding back its own s accumulates errors, the more so the more it relies on s, hence the noisy s in training.

**RA-BC change**: with `--rabc_lookahead_max=<frames>` the progress delta = the best progress reached within that many frames −
the current one, so stepping back to do better (re-grasp, re-align) is not down-weighted.

**Training** (2026-11-08, git `5c82a505`, 140K steps, the same flow recipe; data `v6-handover-curated-cumprog`, built from
`v6-handover-curated-stagelabel` on server2, not on HF):

| job | model | notes |
|---|---|---|
| `flow:v6progself` | `v6-flow_h16_s8_progself` | self + check head (weight 1.0, 35% wrong guesses) |
| `flow:v6progdelta` | `v6-flow_h16_s8_progdelta` | delta |
| `flow:v6progdeltainc` | `v6-flow_h16_s8_progdeltainc` | deltainc |
| `flow:v6prog<mode>rabc` | `v6-flow_h16_s8_prog<mode>_rabc` | plus RA-BC (90-frame look-ahead, κ = 0.15) |
| `est:v6mix20/35/50` | `v6-progcheck_mix20/35/50` | separate estimator, 40K steps, 20 / 35 / 50% wrong guesses |

**Eval** (wired 2026-11-12): `lerobot_record_eval.py` and `eval_remote_trials.py` switch **automatically** to a progress memory
(`ProgressMemory`) when the model config has `progress_mode`, instead of feeding the fine9 one-hot: s starts at all zeros in every
trial and is updated as in the table above when the last (8th) action of a chunk has been taken, kept in 0..1. It uses the chunk's next step, the 9th
(`diffusion.progress_next`): step 1 is the planning frame, step 8 is only 7 frames on and the next plan is made 8 frames on;
with step 8 deltainc counts 7 frames out of every 8 and ends near 7.9 instead of 9 (offline replay 2026-11-12 of ep3 / ep20, real
weights, demo frames, s closed loop, stage agreement: step 8 0.44 / 0.55, step 9 0.66 / 0.80; progself 0.95 / 0.93, progdelta
0.84 / 0.84). Startup prints
`Progress memory on: ...` and a `[mem]` line follows every 0.1 stage of change. No debounce and no lock after completion; s stays
as it is during a human takeover. In `stages.csv` these models have `rule` = −1, `pred` = the stage of s, `progress` = sum(s) / 9.
Run it like any other model: `outputs/eval/start_hf_eval.sh <model name>`. At s ≥ 97% (9/9) the trial ends and the arms
reset, like the Right arrow; to test only the grasp set `PROG_END=0.43` (median progress 2 s after A抓住 ends on the cumprog
labels, 3.84 / 9, 58 demos; 1 s 37%, 3 s 48%).
With `PROG_END` set there is no y/n: reaching `PROG_END` is logged as success, anything else as failure; press Enter after each trial.

s2 (wired 2026-11-13, `self` mode only): set the environment variable `PROGRESS_S2=head` (the model's own check head) or
`PROGRESS_S2=<estimator dir>` (e.g. `outputs/hf_models/v6-progcheck_mix35`) before starting. Before every new plan, s2 is computed
from the new observation, the s the last chunk was planned from and the s1 it predicted (`policy.progress_check`), and replaces the
progress in memory. Startup prints `Progress check s2 on: ...` and `[s2]` lines follow while running; if it is not printed, it is off.
`v6-progcheck_mix<NN>` is only an estimator and cannot be evaluated alone. Unit tests are in
`tests/policies/test_diffusion_progress.py` (random weights); robot evals are the `eval-v6-flow_h16_s8_prog*` test sets.

deltainc does not add per dim (2026-11-13): pure increments have no pull back, and clipping every dim to 0..1 keeps the negative error on
finished stages and drops the positive, so such a dim sinks below 1 for good. Offline check (real weights, ep3 / 20 / 41 / 10 / 30 / 50 of
`v6-handover-curated-cumprog`): with the true s fed at every plan, summed predicted increments ÷ summed true increments = 1.06 (0.99–1.17 per
episode), so the amounts are right; but with s closed loop and per-dim clipping the final progress was 8.76 / 8.20 / 7.50 / 8.25 / 8.64 / 8.17
(truth 9, ep41 8). Adding only the total to v and rebuilding the cumulative array (the only shape of the training input) gives
9.00 / 8.98 / 7.55 / 8.64 / 9.00 / 9.00. self and delta are unchanged.

## Eval

In real-robot eval the model needs the stage of every frame. `lerobot_record_eval.py` and `examples/xlerobot/eval_remote_trials.py` handle it
**automatically**: when the model's inputs include `observation.environment_state` (a model trained on a `*-stagelabel` dataset), each frame
`stage_labels.LiveStage` (joint readings + the wrist images `left_wrist` / `right_wrist` + the command sent last) computes the `fine9` stage
and feeds it to the model; startup prints `Stage input on: ...`. It keeps updating during a human takeover, so the stage is current when the
policy resumes. The stage is not written into the recorded data (the same rule recomputes it offline); `lerobot_record_eval.py` also
logs it per frame, with the model's own stage guess, to `stages.csv` next to `success.csv`, which the dataset viewer's "阶段 / 进度" page draws.
No extra flag; no `Stage input on` line means the model has no such input.

## Command line

```bash
PYTHONPATH=src python examples/xlerobot/stage_labels.py --dataset v8-handover2-stagelabel [--rule fine9|std9] [--episodes 0 1] [--compare]
```

`--compare`: compares `--rule` with `std9` episode by episode and prints frame agreement and how many frames later each stage is entered.
The first time, the wrist-camera tape diameters need both wrist videos decoded (about 6 s per episode); they are cached in
`outputs/dataset_viewer/cache/tape/` and shared with the dataset viewer.
