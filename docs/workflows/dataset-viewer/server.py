"""Local dataset viewer: trim review, training-set quality, batch playback and eval scores in one page (see README.md).

The page plays the datasets' own mp4 files (h264, seeked to each episode's from_timestamp, nothing is transcoded) and
gets everything else from a small JSON API. Rules come from the existing scripts, nothing is re-implemented here:
keep_range / reach_start (trim_stagnant_frames.py), snaps / pauses / propose (review_page.py), episode_metrics /
flag_outliers (lerobot_dataset_quality.py), trials / quality / summarize (eval-scoring/report.py).
Trim edits go into the spec JSON (examples/xlerobot/*.json), review / notes / tags into examples/xlerobot/dataset_labels.json.

usage: PYTHONPATH=src python docs/workflows/dataset-viewer/server.py [--port 8770]   then open http://localhost:8770
"""
import argparse
import glob
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for p in ("src", "src/lerobot/scripts", "examples/xlerobot", "docs/workflows/eval-grid-video", "docs/workflows/handover-dataset-curation",
          "docs/workflows/eval-scoring"):
    sys.path.insert(0, str(REPO / p))
from lerobot.scripts.lerobot_dataset_quality import episode_metrics, flag_outliers  # noqa: E402
import mark_end  # noqa: E402
import report  # noqa: E402
from mark_end import reset_start, task_end  # noqa: E402
from make_grid import first_arm  # noqa: E402
from review_page import NAMES, pauses, propose, snaps  # noqa: E402
from score import GR, runs  # noqa: E402
import stage_labels  # noqa: E402
from trim_stagnant_frames import keep_range, reach_start  # noqa: E402
sys.path.insert(0, str(HERE))
import curate  # noqa: E402

HOME = Path(os.path.expanduser("~/.cache/huggingface/lerobot"))
OWNER = HOME / "wwqcleverghost"
SPECS = REPO / "examples/xlerobot"
LABELS = SPECS / "dataset_labels.json"
REVIEWED = "_reviewed"  # dataset-level entry of dataset_labels.json: {"at": "YYYY-MM-DD"} once its eval labels were checked (eval page)
OUT = REPO / "outputs/dataset_viewer"
REF = "v4-handover2-trimmed"  # human reference demos for the quality score (eval-scoring README)
PYTHON = sys.executable
lock = threading.RLock()  # freeze() loads datasets while holding it
_cache = {}


# ---------- datasets ----------

def scan():
    """Every LeRobot dataset under OWNER: id = path relative to OWNER without a trailing /dataset. Symlinked aliases
    (old names) are skipped, eval uploads nest the dataset in <dir>/dataset or <dir>/<set>/dataset."""
    out = []
    for top in sorted(OWNER.iterdir()):
        if top.is_symlink() or not top.is_dir():
            continue
        for info in sorted([*top.glob("meta/info.json"), *top.glob("dataset/meta/info.json"), *top.glob("*/dataset/meta/info.json")]):
            root = info.parent.parent
            rel = str(root.relative_to(OWNER))
            out.append(dict(id=re.sub(r"/dataset$", "", rel), root=root))
    return out


# Raw recordings that are not DAgger runs (those are found by their interventions.csv). Add new recordings here.
# ponytail: a hand-kept list; a recording flag in the dataset if this grows
RAW = {"v1-handover1", "v2-handover2"}


def role(ds_id, root):
    """raw (recordings; the only ones the trim mode edits) / eval / built (made from others by a spec)."""
    if ds_id in RAW or (root / "interventions.csv").exists():
        return "raw"
    return "eval" if is_eval(root) else "built"


def is_eval(root):
    """An eval run: has success.csv. Runs with human takeovers (interventions.csv) are DAgger data, listed with the training sets."""
    return (root / "success.csv").exists() and not (root / "interventions.csv").exists()


def root_of(ds_id):
    p = Path(ds_id) if os.path.isabs(ds_id) else OWNER / ds_id
    p = p / "dataset" if (p / "dataset/meta/info.json").exists() else p
    p = p.resolve()
    assert (p / "meta/info.json").exists(), f"no dataset at {ds_id}"
    return p


def ds_id_of(source):
    """Spec source -> dataset id."""
    if source.get("root"):
        p = Path(os.path.expanduser(source["root"])).resolve()
        try:
            return re.sub(r"/dataset$", "", str(p.relative_to(OWNER.resolve())))
        except ValueError:
            return str(p)
    return source["repo"].split("/")[-1]


def building():
    """--dst of every trim_stagnant_frames.py process that is running now."""
    out = set()
    for f in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            a = open(f, "rb").read().decode(errors="ignore").split("\0")
        except OSError:
            continue
        if any(x.endswith("trim_stagnant_frames.py") for x in a) and "--dst" in a:
            out.add(a[a.index("--dst") + 1].split("/")[-1])
    return out


def revision(root):
    """HF commit the local copy was downloaded at (huggingface_hub keeps it in .cache), None for local builds."""
    for top in (root, root.parent, root.parent.parent):
        m = top / ".cache/huggingface/download" / (root / "meta/info.json").relative_to(top)
        m = m.with_name(m.name + ".metadata")
        if m.exists():
            return m.read_text().split("\n")[0].strip()
    return None


def build_record(ds_id):
    recs = sorted(glob.glob(str(OUT / "builds" / f"*_{ds_id}.json")))
    return json.load(open(recs[-1])) if recs else None


def ds_list():
    busy, out = building(), []
    for d in scan():
        is_busy = d["id"].split("/")[0] in busy
        if not is_busy and not glob.glob(str(d["root"] / "data/*/*.parquet")):
            continue  # meta only (e.g. an eval run that recorded nothing): nothing to show
        info = json.load(open(d["root"] / "meta/info.json"))
        rec = build_record(d["id"])
        out.append(dict(id=d["id"], episodes=info["total_episodes"], frames=info["total_frames"], fps=info["fps"],
                        dims=info["features"]["action"]["shape"][0], eval=is_eval(d["root"]), dagger=(d["root"] / "interventions.csv").exists(), role=role(d["id"], d["root"]),
                        revision=revision(d["root"]), building=is_busy,
                        built=rec and dict(git=rec["git"], started=rec["started"], spec=rec["spec"])))
    return out


def load(ds_id):
    """Arrays of one dataset, cached until its data files change."""
    root = root_of(ds_id)
    files = sorted(glob.glob(str(root / "data/*/*.parquet")))
    csv = root / "success.csv"  # relabeling a trial must reload the labels too
    key = tuple((f, os.path.getmtime(f)) for f in files) + (os.path.getmtime(root / "meta/info.json"),
                                                            os.path.getmtime(csv) if csv.exists() else 0)
    with lock:
        if ds_id in _cache and _cache[ds_id]["key"] == key:
            return _cache[ds_id]
    info = json.load(open(root / "meta/info.json"))
    d = pd.concat(pd.read_parquet(f, columns=["index", "action", "observation.state"]) for f in files).sort_values("index")
    eps = pd.concat(map(pd.read_parquet, sorted(glob.glob(str(root / "meta/episodes/*/*.parquet"))))).sort_values("episode_index")
    eps = eps.set_index("episode_index")
    cams = sorted((k[len("observation.images."):] for k, v in info["features"].items() if v["dtype"] == "video"),
                  key=lambda c: (not c.startswith("head"), c))
    csv = root / "success.csv"
    obj = dict(key=key, root=root, info=info, fps=info["fps"], eps=eps, cams=cams,
               A=np.stack(d["action"].values).astype(float), S=np.stack(d["observation.state"].values).astype(float),
               success=pd.read_csv(csv).set_index("episode").success.to_dict() if csv.exists() else None)
    assert len(obj["A"]) == info["total_frames"], "data files incomplete (still being written?)"
    with lock:
        _cache[ds_id] = obj
    return obj


def ep_arrays(o, ep):
    lo, hi = int(o["eps"].loc[ep, "dataset_from_index"]), int(o["eps"].loc[ep, "dataset_to_index"])
    return o["A"][lo:hi, :12], o["S"][lo:hi, :12]


def videos(ds_id, o, ep):
    row, out = o["eps"].loc[ep], {}
    for c in o["cams"]:
        v = f"videos/observation.images.{c}"
        p = f"{v}/chunk-{int(row[f'{v}/chunk_index']):03d}/file-{int(row[f'{v}/file_index']):03d}.mp4"
        mt = int(os.path.getmtime(o["root"] / p))
        out[c] = dict(url=f"/video?id={ds_id}&p={p}&v={mt}", path=p, t0=float(row[f"{v}/from_timestamp"]),
                      t1=float(row[f"{v}/to_timestamp"]))
    return out


def episodes(ds_id):
    o = load(ds_id)
    labels = read_json(LABELS, {}).get(ds_id, {})
    out = []
    for ep in o["eps"].index:
        a, _ = ep_arrays(o, ep)
        out.append(dict(ep=int(ep), n=len(a), video=videos(ds_id, o, ep), arm=first_arm(a), label=labels.get(str(ep), {}),
                        success=None if o["success"] is None else int(o["success"].get(int(ep), 0))))
    return dict(id=ds_id, fps=o["fps"], cams=o["cams"], episodes=out)


def curves(ds_id, ep):
    a, s = ep_arrays(load(ds_id), ep)
    return dict(names=NAMES, action=np.round(a, 1).tolist(), state=np.round(s, 1).tolist())


def tape_sizes(ds_id, ep):
    """{'L', 'R'}: apparent tape diameter per frame in each wrist camera (stage_labels.video_sizes), cached per video file version."""
    o = load(ds_id)
    v, n = videos(ds_id, o, ep), len(ep_arrays(o, ep)[0])
    out = {}
    for k, cam in stage_labels.CAM.items():
        assert cam in v, f"{ds_id} 没有 {cam} 相机"
        mt = v[cam]["url"].rsplit("v=", 1)[-1]
        p = OUT / "cache/tape" / f"{ds_id.replace('/', '__')}_{ep}_{cam}_{mt}_s{stage_labels.SIZE_VERSION}.npy"
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, stage_labels.video_sizes(o["root"] / v[cam]["path"], v[cam]["t0"], n, o["fps"]))
        out[k] = np.load(p)
    return out


def stages(ds_id, ep, rule):
    """Stage labels of one episode (examples/xlerobot/stage_labels.py) as [(start, end, stage)] runs. fine9 includes the
    hand-set starts (stage_edits.json, what add_stage_labels.py writes); auto = the rule alone."""
    a, s = ep_arrays(load(ds_id), ep)
    names, fn, _, vision = stage_labels.RULES[rule]
    lab = fn(s, a, tape_sizes(ds_id, ep) if vision else None)
    ed = stage_labels.edits(ds_id, ep) if rule == "fine9" else {}
    return dict(names=names, segs=stage_labels.segments(stage_labels.apply_edits(lab, ed)), auto=stage_labels.segments(lab),
                edits=ed, editable=rule == "fine9")


def fine9_of(ds_id):
    """ep -> per-frame fine9 labels of this dataset (hand-set starts included), what mark_end.py scores with."""
    return lambda ep: np.concatenate([[g] * (b - a) for a, b, g in stages(ds_id, int(ep), "fine9")["segs"]])


def ends_of(ds_id):
    """episode_end.csv of a dataset (eval-scoring/mark_end.py: task end, how, furthest fine9 stage per episode), indexed by
    episode. Written when it is missing: that decodes the wrist videos of every episode once."""
    o = load(ds_id)
    path = mark_end.end_file(str(o["root"]))
    mt = os.path.getmtime(path) if os.path.exists(path) else None
    if mt is None or o.get("ends", (None,))[0] != mt:
        df = mark_end.load(str(o["root"]), fine9_of(ds_id), set(o["eps"].index))
        o["ends"] = (os.path.getmtime(path), df)
    return o["ends"][1]


def grip_runs(st, ac):
    """[[start, end, "L" / "R"]] where a gripper holds something (>= 0.5 s): commanded closed below a stalled reading that is
    neither empty (> 4) nor wide open (< 20). Independent of the stage rule, to check stages against (stage page)."""
    return [[int(s), int(e), k] for k, g in GR.items() for s, e in runs((ac[:, g] < st[:, g] - 2.0) & (st[:, g] > 4) & (st[:, g] < 20))]


def stage_view(ds_id, src="live"):
    """Per episode of an eval: the task end (episode_end.csv of eval-scoring/mark_end.py; without it, computed here from the
    live stage of stages.csv, else None: mark_end.py recomputes fine9 from the videos, too slow for this request)
    and, when the eval wrote stages.csv (stage models, lerobot_record_eval.save_stage_log), the live rule stage fed to the
    model and the model's own guess as runs, plus per frame its probability and (*-progpred) its progress.
    src="offline": stages_offline.csv instead (same columns; one stage model replayed over every eval, see README)."""
    o = load(ds_id)
    root = o["root"]
    ends = pd.read_csv(root / "episode_end.csv").set_index("episode") if (root / "episode_end.csv").exists() else None
    f = root / ("stages_offline.csv" if src == "offline" else "stages.csv")
    log = pd.read_csv(f) if f.exists() else None
    out = []
    for ep in o["eps"].index:
        a, st = ep_arrays(o, ep)
        n, ok = len(a), bool((o["success"] or {}).get(int(ep), 0))
        e = dict(ep=int(ep), n=n, success=ok, end=None, how=None, marked=False, live=None, pred=None, prob=None, progress=None,
                 grip=grip_runs(st, a))
        g = None if log is None else log[log.episode == ep]
        rule = None
        if g is not None and len(g):
            rule, pred = np.full(n, -1), np.full(n, -1)
            f = g.frame.values.clip(0, n - 1)
            rule[f], pred[f] = g.rule.values, g.pred.values
            e["live"] = stage_labels.segments(rule) if (rule >= 0).any() else None
            e["pred"] = stage_labels.segments(pred) if (pred >= 0).any() else None
            for k in ("prob", "progress"):
                if k not in g:  # stages.csv of 2026-11-05 21:43 (v8 stagelabel) has one "value" column, empty there
                    continue
                v = np.full(n, np.nan)
                v[f] = g[k].values
                e[k] = None if np.isnan(v).all() else np.round(v, 3).tolist()
        if ends is not None and ep in ends.index:
            e.update(end=int(ends.loc[ep, "end_frame"]), how=ends.loc[ep, "how"], marked=True)
        elif e["live"]:
            e["end"], e["how"] = task_end(st, a, reset_start(rule))
        out.append(e)
    return dict(id=ds_id, fps=o["fps"], names=stage_labels.STAGES, shares=stage_labels.PROG_SHARES.tolist(),
                has_log=log is not None, has_end=ends is not None, episodes=out)


def set_stage_edit(ds_id, ep, stage, start):
    """Hand-set the start frame of one stage (start None = back to the rule); returns the episode's new fine9 stages."""
    assert stage in stage_labels.STAGES, stage
    key = ds_id.removesuffix("-stagelabel")
    with lock:
        d = read_json(stage_labels.EDITS, {})
        e = d.setdefault(key, {}).setdefault(str(ep), {})
        if start is None:
            e.pop(stage, None)
        else:
            e[stage] = int(start)
        if not e:
            del d[key][str(ep)]
        if not d[key]:
            del d[key]
        write_json(stage_labels.EDITS, d)
    return stages(ds_id, ep, "fine9")


BATCHES = REPO / "docs/model_batches.csv"  # the user's notes: why each batch of models was trained (bilingual, in git)
BATCH_ZH = ["batch_zh", "dates", "models", "what_zh", "why_zh", "result_zh"]  # what the page edits; *_en are written by hand


def read_batches():
    return pd.read_csv(BATCHES, dtype=str, keep_default_na=False)


def edit_batch(i, col, text):
    """One cell of docs/model_batches.csv; i = None adds an empty row. Editing a _zh cell empties its _en twin, so a stale
    translation shows as missing instead of wrong; a row whose page columns are all empty is removed."""
    with lock:
        d = read_batches()
        if i is None:
            d.loc[len(d)] = ""
        else:
            assert col in BATCH_ZH and 0 <= i < len(d), (col, i)
            text = text.strip()
            if d.at[i, col] != text and col.endswith("_zh"):
                d.at[i, col.replace("_zh", "_en")] = ""
            d.at[i, col] = text
            if not "".join(d.loc[i, BATCH_ZH]):
                d = d.drop(index=i)
        d.to_csv(BATCHES, index=False, lineterminator="\n")
    return dict(rows=read_batches().to_dict("records"))


def decode_frame(ds_id, cam, ep, f):
    """Frame f of an episode from the dataset's mp4, full size (PIL image)."""
    import av
    o = load(ds_id)
    v = videos(ds_id, o, ep)[cam]
    t = v["t0"] + (f + 0.5) / o["fps"]
    with av.open(str(o["root"] / v["path"])) as c:
        s = c.streams.video[0]
        c.seek(max(int((t - 1) / s.time_base), 0), stream=s)
        img = None
        for fr in c.decode(s):
            img = fr
            if fr.time >= t - 1 / o["fps"]:
                break
    return img.to_image()


def frame_jpg(ds_id, cam, ep, f, w=320):
    """One camera frame as a JPEG w pixels wide (posters / stills: 320, start / end review: 640), cached on disk."""
    w = 640 if w > 320 else 320
    out = OUT / "cache/frames" / ds_id.replace("/", "__") / f"{cam}_{ep}_{f}{'' if w == 320 else f'_w{w}'}.jpg"
    if out.exists():
        return out.read_bytes()
    buf = io.BytesIO()
    decode_frame(ds_id, cam, ep, f).resize((w, w * 3 // 4)).save(buf, "JPEG", quality=78 if w == 320 else 85)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(buf.getvalue())
    return buf.getvalue()


# ---------- labels / specs ----------

def read_json(path, default):
    try:
        return json.load(open(path))
    except FileNotFoundError:
        return default


def write_json(path, obj, spec=False):
    tmp = Path(str(path) + ".tmp")
    if spec:  # same layout as the hand-written specs: one source per line
        tmp.write_text("[\n" + ",\n".join(" " + json.dumps(s, ensure_ascii=False) for s in obj) + "\n]\n")
    else:
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def set_label(ds_id, ep, patch):
    with lock:
        lab = read_json(LABELS, {})
        e = lab.setdefault(ds_id, {}).setdefault(str(ep), {})
        e.update(patch)
        for k in [k for k, v in e.items() if v in ("", [], None)]:
            del e[k]
        if not e:
            del lab[ds_id][str(ep)]
        if not lab[ds_id]:
            del lab[ds_id]
        write_json(LABELS, lab)
        return e


def spec_path(name):
    p = (SPECS / name).resolve()
    assert p.parent == SPECS.resolve() and p.suffix == ".json" and p != LABELS.resolve(), name
    return p


def built(spec):
    """A spec whose dataset was built is read-only: its sources carry "built" (the rebuild writes it)."""
    return next((x["built"] for x in spec if x.get("built")), "")


def draft(name):
    spec = json.load(open(spec_path(name)))
    assert not built(spec), f"{name} 已构建（{built(spec)}），只读；要改请另存为新名字"
    return spec


def spec_list():
    out = []
    for p in sorted(SPECS.glob("*.json")):
        try:
            s = json.load(open(p))
        except ValueError:
            continue
        if isinstance(s, list) and s and all(isinstance(x, dict) and "repo" in x for x in s):
            out.append(dict(name=p.name, sources=[ds_id_of(x) for x in s], segments=any("segments" in x for x in s), built=built(s)))
    return out


def rule_eps(o, source, reset_tol, to_target, snap_rule):
    """The rule's cut for every episode of one source (what review_page.py shows)."""
    start_s = {int(k): v for k, v in source.get("start_s", {}).items()}
    out = []
    for ep in o["eps"].index:
        a, s = ep_arrays(o, ep)
        f, e = keep_range(a, s, list(range(12)), 0.2, 2.0, reset_tol)
        if to_target:
            f = reach_start(a, s, f, e)
        f = min(f + round(start_s.get(int(ep), 0) * o["fps"]), e - 1)
        sn = snaps(a, s, 0, len(a))
        pf, pe, pdrop = propose(f, e, [x for x in sn if f <= x[0] < e]) if snap_rule else (f, e, False)
        out.append(dict(ep=int(ep), n=len(a), first=f, end=e, pfirst=pf, pend=pe, pdrop=bool(pdrop), snaps=sn,
                        pauses=pauses(a, f, e), arm=first_arm(a)))
    return out


def range_q(ds_id, ep, a, s, f, e):
    """report.py quality of the kept frames [f, e) vs the human demos: [q, smooth, speed, idle]. The task end is the first
    复位 frame (episode_end.csv) when it lies inside the kept part; else speed is NaN (not counted): the kept part is not a
    whole task, e.g. a takeover segment."""
    try:
        r = ends_of(ds_id).loc[ep]
        whole = r.how == "reset" and f <= r.end_frame < e
    except Exception:  # no fine9 for this dataset (e.g. no wrist cameras): quality without the speed term
        whole = False
    t = report.trial(s[f:e], a[f:e], None, int(r.end_frame) - f if whole else None, "reset" if whole else None)
    q, sub = report.quality(pd.DataFrame([t]), ref())
    return [float(q[0]), *map(float, sub.iloc[0][["smooth", "speed", "idle"]])]


def seg_cards(name, source, labels):
    """One card per segment of a segment source (takeover corrections); the "rule" range is the segment as first
    written (spec_orig), labels are keyed "<ep>.<segment>"."""
    ds_id, orig = ds_id_of(source), OUT / "spec_orig" / name
    o = load(ds_id)
    first = next(s for s in json.load(open(orig)) if ds_id_of(s) == ds_id) if orig.exists() else source
    out = []
    for k, segs in source["segments"].items():
        a, s = ep_arrays(o, int(k))
        for i, (f, e) in enumerate(first["segments"][k]):
            cur = segs[i]
            out.append(dict(ep=int(k), seg=i, n=len(a), first=f, end=e, pfirst=f, pend=e, pdrop=False, snaps=snaps(a, s, 0, len(a)),
                            pauses=pauses(a, *cur), arm=first_arm(a), q=range_q(ds_id, int(k), a, s, *cur), ds=ds_id, repo=source["repo"], video=videos(ds_id, o, int(k)),
                            label=labels.get(ds_id, {}).get(f"{k}.{i}", {}),
                            edit=dict(range=cur, cut=[], drop=i in source.get("drop_seg", {}).get(k, []))))
    return out


def review(name, reset_tol, to_target, snap_rule):
    spec, labels, out = json.load(open(spec_path(name))), read_json(LABELS, {}), []
    for source in spec:
        if "segments" in source:
            out += seg_cards(name, source, labels)
            continue
        ds_id = ds_id_of(source)
        o = load(ds_id)
        rng, cut, drop = source.get("range", {}), source.get("cut", {}), set(source.get("drop", []))
        for r in rule_eps(o, source, reset_tol, to_target, snap_rule):
            k = str(r["ep"])
            lab = labels.get(ds_id, {}).get(k, {})
            a, s = ep_arrays(o, r["ep"])
            r.update(ds=ds_id, repo=source["repo"], video=videos(ds_id, o, r["ep"]), label=lab,
                     q=range_q(ds_id, r["ep"], a, s, *(rng.get(k) or (r["pfirst"], r["pend"]))),
                     edit=dict(range=rng.get(k), cut=cut.get(k, []), drop=r["ep"] in drop))
            out.append(r)
    return dict(spec=name, fps=30, episodes=out, sources=[dict(repo=s["repo"], ds=ds_id_of(s), dst=s.get("dst", "")) for s in spec],
                rule=next((s["rule"] for s in spec if "rule" in s), None))


def edit_spec(name, ds, ep, edit, seg=None):
    """edit = {a, b, cuts, drop} writes this episode's exact range; edit = None resets it to the original spec.
    seg = index of the segment in a segment source: its [a, b] goes into "segments", drop into "drop_seg"."""
    p, k = spec_path(name), str(ep)
    with lock:
        spec = draft(name)
        orig = OUT / "spec_orig" / name
        if not orig.exists():  # first write ever: keep the hand-written version for "reset"
            orig.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(p, orig)
        src = next(s for s in spec if ds_id_of(s) == ds)  # not by repo: set1 / set2 of one eval share it
        if seg is not None:
            if edit is None:
                o = next(s for s in json.load(open(orig)) if ds_id_of(s) == ds)
                (a, b), drop = o["segments"][k][seg], seg in o.get("drop_seg", {}).get(k, [])
            else:
                a, b, drop = int(edit["a"]), int(edit["b"]), bool(edit["drop"])
            assert 0 <= a < b, (a, b)
            src["segments"][k][seg] = [a, b]
            sd = src.setdefault("drop_seg", {})
            d = set(sd.get(k, [])) - {seg} | ({seg} if drop else set())
            if d:
                sd[k] = sorted(d)
            else:
                sd.pop(k, None)
            if not sd:
                del src["drop_seg"]
            write_json(p, spec, spec=True)
            return dict(range=[a, b], cut=[], drop=drop)
        if edit is None:
            o = next((s for s in json.load(open(orig)) if ds_id_of(s) == ds), {})
            edit = dict(range=o.get("range", {}).get(k), cuts=o.get("cut", {}).get(k, []), drop=ep in o.get("drop", []))
        else:
            assert 0 <= edit["a"] < edit["b"], edit
            cuts = sorted([max(c0, edit["a"]), min(c1, edit["b"])] for c0, c1 in edit["cuts"])
            edit = dict(range=[int(edit["a"]), int(edit["b"])], cuts=[c for c in cuts if c[0] < c[1]], drop=bool(edit["drop"]))
        for key, val in (("range", edit["range"]), ("cut", edit["cuts"])):
            d = src.setdefault(key, {})
            if val:
                d[k] = val
            else:
                d.pop(k, None)
            if not d:
                del src[key]
        drop = set(src.get("drop", [])) - {ep} | ({ep} if edit["drop"] else set())
        if drop:
            src["drop"] = sorted(drop)
        else:
            src.pop("drop", None)
        write_json(p, spec, spec=True)
        return dict(range=edit["range"], cut=edit["cuts"], drop=edit["drop"])


# ---------- rebuild ----------

def git_info():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO, capture_output=True,
                                text=True).stdout.strip())
    return dict(commit=head, dirty=dirty)


def freeze(name, rule):
    """Write the exact range of every episode into the spec (edited ones keep theirs, the rest get the rule's),
    so the rebuild is exactly what the page shows whatever the CLI defaults are."""
    p = spec_path(name)
    with lock:
        spec = draft(name)
        for source in spec:
            if "segments" in source:
                continue
            o = load(ds_id_of(source))
            rng, drop = source.setdefault("range", {}), set(source.get("drop", []))
            for r in rule_eps(o, source, rule["reset_tol"], rule["to_target"], rule["snap_rule"]):
                k = str(r["ep"])
                if k not in rng:
                    rng[k] = [r["pfirst"], r["pend"]]
                    if r["pdrop"]:
                        drop.add(r["ep"])
            if drop:
                source["drop"] = sorted(drop)
            source["rule"] = rule
        write_json(p, spec, spec=True)
        return spec


def rebuild(name, rule, dsts, overwrite, arm_only):
    """dsts = {repo: dst name}; sources with the same dst are merged into one dataset. Starts one detached
    (setsid) trim_stagnant_frames.py per dst; logs in outputs/dataset_viewer/builds."""
    busy = building()
    groups = {}
    for repo, dst in dsts.items():
        assert re.fullmatch(r"[A-Za-z0-9._-]+", dst), f"bad name {dst}"
        assert dst not in busy, f"{dst} is being built right now"
        groups.setdefault(dst, []).append(repo)
    spec = freeze(name, rule)
    jobs, ts, git = [], time.strftime("%Y%m%d_%H%M%S"), git_info()
    with lock:  # remember each source's dst in the spec; from now on it is read-only
        for s in spec:
            if s["repo"] in dsts:
                s["dst"] = dsts[s["repo"]]
            s["built"] = f"{ts} git {git['commit'][:8]}{' (dirty)' if git['dirty'] else ''}"
        write_json(spec_path(name), spec, spec=True)
    (OUT / "builds").mkdir(parents=True, exist_ok=True)
    for dst, repos in groups.items():
        if (OWNER / dst).exists():
            assert overwrite, f"{dst} exists (tick overwrite: the old copy is renamed, not deleted)"
            os.rename(OWNER / dst, OWNER / f"{dst}.old_{ts}")
        base = OUT / "builds" / f"{ts}_{dst}"
        write_json(f"{base}.spec.json", [s for s in spec if s["repo"] in repos], spec=True)
        cmd = [PYTHON, "examples/xlerobot/trim_stagnant_frames.py", "--spec", f"{base}.spec.json",
               "--dst", f"wwqcleverghost/{dst}", "--reset_tol", str(rule["reset_tol"]), "--num_workers", "6"]
        cmd += ["--to_target"] * rule["to_target"] + ["--arm_only"] * arm_only
        env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
        with open(f"{base}.log", "w") as log:
            pid = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True).pid
        rec = dict(dst=dst, spec=name, cmd=" ".join(cmd), log=f"{base}.log", pid=pid, started=ts, git=git,
                   sources=repos, rule=rule, arm_only=arm_only)
        write_json(f"{base}.json", rec)
        jobs.append(rec)
    return jobs


def builds():
    out = []
    for f in sorted(glob.glob(str(OUT / "builds/*_*.json")))[::-1]:
        if f.endswith(".spec.json"):
            continue
        r = json.load(open(f))
        try:
            alive = "trim_stagnant_frames" in open(f"/proc/{r['pid']}/cmdline").read()
        except OSError:
            alive = False
        tail = open(r["log"], errors="ignore").read()[-6000:].replace("\r", "\n").split("\n")
        tail = [x for x in tail if x.strip()][-25:]
        r.update(running=alive, ok=any(x.startswith("wrote ") for x in tail), tail=tail)
        out.append(r)
        if len(out) == 8:
            break
    return out


# ---------- quality / eval ----------

def ref():
    if "ref" not in _cache:
        df, _ = report.trials(str(root_of(REF)), REF, fine9_of(REF))
        _cache["ref"] = {"rev_rate": float(df.rev_rate.median()), "task_s": float(df.task_s.median())}
    return _cache["ref"]


def scored(ds_id):
    """report.trials + quality per episode, cached with the dataset, its episode_end.csv and its notes."""
    o = load(ds_id)
    key = (id(ends_of(ds_id)), repr(report.notes(ds_id)))
    if o.get("trials", (None,))[0] != key:
        df, is_eval = report.trials(str(o["root"]), ds_id, fine9_of(ds_id))
        q, sub = report.quality(df, ref())
        o["trials"] = (key, (df.assign(q=q.values, q_smooth=sub.smooth.values, q_speed=sub.speed.values, q_idle=sub.idle.values),
                             is_eval))
    return o["trials"][1]


def _quality(ds_id):
    o = load(ds_id)
    m = {}
    for ep in o["eps"].index:
        a, s = ep_arrays(o, ep)
        m[int(ep)] = episode_metrics(a, o["fps"], s)
    flags = flag_outliers(m)
    df, is_eval = scored(ds_id)
    tr = df.set_index("ep")
    rows = [dict(ep=ep, **{k: v for k, v in x.items() if k != "final"}, rev_rate=tr.rev_rate.get(ep), q=tr.q.get(ep),
                 task_s=tr.task_s.get(ep), flags=flags.get(ep, [])) for ep, x in m.items()]
    report.rng = np.random.default_rng(0)  # same CI as running report.py on this dataset alone
    s = report.summarize(ds_id, df, False, ref())
    med = {k: float(np.median([r[k] for r in rows if r[k] is not None and not np.isnan(r[k])] or [np.nan]))
           for k in ("duration_s", "median_jerk", "p95_jerk", "max_velocity", "static_fraction", "max_pause_s", "rev_rate", "q")}
    return dict(id=ds_id, eval=is_eval, rows=rows, quality=[s["quality"], s["quality_lo"], s["quality_hi"]], ref=ref(),
                summary=dict(id=ds_id, n=len(rows), flagged=sum(bool(r["flags"]) for r in rows),
                             quality=[s["quality"], s["quality_lo"], s["quality_hi"]], **med))


def fail_time(st, ac, fps):
    """Rough moment a failed trial went wrong: the end of its last grasp (tape dropped / released), else 3 s before the end."""
    ends = [e for g in GR.values() for _, e in runs((ac[:, g] < st[:, g] - 2.0) & (st[:, g] > 4))]
    return max(max(ends) - fps // 2, 0) if ends else max(len(st) - 3 * fps, 0)


def _evaluation(ds_id):
    o = load(ds_id)
    df, is_eval = scored(ds_id)
    assert is_eval, f"{ds_id} has no success.csv"
    report.rng = np.random.default_rng(0)
    s = report.summarize(ds_id, df, True, ref())
    _, k, n = report.completion(df)
    stages = [dict(stage=st, k=int(ki), n=int(ni), rate=(ki + 1) / (ni + 2), ci=report.wilson(ki, ni))
              for st, ki, ni in zip(report.STAGES, k, n)]
    trials = []
    for _, r in df.iterrows():
        a, st = ep_arrays(o, int(r.ep))
        # top = the stage the trial got to (entered, not passed; 8 with success = all passed); top_by = label / note / rule;
        # rule_top = the furthest stage the rule alone saw (episode_end.csv), to check the y/n label against
        trials.append(dict(ep=int(r.ep), label=int(o["success"].get(int(r.ep), 0)), top=int(r.top), top_by=r.top_by, rule_top=int(r.rule_top),
                           success=int(r.success), q=r.q, q_smooth=r.q_smooth, q_speed=r.q_speed, q_idle=r.q_idle,
                           task_s=r.task_s, rev_rate=r.rev_rate, idle_frac=r.idle_frac, n=len(a),
                           fail=None if r.success else fail_time(st, a, o["fps"])))
    ci = lambda k, lo, hi: [s[k], s[lo], s[hi]]  # noqa: E731
    out = dict(id=ds_id, n=len(df), success=s["success"], stages=stages,
               completion=ci("completion", "completion_lo", "completion_hi"), quality=ci("quality", "quality_lo", "quality_hi"),
               total=ci("total", "total_lo", "total_hi"), success_rate=ci("success_rate", "success_lo", "success_hi"))
    return dict(out, trials=trials, summary=out, weights=dict(completion=report.W_COMPLETION, quality=report.W_QUALITY))


# Scores are cached on disk (outputs/dataset_viewer/cache/scores) until the dataset's files or a scoring script change,
# so the history tables open at once; a background thread fills in what is missing.
CODE = [REPO / f for f in ("docs/workflows/eval-scoring/report.py", "docs/workflows/eval-scoring/score.py",
                           "docs/workflows/eval-scoring/mark_end.py", "docs/workflows/eval-scoring/smooth.py",
                           "src/lerobot/scripts/lerobot_dataset_quality.py")]
CURATE_CODE = CODE + [REPO / f for f in ("docs/workflows/dataset-viewer/curate.py", "docs/workflows/handover-dataset-curation/review_page.py",
                                          "docs/workflows/handover-dataset-curation/ep_score.py")]
SCORE_VERSION = 3  # bump when _quality / _evaluation change what they return. 2 (2026-11-14): 9 fine9 stages for everything; 3: rule_top per trial
score_lock = threading.Lock()  # report.rng is global: one scoring at a time
_failed = {}


def score_key(ds_id, kind="quality"):
    root = root_of(ds_id)
    # episode_end.csv of the dataset and of the human reference (stages, task ends) and the dataset's notes (a note can
    # name the failure stage) are part of the score
    files = sorted(glob.glob(str(root / "data/*/*.parquet"))) + [str(root / "meta/info.json"), str(root / "success.csv"),
                                                                  mark_end.end_file(str(root)), str(root_of(REF) / "meta/info.json"),
                                                                  mark_end.end_file(str(root_of(REF)))]
    stamp = [(f, os.path.getmtime(f) if os.path.exists(f) else 0) for f in files] + [os.path.getmtime(f) for f in (CURATE_CODE if kind == "curate" else CODE)] + [SCORE_VERSION, repr(report.notes(ds_id))]
    return hashlib.md5(repr(stamp).encode()).hexdigest()


def cached(kind, ds_id, compute=True):
    # the version is in the file name: scores of the 5-stage rule (version 1, no suffix) stay on disk next to these
    path = OUT / "cache/scores" / f"{ds_id.replace('/', '__')}.{kind}.v{SCORE_VERSION}.json"
    try:
        c = json.load(open(path))
        if c["key"] == score_key(ds_id, kind):
            return c["value"]
    except (FileNotFoundError, ValueError, KeyError):
        pass
    if not compute:
        return None
    with score_lock:
        value = jsonable({"quality": _quality, "eval": _evaluation, "curate": _curate}[kind](ds_id))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {"key": score_key(ds_id, kind), "value": value})  # key after computing: that may write episode_end.csv
    return value


def _curate(ds_id):
    """curate.py metrics of every episode (arm arrays + first / last head-camera frame)."""
    o = load(ds_id)
    head, rows = o["cams"][0], []
    for ep in o["eps"].index:
        a, s = ep_arrays(o, ep)
        start, end = (np.asarray(decode_frame(ds_id, head, int(ep), f).convert("RGB")) for f in (0, len(a) - 1))
        rows.append(dict(ep=int(ep), **curate.episode(a, s, o["fps"]), **curate.vision(start, end)))
    return dict(id=ds_id, fps=o["fps"], rows=rows)


def curate_run(ids, preset):
    """Same evaluation for the web page and curate.py: rows (kept, reasons), cumulative counts, the reference medians."""
    p = curate.full(preset)
    metrics = {i: cached("curate", i)["rows"] for i in ids}
    refs = {k: float(np.median([m[col] for m in cached("curate", p[k]["ref"])["rows"]]))
            for k, col in (("rev", "rev_rate"), ("jerk", "jerk")) if p[k]["on"] and p[k].get("ref")}
    labels = read_json(LABELS, {})
    force = {i: {int(e): v["force"] for e, v in labels.get(i, {}).items() if v.get("force")} for i in ids}
    manual = {i: {int(e): v["manual"] for e, v in labels.get(i, {}).items() if v.get("manual")} for i in ids}
    rows, steps = curate.evaluate(metrics, preset, refs, force, manual)
    for r in rows:
        r["label"] = labels.get(r["ds"], {}).get(str(r["ep"]), {})
    return dict(rows=rows, steps=steps, refs=refs, preset=p)


def curate_spec(ids, preset, name, preset_name=""):
    """Trim spec with the kept episodes of each dataset, whole (they are already trimmed): range [0, n), the rest dropped."""
    assert re.fullmatch(r"[A-Za-z0-9._-]+", name), f"bad spec name {name}"
    p = spec_path(f"{name}.json")
    assert not p.exists(), f"{p.name} exists, pick another name"
    res, spec = curate_run(ids, preset), []
    for ds in ids:
        rows = [r for r in res["rows"] if r["ds"] == ds]
        src = {"repo": f"wwqcleverghost/{ds.split('/')[0]}"}
        if "/" in ds:
            src["root"] = str(root_of(ds))
        src["note"] = (f"curated {time.strftime('%Y-%m-%d')} with preset {preset_name or '-'}: " +
                       json.dumps({k: v for k, v in res["preset"].items() if v["on"]}, ensure_ascii=False))
        src["drop"] = [r["ep"] for r in rows if not r["kept"]]
        src["range"] = {str(r["ep"]): [0, r["n"]] for r in rows if r["kept"]}
        src["dst"] = name  # one merged dataset by default; the rebuild dialog can change it
        spec.append(src)
    write_json(p, spec, spec=True)
    return p.name


def save_preset(name, preset):
    assert re.fullmatch(r"[A-Za-z0-9._\-\u4e00-\u9fff]+", name), f"bad preset name {name}"
    curate.PRESETS.mkdir(exist_ok=True)
    write_json(curate.PRESETS / f"{name}.json", curate.full(preset))
    return curate.presets()


def with_labels(ds_id, value, key):
    labels = read_json(LABELS, {}).get(ds_id, {})
    for r in value[key]:
        r["label"] = labels.get(str(r["ep"]), {})
    return value


def quality(ds_id):
    return with_labels(ds_id, cached("quality", ds_id), "rows")


def evaluation(ds_id):
    v = with_labels(ds_id, cached("eval", ds_id), "trials")
    return dict(v, reviewed=read_json(LABELS, {}).get(ds_id, {}).get(REVIEWED, {}).get("at"))


def version(ds_id):
    m = re.match(r"(?:eval-)?v(\d+)-", ds_id)  # test sets carry an eval- prefix (naming README, 2026-10-30)
    return int(m[1]) if m else 0


def errmsg(e):
    """Short text for the page; data that is not on this machine (videos not downloaded) is said plainly."""
    return f"这台机器上缺少文件：{Path(e.filename).name}" if isinstance(e, FileNotFoundError) and e.filename else f"{type(e).__name__}: {e}"


_worker = {"thread": None, "todo": []}


def history(kind):
    """Summary row of every dataset of this kind (training/demo or eval); missing ones are computed in the background."""
    busy, rows, pending = building(), [], []
    for d in scan():
        if is_eval(d["root"]) != (kind == "eval") or d["id"].split("/")[0] in busy:
            continue
        err = _failed.get((kind, d["id"]))
        if err and err[0] == score_key(d["id"], kind):  # retried once the data or a scoring script changes
            rows.append(dict(id=d["id"], version=version(d["id"]), error=err[1]))
            continue
        v = cached(kind, d["id"], compute=False)
        if v is None:
            pending.append(d["id"])
        else:
            rows.append(dict(v["summary"], version=version(d["id"])))
    if pending:
        with lock:
            # merged, not replaced: the eval and the training-set tables poll in turn and must not drop each other's queue
            _worker["todo"] = list(dict.fromkeys(_worker["todo"] + [(kind, i) for i in pending]))
            if not (_worker["thread"] and _worker["thread"].is_alive()):
                _worker["thread"] = threading.Thread(target=fill, daemon=True)
                _worker["thread"].start()
    labels = read_json(LABELS, {})
    for r in rows:
        r["reviewed"] = labels.get(r["id"], {}).get(REVIEWED, {}).get("at")
    return dict(kind=kind, rows=rows, pending=pending)


def fill():
    while True:
        with lock:
            if not _worker["todo"]:
                return
            kind, ds_id = _worker["todo"].pop(0)
        try:
            cached(kind, ds_id)
            _failed.pop((kind, ds_id), None)
        except Exception as e:
            _failed[(kind, ds_id)] = (score_key(ds_id, kind), errmsg(e))


# ---------- http ----------

def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if math.isnan(x) or math.isinf(x) else float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def source_of(ds_id):
    src = {"repo": f"wwqcleverghost/{ds_id.split('/')[0]}"}
    if "/" in ds_id:
        src["root"] = str(root_of(ds_id))
    return src


def new_spec(dst, ds_id):
    """A draft trim spec of one raw recording, named after the dataset it will build."""
    assert re.fullmatch(r"[A-Za-z0-9._-]+", dst), f"bad name {dst}"
    p = spec_path(f"{dst}.json")
    assert not p.exists(), f"{p.name} 已存在"
    write_json(p, [source_of(ds_id)], spec=True)
    return dict(name=p.name)


def save_as(name, dst):
    """Copy of a spec (e.g. a built, read-only one) as a new draft for another dataset."""
    assert re.fullmatch(r"[A-Za-z0-9._-]+", dst), f"bad name {dst}"
    p = spec_path(f"{dst}.json")
    assert not p.exists(), f"{p.name} 已存在"
    spec = json.load(open(spec_path(name)))
    for x in spec:
        x.pop("built", None); x.pop("dst", None)
        x["note"] = f"copied from {name} on {time.strftime('%Y-%m-%d')}" + (f"; {x['note']}" if x.get("note") else "")
    write_json(p, spec, spec=True)
    return dict(name=p.name)


def review_ds(ds_id):
    """Review mode: every episode of one dataset, whole, read-only (labels only)."""
    o, labels = load(ds_id), read_json(LABELS, {}).get(ds_id, {})
    out = []
    for ep in o["eps"].index:
        a, s = ep_arrays(o, ep)
        n = len(a)
        out.append(dict(ep=int(ep), n=n, first=0, end=n, pfirst=0, pend=n, pdrop=False, snaps=snaps(a, s, 0, n), pauses=pauses(a, 0, n),
                        arm=first_arm(a), q=range_q(ds_id, ep, a, s, 0, n), ds=ds_id, repo=source_of(ds_id)["repo"], video=videos(ds_id, o, int(ep)),
                        label=labels.get(str(ep), {}), edit=dict(range=None, cut=[], drop=False)))
    return dict(spec=None, fps=o["fps"], episodes=out, sources=[dict(repo=source_of(ds_id)["repo"], ds=ds_id, dst="")], rule=None)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if not self.path.startswith(("/video", "/api/frame", "/api/builds")):
            sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def send(self, code, body, ctype="application/json", headers=()):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def api(self, fn):
        try:
            body = json.dumps(jsonable(fn()), ensure_ascii=False, allow_nan=False).encode()
        except Exception as e:  # shown on the page
            import traceback
            traceback.print_exc()
            return self.send(500, json.dumps({"error": errmsg(e), "detail": f"{type(e).__name__}: {e}"}, ensure_ascii=False).encode())
        try:
            self.send(200, body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[-1] for k, v in parse_qs(u.query).items()}
        static = {"/": ("index.html", "text/html"), "/index.html": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript")}
        if u.path in static:
            f, t = static[u.path]
            return self.send(200, (HERE / f).read_bytes(), t + "; charset=utf-8", [("Cache-Control", "no-cache")])
        if u.path == "/video":
            return self.video(q)
        if u.path == "/api/frame":
            try:
                body = frame_jpg(q["id"], q["cam"], int(q["ep"]), int(q["f"]), int(q.get("w", 320)))
            except Exception as e:
                return self.send(404, str(e).encode(), "text/plain")
            try:
                return self.send(200, body, "image/jpeg", [("Cache-Control", "max-age=86400")])
            except (BrokenPipeError, ConnectionResetError):
                return
        routes = {
            "/api/datasets": lambda: dict(datasets=ds_list(), git=git_info()),
            "/api/episodes": lambda: episodes(q["id"]),
            "/api/curves": lambda: curves(q["id"], int(q["ep"])),
            "/api/stages": lambda: stages(q["id"], int(q["ep"]), q["rule"]),
            "/api/stageview": lambda: stage_view(q["id"], q.get("src", "live")),
            # std9 (the reference) stays on the command line (--compare); the page shows fine9, what training uses
            "/api/stage_rules": lambda: {k: dict(names=v[0], desc=v[2], vision=v[3]) for k, v in stage_labels.RULES.items() if k != "std9"},
            "/api/specs": spec_list,
            "/api/review": lambda: review_ds(q["ds"]) if q.get("ds") else review(q["spec"], float(q.get("reset_tol", 10)),
                                                                                  q.get("to_target") == "1", q.get("snap_rule") == "1"),
            "/api/builds": builds,
            "/api/quality": lambda: quality(q["id"]),
            "/api/eval": lambda: evaluation(q["id"]),
            "/api/history": lambda: history(q["kind"]),
            # the model table docs/models.csv (docs/workflows/sync/models.py), as it is
            "/api/models": lambda: dict(rows=pd.read_csv(REPO / "docs/models.csv", dtype=str, keep_default_na=False).to_dict("records")),
            "/api/model_batches": lambda: dict(rows=read_batches().to_dict("records")),
            "/api/curate/presets": lambda: dict(presets=curate.presets(), rules=curate.RULES, default=curate.DEFAULT),
        }
        if u.path in routes:
            return self.api(routes[u.path])
        self.send(404, b"not found", "text/plain")

    def do_POST(self):
        u = urlparse(self.path)
        b = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        routes = {
            "/api/label": lambda: set_label(b["id"], b["ep"], b["patch"]),  # ep or "<ep>.<segment>"
            "/api/stage_edit": lambda: set_stage_edit(b["id"], int(b["ep"]), b["stage"], b.get("start")),
            "/api/review/edit": lambda: edit_spec(b["spec"], b["ds"], int(b["ep"]), b.get("edit"), b.get("seg")),
            "/api/rebuild": lambda: rebuild(b["spec"], b["rule"], b["dsts"], b.get("overwrite", False), b.get("arm_only", False)),
            "/api/spec/new": lambda: new_spec(b["dst"], b["id"]),
            "/api/spec/saveas": lambda: save_as(b["spec"], b["dst"]),
            "/api/model_batches": lambda: edit_batch(b.get("i"), b.get("col"), b.get("text", "")),
            "/api/curate/run": lambda: curate_run(b["ids"], b["preset"]),
            "/api/curate/spec": lambda: dict(name=curate_spec(b["ids"], b["preset"], b["name"], b.get("preset_name", ""))),
            "/api/curate/preset": lambda: save_preset(b["name"], b["preset"]),
        }
        if u.path in routes:
            return self.api(routes[u.path])
        self.send(404, b"not found", "text/plain")

    def video(self, q):
        """A dataset's own mp4 with HTTP Range (the browser seeks with it; raw recordings keep the moov at the end)."""
        try:
            root = root_of(q["id"])
            # inside the dataset by its path ("..", absolute paths refused), not by where symlinks point: a dataset may
            # link its videos/ to another one (eval-v6-flow_h16_s8_first30 -> eval-v6-flow_h16_s8)
            p = Path(os.path.normpath(root / q["p"]))
            assert p.is_relative_to(root) and p.suffix == ".mp4"
            size = p.stat().st_size
        except Exception:
            return self.send(404, b"no video", "text/plain")
        start, end = 0, size - 1
        m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if m and (m[1] or m[2]):
            start, end = (int(m[1]), int(m[2] or size - 1)) if m[1] else (size - int(m[2]), size - 1)
            # at most 2 MB per answer: the browser has 6 connections per host, and a player that streams a whole
            # 100 MB file would hold one; with short answers dozens of players share them (it asks for the rest itself)
            end = min(end, size - 1, start + (2 << 20) - 1)
        n = end - start + 1
        try:
            self.send_response(206 if m else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(n))
            self.send_header("Cache-Control", "max-age=31536000, immutable")  # the url carries the file's mtime
            if m:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with open(p, "rb") as f:
                f.seek(start)
                while n > 0:
                    chunk = f.read(min(n, 1 << 20))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    n -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass


def selfcheck():
    assert built([{"repo": "a"}, {"repo": "b", "built": "x"}]) == "x" and built([{"repo": "a"}]) == ""
    assert role("v1-handover1", OUT) == "raw"
    assert jsonable({"a": float("nan"), "b": np.int64(3), "c": [np.float32(1.5)]}) == {"a": None, "b": 3, "c": [1.5]}
    # fail_time: left gripper holds the tape (command 1, state 8) frames 10-40, then drops it
    st, ac = np.zeros((100, 12)), np.zeros((100, 12))
    st[:, 5], ac[:, 5] = 20, 20
    st[10:40, 5], ac[10:40, 5] = 8, 1
    assert fail_time(st, ac, 30) == 40 - 15, fail_time(st, ac, 30)
    assert fail_time(np.zeros((200, 12)), np.zeros((200, 12)), 30) == 110
    assert version("v6-handover-curated") == 6 and version("v10-x") == 10 and version("handover2") == 0
    assert version("eval-v4-flow_h16_s8") == 4 and version("scores-v4-v5") == 0
    stage_labels.selfcheck()
    global BATCHES  # edit_batch on a scratch copy: editing _zh empties _en, an emptied row goes, a new row is added
    keep, BATCHES = BATCHES, Path(tempfile.mkdtemp()) / "b.csv"
    try:
        cols = ["batch_zh", "batch_en", "dates", "models", "what_zh", "why_zh", "result_zh", "what_en", "why_en", "result_en"]
        pd.DataFrame([dict.fromkeys(cols, "x")]).to_csv(BATCHES, index=False)
        r = edit_batch(0, "why_zh", " y ")["rows"][0]
        assert r["why_zh"] == "y" and r["why_en"] == "" and r["what_en"] == "x", r
        assert len(edit_batch(None, None, "")["rows"]) == 2
        for c in BATCH_ZH:
            rows = edit_batch(0, c, "")["rows"]
        assert len(rows) == 1 and rows[0]["batch_zh"] == "", rows
    finally:
        shutil.rmtree(BATCHES.parent)
        BATCHES = keep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8770)))
    ap.add_argument("--host", default="127.0.0.1", help="listen address; use the Tailscale IP to open it on a phone (no login, so never 0.0.0.0)")
    x = ap.parse_args()
    selfcheck()
    print(f"dataset viewer on http://{x.host}:{x.port}", flush=True)
    ThreadingHTTPServer((x.host, x.port), Handler).serve_forever()
