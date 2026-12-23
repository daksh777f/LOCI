"""A page on which a person judges the pictures of ``audit.py``.

The answers map to the verdicts that ``audit.py`` fixed beforehand. The page does not show the AI
model's verdict, the detector's score or the distance to the annotations. The person sees more than
the model did: the full-size picture instead of a 420-pixel one, a close-up of the box, and the room
about one second before and after.

The first version of the page asked in one step whether the object is real and whether a blue box is
drawn around it. In 24 of the 30 places that got the answer "real, with a blue box", no blue box
touches the detection, so that pass is not used (it is kept in first_pass/). Now the page asks only
what is in the box. It asks about an annotated object in a second step, and only where the drawing
of one meets the detection. Three practice places from the development rooms come first.

    python -m benchmarks.absence.judge prepare   # fetch the pictures
    python -m benchmarks.absence.judge serve     # http://127.0.0.1:8765
    python -m benchmarks.absence.judge collect   # put the verdicts in absence_audit.json

Pictures and answers go to benchmarks/data/absence/audit/person/, which is not committed. The
verdicts of both passes and of the model go to benchmarks/results/absence_audit.json.
"""

from __future__ import annotations

import io
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageDraw

from benchmarks.absence.audit import EDGES
from benchmarks.absence.audit import OUT as AUDIT
from benchmarks.absence.classes import CLASSES
from benchmarks.absence.freeze_rooms import OUT as ROOMS
from benchmarks.absence.freeze_rooms import urls
from benchmarks.absence.geometry import Views, corners, quarter_turns
from benchmarks.absence.process_rooms import _stamp
from benchmarks.absence.remote import DATA, RemoteZip, spend

HERE = DATA / "audit" / "person"
ANSWERS = HERE / "answers.json"
VERDICTS = ("there", "annotated", "mirror", "other", "unclear")
VIEWS = ("box", "zoom", "before", "after")
PLACES = HERE / "places.json"
PRACTICE = (5, 6, 4)  # places of the development audit where the answer is plain
NAMES = {
    "cabinet_shelf": "cabinet or shelf",
    "tv_monitor": "TV or monitor",
    "washer": "washing machine",
}
PORT = 8765
WIDTH = 640  # of the pictures in which the detections are given
_lock = Lock()


def sampled() -> list[dict]:
    return json.loads(AUDIT.read_text())["sampled"]


def outlines(p: dict, a: dict, width: int) -> list[list[tuple[float, float, float, float]]]:
    """The visible edges of each annotated object of the class, in pixels of the picture."""
    view = Views(a, np.array([p["frame"]]))
    scale = width / view.w
    out = []
    for k in np.flatnonzero(a["box_class"] == CLASSES.index(p["class"])):
        q = view.project(corners(a["box_center"][k], a["box_size"][k], a["box_axes"][k]))[0]
        lines = [(q[i], q[j]) for i, j in EDGES if min(q[i, 2], q[j, 2]) > 0.1]
        out.append([(*(s[:2] * scale), *(e[:2] * scale)) for s, e in lines])
    return out


def meets(lines: list[tuple], box: list[float], size: tuple[int, int]) -> bool:
    """Whether the drawing of one annotated object and the detection overlap in the picture."""
    xy = np.array([(x0 + (x1 - x0) * s, y0 + (y1 - y0) * s)
                   for x0, y0, x1, y1 in lines for s in np.linspace(0, 1, 50)])  # fmt: skip
    xy = xy[((xy >= 0) & (xy <= size)).all(1)] if len(xy) else xy
    if not len(xy):
        return False
    (x0, y0), (x1, y1) = xy.min(0), xy.max(0)
    return bool(x0 < box[2] and x1 > box[0] and y0 < box[3] and y1 > box[1])


def rays_that_hit(p: dict, a: dict, side: int = 40) -> float:
    """Share of the rays through the detection that enter an annotated object of the class.

    Unlike ``meets`` it also works when the edges of a large object lie outside the picture.
    """
    view = Views(a, np.array([p["frame"]]))
    fx, fy, cx, cy = view.K[0][2:6]
    x0, y0, x1, y1 = np.array(p["box"]) * view.w / WIDTH
    part = (np.arange(side) + 0.5) / side
    u, v = (g.ravel() for g in np.meshgrid(x0 + part * (x1 - x0), y0 + part * (y1 - y0)))
    rays = np.c_[(u - cx) / fx, (v - cy) / fy, np.ones(len(u))] @ view.R[0]
    hit = np.zeros(len(rays), bool)
    for k in np.flatnonzero(a["box_class"] == CLASSES.index(p["class"])):
        axes, half = a["box_axes"][k], a["box_size"][k] / 2
        start, step = axes @ (view.org[0] - a["box_center"][k]), rays @ axes.T
        step = np.where(np.abs(step) < 1e-9, 1e-9, step)
        ends = np.stack([(-half - start) / step, (half - start) / step])
        enter, leave = ends.min(0).max(1), ends.max(0).min(1)
        hit |= (leave >= enter) & (leave > 0)
    return float(hit.mean())


def close_up(im: Image.Image, box: list[float]) -> Image.Image:
    """The box with some of its surroundings, enlarged."""
    x0, y0, x1, y1 = box
    pad = max(40.0, 0.35 * max(x1 - x0, y1 - y0))
    part = im.crop(
        (
            int(max(0, x0 - pad)),
            int(max(0, y0 - pad)),
            int(min(im.size[0], x1 + pad)),
            int(min(im.size[1], y1 + pad)),
        )
    )
    f = 640 / max(part.size)
    return part.resize((round(part.size[0] * f), round(part.size[1] * f)), Image.Resampling.LANCZOS)


def pictures(video: str, fold: str, places: list[dict]) -> tuple[dict[str, bool], int]:
    """Write the views of each place in one recording.

    Returns, for each place, whether an annotated object meets the detection, and the bytes fetched.
    """
    rgb = RemoteZip(urls(fold, video)["rgb"])
    names = [n for n in rgb.members if n.endswith(".png")]
    with np.load(DATA / "rooms" / f"{video}.npz") as z:
        a = {k: z[k] for k in z.files}
    blue = {}
    for p in places:
        turns = 90 * quarter_turns(a["R"][p["frame"]])

        def write(im: Image.Image, view: str, p: dict = p, turns: int = turns) -> None:
            im.rotate(turns, expand=True).save(HERE / f"{p['key']}_{view}.jpg", quality=92)

        for view, shift in (("box", 0.0), ("before", -1.0), ("after", 1.0)):
            name = min(names, key=lambda n: abs(_stamp(n) - p["time"] - shift))  # noqa: B023
            im = Image.open(io.BytesIO(rgb.get(name))).convert("RGB")
            if view == "box":
                near = [o for o in outlines(p, a, im.size[0]) if meets(o, p["box"], im.size)]
                blue[p["key"]] = bool(near)
                both = im.copy()
                for line in (x for o in near for x in o):
                    ImageDraw.Draw(both).line(line, fill=(40, 120, 255), width=3)
                for picture in (im, both):
                    ImageDraw.Draw(picture).rectangle(p["box"], outline=(255, 60, 0), width=4)
                write(both, "blue")
                write(close_up(im, p["box"]), "zoom")
            write(im, view)
    return blue, rgb.got


def prepare() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    rooms = json.loads(ROOMS.read_text())
    fold = {r["video"]: r["fold"] for k, v in rooms.items() if k != "seed" for r in v}
    trial = json.loads((DATA / "audit" / "development.json").read_text())["sampled"]
    places = [{**p, "key": f"practice{p['id']}"} for i in PRACTICE for p in trial if p["id"] == i]
    places += [{**p, "key": str(p["id"])} for p in sampled()]
    by_video: dict[str, list[dict]] = defaultdict(list)
    for p in places:
        by_video[p["video"]].append(p)
    blue, total = {}, 0
    with ThreadPoolExecutor(6) as pool:
        for found, got in pool.map(lambda v: pictures(v, fold[v], by_video[v]), by_video):
            blue |= found
            total += got
            spend(got)
    listed = [
        {"id": p["key"], "name": NAMES.get(p["class"], p["class"]), "blue": blue[p["key"]]}
        for p in places
    ]
    PLACES.write_text(json.dumps(listed, indent=1) + "\n")
    met = sum(p["blue"] for p in listed if p["id"].isdigit())
    print(f"{len(listed)} places, {met} of the test places meet a blue box, {total / 1e6:.0f} MB")


def answers() -> dict:
    return json.loads(ANSWERS.read_text("utf-8")) if ANSWERS.exists() else {}


def record(change: dict) -> dict:
    """Store one answer or note, and return all answers."""
    key = str(change["id"])
    if key not in {str(p["id"]) for p in sampled()}:
        raise ValueError(f"no picture {key}")
    if "verdict" in change and change["verdict"] not in VERDICTS:
        raise ValueError(f"unknown verdict {change['verdict']}")
    with _lock:
        now = answers()
        new = {k: change[k] for k in ("verdict", "seen", "note") if k in change}
        if "verdict" in new:
            new["at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        now[key] = {**now.get(key, {}), **new}
        part = ANSWERS.with_suffix(".part")
        part.write_text(json.dumps(now, indent=1, ensure_ascii=False) + "\n", "utf-8")
        part.replace(ANSWERS)
        return now


def collect() -> None:
    """Add the person's verdicts to the committed result, next to the model's."""
    audit = json.loads(AUDIT.read_text())
    now = answers()
    first = json.loads((HERE / "first_pass" / ANSWERS.name).read_text("utf-8"))
    blue = {p["id"]: p["blue"] for p in json.loads(PLACES.read_text())}
    for p in audit["sampled"]:
        key = str(p["id"])
        model = p.get("verdict_model", p["verdict"])  # the only verdict before this step
        p["verdict"] = now[key]["verdict"]
        p["verdict_model"] = model
        p["verdict_first_try"] = first[key]["verdict"]
        p["annotated_box_overlaps"] = blue[key]
        with np.load(DATA / "rooms" / f"{p['video']}.npz") as z:
            hit = rays_that_hit(p, {k: z[k] for k in z.files})
        p["share_of_rays_that_hit_an_annotated_box"] = round(hit, 3)
    rows = audit["sampled"]

    def count(name: str) -> dict[str, int]:
        seen = Counter(p[name] for p in rows)
        return {v: seen[v] for v in VERDICTS}

    settled = [p for p in rows if "unclear" not in (p["verdict"], p["verdict_model"])]
    claimed = [p for p in rows if p["verdict_first_try"] == "annotated"]
    summary = {
        "judged_by": {
            "verdict": "the author of the study; the page did not show the model's verdicts",
            "verdict_model": "one pass by an AI model, on smaller pictures and before the author",
            "verdict_first_try": "the author, on an unclear form; not used, see judge.py",
        },
        "verdicts": {k: count(k) for k in ("verdict", "verdict_model", "verdict_first_try")},
        "person_and_model": {
            "same_verdict": sum(p["verdict"] == p["verdict_model"] for p in rows),
            "both_settled": len(settled),
            "same_verdict_where_both_settled": sum(
                p["verdict"] == p["verdict_model"] for p in settled
            ),
        },
        "annotated_box_at_the_detection": {
            "by_drawing": sum(p["annotated_box_overlaps"] for p in rows),
            "by_rays": sum(p["share_of_rays_that_hit_an_annotated_box"] > 0 for p in rows),
            "same_answer": sum(
                p["annotated_box_overlaps"] == (p["share_of_rays_that_hit_an_annotated_box"] > 0)
                for p in rows
            ),
        },
        "first_try": {
            "called_annotated": len(claimed),
            "of_these_without_an_annotated_box_at_the_detection": sum(
                not p["annotated_box_overlaps"] for p in claimed
            ),
        },
    }
    head = {k: v for k, v in audit.items() if k not in (*summary, "sampled")}
    AUDIT.write_text(json.dumps({**head, **summary, "sampled": rows}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


class Page(BaseHTTPRequestHandler):
    def reply(self, body: bytes, kind: str = "application/json", status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - name set by http.server
        places = json.loads(PLACES.read_text())
        pictures = {f"/img/{p['id']}_{v}.jpg" for p in places for v in (*VIEWS, "blue")}
        if self.path == "/":
            page = Path(__file__).with_name("judge.html").read_bytes()
            self.reply(page, "text/html; charset=utf-8")
        elif self.path == "/state":
            self.reply(json.dumps({"places": places, "answers": answers()}).encode())
        elif self.path in pictures:
            self.reply((HERE / self.path.rsplit("/", 1)[1]).read_bytes(), "image/jpeg")
        else:
            self.reply(b"{}", status=404)

    def do_POST(self) -> None:  # noqa: N802 - name set by http.server
        if self.path != "/save" or self.headers.get("Content-Type") != "application/json":
            return self.reply(b"{}", status=404)
        try:
            change = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.reply(json.dumps(record(change)).encode())
        except (ValueError, KeyError, TypeError) as e:
            self.reply(json.dumps({"error": str(e)}).encode(), status=400)

    def log_message(self, *_: object) -> None:
        pass


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["collect"]:
        collect()
    elif sys.argv[1:] == ["serve"]:
        print(f"http://127.0.0.1:{PORT}", flush=True)
        ThreadingHTTPServer(("127.0.0.1", PORT), Page).serve_forever()
    else:
        raise SystemExit(__doc__)
