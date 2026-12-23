"""Does the rule in ``vestige.spatial.absence`` do as well as the one that was tested?

    python -m benchmarks.absence.library_check

The library has ECROM's evidence term plus class frequency (``score_opportunity_and_class``), in a
form that works for places of any size: a density per square metre for each class. Fitted on the
development rooms, threshold from the calibration rooms, measured on the test rooms.

Written after the test run, and run twice. The first version ignored the size of the place and had
fewer useful Nos (D-FINE 46.0 %, OWL-ViT 32.8 %; copied below from that run, its code is not in the
history). Comparing variants on the calibration rooms showed that the size was missing. The density
was then chosen by cross-validation inside the development rooms. So these numbers are a check of
the code, not an independent test, and the calibration rooms had been looked at before they set the
threshold.

``AbsenceRule`` knows one score per place. As in the benchmark, this script also refuses a No when a
confident detection lies just outside the place. A caller has to do the same to get these numbers.
"""

from __future__ import annotations

import json

import numpy as np

from benchmarks.absence.classes import CLASSES
from benchmarks.absence.evaluate import RESULT, TARGET, videos
from benchmarks.absence.learned import noticed
from benchmarks.absence.rules import Feat, config
from vestige.spatial.absence import AbsenceRule, Answer, LowScoreEvidence, choose_threshold

FIRST_VERSION = {  # what the first run gave, before the density
    "dfine": {"wrong_no": 0.0929, "useful_no": 0.4603},
    "owlvit": {"wrong_no": 0.0639, "useful_no": 0.3284},
}


def queries(part: str, det: str) -> dict[str, np.ndarray]:
    out: dict[str, list] = {
        k: [] for k in ("label", "top", "seen", "present", "area", "noticed", "room")
    }
    for i, v in enumerate(videos(part)):
        r = Feat(v)
        out["label"].append(np.array(CLASSES)[r.cls])
        out["top"].append(r.col[f"in_{det}_all"])
        out["seen"].append(r.col["seen"])
        out["present"].append(r.col["present"] > 0)
        out["area"].append(r.col["side"] ** 2)
        out["noticed"].append(noticed(r, det))
        out["room"].append(np.full(len(r.cls), i))
    q = {k: np.concatenate(v) for k, v in out.items()}
    use = q["seen"] >= 0.05
    return {k: v[use] for k, v in q.items()}


def main() -> None:
    tested = json.loads(RESULT.read_text())["guarantee"]
    res = {}
    for det in ("dfine", "owlvit"):
        dev, cal, test = (queries(p, det) for p in ("development", "calibration", "test"))
        extra = queries("development_extra", det)
        dev = {k: np.concatenate([dev[k], extra[k]]) for k in dev}
        model = LowScoreEvidence.fit(*(dev[k] for k in ("label", "top", "seen", "present", "area")))
        s = model(*(cal[k] for k in ("label", "top", "seen", "area")))
        s = np.where(cal["noticed"], -np.inf, s)
        limit = choose_threshold(s, cal["present"], cal["room"], TARGET)
        rule = AbsenceRule(model, limit, detection=config()["yes_score"][det])
        # A detection just outside the place also rules out a No, as in the benchmark.
        rows = zip(*(test[k] for k in ("label", "top", "seen", "area", "noticed")), strict=True)
        no = np.array(
            [
                not near and rule.answer(str(c), float(t), float(v), float(a)) is Answer.NO
                for c, t, v, a, near in rows
            ]
        )
        share = {}
        for name, kind in (("wrong_no", test["present"]), ("useful_no", ~test["present"])):
            by_room = [no[kind & (test["room"] == k)] for k in np.unique(test["room"])]
            share[name] = round(float(np.mean([x.mean() for x in by_room if len(x)])), 4)
        same = tested[f"{det}/score_opportunity_and_class"]
        res[det] = {
            "library": share,
            "tested_rule": {k: same[k] for k in share},
            "library_first_version": FIRST_VERSION[det],
        }
        print(det, res[det])
    path = RESULT.with_name("absence_library_check.json")
    path.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
