"""Reproduce all 19 sets with the bench's pinned dataset and inference scripts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request

from verify import META, RESULTS, ROOT, checked, digest


SCRIPT_HASHES = {
    "data.py": "4accaf6008026a263d6645fa828d5fbf3281ff7e89e2342db2f0e605ac6efc03",
    "answers.py": META["runner_sha256"],
}
SIZES = {"test": 10_000, "qmnist": 50_000, "train": 60_000, "shifted": 40_000}


def get_scripts(folder):
    repo, revision_path = META["runner"].split("@")
    prefix = revision_path.rsplit("/", 1)[0]
    for name, expected in SCRIPT_HASHES.items():
        url = f"https://raw.githubusercontent.com/{repo}/{prefix}/{name}"
        with urllib.request.urlopen(url, timeout=90) as response:
            source = response.read()
        if digest(source) != expected:
            raise ValueError(f"Unexpected {name} checksum")
        (folder / name).write_bytes(source)


def score(labels, answers):
    corruptions = sorted(p.name for p in labels.glob("c_*") if p.is_file())
    if len(corruptions) != 15:
        raise ValueError("Expected exactly 15 MNIST-C conditions")
    sizes = {**SIZES, **dict.fromkeys(corruptions, 10_000)}
    result = {}
    for name, count in sizes.items():
        y = (labels / name).read_bytes()
        p = (answers / name).read_bytes()
        if len(p) != count or len(y) != count or max(y) > 9:
            raise ValueError(f"Invalid labels or incomplete predictions for {name}")
        if name == "test" and p != (RESULTS / "digit.pred").read_bytes():
            raise ValueError("Test predictions differ from the frozen run")
        result[name] = dict(
            correct=sum(a == b for a, b in zip(p, y)),
            total=count,
            invalid=sum(x > 9 for x in p),
            predictions_sha256=digest(p),
        )
    result["mnistc"] = {
        key: sum(result[name][key] for name in corruptions)
        for key in ("correct", "total", "invalid")
    }
    return result


def run(folder, workers):
    get_scripts(folder)
    images, labels, answers = (folder / name for name in ("images", "labels", "answers"))
    answers.mkdir()
    subprocess.run([sys.executable, folder / "data.py", folder], check=True)
    names = [*SIZES, *sorted(p.name for p in images.glob("c_*"))]
    subprocess.run(
        [sys.executable, folder / "answers.py", ROOT / META["program"], "python",
         images, answers, ",".join(names)],
        check=True, env=dict(os.environ, WORKERS=str(workers)),
    )
    return score(labels, answers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    checked()
    with tempfile.TemporaryDirectory() as tmp:
        got = run(Path(tmp), args.workers)
    saved = json.loads((RESULTS / "all-results.json").read_text())
    for name, stats in got.items():
        n, d = stats["correct"], stats["total"]
        print(f"{name:<20} {n:>6}/{d:<6} {n/d:>8.3%}  invalid {stats['invalid']}")
    if got != saved["scores"] or META["sha256"] != saved["program_sha256"]:
        raise SystemExit("Scores or prediction hashes differ from the recorded run.")
    print("All scores and prediction hashes match.")
