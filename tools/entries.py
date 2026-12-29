"""Create an entry or refresh the repository's table of local MNIST results."""
import argparse
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FILENAME = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
LABEL = r"[a-z0-9]+(?:-[a-z0-9]+)*"
START, END = "<!-- entries:start -->", "<!-- entries:end -->"
FOLDERS = ("build", "eval", "results", "upstream")


def identity(name, data):
    if not re.fullmatch(FILENAME, name) or not data:
        raise ValueError("Use a nonempty program with a simple filename")
    return dict(program=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def new(program, label):
    if not re.fullmatch(LABEL, label):
        raise ValueError("Use a label like pytorch, jelly or pytorch-v2")
    if program.name.lower() in {"readme.md", "frozen.json", *FOLDERS}:
        raise ValueError("The program name conflicts with the entry layout")
    data = program.read_bytes()
    meta = identity(program.name, data)
    entry = ROOT / "entries" / f"{len(data)}-{label}"
    template = (ROOT / "tools/entry.md.in").read_text(encoding="utf-8")
    entry.mkdir(parents=True, exist_ok=False)
    for name in FOLDERS:
        (entry / name).mkdir()
    (entry / program.name).write_bytes(data)
    (entry / "README.md").write_text(template.format(entry=entry.name, **meta), encoding="utf-8")
    test = dict(correct=None, total=10_000, invalid=None)
    for path, record in (("frozen.json", meta), ("results/result.json", dict(meta, test=test))):
        (entry / path).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Created {entry.relative_to(ROOT)}. Fill in results/result.json after evaluation.")


def accuracy(stats, total):
    correct, invalid = stats["correct"], stats["invalid"]
    if (
        type(correct) is not int or type(invalid) is not int
        or stats["total"] != total or min(correct, invalid) < 0 or correct + invalid > total
    ):
        raise ValueError(f"Invalid counts for {total} images")
    value = correct / total
    if stats.get("accuracy", value) != value:
        raise ValueError("Accuracy differs from the recorded counts")
    return value


def row(entry):
    def read(name):
        return json.loads((entry / name).read_text(encoding="utf-8"))

    frozen, result = read("frozen.json"), read("results/result.json")
    name = frozen["program"]
    if not re.fullmatch(FILENAME, name):
        raise ValueError("Expected a program filename within the entry")
    meta = identity(name, (entry / name).read_bytes())
    size = meta["bytes"]
    if not re.fullmatch(f"{size}-{LABEL}", entry.name) or not (entry / "README.md").is_file():
        raise ValueError("Check the directory name, program size and README.md")
    if any(record[k] != v for record in (frozen, result) for k, v in meta.items()):
        raise ValueError("The program differs from frozen.json or results/result.json")

    test = result["test"]
    if test["correct"] is None and test["invalid"] is None:
        return None
    score = accuracy(test, 10_000)
    if "predictions_sha256" in test:
        predictions = (entry / "results/digit.pred").read_bytes()
        if (
            len(predictions) != test["total"]
            or sum(p > 9 for p in predictions) != test["invalid"]
            or hashlib.sha256(predictions).hexdigest() != test["predictions_sha256"]
        ):
            raise ValueError("The saved predictions differ from the test record")

    qmnist = mnistc = "—"
    if (entry / "results/all-results.json").is_file():
        full = read("results/all-results.json")
        scores = full["scores"]
        if full["program"] != name or full["program_sha256"] != meta["sha256"]:
            raise ValueError("External results belong to another program")
        if any(test[k] != scores["test"][k] for k in ("correct", "invalid", "total")):
            raise ValueError("The two reports disagree on the test set")
        if "predictions_sha256" in test and test["predictions_sha256"] != scores["test"]["predictions_sha256"]:
            raise ValueError("The two reports refer to different test predictions")
        qmnist = f"{accuracy(scores['qmnist'], 50_000):.3%}"
        mnistc = f"{accuracy(scores['mnistc'], 150_000):.3%}"

    path = entry.relative_to(ROOT).as_posix()
    line = (
        f"| [{entry.name}]({path}/) | {size} | [{score:.2%}]({path}/results/result.json) "
        f"| {qmnist} | {mnistc} | [{name}]({path}/{name}) | [Results]({path}/results/) |"
    )
    return size, -score, line


def index(check):
    rows = []
    for entry in sorted((ROOT / "entries").iterdir()):
        if entry.is_dir() and not entry.name.startswith("."):
            try:
                record = row(entry)
            except (KeyError, TypeError, OSError, ValueError) as error:
                raise ValueError(f"{entry.name} — {error}") from error
            if record:
                rows.append(record)
    table = [
        "| Entry | Bytes | MNIST test | QMNIST | MNIST-C | Program | Reports |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
        *(line for _, _, line in sorted(rows)),
    ]
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    if text.count(START) != 1 or text.count(END) != 1 or text.index(END) < text.index(START):
        raise ValueError("Check the entries markers in README.md")
    updated = "\n".join([text.split(START)[0] + START, "", *table, "", END + text.split(END)[1]])
    if updated != text:
        if check:
            raise ValueError("Table out of date. Run python tools/entries.py index")
        readme.write_text(updated, encoding="utf-8", newline="\n")
    print(f"README.md up to date. Completed entries: {len(rows)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("new", help="Copy and freeze a program in a new directory")
    create.add_argument("program", type=Path)
    create.add_argument("label", help="Lowercase runtime and optional variant, e.g. pytorch-v2")
    commands.add_parser("index", help="Update the results table in README.md")
    commands.add_parser("check", help="Verify the files and table without writing anything")
    args = parser.parse_args()
    try:
        if args.command == "new":
            new(args.program, args.label)
        else:
            index(check=args.command == "check")
    except (ValueError, OSError) as error:
        parser.error(str(error))
