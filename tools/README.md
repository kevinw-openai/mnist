# Entry tools

Run these commands from the repository root with Python 3.12. They use only the standard library.

| Command | Purpose |
| --- | --- |
| `python tools/entries.py new ../digit.py.gz pytorch` | Copy a program into a new entry, record its size and SHA-256, and create a [README](entry.md.in) and score record. |
| `python tools/entries.py index` | Refresh the results table in the [project README](../README.md). |
| `python tools/entries.py check` | Check the files, scores and table without running inference. |

Each entry lives in `entries/<bytes>-<runtime>[-variant]/`. Use a label like `pytorch-v2` for a second program of the same size. Existing directories are protected from overwrites.

After evaluation, set `test.correct` and `test.invalid` in [results/result.json](../entries/649-pytorch/results/result.json). Leave both as `null` to keep a draft out of the table. If you record `test.predictions_sha256`, store one byte per image in `results/digit.pred`. External scores go in [results/all-results.json](../entries/649-pytorch/results/all-results.json).
