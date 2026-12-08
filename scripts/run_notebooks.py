"""Run notebooks headless, cell by cell, each in its own directory; log progress and errors.

    uv run scripts/run_notebooks.py NB [NB ...] [--out runs/notebooks] [--sub 'old=>new' ...]
                                    [--timeout SECONDS] [--stop-on-error] [--raw] [--model ID]

For each notebook, the executed copy is written to OUT/<name>.ipynb after every cell (the source
notebook is untouched), and a summary with per-cell seconds and errors to OUT/<name>.json.
Unless --raw, the copy is trimmed for reading: adjacent stream outputs are merged, progress bars
keep only their final state, and transformers' repeated slow-kernel fallback notices are dropped.
--sub edits code-cell sources before running (for shortened smoke runs). --model sets
STEERING_MODEL, which the notebooks that support both models read (02, 02b, 02c); an MLX model
needs the mlx extra (uv run --extra mlx ...). Exits nonzero if any cell failed.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError, CellTimeoutError

NOISE = re.compile(r"^\[transformers\] `\w+` is falling back to its reference PyTorch implementation.*$")


def collapse(nb) -> None:
    """Merge adjacent streams, keep text after the last carriage return per line, drop noise."""
    for c in nb.cells:
        if c.cell_type != "code":
            continue
        merged = []
        for o in c.get("outputs", []):
            if (o.get("output_type") == "stream" and merged and merged[-1].get("output_type") == "stream"
                    and merged[-1]["name"] == o["name"]):
                merged[-1]["text"] += o["text"]
            else:
                merged.append(o)
        for o in merged:
            if o.get("output_type") == "stream":
                lines = [ln.rsplit("\r", 1)[-1] for ln in o["text"].split("\n")]
                o["text"] = "\n".join(ln for ln in lines if not NOISE.match(ln))
        c["outputs"] = [o for o in merged if o.get("output_type") != "stream" or o["text"].strip()]


def run(path: Path, out_dir: Path, subs: list[str], timeout: int, stop_on_error: bool, raw: bool) -> dict:
    nb = nbformat.read(path, as_version=4)
    for s in subs:
        old, new = s.split("=>", 1)
        hits = 0
        for c in nb.cells:
            if c.cell_type == "code" and old in c.source:
                c.source = c.source.replace(old, new)
                hits += 1
        print(f"sub {old!r} -> {new!r}: {hits} cells", flush=True)

    out = out_dir / path.name
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3",
                            resources={"metadata": {"path": str(path.parent.resolve())}})
    summary: dict = {"notebook": str(path), "cells": []}
    t_all = time.time()
    print(f"START {path} {time.strftime('%H:%M:%S')}", flush=True)
    with client.setup_kernel():
        for i, cell in enumerate(nb.cells):
            if cell.cell_type != "code" or not cell.source.strip():
                continue
            head = cell.source.strip().splitlines()[0][:70]
            t0 = time.time()
            err = None
            try:
                client.execute_cell(cell, i)
            except CellTimeoutError as e:
                err = f"timeout: {e}"
            except CellExecutionError as e:
                err = f"{e.ename}: {e.evalue}"
            dt = time.time() - t0
            summary["cells"].append({"cell": i, "seconds": round(dt, 1), "error": err, "head": head})
            print(f"[{i:2d}] {dt:7.1f}s {'ERROR ' + err[:300] if err else 'ok'}   | {head}", flush=True)
            nbformat.write(nb, out)
            if err and stop_on_error:
                break
    if not raw:
        collapse(nb)
        nbformat.write(nb, out)
    summary["seconds"] = round(time.time() - t_all, 1)
    summary["errors"] = sum(1 for c in summary["cells"] if c["error"])
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"DONE {path.name}: {summary['errors']} errors in {summary['seconds']}s", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("notebooks", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("runs/notebooks"))
    ap.add_argument("--sub", action="append", default=[])
    ap.add_argument("--timeout", type=int, default=4 * 3600, help="per cell")
    ap.add_argument("--stop-on-error", action="store_true")
    ap.add_argument("--raw", action="store_true", help="keep outputs exactly as executed")
    ap.add_argument("--model", help="STEERING_MODEL for notebooks that read it, e.g. mlx-community/Qwen4-35B-A3B-3bit-text")
    a = ap.parse_args()
    if a.model:
        os.environ["STEERING_MODEL"] = a.model

    # Offline: models come from the HF cache. Sequential loading: see load_model.
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1",
                      HF_DEACTIVATE_ASYNC_LOAD="1")
    a.out.mkdir(parents=True, exist_ok=True)
    failed = [s["notebook"] for nb in a.notebooks
              if (s := run(nb, a.out, a.sub, a.timeout, a.stop_on_error, a.raw))["errors"]]
    if failed:
        print("FAILED: " + ", ".join(failed), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
