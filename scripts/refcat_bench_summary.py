#!/usr/bin/env python
"""Compare refcat_bench.py runs: one row per run.

Reads the `run_sequence.py --record` files a bench left behind -- a directory
of them, or the files themselves. `refcat_bench.py` names them
`r<rep>-<label>.jsonl`, and the rows are ordered by label, then rep. Reps are
deliberately not pooled: if the refcat files were evicted before the bench, rep
1 of every configuration read them cold and every later rep warm, and those are
two different measurements. A file not named that way is still read, as a run
of its own.

Every column is over DONE exposures:

- `src`: the backend and level the server *reported*, read off the data rather
  than the filename, so a run that quietly fell back to another backend shows
  up here instead of as a surprising number.
- `refcat`: total refcat prepare time over the sequence. The bottom line: what
  one pass over these exposures spends in the refcat.
- `miss`: exposures that read at least one shard. `med`, `p95` and `max` are of
  those alone -- an exposure that read nothing costs ~0 under every backend,
  and counting it would only dilute the difference being measured.
- `rows`: median catalog rows held per pointing, on misses. This is what a
  backend costs in memory, at ~175 B a row resident.
- `reuse%`: the share of the shards a pointing needed that were already in the
  shard cache. Not a constant of the sequence: a dither keeps more of its
  shards when they are coarse, so this can differ by level over the same
  exposures. Zero for a sequence of distinct fields.
- `push` and `submit`: medians of `coordinator_total_s` and of the `/submit`
  round trip, the run's first exposure left out, since a fresh coordinator's
  first `runQuantum` costs 1-2 s more whatever the refcat. `push` should not
  move between backends -- the task is handed level 7 either way -- so if it
  does, that is a finding.
- `rss`: peak coordinator RSS.

Then two checks. A coordinator whose pid changed mid-run restarted with empty
caches, so every timing after it is from a different experiment. And every run
should have fitted the same donuts for each exposure, since the backends serve
the same stars; any exposure where they did not is listed.

    scripts/refcat_bench_summary.py bench/20261210
    scripts/refcat_bench_summary.py bench/20261210 --per-exposure

Standard library only, so it runs wherever the records are copied to.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import statistics
import sys

_RUN_RE = re.compile(r"r(\d+)-(.+)")


def load(path: str) -> list[dict]:
    """One record file's lines. A truncated last line -- a killed run -- is
    dropped rather than fatal, since everything before it is still good."""
    lines = []
    with open(path) as f:
        for text in f:
            text = text.strip()
            if not text:
                continue
            try:
                lines.append(json.loads(text))
            except ValueError:
                print(f"warning: {path}: skipping an unreadable line", file=sys.stderr)
    return lines


def run_of(path: str) -> tuple[str, int | None]:
    """`(label, rep)` from a filename: `r2-htm7` -> `(htm7, 2)`."""
    stem = os.path.basename(path).removesuffix(".jsonl")
    m = _RUN_RE.fullmatch(stem)
    return (m.group(2), int(m.group(1))) if m else (stem, None)


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank, which never invents a value: with few runs it is a max."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def _refcat(line: dict) -> dict:
    return (line.get("prepare_timings") or {}).get("refcat") or {}


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _fmt(value, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def summarize(run: list[dict]) -> dict:
    """One run's numbers."""
    done = [line for line in run if line["state"] == "DONE"]
    refcats = [_refcat(line) for line in done]
    misses = [rc for rc in refcats if rc.get("n_shards_loaded")]
    needed = sum(rc.get("n_source_shards", 0) for rc in refcats)
    loaded = sum(rc.get("n_shards_loaded", 0) for rc in refcats)
    steady = done[1:]
    rss = [
        line["coordinator"]["rss_bytes"]
        for line in done
        if (line.get("coordinator") or {}).get("rss_bytes")
    ]
    return {
        "sources": sorted({f"{rc.get('backend')}/{rc.get('source_level')}" for rc in refcats}),
        "n_done": len(done),
        "n_skipped": sum(line["state"] == "SKIPPED" for line in run),
        "n_failed": sum(line["state"] == "FAILED" for line in run),
        "total": sum(rc.get("elapsed_s", 0.0) for rc in refcats),
        "misses": [rc["elapsed_s"] for rc in misses],
        "miss_rows": [rc["n_rows"] for rc in misses],
        "reuse": 1 - loaded / needed if needed else None,
        "push": [
            line["timings"]["coordinator_total_s"]
            for line in steady
            if "coordinator_total_s" in (line.get("timings") or {})
        ],
        "submit": [line["submit_s"] for line in steady],
        "rss": max(rss) if rss else None,
    }


def render(headers: list[str], rows: list[list[str]]) -> str:
    """A plain text table: the first column left-aligned, the rest right."""
    widths = [max(len(row[i]) for row in [headers, *rows]) for i in range(len(headers))]

    def line(cells: list[str]) -> str:
        first = cells[0].ljust(widths[0])
        rest = (cell.rjust(width) for cell, width in zip(cells[1:], widths[1:]))
        return "  ".join([first, *rest])

    return "\n".join([line(headers), *(line(row) for row in rows)])


def table(runs: dict[str, list[dict]]) -> str:
    headers = [
        "run", "src", "n", "refcat", "miss", "med", "p95", "max",
        "rows", "reuse%", "push", "submit", "rss GB",
    ]
    rows = []
    for name, run in runs.items():
        s = summarize(run)
        misses = s["misses"]
        n = str(s["n_done"])
        if s["n_skipped"] or s["n_failed"]:
            n += f" (+{s['n_skipped']}s/{s['n_failed']}f)"
        rows.append([
            name,
            ",".join(s["sources"]) or "-",
            n,
            f"{s['total']:.2f}",
            str(len(misses)),
            _fmt(_median(misses), ".3f"),
            _fmt(percentile(misses, 0.95) if misses else None, ".3f"),
            _fmt(max(misses) if misses else None, ".3f"),
            f"{_median(s['miss_rows']) / 1e3:.0f}k" if s["miss_rows"] else "-",
            _fmt(100 * s["reuse"] if s["reuse"] is not None else None, ".0f"),
            _fmt(_median(s["push"]), ".2f"),
            _fmt(_median(s["submit"]), ".2f"),
            _fmt(s["rss"] / 1e9 if s["rss"] else None, ".1f"),
        ])
    return render(headers, rows)


def respawns(runs: dict[str, list[dict]]) -> list[str]:
    """Runs in which the serving coordinator's pid changed."""
    found = []
    for name, run in runs.items():
        pids = []
        for line in run:
            pid = (line.get("coordinator") or {}).get("pid")
            if pid is not None and (not pids or pids[-1] != pid):
                pids.append(pid)
        if len(pids) > 1:
            found.append(f"{name}: coordinator pid went {' -> '.join(map(str, pids))}")
    return found


def science_mismatches(runs: dict[str, list[dict]]) -> tuple[int, list[str]]:
    """Exposures whose donut rows or fitted groups differ between runs.

    Returns how many exposures were compared, and one line per disagreement.
    """
    seen: dict[str, dict[str, tuple]] = {}
    for name, run in runs.items():
        for line in run:
            if line["state"] != "DONE":
                continue
            summary = line.get("summary") or {}
            seen.setdefault(line["name"], {})[name] = (
                summary.get("n_rows"),
                summary.get("n_groups_succeeded"),
                summary.get("n_groups"),
            )
    out = []
    for exposure, by_run in seen.items():
        if len(set(by_run.values())) > 1:
            parts = ", ".join(
                f"{run} {rows} rows {ok}/{groups}" for run, (rows, ok, groups) in by_run.items()
            )
            out.append(f"{exposure}: {parts}")
    return len(seen), out


def per_exposure(runs: dict[str, list[dict]]) -> str:
    """Refcat prepare time per exposure per run.

    `.` is an exposure that read nothing and the number one that read shards,
    so where in the sequence each backend pays shows at a glance.
    """
    order: list[str] = []
    cells: dict[str, dict[str, dict]] = {}
    for name, run in runs.items():
        for line in run:
            if line["name"] not in cells:
                order.append(line["name"])
            cells.setdefault(line["name"], {})[name] = line

    def cell(line: dict | None) -> str:
        if line is None:
            return "-"
        if line["state"] != "DONE":
            return line["state"].lower()
        refcat = _refcat(line)
        if not refcat.get("n_shards_loaded"):
            return "."
        return f"{refcat.get('elapsed_s', 0.0):.3f}"

    rows = [[exposure, *(cell(cells[exposure].get(name)) for name in runs)] for exposure in order]
    return render(["exposure", *runs], rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="record files, or directories whose *.jsonl are all read",
    )
    parser.add_argument(
        "--per-exposure",
        action="store_true",
        help="also print each exposure's refcat time in every run",
    )
    args = parser.parse_args()

    files: list[str] = []
    for path in args.paths:
        if os.path.isdir(path):
            files.extend(glob.glob(os.path.join(path, "*.jsonl")))
        else:
            files.append(path)
    if not files:
        parser.error(f"no .jsonl records in {args.paths}")

    # Label first, then rep, so a configuration's reps sit together; a file
    # with no rep in its name sorts after any that have one.
    def key(path: str) -> tuple:
        label, rep = run_of(path)
        return (label, rep is None, rep or 0)

    runs: dict[str, list[dict]] = {}
    for path in sorted(files, key=key):
        label, rep = run_of(path)
        runs[label if rep is None else f"{label} r{rep}"] = load(path)

    print(table(runs))
    print(
        "\nrefcat times in s; push and submit are medians, first exposure of each "
        "run left out.\nr1 read cold only if the refcat files were evicted before "
        "the bench."
    )

    if found := respawns(runs):
        print("\nRespawned mid-run -- timings after the respawn started from empty caches:")
        for text in found:
            print(f"  {text}")

    n_compared, mismatches = science_mismatches(runs)
    if mismatches:
        print(f"\nDonut results differ for {len(mismatches)}/{n_compared} exposure(s):")
        for text in mismatches:
            print(f"  {text}")
    else:
        print(f"\nDonut rows and fitted groups agree across every run ({n_compared} exposures)")

    if args.per_exposure:
        print()
        print(per_exposure(runs))


if __name__ == "__main__":
    main()
