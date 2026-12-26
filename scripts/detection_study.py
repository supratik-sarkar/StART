#!/usr/bin/env python3
"""How strong must a leak be before the checks notice, and which ledger edits are caught?

Part 1 plants a column that copies the answer with a chosen accuracy and counts how often
any leakage check raises a warning. Part 2 makes many kinds of edit to a finished ledger
and asks the ledger whether it is intact. Everything is made up and runs offline.

    python scripts/detection_study.py --out docs/results/detection.json
    python scripts/detection_study.py --plot-only
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import tempfile
from pathlib import Path

import numpy as np

from start import __version__
from start.core.hashing import canonical_json, sha256_hex
from start.core.schemas import Status
from start.demo import HONEST, LEAK, make_customers, run_demo
from start.evidence.ledger import GENESIS, EvidenceLedger
from start.registry import TestContext, get_test, list_tests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/results/detection.json"
COPIES = (None, 0.70, 0.80, 0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.98, 1.00)


def leak_study(seeds: int, rows: int) -> list[dict]:
    """Count warnings for a planted column that matches the answer ``copy`` of the time."""
    checks = [t.test_id for t in list_tests() if "leakage" in t.test_id]
    out = []
    for copy in COPIES:
        hits = dict.fromkeys(checks, 0)
        any_hit = 0
        for seed in range(seeds):
            data = make_customers(rows, seed)
            rng = np.random.default_rng(10_000 + seed)
            target = data["target"].to_numpy()
            columns = list(HONEST)
            if copy is not None:
                data[LEAK] = np.where(rng.random(rows) < copy, target, 1 - target)
                columns.append(LEAK)
            # The planted column has an innocent name, so the name check cannot help.
            data = data[[*columns, "target"]].rename(columns={LEAK: "field_7"})
            cut = int(rows * 0.7)
            ctx = TestContext(train=data[:cut], test=data[cut:], target_column="target")
            found = [
                c
                for c in checks
                if get_test(c).fn(ctx, **(get_test(c).default_params or {})).status
                in (Status.WARN, Status.FAIL)
            ]
            for c in found:
                hits[c] += 1
            any_hit += bool(found)
        out.append(
            {
                "copy": copy,
                "runs": seeds,
                "flagged": any_hit,
                "by_check": {k: v for k, v in hits.items() if v},
            }
        )
    return out


def _rehash(entries: list[dict]) -> None:
    """Recompute the whole chain, as someone who controls the file could."""
    previous = GENESIS
    for i, entry in enumerate(entries):
        entry["index"] = i
        entry["prev_hash"] = previous
        entry["record_hash"] = sha256_hex(canonical_json(entry["record"]))
        previous = entry["entry_hash"] = sha256_hex(previous + entry["record_hash"])


def ledger_study(trials: int) -> list[dict]:
    """Edit a finished ledger in different ways and record whether it is noticed."""
    rng = random.Random(0)
    with tempfile.TemporaryDirectory() as tmp:
        demo = run_demo(tmp, say=lambda _: None)
        original = [json.loads(x) for x in (demo.folder / "ledger.jsonl").read_text().splitlines()]

        def number(e: list[dict]) -> None:
            choices = [
                (r, k)
                for r in e
                for k, v in r["record"]["metrics"].items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            ]
            row, key = rng.choice(choices)
            row["record"]["metrics"][key] += 1e-6

        def status(e: list[dict]) -> None:
            row = rng.choice([r for r in e if r["record"]["status"] == "warn"])
            row["record"]["status"] = "pass"

        def drop(e: list[dict]) -> None:
            del e[rng.randrange(len(e) - 1)]

        def swap(e: list[dict]) -> None:
            i = rng.randrange(len(e) - 1)
            e[i], e[i + 1] = e[i + 1], e[i]

        def drop_last(e: list[dict]) -> None:
            del e[-rng.randint(1, 5) :]

        def rewrite(e: list[dict]) -> None:
            number(e)
            _rehash(e)

        out = []
        for name, edit in (
            ("Change one number by 0.000001", number),
            ("Turn a warning into a pass", status),
            ("Delete a record", drop),
            ("Swap two records", swap),
            ("Cut records off the end", drop_last),
            ("Change a number and recompute every hash", rewrite),
        ):
            chain = head = 0
            for t in range(trials):
                entries = json.loads(json.dumps(original))
                edit(entries)
                path = Path(tmp) / f"{t}.jsonl"
                path.write_text("\n".join(json.dumps(x) for x in entries) + "\n")
                intact = EvidenceLedger(path, Path(tmp) / "store").verify()
                chain += not intact
                head += not intact or entries[-1]["entry_hash"] != original[-1]["entry_hash"]
            out.append({"edit": name, "trials": trials, "caught": chain, "caught_with_saved_hash": head})
    return out


def plot(result: dict, folder: Path) -> None:
    """Draw the detection curve in a light and a dark version."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in result["leaks"] if r["copy"] is not None]
    clean = next(r for r in result["leaks"] if r["copy"] is None)
    x = [100 * r["copy"] for r in rows]
    y = [100 * r["flagged"] / r["runs"] for r in rows]
    for mode, bg, ink, soft, grid, line in (
        ("light", "#ffffff", "#1f2328", "#59636e", "#d8dee4", "#257de0"),
        ("dark", "#0d1117", "#e6edf3", "#9ba6b1", "#30363d", "#338ced"),
    ):
        fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=170, facecolor=bg)
        ax.set_facecolor(bg)
        ax.plot(x, y, color=line, lw=2, marker="o", ms=8, mec=bg, mew=2, clip_on=False, zorder=3)
        ax.set_ylim(-4, 105)
        ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
        ax.set_xticks([70, 80, 90, 100], ["70%", "80%", "90%", "100%"])
        ax.set_xlabel("How often the leaking column matches the answer", color=soft, fontsize=12)
        ax.set_title(
            f"Runs where a leak was flagged ({clean['runs']} runs per point)",
            loc="left",
            color=ink,
            fontsize=13,
            pad=14,
        )
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.tick_params(colors=soft, length=0, labelsize=12, pad=8)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.annotate(
            f"No leak at all: {clean['flagged']} of {clean['runs']} runs flagged",
            (70, 5),
            (70, 14),
            color=soft,
            fontsize=12,
        )
        fig.tight_layout()
        fig.savefig(folder / f"detection-{mode}.png", facecolor=bg, metadata={"Software": None})
        plt.close(fig)


def interval(hits: int, runs: int) -> str:
    """95 percent Wilson interval for a rate."""
    z, p = 1.96, hits / runs
    middle = p + z * z / (2 * runs)
    half = z * (p * (1 - p) / runs + z * z / (4 * runs * runs)) ** 0.5
    low, high = ((middle + s * half) / (1 + z * z / runs) for s in (-1, 1))
    return f"{max(low, 0):.0%} to {min(high, 1):.0%}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=OUT, help="JSON file to write or read")
    parser.add_argument("--images", type=Path, default=ROOT / "docs/images", help="folder for the chart")
    parser.add_argument("--seeds", type=int, default=50, help="data sets per point")
    parser.add_argument("--rows", type=int, default=2000, help="customers per data set")
    parser.add_argument("--trials", type=int, default=50, help="edits of each kind")
    parser.add_argument("--plot-only", action="store_true", help="redraw the chart from --out")
    args = parser.parse_args()
    if args.plot_only:
        result = json.loads(args.out.read_text())
    else:
        result = {
            "command": f"python scripts/detection_study.py --seeds {args.seeds} --rows {args.rows} "
            f"--trials {args.trials}",
            "version": __version__,
            "python": platform.python_version(),
            "rows": args.rows,
            "leaks": leak_study(args.seeds, args.rows),
            "ledger_edits": ledger_study(args.trials),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    for r in result["leaks"]:
        label = "no leak" if r["copy"] is None else f"{r['copy']:.0%} copy"
        print(
            f"{label:>9}  flagged {r['flagged']:>3}/{r['runs']}  "
            f"(95% interval {interval(r['flagged'], r['runs'])})  {r['by_check']}"
        )
    for r in result["ledger_edits"]:
        print(
            f"{r['edit']:<42} caught {r['caught']}/{r['trials']}, "
            f"with a saved hash {r['caught_with_saved_hash']}/{r['trials']}"
        )
    args.images.mkdir(parents=True, exist_ok=True)
    plot(result, args.images)


if __name__ == "__main__":
    main()
