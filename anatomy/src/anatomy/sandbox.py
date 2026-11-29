"""Dashboard sandbox export: the measured substitutions (table T10) joined with the hand-curated
mechanism and published evidence. Standard library only, so it runs without the profiling stack and
leaves the other export files (and their recorded commit) untouched."""
import csv
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
NUMBERS = ("e_total_base_j", "e_total_sub_j", "delta_pct_med", "delta_pct_iqr", "replaced_c3_med", "sub_c3_med")


def _rows(path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def build() -> dict:
    swaps = [{"config": f"{r['model']}/{r['seq_len']}/{r['precision']}", "substitution": r["substitution"],
              "replaces": r["replaces"].split("+"), "n_passes": int(r["n_passes"]),
              **{k: float(r[k]) for k in NUMBERS}}
             for r in _rows(DATA / "tables" / "T10.csv")]
    evidence = {r["substitution"]: {k: r[k] for k in ("mechanism", "source", "published_metric", "published_value")}
                for r in _rows(DATA / "manual" / "substitutions.csv")}
    missing = {s["substitution"] for s in swaps} - set(evidence)
    if missing:
        raise ValueError(f"no evidence row for {sorted(missing)}")
    return {"swaps": swaps, "substitutions": evidence}


def write() -> Path:
    path = DATA / "export" / "sandbox.json"
    path.write_text(json.dumps(build(), indent=1, allow_nan=False) + "\n")
    return path


if __name__ == "__main__":
    print(write())
