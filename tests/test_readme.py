"""The README's numbers must match the results files they come from.

Every figure the README quotes from a results file (or the served bundle) is
regenerated here from that file, in the README's own format, and must appear
in the README word for word. Rerunning an experiment without updating the
README makes this fail.
"""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name: str) -> dict:
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def pct(held: int, n: int) -> str:
    return f"{round(100 * held / n)}%"


def count(held: int, n: int) -> str:
    return f"{held:,} / {n:,} ({pct(held, n)})"


def model_row(summary: dict) -> list[str]:
    rmse, nasa = summary["test"]["rmse"], summary["test"]["nasa"]
    # checked separately: the winning row is in bold
    return [f"{rmse['mean']:.2f} ± {rmse['std']:.2f}", f"{round(nasa['mean'])} ± {round(nasa['std'])}"]


def expected() -> list[str]:
    out: list[str] = []
    base = load("results/baseline_FD001.json")["models"]
    v1 = load("results/nn_FD001.json")["models"]
    v2 = load("results/nn_FD001_v2.json")["models"]
    hybrid = load("results/nn_FD001_hybrid.json")["models"]["hybrid"]
    # Results table: the CNN keeps v2, the LSTM keeps v1 (the tuning rule's outcome).
    for summary in (base["ridge"]["summary"], base["gradient_boosting"]["summary"],
                    v2["cnn"]["summary"], v1["lstm"]["summary"], hybrid["summary"]):
        out.extend(model_row(summary))
    out.append(f"validation {v1['cnn']['summary']['val']['rmse']['mean']:.2f} → "
               f"{v2['cnn']['summary']['val']['rmse']['mean']:.2f}")
    out.append(f"validation {hybrid['summary']['val']['rmse']['mean']:.2f}")

    # Ranges, 3 seeds: per band and overall, summed over seeds.
    conf = load("results/conformal_FD001.json")["per_seed"]
    seeds = list(conf.values())
    for b in range(3):
        held = sum(s["bands"][b]["covered"] for s in seeds)
        n = sum(s["bands"][b]["n_test"] for s in seeds)
        width = sum(s["bands"][b]["mean_width"] for s in seeds) / len(seeds)
        out.append(f"about {round(width / 5) * 5} cycles")
        out.append(count(held, n))
    out.append(f"**{count(sum(s['covered'] for s in seeds), sum(s['n_test'] for s in seeds))}**")
    mean_rmse = sum(s["test_rmse"] for s in seeds) / len(seeds)
    out.append(f"test RMSE is {mean_rmse:.2f} on average")

    # The served model: what the demo claims, scored at every cycle from the 30th.
    test = load("artifacts/bundle.json")["test"]
    every = test["every_flight"]
    out.append(f"| {count(every['in_reach']['held'], every['in_reach']['n'])} |")
    out.append(f"| {count(every['beyond_reach']['held'], every['beyond_reach']['n'])} |")
    out.append(f"| {test['last_flight']['held']} / {test['last_flight']['n']} |")
    out.append(f"RMSE is {test['test_rmse']:g}.")
    out.append(f"held {pct(every['in_reach']['held'], every['in_reach']['n'])} of the time")
    spread = test["error_spread"]
    out.append(f"spread about {round(spread['test'])} cycles")
    out.append(f"against about {round(spread['calibration'])} on the 35 engines")

    # Drift table.
    for name, d in load("results/drift.json")["subsets"].items():
        rmse = d["model_rmse"]
        shown = f"{rmse:g}" if rmse < 50 else f"{round(rmse):,}"
        out.append(f"| {name} |")
        out.append(f"| {d['engines_warned']} / {d['engines']} | {d['max_psi']:.2f}")
        out.append(f"| {shown} |")
    return out


@pytest.mark.parametrize("snippet", expected())
def test_readme_quotes_the_results(snippet):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert snippet in readme, f"README should say {snippet!r} (from the results files)"
