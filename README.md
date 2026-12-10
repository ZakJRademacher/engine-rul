# Engine RUL

![The demo on engine 86, a typical engine, at its last logged flight (110): failure is further off than the model can see, so it says only 'not before flight 200' (90 or more flights left), and this time it missed by one flight: the engine failed at flight 199. A line shows its life so far against those two points. Below, the dashed 'not before' line over the engine's life, with a range around a guess where failure came within reach](docs/screenshot.jpg)

**Live demo:** https://zakjrademacher.github.io/engine-rul/ (the model runs in your browser)

How many more flights will this jet engine make before it fails? This project predicts an
engine's **remaining useful life** (RUL) from its sensor log, gives a **range** around the
guess, says only "not before flight N" when failure is further off than it learned to see, and
**warns** when the readings look unlike anything it was trained on.

- A 1D convolutional network in **PyTorch**, compared honestly with simpler models.
- Every training run tracked in **MLflow**; benchmark results averaged over 3 seeds.
- **Conformal prediction** turns each prediction into a calibrated range.
- Exported to **ONNX** and served by a small **FastAPI** service (Dockerfile included) that needs no PyTorch.
- A **drift check** flags data from conditions the model never saw.
- A demo page runs the same ONNX model **in the browser** with ONNX Runtime Web. A test checks it gives the same answers as the Python service.

## The problem

Airlines replace engine parts on fixed schedules or after something goes wrong. Predicting
remaining life lets maintenance be planned just in time. The two ways of being wrong do not
cost the same. Predicting too *much* life means an engine can fail in service; predicting too
little wastes parts and hangar time. NASA's scoring function, used alongside RMSE here,
punishes late predictions harder than early ones.

The data is NASA's **C-MAPSS** turbofan simulation: fleets of engines, each with 21 sensors
recorded once per flight cycle, run until failure. This project trains on subset **FD001**
(one flight condition, one failure mode) and uses the other subsets to test drift.

## Results (FD001 test set, 100 engines, mean ± spread over 3 seeds)

| Model | Test RMSE (cycles) | NASA score (lower is better) |
|---|---|---|
| Linear model on window summaries | 19.11 ± 0.04 | 659 ± 25 |
| **Gradient-boosted trees on window summaries** | **13.49 ± 0.24** | **259 ± 6** |
| 1D-CNN (the served model's architecture) | 14.56 ± 0.12 | 343 ± 18 |
| LSTM | 14.71 ± 0.34 | 380 ± 68 |
| CNN + the trees' summary features | 14.82 ± 0.37 | 325 ± 11 |

**The trees win.** On FD001, gradient-boosted trees on three numbers per sensor (last value,
mean and slope over a 30-cycle window) beat every network tried, by about one cycle. Three
attempts to close the gap were each decided by a rule written down *before* running and
judged on validation engines only, never on the test set:

1. Longer training with a learning-rate schedule: kept for the CNN (validation 12.84 → 12.77), no change on test.
2. The same for the LSTM: not kept (validation got worse).
3. Giving the CNN the trees' features as well: not kept (validation 13.20).

FD001 is the simplest subset, and 30 cycles of these sensors seem to hold little beyond what
last value, mean and slope already capture. The CNN is still the served model because the
point of the project is the full neural-network path (training, export, serving, browser);
the comparison above is reported rather than hidden.

### Ranges (90% target)

The 35 engines the model never trained on (15 calibration engines and the 20 validation
engines) set the ranges, separately for three bands of predicted cycles left. They are
calibrated against the true cycles left, not the capped training labels. The validation
engines also chose when to stop training, which makes their errors very slightly optimistic.

| Predicted cycles left | Typical range width | Truth inside the range |
|---|---|---|
| under 50 | about 20 cycles | 85 / 97 (88%) |
| 50 to 100 | about 65 cycles | 72 / 77 (94%) |
| 100 or more | about 130 cycles, stretched upward | 117 / 126 (93%) |
| **all** | | **274 / 300 (91%)** |

Near failure, the band that matters most, the ranges are slightly too narrow (88% against a
90% target). Windows from one calibration engine are correlated, so the guarantee is only
approximate; the independent test engines are the honest check. Holding out calibration
engines costs a little accuracy: this model's test RMSE is 14.85 on average instead of 14.56.

Calibrating on 35 engines instead of the original 15 barely moved the test results (91% and
273 / 300 before). The shortfall comes from the test engines themselves: in the cycles where
the page shows a full range, the served model's errors spread about 24 cycles (standard
deviation) on the test engines against about 14 on the 35 engines it never trained on. Ranges
sized on one group of engines are too narrow for a harder group, however many engines size them.
The calibration engines were training engines in the earlier tuning runs, so the training
settings were chosen with them in view; the models calibrated here never trained on them.

**What the demo claims, and how often it held.** The coverage above is measured once per test
engine, at its last logged cycle. The demo replays every cycle, so it is scored the same way:
the served model (seed 0) at every cycle from the 30th, on all 100 FD001 test engines.

| What the page shows | When | Held the truth |
|---|---|---|
| A range around a guess | the guess is under 100 cycles | 2,557 / 3,056 (84%) |
| "Not before cycle N" only | the guess is 100 or more | 6,818 / 7,140 (95%) |
| At the last logged cycle | either | 91 / 100 |

Training answers were capped at 125 cycles left, so the network never says much more than 125.
When its guess reaches 100, failure is often much further off, and a point guess there would be
a lower bound passed off as a forecast; the page shows only the low end instead. Before the
30th cycle there is less than one window of data, so the page shows no guess. Consecutive
cycles of one engine overlap almost entirely, so these counts overstate how much independent
evidence there is.

The demo shows five test engines picked by a rule fixed in advance: among engines with at least
100 logged cycles, the ones whose lifespans sit nearest the 10th, 30th, 50th, 70th and 90th
percentile of all 100 test engines, plus one FD002 engine for the drift warning. It opens on
the middle one. An earlier version showed the five longest records, the least typical engines,
and opened on its best moment.

### Drift (the FD001 model on other subsets)

These numbers come from the single served model (seed 0), not a 3-seed mean; its FD001 test
RMSE is 15.2.

| Test set | What is different | Engines warned | Fleet PSI | FD001 model's RMSE |
|---|---|---|---|---|
| FD001 | nothing | 0 / 100 | 0.35 (false alarm) | 15.2 |
| FD002 | six flight conditions | 259 / 259 | 4.66 | 2,963 |
| FD003 | a second failure mode | 25 / 100 | 1.35 | 72 |
| FD004 | both | 248 / 248 | 5.13 | 3,112 |

The per-request check (more than 10% of a window's readings outside the training range) does
its job: silent on familiar data, loud on new flight conditions where the model's answers are
nonsense. Two limits are reported rather than tuned away: the fleet-level PSI flags FD001's
own test set, because test engines stop part-way through life while the reference covers whole
lives; and a new failure mode under familiar conditions (FD003) is only partly caught.

## How it is built

| Step | Tools |
|---|---|
| Data, labels, windows | pandas, NumPy; labels capped at 125 cycles; validation split by whole engine |
| Baselines | scikit-learn (ridge regression, histogram gradient boosting) |
| Networks | PyTorch (1D-CNN, LSTM), early stopping, MLflow tracking |
| Ranges | split conformal prediction, per band, with a finite-sample correction |
| Serving | ONNX export, ONNX Runtime, FastAPI, Docker |
| Monitoring | per-request range check, per-sensor PSI |
| Demo | TypeScript, Vite, ONNX Runtime Web; no server |
| Checks | pytest (Python), Vitest (web), GitHub Actions |

Design choices and the reasons for them are in [docs/decisions.md](docs/decisions.md).

## Run it

Python 3.12 and [uv](https://docs.astral.sh/uv/). Download `CMAPSSData.zip` from NASA's open
data portal (dataset "CMAPSS Jet Engine Simulated Data") and unzip the text files into
`data/raw/`.

```bash
uv sync                                               # CPU PyTorch and everything else
uv run pytest                                         # Python tests
uv run python -m engine_rul.baseline                  # trees and linear model, 3 seeds
uv run python -m engine_rul.train --models cnn lstm   # networks, logged to mlflow.db
uv run python -m engine_rul.uncertainty               # ranges and their coverage
uv run python -m engine_rul.export                    # artifacts/model.onnx + bundle.json
uv run python -m engine_rul.rescore                   # the served model's claims, every cycle
uv run python -m engine_rul.demo_data                 # the demo's engines, by a fixed rule
uv run python -m engine_rul.drift                     # drift on FD001-FD004
uv run uvicorn engine_rul.service:app                 # API at http://localhost:8000/docs
```

The service:

```bash
docker build -t engine-rul .
docker run -p 8000:8000 engine-rul
```

`POST /predict` takes one object per flight cycle (sensor name → reading, oldest first) and
returns `rul`, `low`, `high`, `beyond_reach` (true when `rul` is 100 or more, so only `low`
means anything), and a `warning` when the readings look unfamiliar.

The demo page: `npm --prefix web install`, then `npm --prefix web test -- --run` and
`npm --prefix web run dev`.

## What is not verified

- Only FD001 is used for training; the other subsets serve as drift tests.
- The Docker image is built in CI, not run against real traffic.
- The 90% ranges fall short near failure (86%), and their guarantee is approximate because calibration windows are correlated.
- Replayed at every cycle, the full range held 84% of the time, under its 90% target; overlapping cycles make that figure less certain than its count suggests.
- The fleet drift check raises a false alarm on FD001's own test set (see above).
- Results come from NASA's simulation, not real engines.

## Data

A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine
Run-to-Failure Simulation", *Proceedings of the 1st International Conference on Prognostics and
Health Management (PHM08)*, Denver, 2008. Data from the NASA Ames Prognostics Data Repository.
The data files are not included in this repository.

## License

MIT
