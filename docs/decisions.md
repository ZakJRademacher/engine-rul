# Decisions

One line per design choice, with the reason.

- **Problem: remaining useful life on NASA C-MAPSS.** Sensor time series is where a neural network earns its place over gradient-boosted trees, and the public benchmark gives known numbers to check against.
- **Report the NASA score as well as RMSE.** A late prediction (engine fails in service) costs far more than an early one (maintenance done too soon); RMSE treats both the same, the NASA score does not.
- **Split validation by engine, not by window.** Windows from one engine overlap almost entirely, so a random window split puts near-copies of the answers in validation and inflates the score.
- **14 sensors, not 21.** Seven sensors barely move in FD001 (a test checks their spread is under 0.01); feeding them in adds inputs with no signal.
- **Windows of 30 cycles.** Long enough to show a trend, short enough that every FD001 test engine (shortest: 31 cycles) has a full window. Shorter engines in other subsets are padded with their first, healthiest reading.
- **Scaler fit on training engines only.** Using test or validation data to set the 0–1 range would quietly leak information about them into training.
- **NASA score constants: late errors over 10, early over 13, summed per engine.** This is the PHM08 challenge convention; the 2008 damage-propagation paper prints the two denominators the other way round below its Eq. 11, but its Figure 9 and the challenge use this version.
- **NASA score only on the official test set.** It is a sum, so it grows with the number of predictions; over thousands of validation windows it is not comparable with anything. Validation uses RMSE.
- **Two baselines before any neural net.** A linear model and gradient-boosted trees on three hand-made features per sensor (last value, mean, slope). The trees reach test RMSE 13.5 on FD001, which is the bar the network must clear.
- **Every result is mean ± spread over 3 seeds.** One lucky split can flatter a model; the spread shows how much of a difference is real.
- **A 1D-CNN that flattens instead of averaging over time.** Global average pooling would throw away *when* in the window a pattern appeared; wear in the last few cycles matters more than wear 30 cycles ago.
- **An LSTM as the second model.** It reads the window cycle by cycle, the classic sequence approach, so comparing it with the CNN shows whether the extra memory machinery pays off on this data.
- **Train on targets scaled to about 0–1, with the scale stored inside the model.** Networks learn faster near 1 than near 125, and baking the scale in means the exported model's output is already in cycles.
- **Early stopping on validation engines, restoring the best epoch.** Training stops after 10 epochs without improvement, and the weights from the best epoch are kept, not the last.
- **MLflow tracks every run.** Parameters, per-epoch curves, final scores and weights are logged, so any number in the README can be traced back to the run that produced it.
- **Tuning rule written before running, judged on validation only.** One change (longer patience plus a learning-rate schedule) was kept per model only if its mean validation RMSE over 3 seeds improved. It did for the CNN (12.84 → 12.77), not for the LSTM (12.91 → 13.02). Test scores did not move either way, and the trees still lead (13.49 vs 14.56).
- **Hybrid CNN tried and not kept.** Giving the CNN the trees' summary features as well as the raw window made validation worse (13.20 vs 12.77) and test no better (14.82). On FD001, 30 cycles of these sensors seem to hold little beyond what last value, mean and slope already capture.
- **Split conformal ranges, calibrated per band of prediction (<50, 50–100, ≥100 cycles).** One global range would be as wide near failure as mid-life; per-band calibration gives about ±8 cycles near failure and wider ranges where the model knows less. The ranges can be lopsided: in the top band they stretch much further up than down, because early in life the engine may have far more than 125 cycles left.
- **A separate set of 15 calibration engines.** They are never trained on or used for early stopping; calibrating on the validation engines would reuse data that already picked the best epoch, making the ranges optimistic.
- **Calibrated against true cycles left, not the capped labels.** The cap helps training, but a maintenance planner needs the range to hold the real number. 11 of the 100 test engines have more than 125 cycles left; the ranges covered 32 of those 33 cases across three seeds.
- **Coverage reported as a count with a confidence interval, per band.** Overall 273/300 (91%) against a 90% target, but only 83/97 (86%) for predictions under 50 cycles, the band that matters most. Windows from one calibration engine are correlated, so the 90% guarantee is approximate; the 100 independent test engines are the honest check.
- **Serve with ONNX Runtime, not TorchServe.** TorchServe is in limited maintenance with no planned security fixes. Exporting to ONNX gives one file that runs in Python, in a container and in the browser; a test proves its answers match PyTorch to within 0.0001 cycles.
- **The served model was fixed as seed 0 before training.** It turned out to be the weakest of the three seeds (test RMSE 15.2); swapping in the best seed after seeing test scores would be cherry-picking.
- **The service imports no PyTorch or pandas.** Training and serving have separate dependency sets, so the image carries only ONNX Runtime, FastAPI and NumPy.
- **The service takes raw sensor readings, not prepared windows.** Scaling, the 30-cycle window and padding happen server-side using the exported scaler numbers, so clients can't prepare data differently from training. Missing sensors are rejected by name.
- **Scale in 64-bit, then convert to 32-bit, in every path.** Converting raw readings like 9046.19 to 32-bit before scaling shifted predictions by about 0.03 cycles; a test that compares the service with offline inference caught it.
- **CPU PyTorch by default.** The data is small (about 20k rows per subset), so training takes minutes on a CPU and CI can retrain the model on every push.
