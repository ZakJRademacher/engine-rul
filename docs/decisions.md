# Decisions

One line per design choice, with the reason.

- **Problem: remaining useful life on NASA C-MAPSS.** Sensor time series is where a neural network earns its place over gradient-boosted trees, and the public benchmark gives known numbers to check against.
- **Report the NASA score as well as RMSE.** A late prediction (engine fails in service) costs far more than an early one (maintenance done too soon); RMSE treats both the same, the NASA score does not.
- **Split validation by engine, not by window.** Windows from one engine overlap almost entirely, so a random window split puts near-copies of the answers in validation and inflates the score.
- **14 sensors, not 21.** Seven sensors barely move in FD001 (a test checks their spread is under 0.01); feeding them in adds inputs with no signal.
- **Windows of 30 cycles.** Long enough to show a trend, short enough that every FD001 test engine (shortest: 31 cycles) has a full window. Shorter engines in other subsets are padded with their first, healthiest reading.
- **Scaler fit on training engines only.** Using test or validation data to set the 0–1 range would quietly leak information about them into training.
- **CPU PyTorch by default.** The data is small (about 20k rows per subset), so training takes minutes on a CPU and CI can retrain the model on every push.
