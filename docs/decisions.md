# Decisions

One line per design choice, with the reason.

- **Problem: remaining useful life on NASA C-MAPSS.** Sensor time series is where a neural network earns its place over gradient-boosted trees, and the public benchmark gives known numbers to check against.
- **Report the NASA score as well as RMSE.** A late prediction (engine fails in service) costs far more than an early one (maintenance done too soon); RMSE treats both the same, the NASA score does not.
- **Split validation by engine, not by window.** Windows from one engine overlap almost entirely, so a random window split puts near-copies of the answers in validation and inflates the score.
- **CPU PyTorch by default.** The data is small (about 20k rows per subset), so training takes minutes on a CPU and CI can retrain the model on every push.
