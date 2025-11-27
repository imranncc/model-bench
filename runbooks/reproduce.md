# Replay and diagnosis

Use the README environment. Run one file’s checks with `python -B -m unittest -v test_features` or substitute test_calibration, test_boundary or test_stripes. Run the corresponding script and compare its JSON with examples. Use one numerical thread for repeatability. Different numerical libraries may change last digits. The tests assert decisions and tolerances.

| Symptom | Check | Stop condition |
| --- | --- | --- |
| Coefficients differ | Inspect the budget and restore input units before comparing | A constant sensor has no slope estimate |
| Skill changes after relabeling | Compare epoch and weights before the scores | A changed checkpoint indicates leakage |
| Feature ranking changes | Compare partition count, training means and paired seeds | A repeated row across a fold boundary invalidates the estimate |
| Spatial score collapses | Check per-position output and run the gradient and translation tests | A failed derivative check invalidates training |

On import errors, run `python -m pip check` and confirm the active environment. Stop on solver warnings or nonfinite scores. Retain the failing input settings and output separately. Restart to reset all model state. Recreate only the disposable environment if needed.
