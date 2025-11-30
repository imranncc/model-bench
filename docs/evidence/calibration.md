# When does a better fit repeat?

A converged line can still miss curvature. Compare optimization error first, then compare model families on the same rows.

Inspect [the saved output](../../examples/calibration.json) and [the tests](../../test_calibration.py). Run the commands from the repository root. Each fault below was introduced separately in a disposable copy. The named test failed by assertion. The unchanged implementation passed.

## Compare mean forecasts with absolute and squared errors

A single large residual can disappear behind the average absolute error. Keep both units visible. Four residuals with one error of four give MAE 1 and RMSE 2. Revisit if the loss must be bounded.

**Observed.** Mean RMSE 3.287 and MAE 2.831 on the 60 reserved readings. A large residual matters more under squared loss.

**Fault check.** Replace RMSE with the mean absolute residual. The outlier score falls from 2 to 1.

`python -B -m unittest -v test_calibration.Calibration.test_outlier`

## Recover the fitted line in sensor units

Reporting a standardized slope makes an intercept wrong away from zero. Fit in normalized coordinates and convert back. The line through readings 10, 20 and 30 must recover intercept 7 and slope 3. Reject a constant sensor.

**Observed.** The known line returned 7 and 3. A constant sensor was refused.

**Fault check.** Skip the intercept correction. The fitted offset stays in standardized coordinates.

`python -B -m unittest -v test_calibration.Calibration.test_units`

## Measure descent error across rates and iteration budgets

A short run can resemble model bias. Compare six settings with the exact solution. Require a gap below 1e−10 after 120 steps at 0.25 and above 0.1 at 0.01. Recheck stability if the design gains correlated columns.

**Observed.** The 120-step maximum coefficient gap was 3.005 at rate 0.01 and 7.11e−15 at 0.25.

**Fault check.** Stop every run after one step. The coefficient gap stays above 7 at the nominal 120-step budget.

`python -B -m unittest -v test_calibration.Calibration.test_convergence`

## Compare curved and linear fits on identical readings

Converged weights cannot represent curvature with one linear term. Add degree two and check a noiseless parabola at 2 gives 4. Require less than half the linear RMSE on the noisy holdout. Higher degrees need an independent reason.

**Observed.** Linear RMSE 1.892 fell to 0.421 with degree two. The noiseless extrapolation check returned 4.

**Fault check.** Drop the squared term. The fitted line misses the noiseless extrapolation.

`python -B -m unittest -v test_calibration.Calibration.test_parabola`

## Choose ridge strength before scoring the final readings

Choosing the smallest test error makes the comparison optimistic. Fit 140, validate 40 and refit 180. Perturb the last 60 outputs by 100 and require identical validation scores. Separate exploratory comparisons from a predeclared choice.

**Observed.** Penalty 1 won validation at 0.407 RMSE and reached 0.417 after refitting. Penalty 10 looked best among the two fixed examples on the holdout.

**Fault check.** Score penalties on final responses. Changing the final block then changes validation losses.

`python -B -m unittest -v test_calibration.Calibration.test_penalty`

## Check whether the ridge gain repeats on paired draws

One favorable noise draw can reverse a penalty recommendation. Retain all 20 signed RMSE differences. Verify the direction on seed 50 and count only positive gains. Revisit the penalty if the sample size changes.

**Observed.** Penalty 10 won zero of 20 follow-ups. Median gain was −0.051 RMSE. Preserve the unpenalized comparator.

**Fault check.** Reverse the subtraction. The first signed difference switches from −0.0365 to +0.0365.

`python -B -m unittest -v test_calibration.Calibration.test_direction`
