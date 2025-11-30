# Which mistakes change the decision?

Truth labels define the denominators. Selecting a checkpoint and estimating its cost require separate data.

Inspect [the saved output](../../examples/boundary.json) and [the tests](../../test_boundary.py). Run the commands from the repository root. Each fault below was introduced separately in a disposable copy. The named test failed by assertion. The unchanged implementation passed.

## Keep misses separate from false alarms

Swapping truth and prediction leaves accuracy unchanged. Count the four cells directly. A five-row fixture must give one miss and two false alarms. Reject nonbinary input before comparison.

**Observed.** The asymmetric control returned one miss and two false alarms. Accuracy alone cannot identify this swap.

**Fault check.** Count false alarms as misses. The fixture then reports two misses instead of one.

`python -B -m unittest -v test_boundary.Boundary.test_orientation`

## Report class recall and reject undefined skill scores

A constant predictor can look useful in a skewed sample. Use positive and negative truth totals. The constant predictor must score zero and reversed predictions must score −1. Reject missing classes instead of assigning a rate.

**Observed.** The constant prediction scored zero skill despite 90% fixture accuracy. A missing class raised ValueError.

**Fault check.** Divide hits by predicted positives. The asymmetric example gives 1/3 instead of 1/2.

`python -B -m unittest -v test_boundary.Boundary.test_rates`

## Fit Fisher and scaling parameters on training rows only

A large holdout outlier can change the training coordinates. Fit on 360 and reserve two blocks of 120. Add one million to final inputs and require training means within 1e−12 of zero. Use a constant reference alongside Fisher.

**Observed.** Fisher achieved 0.465 skill. The training mean remained zero within tolerance despite the extreme final block.

**Fault check.** Fit the scaler on every input. The held-out outlier shifts the training mean.

`python -B -m unittest -v test_boundary.Boundary.test_outlier_isolation`

## Preserve each online update pass for later comparison

Saving mutable weights makes every checkpoint equal to the last. Keep 40 independent arrays and predict positive at zero. Require disjoint memory between first and last. Use streaming selection for larger models.

**Observed.** Forty distinct snapshots survived. The margin fixture classified zero as positive.

**Fault check.** Yield the live weight array. The first and last checkpoints then share memory.

`python -B -m unittest -v test_boundary.Boundary.test_snapshots`

## Select the earliest best epoch using validation skill

Using final labels for selection leaks answers. Select the first maximum and retain the last pass as a control. Flip all final labels and require epoch 24 and unchanged coefficients with different scores.

**Observed.** Epoch 24 survived relabeling. The saved model detected 16 of 25 positives compared with one at epoch 40.

**Fault check.** Select on the final block. The chosen epoch moves from 24 to 29.

`python -B -m unittest -v test_boundary.Boundary.test_label_isolation`

## Compare model choices under different miss costs

A single headline accuracy hides the cost of missed positives. Price false alarms at one and misses at 1, 5 and 20. Two alarms and three misses cost 17 at five. Report switches without inventing a real cost ratio.

**Observed.** Fisher and saved weights cost 20 and 40 at equal cost, then 229 and 211 at twenty units per miss. The crossover is eleven.

**Fault check.** Charge the miss multiplier against false alarms. The fixture costs 12 instead of 17.

`python -B -m unittest -v test_boundary.Boundary.test_cost_units`
