# Does the proxy travel?

Keep latent values, noise and fold membership paired. The stress sweep varies the proxy relationship while holding the fitted model fixed.

Inspect [the saved output](../../examples/features.json) and [the tests](../../test_features.py). Run the commands from the repository root. Each fault below was introduced separately in a disposable copy. The named test failed by assertion. The unchanged implementation passed.

## Isolate a change in proxy direction on matched draws

Resampling stable inputs confounds the effect of reversal. Reuse one latent draw and both noise vectors. Require identical truth and stable values across signs and a negative proxy mean for positives after reversal.

**Observed.** The stable readings and labels matched and the proxy midpoint recovered its independent noise.

**Fault check.** Take the absolute coupling. The reversed positive-class proxy then has positive mean.

`python -B -m unittest -v test_features.Features.test_sign`

## Reject overlapping folds and fit a scaler per split

Shared rows can inflate validation scores. Reject repeated train and validation indices across the boundary. Check that each row validates once and scaling moments match only the training slice.

**Observed.** Every row appeared in validation once. Overlap and inadequate minority support were refused.

**Fault check.** Disable overlap rejection. A validation fold identical to training slips through.

`python -B -m unittest -v test_features.Features.test_partition`

## Rank sensor combinations without dropping tied leaders

A highlighted row can hide a better pair or an equal alternative. Compare unrounded mean skill on the same partitions. Return both exact co-leaders in sorted order. A rounded display cannot decide an exact tie.

**Observed.** Both channels led at 0.854. The artificial exact tie preserved both names.

**Fault check.** Keep only the first leader. The other tied name disappears.

`python -B -m unittest -v test_features.Features.test_ties`

## Separate five-fold and ten-fold estimates

Combining fold logs can attach the wrong spread to a score. Store the fold count, all scores, arithmetic mean and population SD per design. Require five and ten separate scores. The SD describes split variation only.

**Observed.** Combined mean TSS was 0.854 on five folds and 0.843 on ten. Neither spread should be treated as a confidence interval.

**Fault check.** Reuse five folds for both estimates. The ten-fold row contains only five scores.

`python -B -m unittest -v test_features.Features.test_fold_identity`

## Freeze fitted sensors before changing the proxy

Refitting after reversal answers a different deployment question. Keep models trained at positive coupling and evaluate three settings. Stable skill must stay fixed and proxy skill must move from above 0.5 to below −0.5.

**Observed.** At negative coupling, stable scored 0.486 and both scored −0.759. Sign reversal defeated the proxy.

**Fault check.** Force positive coupling during evaluation. Proxy skill stays above 0.8 in the reversal case.

`python -B -m unittest -v test_features.Features.test_reverse`

## Measure paired skill differences over twenty populations

A mean alone hides ties and seed-specific reversals. Keep one fitted training design and vary evaluation populations. Count wins, losses and ties for both minus stable. Require 20 wins with aligned signals and 20 losses after reversal.

**Observed.** Median gains over stable were 0.293, −0.392 and −1.260. The direction flipped for every draw between positive and negative coupling.

**Fault check.** Subtract combined skill from stable skill. All 20 aligned wins disappear.

`python -B -m unittest -v test_features.Features.test_paired`
