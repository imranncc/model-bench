# Where does the spatial model fail?

The original goal was unseen skill above 0.8. Splitting the 0.625 result by position exposes the failure. Wrapping assumes periodic inputs.

Inspect [the saved output](../../examples/stripes.json) and [the tests](../../test_stripes.py). Run the commands from the repository root. Each fault below was introduced separately in a disposable copy. The named test failed by assertion. The unchanged implementation passed.

## Reserve unseen stripe locations for spatial evaluation

Random tile splits can share the same positions. Use balanced horizontal and vertical stripes. Check noiseless orientation and require unseen horizontal peaks at indices 4–6. Validation has independent noise on familiar positions.

**Observed.** The noiseless check separated row from column stripes. Training and validation noise differed.

**Fault check.** Draw stress tiles from the training positions. Horizontal peaks fall in the familiar band.

`python -B -m unittest -v test_stripes.Stripes.test_unseen`

## Measure how a pixel network memorizes training positions

Training accuracy can mask an inverted decision on shifted tiles. Use a fixed eight-unit head. Require training skill above 0.9 and unseen skill below 0.4. Treat this as a diagnostic baseline, never a deployment rule.

**Observed.** Pixel training skill was 1.0 and shifted skill was −0.992 at weak regularization.

**Fault check.** Score the training pixels twice. The unseen score falsely reaches 1.0.

`python -B -m unittest -v test_stripes.Stripes.test_memorization`

## Pool directional differences before fitting the network

A location-specific weight can fail under translation. Average absolute differences along each axis. Transposing a tile must swap channels and adding a constant must preserve both. Pooling loses position information.

**Observed.** Pooled skill reached 1.0 at both penalties. Transposition exchanged responses and constant offsets disappeared.

**Fault check.** Use the same difference axis twice. Transposing the tile no longer swaps the channels correctly.

`python -B -m unittest -v test_stripes.Stripes.test_axis`

## Check gradients through shared spatial filters

Summing spatial gradients changes the effective learning rate. Differentiate through four filters and global mean pooling. Compare each of 41 coordinates to centered finite differences at six decimal places. Recheck when changing the pooling rule.

**Observed.** All 41 finite differences matched at six decimal places. Zero weights gave loss log(2).

**Fault check.** Sum rather than average the spatial derivatives. The numerical slope and analytic slope disagree.

`python -B -m unittest -v test_stripes.Stripes.test_derivatives`

## Separate dropout masks from weight decay during training

Applying a mask only in the forward path leaves spurious gradients. Apply inverted masking to activations and derivatives. With a zero mask and no penalty all nonbias gradients must vanish. Use unmasked validation.

**Observed.** Zero masks eliminated nonbias gradients. Weight decay and dropout separately changed the update.

**Fault check.** Drop the mask from backpropagation. Suppressed channels receive nonzero gradients.

`python -B -m unittest -v test_stripes.Stripes.test_mask`

## Restore the lowest validation loss checkpoint

A live parameter reference silently tracks later updates. Clone the state on strict improvement. Invert validation targets to force deterioration and require the first snapshot after six passes. Reconsider the epoch budget separately.

**Observed.** A deteriorating validation sequence restored the first weights. Longer training preserved the common loss prefix.

**Fault check.** Keep a live reference to the best parameters. Later updates overwrite the first checkpoint.

`python -B -m unittest -v test_stripes.Stripes.test_worse_validation`

## Locate a spatial failure hidden by aggregate validation loss

An average can hide a failed border position. Inspect six positions separately. Preserve the observed 0.625 aggregate and zero skill at position 6 as a regression fixture. The initial target above 0.8 failed.

**Observed.** The initial >0.8 target failed at 0.625. Position 6 scored zero while positions 1–5 scored one. Dropout alone reached 0.900 on the aggregate.

**Fault check.** Probe position 2 for every row. The reported position 6 score jumps to 1.0.

`python -B -m unittest -v test_stripes.Stripes.test_shared`

## Test circular padding on independent border fixtures

Valid windows give near-edge stripes fewer filter placements. Compare default and wrapped windows across three fresh noise draws. Require logit invariance to circular shifts and minimum wrapped skill above 0.8. Only use wraparound for periodic inputs.

**Observed.** At position 6 the valid model scored 0.008, 0.017 and 0.008. The wrapped model scored 1.0 across all 18 position and seed pairs.

**Fault check.** Use constant padding. A circular shift changes the model logits.

`python -B -m unittest -v test_stripes.Stripes.test_translation`
