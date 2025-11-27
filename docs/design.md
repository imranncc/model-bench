# Data flow and output contracts

The scripts share one binary scorer. Each owns its data generator and split. Training functions receive only the arrays needed for their decision. Every command emits one JSON object. No dataset, model file or service is required.

## Calibration

Seed 41 draws 240 uniform inputs on [−3, 3] with response 8 + 2x + 0.7x² and noise SD 0.4. The first 180 rows fit the mean, line and quadratic models. The last 60 measure error in response units. MAE averages absolute residuals. RMSE squares before averaging and takes the square root.

`gap` compares the largest absolute coefficient difference against least squares after undoing standardization. The intercept and normalized scalar input are orthogonal with unit mean square. That makes the open learning-rate interval (0, 2) appropriate for this gradient. It does not generalize to arbitrary designs.

`selection` fits on 140, chooses a penalty on 40, then refits on 180. `repeated` compares fixed penalties on 20 new training and evaluation draws, seeds 50–69. A positive gain means penalty 10 reduced RMSE.

## Binary decisions

Seed 42 generates 600 pairs of independent standard normal readings. A noisy linear combination above one defines the positive class. Rows 0–359 fit the scaler and classifiers, 360–479 select the earliest highest validation TSS, and 480–599 measure performance. Seed 43 orders the 40 update passes. A zero margin predicts positive.

`counts` uses truth first. TP and FN sum to the number of positives. TN and FP sum to negatives. `scores` rejects missing truth classes. `coefficients` lists two standardized weights then a bias. `cost` charges one per false alarm and the key’s value per miss.

## Sensor stress test

A hidden standard normal value defines the label through its sign. One channel adds unit noise. The other multiplies the hidden value by a coupling and adds noise SD 0.35. Seed 44 generates 400 training rows. Seed 46 sets stratified folds. Each fold fits a new scaler and linear SVM with C equal to one. `validation` keeps five and ten folds separate. Rank the full means and retain exact ties. SD uses the population convention.

`stress` fits on the original population and uses seed 45 to hold noise constant as coupling changes. `paired` fixes training data and changes only evaluation draws, seeds 50–69. Delta means TSS of both channels minus stable alone. Its spread excludes training uncertainty.

## Spatial classification

Seeds 47, 73 and 48 generate train, validation and stress batches of 240 balanced 8×8 tiles. Gaussian noise SD is 0.22. Horizontal stripes are class zero. Positions use zero-based indices. Dense models fit eight hidden units with L-BFGS, seed 49. Their inputs are either 64 raw pixels or two pooled absolute differences.

The learned model has 36 kernel weights, four head weights and one bias. Each shared 3×3 filter produces 36 valid or 64 wrapped activations per tile. Rectify, spatially average, optionally mask channels during training, then compute one binary logit. The loss is mean binary cross entropy plus half the L2 coefficient times the squared nonbias norm. Seed 75 initializes weights. Seed 76 orders six minibatches per epoch and samples dropout. Use step size 0.8 for 40 epochs and restore the earliest minimum validation loss.

`shared` reports four regularization settings on valid windows. `valid_positions` separates the initial failure by location. `borders` refits each geometry without regularization and uses seeds 81–83 for paired position checks. Reusing one noise field across positions isolates the change. These are dependent observations.
