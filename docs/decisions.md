# Decisions to review

## 01 · Separate optimization error from model error

After 120 updates at 0.25, descent agrees with least squares within 1e−10. Linear RMSE is still 1.892. The quadratic reaches 0.421. Choose degree two for this generator. Penalty 10 looks better at 0.413, but the median paired gain across new draws is −0.051. Keep penalty zero as a reference. Recheck at lower sample sizes.

## 02 · Choose weights without final labels

Always predicting zero achieves 79.2% accuracy while missing every positive. Epoch 24 detects 16 of 25 positives at a cost of 31 false alarms. Fisher detects 14 with nine false alarms. Two fewer misses cost 22 more alarms, so their total costs tie at 11 units per miss. Use a stated cost model before choosing a classifier.

## 03 · Check the stable feature before trusting the proxy

Both channels win all 20 paired evaluations with aligned coupling. Median gains are 0.293, −0.392 and −1.260 as coupling moves from positive to zero to negative. If sign changes are credible, retain the stable comparison. Revisit under a specified distribution of shifts and different training draws.

## 04 · Test the boundary before increasing capacity

The unregularized learned network reaches validation loss 0.022 but only 0.625 unseen TSS. The initial goal above 0.8 failed. Dropout alone reaches 0.900. Fixed differences reach 1.0 but encode orientation directly. Across three fresh noise fields, valid windows drop below 0.02 at position 6. Wrapping restores equal spatial coverage. Its translation test changes pixels while preserving the logit. This choice assumes periodicity. Test reflection or explicit edge examples before transferring it to bounded scenes.
