# ML Experiments

A classifier recognizes stripes at five positions and fails at the sixth. Its validation loss still looks excellent. Find the failure, change one boundary condition and replay the same tiles through both models.

## Run the experiment

Use Python 3.14 in a fresh environment from this directory. Installation needs package access. The four programs run offline, generate their own data and write JSON to standard output.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B stripes.py
python -B -m unittest discover -v
```

For a smaller check, run `python -B -m unittest test_stripes.Stripes.test_translation`. This rotates the rows of a batch by three places and compares the model’s logits before and after the shift.

### What breaks at the border?

Each number is true skill statistic (TSS) on 240 generated tiles at one position, using noise seed 81. TSS adds sensitivity and specificity and subtracts one. A constant decision scores zero and a perfect decision scores one.

| Filter windows | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fully inside the tile | 1 | 1 | 1 | 1 | 1 | 0.008 |
| Wrap across edges | 1 | 1 | 1 | 1 | 1 | 1 |

Both networks learn on positions 1–3. Inspect `borders` in the [full output](examples/stripes.json) for the other draws. Wrapping treats the tile as periodic. An ordinary photograph may need a different boundary rule.

## Three more ways to challenge a score

| Run | Question | Local observation |
| --- | --- | --- |
| [python -B calibration.py](examples/calibration.json) | Does a small ridge gain repeat? | Penalty 10 wins on the first draw and loses on all 20 follow-ups. |
| [python -B boundary.py](examples/boundary.json) | How much does a miss cost? | Fisher costs 20 versus 40 at equal costs. At 20 units per miss, saved perceptron weights cost 211 versus Fisher’s 229. |
| [python -B features.py](examples/features.json) | Which sensor combination travels best? | Both channels lead on five folds at 0.854. With the proxy reversed, both score −0.759 and the stable channel scores 0.486. |

Read the [experiment contracts](docs/design.md), [decision notes](docs/decisions.md) and [replay guide](runbooks/reproduce.md). The generators deliberately create failure cases. Scores describe these fixtures only. The examples include exploratory comparisons on visible test data. Reserve fresh data for further model selection.

## Experiment records

Each record pairs a design choice with its measured result, a deliberately broken alternative and the test that detects it.

- [Calibration and the ridge comparison](docs/evidence/calibration.md)
- [Class counts, checkpoint selection and error costs](docs/evidence/boundary.md)
- [Paired sensor comparisons and proxy reversal](docs/evidence/features.md)
- [Spatial gradients, checkpoint recovery and the failed border target](docs/evidence/stripes.md)

Run `python -B -m unittest -v test_examples` to compare all four programs with the saved JSON. Keys, types, integer counts and array order must match. Floating-point comparisons allow relative error of 1e−7 or absolute error of 1e−10. Investigate differences before updating any example.
