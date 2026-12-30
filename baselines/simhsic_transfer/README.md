# The same SimHSIC target training from four starting points

Does knowledge from Chikusei help SimHSIC, and is a meta-learned start better than a conventionally
pretrained one? Only the starting weights of the backbone differ between the rows.

| `--start` | Source stage on Chikusei | Target stage |
|---|---|---|
| `scratch` | none | SimHSIC, 200 epochs |
| `pretrain` | supervised classification | the same |
| `protonet` | SimHSIC-ProtoNet's meta-training | the same |
| `fomaml` | SimHSIC-FOMAML's meta-training | the same |

Original SimHSIC (`../simhsic`) is the reference on each scene's own bands. It differs from `scratch`
only in the bands, so `scratch` is the row to compare with.

## Target stage

It is `../simhsic/run_split.py` itself, not a copy: loss, augmentation, optimizer, learning rate schedule,
steps per epoch, scoring and pixels are the same. `target_split.py` changes two things around it:

1. The spectra are interpolated to 128 bands, as in `../simhsic_meta`.
2. The starting backbone is written into the new network before training.

**What is handed over:** the weights of the embedding layer and of the MLP block, including the scale and
shift of their two batch normalization layers. **What is not:** both heads and the classifier, which start
from the same random weights in every row, and the running mean and variance of batch normalization, which
start at 0 and 1 in every row. All four rows use the same random numbers for augmentation and dropout.

## Source stage

- All rows take their source patches from the same pool, `../simhsic_meta/episodes.py`, and start
  from the same random backbone as `scratch`.
- Number of updates: quick 20, dev 1000, final 5000, all with Adam and the same learning rate.
- `pretrain` classifies all source classes of the pool with cross entropy, without augmentation. Its batches
  are random and as large as an episode (20 patches x target classes).
- An update of FOMAML costs more computation than one of the others, because of its inner steps. Updates
  and patches are equal, not time. `source_train_s` has the time.
- `protonet` and `fomaml` take the weights before any adaptation. A finished `../simhsic_meta` run
  with the same settings, mode and split is reused if the code has not changed since. Otherwise the
  meta-training runs here first. `source_train_s` is then from that run, possibly on another GPU.

## Fixed before seeing results

- Report the test OA at epochs 1, 5, 20, 50 and 200. The final result is epoch 200.
- Compare split by split, because all rows share the split's pixels: every start minus `scratch`
  (benefit, or negative transfer) and each meta-learned start minus `pretrain`.
- Conclusions come from the 10 `final` splits. `compare.py` prints both tables, with Wilcoxon's
  signed-rank test. Its p values are not corrected for the number of comparisons.
