# SimHSIC-ProtoNet and SimHSIC-FOMAML

Two meta-learning baselines on the SimHSIC network. They are trained on Chikusei only and use the
target scene's K labelled pixels per class only at meta-test. Nothing in `../simhsic`, `../cpe` or
the original FDFSL files is changed.

| | SimHSIC (`../simhsic`) | SimHSIC-ProtoNet | SimHSIC-FOMAML |
|---|---|---|---|
| Training data | K labelled target pixels per class | Chikusei episodes | Chikusei episodes |
| Training loss | cross entropy + 0.01 x two contrastive losses | cross entropy on -(squared distance to prototypes) | cross entropy |
| Augmentation | mixing and masking | none | none |
| Target pixels used for | thousands of training steps | prototypes and normalization | a few gradient steps and normalization |
| Decision | classifier x two contrastive scores | nearest prototype | classifier |

## Same as the existing experiments

- Labelled and test pixels, split seeds, K, 9 x 9 patches, metrics, output files, W&B layout.
- Splits x episodes as in the FDFSL runs: quick 1 x 20, dev 3 x 1000, final 10 x 5000. One episode is
  one Adam update for both methods. The result is always the last episode's.
- Source pool of FDFSL: the first 100 patches of every Chikusei class that has at least 100.
- Episodes of FDFSL's size: as many classes as the target scene has, 20 patches of each. FDFSL
  uses 1 support + 19 query patches; here it is K + (20 - K), so that training matches the K-shot test.
- Both methods see the same episodes and start from the same weights in a given split.

## Changes to the SimHSIC network, the same for both methods

1. **Bands.** The first layer has Chikusei's 128 inputs. Every target spectrum (103, 200 or 204 bands)
   is interpolated linearly to 128 bands. This adds no parameters. A learned target layer would have
   to be trained on the target, which ProtoNet does not do. The interpolation is by band
   index: the scenes cover different wavelengths, so band i does not mean the same wavelength in both.
2. **Scaling.** Each band is scaled to 0..1, as SimHSIC does. For Chikusei the minimum and maximum
   are those of the labelled patches, because the prepared file holds only these.
3. **Batch normalization.** The two layers keep their trained scale and shift. Mean and variance come
   from the support set and also normalize the queries, in training and in testing (MetaBN in
   Bronskill et al., TaskNorm, ICML 2020). A test pixel's prediction therefore does not depend on
   other test pixels.
4. **Second head.** It only serves SimHSIC's second contrastive loss, so it is removed. ProtoNet has no
   classifier layer and uses the 32 features that enter the classifier in SimHSIC.

`OA_classifier_only` in the SimHSIC results is its number without the two contrastive scores.

Dropout (0.1) is on in every training step, FOMAML's adaptation included, and off for predictions.

## FOMAML

The inner loop is plain gradient descent on the whole support set, for all weights. The outer update
applies the query gradient at the adapted weights to the initial weights. The number of
steps is the same in training and at the target. Defaults: inner learning rate 0.01 and 5 steps, the
training values of Finn et al. (ICML 2017) for mini-ImageNet; Adam with 0.001 outside, as in FDFSL.
They use 2 tasks per update and 10 steps at test; here it is 1 and 5.

`train/accuracy` is measured on Chikusei queries. Choose settings by it, not by the test OA.
