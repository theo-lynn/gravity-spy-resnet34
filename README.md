# Gravity Spy glitch classifier (ResNet-34)

Classifies LIGO glitch spectrograms into 22 classes by fine-tuning an ImageNet-pretrained ResNet-34.

**[Try the demo](https://theo-lynn.github.io/gravity-spy-resnet34/)**: browse glitches and see what the model said about each one.

There are three original Colab notebooks, which differ only in how training starts or in the loss:

| Notebook | Training |
| --- | --- |
| [`gravity_spy_resnet34_baseline.ipynb`](gravity_spy_resnet34_baseline.ipynb) | All layers train for 25 epochs |
| [`gravity_spy_resnet34_warmup.ipynb`](gravity_spy_resnet34_warmup.ipynb) | 2 epochs training only `layer4` and the output layer, then all layers for 23 epochs |
| [`gravity_spy_resnet34_class_weighted.ipynb`](gravity_spy_resnet34_class_weighted.ipynb) | Same as the baseline (the best run so far), but with a class-weighted loss |

## Run it

1. Upload a notebook to [Google Colab](https://colab.research.google.com).
2. Choose Runtime → Change runtime type → T4 GPU.
3. Choose Runtime → Run all.

A run takes about 20 minutes on a T4, including the 3.9 GB download. The data comes from the public Kaggle
copy of the Gravity Spy training set (`tentotheminus9/gravity-spy-gravitational-waves`). No Kaggle credentials
were needed in testing, but if the download asks for them, add `KAGGLE_USERNAME` and `KAGGLE_KEY` to Colab's
Secrets panel.

## Method

- **Data:** 7,967 glitches, each rendered at 4 durations (0.5, 1, 2 and 4 s), using the dataset's own
  split of 5,587 train / 1,200 validation / 1,180 test.
- **Input:** each duration is converted to greyscale and resized to 224×224, then the 4 are stacked as one
  4-channel image.
- **Model:** ResNet-34 with a new 4-channel first layer, initialised from the averaged pretrained RGB
  filters, and a new 22-class output layer.
- **Augmentation:** time shifts of up to ±10% only. Flips and frequency shifts would change what a glitch
  means.
- **Training:** 25 epochs, AdamW with a one-cycle learning rate (peak 1e-3), batch size 64, cross-entropy
  with label smoothing 0.1, and mixed precision on GPU. The weights from the best validation epoch are kept.
- **Class-weighted loss (third notebook only):** each class's loss is weighted by
  `n_train / (22 × n_class)` (sklearn's `balanced` weights), so rare classes such as Paired_Doves (~20 training
  glitches) count as much in total as Blip (~1,300). Label smoothing 0.1 is kept.

## Results

One full run of each notebook on a Colab T4. Test scores use the 1,180 held-out glitches.

| | Baseline | Frozen warm-up |
| --- | --- | --- |
| Test accuracy | **97.80%** | 97.63% |
| Test macro-F1 | **0.9437** | 0.9431 |
| Best validation accuracy | **98.17%** | 98.08% |
| Best epoch (of 25) | 22 | 20 |

**The two are effectively tied.** The gap is 2 test images and 1 validation image, from a single run each,
which is too small to separate from random variation. The frozen warm-up gave no measurable benefit here, and
it didn't remove the validation dips near peak learning rate either: it fell to 68.7% at one point, while the
baseline's lowest point after its first epoch was 88.3%.

### Comparison

| | Baseline | Frozen warm-up |
| --- | --- | --- |
| Correct on test set | 1,154 / 1,180 | 1,152 / 1,180 |
| Classes with the higher F1 | 7 | 3 |
| Classes tied | 12 | 12 |
| Lowest validation accuracy after the first epoch | 88.3% | 68.7% |
| Final train loss | 0.621 | 0.621 |

The baseline's 7 per-class wins are mostly small, and the warm-up's biggest win is on Tomte, a class with only
13 test samples. Since the warm-up adds code without improving results, the baseline is the better default.

### Per-class F1

| Class | Test samples | Baseline | Frozen warm-up |
| --- | --- | --- | --- |
| 1080Lines | 50 | 0.980 | 0.980 |
| 1400Ripples | 9 | 0.947 | 0.947 |
| Air_Compressor | 9 | 0.941 | 0.941 |
| Blip | 273 | 0.989 | 0.991 |
| Chirp | 10 | 1.000 | 1.000 |
| Extremely_Loud | 64 | 0.962 | 0.961 |
| Helix | 42 | 1.000 | 0.988 |
| Koi_Fish | 102 | 0.995 | 0.990 |
| Light_Modulation | 78 | 0.975 | 0.968 |
| Low_Frequency_Burst | 90 | 0.989 | 0.989 |
| Low_Frequency_Lines | 66 | 0.954 | 0.947 |
| No_Glitch | 21 | 0.909 | 0.909 |
| None_of_the_Above | 11 | 0.783 | 0.783 |
| Paired_Doves | 4 | 0.667 | 0.667 |
| Power_Line | 68 | 0.993 | 0.993 |
| Repeating_Blips | 37 | 0.972 | 0.959 |
| Scattered_Light | 67 | 0.985 | 0.970 |
| Scratchy | 50 | 0.971 | 0.980 |
| Tomte | 13 | 0.929 | 0.963 |
| Violin_Mode | 64 | 1.000 | 1.000 |
| Wandering_Line | 7 | 0.833 | 0.833 |
| Whistle | 45 | 0.989 | 0.989 |

The weakest classes are the same in both runs: Paired_Doves, None_of_the_Above and Wandering_Line. They have
very few test samples, so their scores are noisy.

## Class-weighted loss

`gravity_spy_resnet34_class_weighted.ipynb` takes the baseline, the best of the two runs above, and adds
class weights to the loss. The aim is to lift the weakest classes (Paired_Doves, None_of_the_Above and
Wandering_Line), which are also the rarest.

**Result: full class weighting did not help.** It was tested as `weight_balanced` in the
[experiments below](#imbalance-and-accuracy-experiments), not by running this notebook. The loss weights are the same,
but blank training images were removed from both columns. Mean of 3 runs on all 1,180 test glitches:

| | Baseline | Class-weighted |
| --- | --- | --- |
| Test accuracy | **97.63%** | 97.34% |
| Test macro-F1 | **0.942** | 0.935 |
| Paired_Doves F1 (4 test glitches) | **0.635** | 0.505 |
| None_of_the_Above F1 (11) | **0.831** | 0.764 |
| Wandering_Line F1 (7) | 0.798 | **0.893** |

## Data problems found

Checking the files against the metadata CSV turned up two problems that affect the scores above:

- **106 of the 7,967 glitches are blank images** (74 train, 16 validation, 16 test), mostly Extremely_Loud. Two of the
  four Paired_Doves in the test set are blank, which probably explains why both runs above scored exactly 0.667 on that
  class (finding the other two and nothing else gives 0.667).
- **106 of the 1,179 distinct test glitches happened within 4 seconds of a training glitch** on the same detector, so
  their 4-second spectrograms partly show the same moment. This can make test scores look better than they are.

The experiments below therefore leave blank images out of training, score only *clean* glitches (not blank, not
overlapping an earlier split), and keep overlapping glitches in the same cross-validation fold.

## Imbalance and accuracy experiments

[`gravity_spy_experiments.ipynb`](gravity_spy_experiments.ipynb) runs the suite in [`gravityspy/`](gravityspy) on a
Colab GPU. Every method uses the baseline recipe with one change, and 3 seeds, because the runs above showed that
single-seed differences of a couple of images mean nothing.

| Question | Methods |
| --- | --- |
| Does re-weighting the loss help rare classes? | `weight_sqrt` (mild), `weight_balanced` (full) |
| Does oversampling them work better? | `oversample_sqrt` (mild), `oversample_balanced` (full) |
| Does focusing on hard examples help? | `focal` |
| What else improves accuracy? | `physical_shift`, `spec_mask`, `mixup` |

`physical_shift` fixes a flaw in the original augmentation: the four channels cover 0.5, 1, 2 and 4 seconds, so
shifting them all by the same number of pixels moves the glitch by a different time in each. It shifts them by the
same number of seconds instead.

The best imbalance method and every accuracy trick that helps are combined into `final`, using validation scores
only. Baseline and `final` are then compared by 5-fold cross-validation over every usable glitch, because the test
set has only 7 Wandering_Line and, once blank and overlapping images are removed, no Paired_Doves at all.

### Findings

The full tables are in [`results/summary.md`](results/summary.md). Mean ± standard deviation of 3 seeds, on clean
glitches:

| Method | Validation macro-F1 | Test macro-F1 | Test accuracy |
| --- | --- | --- | --- |
| `original` (blank images kept) | 0.955 ± 0.009 | 0.949 ± 0.009 | 97.4% |
| `baseline` (blank images dropped) | 0.944 ± 0.004 | 0.954 ± 0.002 | 97.7% |
| `weight_sqrt` | 0.947 ± 0.001 | 0.957 ± 0.005 | 97.8% |
| `weight_balanced` | 0.948 ± 0.004 | 0.952 ± 0.004 | 97.5% |
| `oversample_sqrt` | **0.961** ± 0.014 | 0.957 ± 0.008 | 97.8% |
| `oversample_balanced` | 0.953 ± 0.010 | 0.954 ± 0.006 | 97.8% |
| `focal` | 0.956 ± 0.007 | **0.962** ± 0.009 | 97.8% |
| `physical_shift` | 0.948 ± 0.003 | 0.957 ± 0.007 | 97.9% |
| `spec_mask` | 0.951 ± 0.009 | 0.952 ± 0.023 | 97.7% |
| `mixup` | 0.956 ± 0.008 | 0.952 ± 0.002 | 97.4% |

![Test macro-F1 of each method, one dot per seed](results/figures/screen.png)

**No single change clearly beats the baseline.** The methods are 0.01 to 0.02 apart, and repeat runs of one method
often differ by about 0.01.

`final` combines `oversample_sqrt`, `physical_shift`, `spec_mask` and `mixup`. It looked better on the test set
(98.1% against 97.7% accuracy, macro-F1 0.961 against 0.954), but **cross-validation did not confirm it**:

| Cross-validation, 6,299 glitches | Baseline | Final |
| --- | --- | --- |
| Correct | **6,169** | 6,159 |
| Accuracy | **97.9%** | 97.8% |
| Macro-F1 | 0.955 | 0.956 |
| Rare-class F1 | 0.908 | 0.917 |

The macro-F1 change is +0.001, with a 95% bootstrap interval of -0.007 to +0.009. The simple baseline is therefore
still the better default. These numbers cover 4 of the 5 folds: the free Colab GPU was reclaimed before the last
`final` run finished.

![F1 per class, baseline against final](results/figures/per_class_f1.png)

**What is left to fix.** The weakest class is None_of_the_Above (F1 0.72), which is a catch-all with no shape of its
own. [`results/disagreements.csv`](results/disagreements.csv) lists the glitches where both models agree with each
other but not with the label. Looking at the ten most confident, some are plain model errors (two clear blips called
one Blip), while others have a doubtful label (a nearly empty image labelled Low_Frequency_Lines).

Run the tests with `python -m pytest`; they need no GPU or download.

## Demo page

The [demo](https://theo-lynn.github.io/gravity-spy-resnet34/) shows 118 glitches with their four spectrograms, the baseline's top five answers and
the dataset's label. It is also in [`docs/`](docs) and opens straight from disk. The predictions are the saved
cross-validation ones, so nothing runs live. Over all 7,860 usable glitches the baseline got 7,686 right (97.8%, macro-F1
0.955). `python -m gravityspy.demo` rebuilds the images and data.

## Trained model

The warm-up model weights (`resnet34_gravityspy_warmup.pt`, 85 MB) are kept locally in `models/`, not in this
repo. Loading them and re-scoring the test set reproduced the 97.63% result. The baseline weights were not kept,
so rerun the baseline notebook to recreate them. The class-weighted notebook saves its weights as
`resnet34_gravityspy_class_weighted.pt`.
