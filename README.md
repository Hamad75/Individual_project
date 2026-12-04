# Does label smoothing improve calibration without sacrificing segmentation?

Hamad, Research Methods in Data Science, image segmentation project.

## What the notebook studies

`Hamad-label-smoothing.ipynb` trains a five-class semantic segmentation network (background 0, person 1, car 2, chair 3, clock 4) on the 700-image teaching set built from ADE20K and COCO. The only thing that changes between runs is the label smoothing factor `eps` in the cross-entropy loss. Each run is judged on two things at once, on the same test pixels at original resolution:

* calibration: expected calibration error (ECE) with 15 equal-width confidence bins fixed before training, computed over all valid pixels, over foreground pixels, in an edge band and in object interiors, and per class (top-label and classwise ECE); reliability diagrams with pixel counts per bin; negative log-likelihood; Brier score; and the signed gap between confidence and accuracy;
* segmentation: IoU, Dice, precision and recall per class, the four-class foreground mean IoU and a three-class mean without clock.

## Arms

| Arm | `eps` | Target for the true class | What changes |
|---|---|---|---|
| ls0.00 | 0.00 | 1.00 | plain cross-entropy, the reference |
| ls0.05 | 0.05 | 0.96 | mild smoothing |
| ls0.10 | 0.10 | 0.92 | stronger smoothing |

Held fixed for all arms: RegNetX-1.6GF encoder with ImageNet weights and a U-Net decoder built from depthwise separable convolutions; 320 by 320 training crops; SGD with momentum 0.9 and weight decay 1e-4, encoder at a quarter of the decoder learning rate; exponential warm-up then cosine decay; uniform class weights (weights would change the class prior inside the loss and so confound calibration); a rare-class feed in which training images containing clock are drawn three times as often (`clock_repeat`) and half of the crops from those images are placed on a clock pixel (`anchor_prob`), the same seeded draws in every arm, because with plain uniform crops the network can learn never to predict clock; 48 epochs and the same number of updates; the crops and batch order within a seed; and the evaluation. Seeds 2901, 2902 and 2903 for every arm; split seed 2990.

Rules fixed before training (also stated in Part A of the notebook): the checkpoint inside a run is the epoch with the best validation four-class IoU; the deployed model is the arm with the lowest validation ECE among arms within 0.01 IoU of the best arm, then its best seed; the hypothesis holds for a smoothing arm if the paired bootstrap 95% interval for the change in test top-label ECE lies below zero and the lower end of the interval for the change in four-class IoU lies above minus 0.02. The answer to the research question rests on the 0.10 arm alone, so only one test decides it; the 0.05 arm is a dose-response check and cannot turn a negative answer into a positive one. A post-hoc temperature fitted on validation is reported separately as a secondary diagnostic and does not enter that rule.

## Limitations of the design

Part A of the notebook lists them in a cell of their own: one architecture and one training budget; checkpoints chosen on validation IoU rather than calibration; a small test split with few clock images; a bootstrap interval that is conditional on the three trained seeds; ECE values that depend on the fixed 15-bin choice; an edge band of fixed pixel width; and a single deciding arm (0.10), with 0.05 read only as a dose-response check.

## Data placement

Put these next to the notebook, or in `/content` on Colab:

* `RMDS_segmentation_dataset_semA_2026.zip` (or the extracted folder holding `annotations.json` and `images/`)
* `Gemini-images.zip`, or a `gemini/` folder with the ten images and `prompts.txt`

If either is missing on Colab, the inputs cell opens one upload prompt for both, so a long run never waits for a file at the end. Outside Colab a missing dataset stops the notebook with a message saying where to put it. If the Gemini images are still missing, Part M prints a note and the rest of the run completes.

## Running on Colab

1. Open the notebook in Colab and choose Runtime, Change runtime type, T4 GPU.
2. Runtime, Run all. Upload the two zips when the prompt appears.
3. Read the timing pilot output in Part F. If it says the projection is over budget on a fresh run, set `HD["epochs"]` to the value it suggests (or set the environment variable `HD_EPOCHS`) and run again. On a resumed session do not change `epochs`: it is part of the run key, so finished runs would be discarded.
4. The last cell downloads `hamad_calibration.zip`. Keep it, and download the executed notebook with File, Download, Download .ipynb.

If the session disconnects during training, set `RESET_EVIDENCE = False` in the first code cell and Run all again. Finished runs whose key (settings plus split) still matches are loaded instead of retrained, and the timing pilot then projects only the runs still to do.

## Run order

| Part | Content |
|---|---|
| A | settings, package check, inputs, rules fixed before training, design limits |
| B | decode label maps, cache images |
| C | duplicate screen and split |
| D | exploratory analysis of the training split |
| E | data feed, network, scoring code |
| F | timing pilot and nine training runs |
| G | selection on validation |
| H | test tables, reliability diagrams, calibration breakdowns |
| I | paired bootstrap, decision records and the overall verdict |
| J | per-image view and failure cases |
| K | temperature scaling (secondary) |
| L | MaskFormer comparator |
| M | segment any image, Gemini images |
| N | facts and evidence archive |

## Runtime

On a Colab Tesla T4 with mixed precision, the timing pilot measured 0.0999 s per training update and 4.5513 s per validation pass, which gives 6.9925 min per run. For the nine runs it projected 69.4536 min for the whole notebook against the 110 min budget, so `epochs` stayed at 48. Each training run took between 7.05 and 7.16 min (the `minutes` column of the run table), and the whole notebook, from the first cell to the archive, took 68.5002 min (`minutes_since_start` in the facts record).

## What the run writes

Everything goes into `hamad_calibration/`, zipped as `hamad_calibration.zip`:

* `settings.json`, `environment.txt`, `split_manifest.csv`, `records.jsonl` (one record per step, in order, for the current session only; it starts again in every session)
* `tables/` with every displayed table as CSV, including `per_image_test.csv`
* `figures/` with every figure as PNG
* `runs/<run key>/<run>/` for the current run key only (folders from earlier settings are not packed) with `result.json` (settings, curves, validation and test metrics, fitted temperature) and `val_T1.npz`, `test_T1.npz`, `test_Tfit.npz` holding per-image 5 by 5 confusion counts and per-image calibration counts
* `runs/comparator_test.npz`, `anyimage/` and `gemini_out/` with label maps and overlays

Checkpoints are written to `hamad_work/runs/<run key>/` and are not zipped.

## Segmenting a new image

After the notebook has run (or after the deployed checkpoint has been loaded in Part G):

```python
labels, confidence = segment_any("my_photo.jpg", save_as="my_photo")
```

`labels` has the original height and width with values 0 to 4, `confidence` holds the winning probability per pixel. With `save_as` the label map PNG and an overlay with a class legend and the confidence map are saved in `hamad_calibration/anyimage/`.

## Reproducibility

The split, the crops and the batch order are seeded, and the same seed gives the same crops and batch order in every arm, so the smoothing factor is the only difference between runs that share a seed. GPU convolution kernels are not bitwise deterministic, so a rerun can differ in the last digits; the three seeds per arm and the bootstrap intervals are there so that conclusions do not rest on those digits. All settings can be overridden from the environment with `HD_` plus the key in capitals, which is useful for a short trial run on a CPU.
