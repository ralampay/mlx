# Zero-shot dataset inputs

For each target in the [evaluation config](zero-shot-adapters.md), supply a unique
`name`, dataset `yaml`, native COCO `annotations`, the `images` root and `metadata`.
Use the original image IDs and category mapping. Check class order against the
foundation before running inference. Keep evaluation images out of training and
checkpoint selection.

Choose the metadata reader that matches the file naming convention. The ACDC
reader extracts weather and sequence from relative paths. The MRTMD reader
groups frames by video. Preserve these names when relocating files. Correlated
frames from the same sequence do not represent independent trials.

Run the `prepare` phase to verify inputs and inspect `datasets.json` for class
counts, crowd annotations and source paths. Keep native crowd flags and areas
when evaluating COCO metrics. Area definitions can affect comparisons across
datasets.
