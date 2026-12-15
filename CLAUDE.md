# CLAUDE.md

## What this is

Code for "Modular Sensor Fusion for Semantic Segmentation" (Blum, Gawel, Siegwart, Cadena,
IROS 2018, arXiv 1807.11249). Single-modality segmentation experts (RGB, depth; FCN or
AdapNet) are trained separately and fused at decision level without joint training:
averaging of softmax scores, Bayes fusion with confusion matrices measured on a held-out
"measure" set, and Dirichlet fusion (class-conditional Dirichlet models of the expert
softmax outputs). The claim is that this modular fusion matches or beats a jointly trained
fusion network (FusionFCN), on SYNTHIA-RAND-CITYSCAPES and Cityscapes.

## Layout

- `xview/models/`: TensorFlow 1.x graph models, sklearn-like interface (`fit`, `score`,
  `predict`, `import_weights`, `export_weights`), all built on `base_model.BaseModel`
  (tf.data feedable iterators). `simple_fcn.py` (VGG16 FCN expert), `adapnet.py`,
  `average_mix.py`, `bayes_mix.py`, `dirichlet_mix.py` (+ `dirichletDifferentiation.py`
  for the parameter fit), `fusion_fcn.py` (joint baseline; its class still uses an older
  queue-based BaseModel API and does not build), `variance_mix.py` (same problem).
- `xview/datasets/`: dataset drivers; `synthia_cityscapes.py` is SYNTHIA-RAND-CITYSCAPES
  (12 classes, 13 with lane markings; `resize=True` gives 768x384; test split is halved into
  measure and test sets).
- `experiments/`: sacred experiment scripts (training, bayes_fusion, dirichlet_fusion,
  rerun) that expect the authors' experiment archive (no longer downloadable).
- Notebooks reproduce the paper tables from the authors' stored experiment records.
- `xview/settings.py` (not tracked) must define `DATA_BASEPATH`,
  `EXPERIMENT_STORAGE_FOLDER`, `EXP_OUT`.

## Docker (replication)

- `Dockerfile`: `nvcr.io/nvidia/tensorflow:23.03-tf1-py3` (TF 1.15.5, Python 3.8), pip deps,
  generated `xview/settings.py` (`/data`, `/work`), two numpy rot fixes applied with sed in
  the image (NpzFile keys indexing, `np.expand_dims` axis). Non-root user `osrr`.
- `docker/prepare_synthia.py`: extracted `SYNTHIA_RAND_CITYSCAPES.rar` -> layout read by
  `SynthiaCityscapes` (768x384, labels as npy, random 80/20 split with seed 1).
- `docker/msf_pipeline.py`: `train --model fcn --modality rgb|depth`, `train --model
  fusion_fcn` (port of the upstream `fusion_fcn` network onto the tf.data BaseModel),
  `evaluate` (RGB, Depth, Average, Bayes, Dirichlet, FusionFCN; per-class IoU table,
  `results.json`). Checkpoints every 1000 iterations and resumes.
- `docker/run_demo.sh` (default CMD): runs the three trainings and the evaluation; prints
  `[demo] RESULT: PASS|FAIL`. Needs `--gpus all`, data at `/data/synthia`, output in `/work`.

```
docker build -t osrr/ethz-asl__modular_semantic_segmentation:demo .
docker run --rm -v <raw>:/raw:ro -v <data>:/data osrr/ethz-asl__modular_semantic_segmentation:demo \
    python3 docker/prepare_synthia.py /raw/RAND_CITYSCAPES /data/synthia
docker run --rm --gpus all -v <data>:/data -v <work>:/work -e ITERS=20000 \
    osrr/ethz-asl__modular_semantic_segmentation:demo
```
