---
venue: IROS
year: 2018
repo: ethz-asl__modular_semantic_segmentation
url: https://github.com/ethz-asl/modular_semantic_segmentation
commit: 7c950f2
paper: Modular Sensor Fusion for Semantic Segmentation
languages: Python (TensorFlow 1.x)
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/prepare_synthia.py, docker/msf_pipeline.py, docker/run_demo.sh
base_image: nvcr.io/nvidia/tensorflow:23.03-tf1-py3
gpu_required: "yes"
data: downloaded SYNTHIA-RAND-CITYSCAPES rar (21 GB, no login, ~5 MB/s with 32 parallel range requests), converted to 768x384 (8.7 GB); the authors' pretrained experts, experiment records and split file (robotics.ethz.ch) are unreachable
demo: train RGB FCN, depth FCN and the jointly trained FusionFCN on SYNTHIA-RAND-CITYSCAPES (15k iterations each, batch 8, 240 px crops), then evaluate RGB, Depth, Average, Bayes and Dirichlet fusion of the separately trained experts and FusionFCN on 940 test images (paper Table V setting, 12 classes)
run_command: "docker build -t osrr/ethz-asl__modular_semantic_segmentation:demo . && docker run --rm -v <raw>:/raw:ro -v <data>:/data osrr/ethz-asl__modular_semantic_segmentation:demo python3 /opt/modular_semantic_segmentation/docker/prepare_synthia.py /raw/RAND_CITYSCAPES /data/synthia && docker run --rm --gpus all --shm-size=2g -v <data>:/data -v <work>:/work -e ITERS=15000 -e BATCH=8 osrr/ethz-asl__modular_semantic_segmentation:demo"
result: partial
result_detail: "Table V setting, 15k-iteration reduced schedule, own 80/20 split, 940 test images, mean IoU (paper): FusionFCN 71.6 (76.9), Dirichlet 65.7 (67.0), Bayes 69.0 (75.0), Average 68.1 (76.4), RGB 61.6 (72.2), Depth 65.2 (72.0). Modular fusion gains +3.9 (Bayes) / +3.0 (Average) mIoU over the best single expert (paper +2.8 / +4.1); joint FusionFCN still best, 2.6 points above Bayes (paper 0.5 above Average). Absolute values 5-10 points below the paper (experts undertrained); AdapNet Table I not run"
fixes: "authors' weights/experiment archive/split unreachable -> experts trained here, random 80/20 split (seed 1); SYNTHIA layout converted by docker/prepare_synthia.py (labels from R channel, resize to 768x384); sed in image: NpzFile keys() indexing, np.expand_dims(depth, 3) AxisError, scipy.misc.imread removed; imgaug installed --no-deps (avoids GUI opencv-python); upstream FusionFCN class (queue-based old BaseModel API) ported to tf.data BaseModel around the upstream fusion_fcn network; DirichletFusion trained-iterator label format and graph-context loss after fit() fixed in a subclass; augmentation scale+rotate can fall below the 240 px crop at 768x384 -> redraw augmentation"
image_size: 16.7 GB
build_minutes: 15
work_minutes: 150
date: "2026-12-15"
---

## Summary

The repository implements decision-level fusion of separately trained single-modality
segmentation experts (RGB, depth): Average of softmax scores, Bayes fusion with confusion
matrices measured on a held-out "measure" set, and Dirichlet fusion (class-conditional
Dirichlet models of the experts' softmax outputs), plus a jointly trained FusionFCN baseline.
The authors' pretrained experts and experiment archive are no longer downloadable, so the
RGB FCN, depth FCN and joint FusionFCN were trained here on SYNTHIA-RAND-CITYSCAPES with a
reduced schedule (15k iterations each, batch 8, 240x240 crops; total GPU time 2 h 11 min on an
RTX 3080 Laptop 16 GB) and the fusion methods were evaluated with the repository's own model
classes. The qualitative findings of Table V hold: every fusion beats both single experts
except Dirichlet (about equal to the depth expert, as in the paper, where it is below both
experts), Bayes and Average give +3 to +4 mIoU over the best expert, and the jointly trained
FusionFCN is the best method. The gap between FusionFCN and the best modular fusion is larger
here (2.6 vs 0.5 points), and absolute IoUs are 5-10 points below the paper because the experts
are undertrained. Result `partial`: reduced schedule, own data split, FCN experts only (the
AdapNet experiments of Table I were not run).

## Repository

- `xview/models/`: TF1 graph models with an sklearn-like interface on `base_model.BaseModel`
  (tf.data feedable iterators): `SimpleFCN` (VGG16 FCN), `Adapnet`, `AverageFusion`,
  `BayesFusion`, `DirichletFusion`; `FusionFCN` and `VarianceFusion` still use an older
  queue/placeholder BaseModel API and cannot be instantiated.
- `xview/datasets/synthia_cityscapes.py`: SYNTHIA-RAND-CITYSCAPES driver (12 classes, 13 with
  lane markings; test split halved into measure and test sets, `random_state=1`).
- `experiments/`: sacred scripts (training, bayes_fusion, dirichlet_fusion, rerun) built around
  the authors' experiment database (not available).
- Notebooks print the paper tables from the authors' stored records. Table V (FCN, no lane
  markings) in `Synthia Rand Cityscapes Examples.ipynb`: FusionFCN 76.90, Dirichlet 66.96,
  Bayes 74.99, Average 76.38, Variance 66.35, RGB 72.24, Depth 72.01 mean IoU.

## Steps

1. README/notebooks: everything depends on `experimental_data.tar.gz` (pretrained models,
   configs) and `synthia_train_test_split.json` on robotics.ethz.ch; both time out (TCP
   connect timeout on ports 80 and 443), no Wayback copy. Training is therefore needed.
2. SYNTHIA download: `synthia-dataset.net/download/808/` redirects to
   `synthia-dataset.cvc.uab.cat/SYNTHIA_RAND_CITYSCAPES.rar` (20 970 055 295 bytes, no login,
   CC BY-NC-SA 3.0). One connection gives ~0.35 MB/s; 64 range chunks with 32 parallel curls
   gave ~5 MB/s, about 2 h in total. Extracted RGB, Depth and GT/LABELS (GT/COLOR skipped);
   9400 frames. Labels are 16-bit PNGs with the class id in the R channel, depth is a 3x16-bit
   PNG.
3. `docker/prepare_synthia.py` converts to the layout `SynthiaCityscapes` reads
   (`RGB|Depth|GT/LABELS_NPY/Stereo_Right/Omni_F`), resized to 768x384 as `resize=True` does,
   with a random 80/20 split (7520 train, 1880 test -> 940 measure + 940 test). 1.5 min.
4. Dockerfile on the NGC TF 1.15.5 image. First build pulled `opencv-python` 5.x through
   imgaug's dependencies; imgaug now installed with `--no-deps`, headless OpenCV 4.8 and numpy
   pinned at 1.22.2.
5. Rot found on a synthetic 60-frame dataset (plumbing test):
   `ImportError: cannot import name 'imread' from 'scipy.misc'` -> `imageio.imread`;
   `numpy.AxisError: axis 3 is out of bounds` in `np.expand_dims(blob['depth'], 3)` -> `-1`;
   `weights.keys()[0]` on NpzFile -> `list(...)[0]` (all sed in the image only);
   `ValueError: empty range for randrange()` in the upstream augmentation (scale to 0.7 then
   rotation leaves < 240 px at 768x384) -> the training generator redraws the augmentation.
6. `docker/msf_pipeline.py`: training loop on the upstream models with 8 parallel generator
   shards, checkpoints every 1000 iterations with resume; FusionFCN ported (`JointFusionFCN`
   wraps the upstream `fusion_fcn` function: two VGG16 encoders, concatenated conv4_3/conv5_3
   features, FCN decoder); `DirichletFusion` needed a subclass (its measurement graph expects
   integer label maps but BaseModel declares one-hot labels; after `fit()` it rebuilds its
   graph and `__exit__` then fails with `RuntimeError: generator didn't stop`).
   Hyperparameters not recorded in the repository: FCN `num_units` 64 (DA-RNN default; AdapNet
   configs use 20), Adam lr 1e-4 (BaseModel default), no batch norm (the fusion pipeline loads
   FCN experts with `batchnorm=False`), Dirichlet delta = beta = 1e-2 (function defaults),
   sigma 1, data class prior.
7. Full run: RGB 15k iterations at 8.5 it/s (30 min), depth 15k at 8.2 it/s (31 min),
   FusionFCN 15k at 4.2 it/s (60 min), evaluation ~10 min. GPU memory 14.6 / 16 GB, RAM < 6 GB.

## Result

Training loss (mean over 100 iterations) at 15k: RGB 0.50, depth 0.46, FusionFCN 0.36.

```
[eval] IoU on 940 test images (mean over classes without void)
               Fusion_FCN  Dirichlet      Bayes    Average        RGB      Depth
          mean     0.7162     0.6571     0.6904     0.6811     0.6156     0.6516
      accuracy     0.9362     0.9234     0.9268     0.9356     0.9022     0.8967
          void     0.6154     0.5246     0.5516     0.5385     0.5295     0.3706
           sky     0.9667     0.9484     0.9709     0.9600     0.9205     0.9710
      building     0.9350     0.9318     0.9260     0.9329     0.8866     0.9195
          road     0.8849     0.8861     0.8727     0.8800     0.8556     0.7234
      sidewalk     0.8919     0.8932     0.8703     0.8857     0.8457     0.7431
         fence     0.6353     0.6040     0.5770     0.6009     0.5621     0.5856
    vegetation     0.8529     0.8357     0.8303     0.8266     0.7462     0.8175
          pole     0.4638     0.2346     0.4323     0.3584     0.2707     0.3917
           car     0.8232     0.8503     0.8121     0.8329     0.7405     0.7698
  traffic sign     0.3144     0.0176     0.2179     0.1591     0.0424     0.2165
    pedestrian     0.6434     0.6043     0.6281     0.6208     0.5140     0.6229
       bicycle     0.4671     0.4218     0.4563     0.4345     0.3871     0.4060
[eval] best modular fusion 0.6904 vs best single expert 0.6516 vs joint FusionFCN 0.7162
[demo] RESULT: PASS
```

Comparison with Table V (FCN experts, SYNTHIA-RAND-CITYSCAPES, no lane markings; mean IoU):

| method | this run | paper | this run - best expert | paper - best expert |
|---|---|---|---|---|
| FusionFCN (joint) | 71.6 | 76.9 | +6.5 | +4.7 |
| Bayes | 69.0 | 75.0 | +3.9 | +2.8 |
| Average | 68.1 | 76.4 | +3.0 | +4.1 |
| Dirichlet | 65.7 | 67.0 | +0.6 | -5.3 |
| RGB | 61.6 | 72.2 | | |
| Depth | 65.2 | 72.0 | | |

Same pattern as the paper: decision-level fusion of separately trained experts improves
clearly over each expert, FusionFCN is the best single number, Dirichlet is the weakest fusion
(collapsing on traffic sign and pole, as in the paper's Table V). Different from the paper:
the modular-vs-joint gap is 2.6 points instead of 0.5, Bayes is above Average (paper: Average
above Bayes), and the RGB expert is weaker than the depth expert here.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ethz-asl__modular_semantic_segmentation.git
cd ethz-asl__modular_semantic_segmentation
docker build -t osrr/ethz-asl__modular_semantic_segmentation:demo .
# SYNTHIA-RAND-CITYSCAPES (21 GB, CC BY-NC-SA 3.0): http://synthia-dataset.cvc.uab.cat/SYNTHIA_RAND_CITYSCAPES.rar
# parallel range requests help (the server limits each connection to ~0.35 MB/s)
unrar x -x'*/GT/COLOR/*' SYNTHIA_RAND_CITYSCAPES.rar <raw>/
docker run --rm -v <raw>:/raw:ro -v <data>:/data osrr/ethz-asl__modular_semantic_segmentation:demo \
    python3 /opt/modular_semantic_segmentation/docker/prepare_synthia.py /raw/RAND_CITYSCAPES /data/synthia
docker run --rm --gpus all --shm-size=2g -v <data>:/data -v <work>:/work \
    -e ITERS=15000 -e BATCH=8 osrr/ethz-asl__modular_semantic_segmentation:demo
```

`<data>` and `<work>` must be writable by uid 1000. Training resumes from the last checkpoint
in `<work>/msf/<network>/`. Quick plumbing check: `-e ITERS=300 -e EVAL_LIMIT=100`.

## Limitations / notes

- Reduced schedule (15k iterations per network, ~2 GPU-hours on an RTX 3080 Laptop); the
  authors' FCN weights were named `..._weights_100000.npz` / `28301`, so their experts were
  trained longer; batch size and `num_units` of their FCN runs are not recorded.
- Own random 80/20 split (the authors' split file is gone); measure/test halves as in the code.
- Only the FCN experiments of Table V; AdapNet experts (Table I, with lane markings) and
  Cityscapes (needs login) not run. Variance fusion (Table V) not run: its class does not build
  against the current BaseModel.
- Dirichlet hyperparameters (sigma, delta, beta, prior) are not recorded; the repository's
  grid-search command (`test_parameters`) was not run, so Dirichlet may be under-tuned.
- `[demo] RESULT: PASS` only checks that all six methods produced finite scores.
- No CPU path in practice (TF1 FCN training on CPU would take days).
- Image 16.7 GB (NGC TF1 base 16.3 GB).
