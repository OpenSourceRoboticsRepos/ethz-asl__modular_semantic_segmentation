# Modular Sensor Fusion for Semantic Segmentation (Blum et al., IROS 2018), TF 1.15 GPU image.
#
# Build:
#   docker build -t osrr/ethz-asl__modular_semantic_segmentation:demo .
#
# Prepare SYNTHIA-RAND-CITYSCAPES once (21 GB rar from synthia-dataset.net, CC BY-NC-SA 3.0),
# extract RGB/, Depth/ and GT/LABELS/ from it into <raw>, then convert it to the layout the
# repository expects (resized to 768x384 as in the paper, random 80/20 train/test split):
#   docker run --rm -v <raw>:/raw:ro -v <data>:/data osrr/ethz-asl__modular_semantic_segmentation:demo \
#       python3 docker/prepare_synthia.py /raw/RAND_CITYSCAPES /data/synthia
#
# Run the whole pipeline (train RGB FCN, depth FCN and jointly trained FusionFCN, then
# evaluate Average / Bayes / Dirichlet fusion against the joint network, Table V):
#   docker run --rm --gpus all -v <data>:/data -v <work>:/work \
#       -e ITERS=20000 osrr/ethz-asl__modular_semantic_segmentation:demo
# Quick plumbing check: -e ITERS=300 -e EVAL_LIMIT=100 (prints "[demo] RESULT: PASS").
FROM nvcr.io/nvidia/tensorflow:23.03-tf1-py3

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1

# numpy is pinned to the base image's version (TF 1.15 needs numpy < 1.24). imgaug is
# installed without dependencies because it would pull the GUI opencv-python build.
RUN python3 -m pip install "numpy==1.22.2" "opencv-python-headless==4.8.1.78" \
        "sacred==0.8.4" "pymongo==4.6.3" "pypng==0.20220715.0" "GitPython==3.1.43" \
        "tifffile==2023.7.10" "imageio==2.34.2" "scikit-image==0.21.0" "Shapely==2.0.6" six \
    && python3 -m pip install --no-deps "imgaug==0.4.0"

WORKDIR /opt/modular_semantic_segmentation
COPY . .
# Paths are given by xview/settings.py (generated, as in the notebooks). Three rot fixes:
# NpzFile.keys() is a view in Python 3 / current numpy and cannot be indexed,
# np.expand_dims with an out-of-range axis now raises, and scipy.misc.imread was removed.
RUN printf "DATA_BASEPATH = '/data'\nEXPERIMENT_STORAGE_FOLDER = '/work/experiments'\nEXP_OUT = '/work/out'\n" \
        > xview/settings.py \
    && sed -i "s/import_prefix = weights.keys()\[0\]/import_prefix = list(weights.keys())[0]/" \
        xview/models/base_model.py \
    && sed -i "s/expand_dims(blob\\['depth'\\], 3)/expand_dims(blob['depth'], -1)/" \
        xview/datasets/synthia_cityscapes.py \
    && sed -i "s/^from scipy.misc import imread/from imageio import imread/" \
        xview/datasets/synthia.py \
    && useradd -m -u 1000 osrr && mkdir -p /work && chown osrr /work
ENV PYTHONPATH=/opt/modular_semantic_segmentation

USER osrr
CMD ["bash", "docker/run_demo.sh"]
