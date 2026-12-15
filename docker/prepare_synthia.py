"""Convert an extracted SYNTHIA-RAND-CITYSCAPES archive into the layout that
xview.datasets.SynthiaCityscapes reads.

Usage: python3 docker/prepare_synthia.py <RAND_CITYSCAPES dir> <out dir> [--limit N]

Input (as extracted from SYNTHIA_RAND_CITYSCAPES.rar):
    RGB/<id>.png, Depth/Depth/<id>.png, GT/LABELS/<id>.png
Output (<out dir>/RAND_CITYSCAPES/...):
    RGB/Stereo_Right/Omni_F/<id>.png          8-bit BGR, 768x384
    Depth/Stereo_Right/Omni_F/<id>.png        16-bit single channel, 768x384 (nearest)
    GT/LABELS_NPY/Stereo_Right/Omni_F/<id>.npy uint8 raw SYNTHIA class ids, 768x384 (nearest)
    train_test_split.json                     random 80/20 split (seed 1)

Images are resized to 768x384 here, exactly as SynthiaCityscapes(resize=True) does
on the fly, so that loading is cheaper. The authors' own split file
(synthia_train_test_split.json on robotics.ethz.ch) is no longer reachable.
"""
import argparse
import json
import os
import random
from multiprocessing import Pool

import cv2
import numpy as np

SIZE = (768, 384)  # (width, height), as in xview/datasets/synthia_cityscapes.py
SUB = os.path.join('Stereo_Right', 'Omni_F')


def find_dir(root, candidates):
    for cand in candidates:
        if os.path.isdir(os.path.join(root, cand)):
            return os.path.join(root, cand)
    raise IOError('none of {} found in {}'.format(candidates, root))


def convert(job):
    name, src, out = job
    rgb = cv2.imread(os.path.join(src['rgb'], name + '.png'), cv2.IMREAD_COLOR)
    depth = cv2.imread(os.path.join(src['depth'], name + '.png'), cv2.IMREAD_ANYDEPTH)
    labels = cv2.imread(os.path.join(src['labels'], name + '.png'), cv2.IMREAD_UNCHANGED)
    if rgb is None or depth is None or labels is None:
        return None
    if labels.ndim == 3:
        # class id is stored in the first (R) channel, cv2 loads BGR
        labels = labels[:, :, 2]
    labels = labels.astype(np.uint8)
    rgb = cv2.resize(rgb, SIZE, interpolation=cv2.INTER_LINEAR)
    depth = cv2.resize(depth, SIZE, interpolation=cv2.INTER_NEAREST)
    labels = cv2.resize(labels, SIZE, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(os.path.join(out['rgb'], name + '.png'), rgb)
    cv2.imwrite(os.path.join(out['depth'], name + '.png'), depth)
    np.save(os.path.join(out['labels'], name + '.npy'), labels)
    return name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('src')
    parser.add_argument('dst')
    parser.add_argument('--limit', type=int, default=0,
                        help='only convert the first N frames (for a quick test)')
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    args = parser.parse_args()

    src = {'rgb': find_dir(args.src, ['RGB']),
           'depth': find_dir(args.src, [os.path.join('Depth', 'Depth'), 'Depth']),
           'labels': find_dir(args.src, [os.path.join('GT', 'LABELS')])}
    base = os.path.join(args.dst, 'RAND_CITYSCAPES')
    out = {'rgb': os.path.join(base, 'RGB', SUB),
           'depth': os.path.join(base, 'Depth', SUB),
           'labels': os.path.join(base, 'GT', 'LABELS_NPY', SUB)}
    for folder in out.values():
        os.makedirs(folder, exist_ok=True)

    names = sorted(f[:-4] for f in os.listdir(src['labels']) if f.endswith('.png'))
    names = [n for n in names
             if os.path.exists(os.path.join(src['rgb'], n + '.png'))
             and os.path.exists(os.path.join(src['depth'], n + '.png'))]
    if args.limit:
        names = names[:args.limit]
    print('[prepare] converting {} frames with {} workers'.format(len(names),
                                                                 args.workers))
    with Pool(args.workers) as pool:
        done = [n for n in pool.imap_unordered(convert, [(n, src, out) for n in names],
                                               chunksize=16) if n is not None]
    done.sort()
    rng = random.Random(1)
    rng.shuffle(done)
    n_test = len(done) // 5
    split = {'trainset': sorted(done[n_test:]), 'testset': sorted(done[:n_test])}
    with open(os.path.join(base, 'train_test_split.json'), 'w') as f:
        json.dump(split, f)
    print('[prepare] done: {} train, {} test frames'.format(len(split['trainset']),
                                                          len(split['testset'])))


if __name__ == '__main__':
    main()
