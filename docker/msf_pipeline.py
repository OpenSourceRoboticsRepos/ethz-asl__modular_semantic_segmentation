"""Replication driver for "Modular Sensor Fusion for Semantic Segmentation" (IROS 2018).

Uses the repository's own models (xview.models.SimpleFCN, AverageFusion, BayesFusion,
DirichletFusion) and dataset class (xview.datasets.SynthiaCityscapes). The released
pretrained experts and experiment records (experimental_data.tar.gz) are no longer
downloadable, so the experts are trained here.

Subcommands:
  train --model fcn --modality rgb|depth   train one single-modality FCN expert
  train --model fusion_fcn                 train the jointly trained FusionFCN baseline
  evaluate                                 RGB, Depth, Average, Bayes, Dirichlet and
                                           FusionFCN on the test half of the test split

Training writes <out>/<name>/weights_<step>.npz every --save-every iterations and resumes
from the latest one, so a stopped run can be restarted with the same command.
"""
import argparse
import glob
import json
import os
import random
import re
import time
from copy import deepcopy

import numpy as np
import tensorflow as tf

from xview.datasets import SynthiaCityscapes
from xview.models import SimpleFCN, AverageFusion, BayesFusion, DirichletFusion
from xview.models.base_model import BaseModel
from xview.models.fusion_fcn import fusion_fcn
from xview.models.utils import cross_entropy

MODALITIES = ('rgb', 'depth')
CHANNELS = {'rgb': 3, 'depth': 1}


class JointFusionFCN(BaseModel):
    """FusionFCN baseline (xview/models/fusion_fcn.py) ported to the tf.data BaseModel.

    The upstream FusionFCN class still uses the removed queue-based BaseModel API; the
    network itself is the upstream `fusion_fcn` function (two VGG16 encoders, conv4_3 and
    conv5_3 features concatenated, shared FCN decoder), trained end to end.
    """

    def __init__(self, data_description, prefixes, output_dir=None, **config):
        self.prefixes = prefixes
        BaseModel.__init__(self, data_description, output_dir=output_dir, **config)

    def _build_graph(self, train_data, test_data):
        with tf.name_scope('training'):
            score = fusion_fcn({m: train_data[m] for m in self.prefixes}, self.prefixes,
                               self.config['num_units'], self.config['num_classes'],
                               is_training=True, reuse=False)['score']
            self.loss = cross_entropy(tf.nn.log_softmax(score),
                                      tf.to_float(train_data['labels']))
        with tf.name_scope('testing'):
            score = fusion_fcn({m: test_data[m] for m in self.prefixes}, self.prefixes,
                               self.config['num_units'], self.config['num_classes'],
                               is_training=False, reuse=True)['score']
            self.prediction = tf.argmax(tf.nn.softmax(score), 3, name='label_2d')


class DirichletFusionTF(DirichletFusion):
    """DirichletFusion measures expert outputs against integer label maps, but BaseModel
    declares one-hot labels for the training iterator; use the test-data format. Also keep
    the entered graph context across the graph rebuild in fit()."""

    def _initialize_graph(self):
        self.data_description = deepcopy(self.testdata_description)
        # fit() rebuilds the graph; keep the context entered by `with` so that
        # __exit__ leaves the one that was entered
        entered = getattr(self, 'graph_context', None)
        DirichletFusion._initialize_graph(self)
        if entered is not None:
            self.graph_context = entered


def make_data(lanemarkings):
    return SynthiaCityscapes(resize=True, labels={'lanemarkings': lanemarkings})


def parallel_trainset(data, modalities, num_classes, shards):
    """Infinite, shuffled training stream (augmentation as in SynthiaCityscapes) using
    several python generators in parallel."""
    names = [item['image_name'] for item in data.trainset]
    types = {'labels': tf.int32, **{m: tf.float32 for m in modalities}}
    shapes = {'labels': tf.TensorShape([None, None, num_classes]),
              **{m: tf.TensorShape([None, None, CHANNELS[m]]) for m in modalities}}

    def generator(shard):
        rng = random.Random(int(shard))
        own = names[int(shard)::shards]
        while True:
            rng.shuffle(own)
            for name in own:
                for _ in range(20):
                    try:
                        blob = data._get_data(image_name=name, training_format=True)
                        break
                    except ValueError:
                        # scale + rotation can leave less than the 240 px crop
                        # (upstream augmentation at 768x384); draw a new augmentation
                        continue
                else:
                    continue
                yield {'labels': blob['labels'].astype(np.int32),
                       **{m: blob[m].astype(np.float32) for m in modalities}}

    return tf.data.Dataset.range(shards).interleave(
        lambda s: tf.data.Dataset.from_generator(generator, types, shapes, args=(s,)),
        cycle_length=shards, block_length=1, num_parallel_calls=shards)


def latest_weights(folder):
    found = []
    for f in glob.glob(os.path.join(folder, 'weights_*.npz')):
        match = re.search(r'weights_(\d+)\.npz$', f)
        if match:
            found.append((int(match.group(1)), f))
    return max(found) if found else (0, None)


def save_weights(net, folder, step):
    with net.graph.as_default():
        values = {v.op.name: net.sess.run(v) for v in tf.global_variables()}
    tmp = os.path.join(folder, 'weights_tmp.npz')
    np.savez(tmp, **values)
    os.replace(tmp, os.path.join(folder, 'weights_{}.npz'.format(step)))
    # keep only the newest two checkpoints
    for old_step, f in sorted((int(re.search(r'(\d+)\.npz$', p).group(1)), p)
                              for p in glob.glob(os.path.join(folder, 'weights_*.npz'))
                              if re.search(r'weights_\d+\.npz$', p))[:-2]:
        os.remove(f)


def train(args):
    data = make_data(args.lanemarkings)
    num_classes = len(data.labelinfo)
    description = SynthiaCityscapes.get_data_description(num_classes=num_classes)
    common = dict(data_description=description, num_units=args.units, batchsize=args.batch,
                  learning_rate=args.lr, trainer='adam')
    if args.model == 'fcn':
        name = args.modality
        net = SimpleFCN(prefix=args.modality, modality=args.modality,
                        batch_normalization=False, **common)
    else:
        name = 'fusion_fcn'
        net = JointFusionFCN(prefixes={'rgb': 'jrgb', 'depth': 'jdepth'}, **common)
    folder = os.path.join(args.out, name)
    os.makedirs(folder, exist_ok=True)
    start, weights = latest_weights(folder)
    if weights:
        net.import_weights(weights, warnings=False)
        print('[train] resumed {} from step {}'.format(name, start))
    with net.graph.as_default():
        # BaseModel's training iterator expects every modality, so both are loaded
        dataset = parallel_trainset(data, MODALITIES, num_classes, args.shards)
        dataset = dataset.batch(args.batch).prefetch(8)
        handle = net.sess.run(dataset.make_one_shot_iterator().string_handle())
    t0 = time.time()
    losses = []
    for step in range(start, args.iters):
        loss, _ = net.sess.run([net.loss, net.trainer],
                               feed_dict={net.training_handle: handle})
        losses.append(loss)
        if not np.isfinite(loss):
            raise RuntimeError('loss is {} at step {}'.format(loss, step))
        if (step + 1) % 100 == 0:
            print('[train] {} step {} loss {:.4f} ({:.2f} it/s)'.format(
                name, step + 1, np.mean(losses), (step + 1 - start) / (time.time() - t0)),
                flush=True)
            losses = []
        if (step + 1) % args.save_every == 0 or step + 1 == args.iters:
            save_weights(net, folder, step + 1)
    if start >= args.iters:
        print('[train] {} already trained to {} iterations'.format(name, start))
    net.close()


def score(net, make_dataset):
    # DirichletFusion rebuilds its graph after fitting, so build the input in net.graph
    with net.graph.as_default():
        dataset = make_dataset()
    m, conf = net.score(dataset)
    return {'mean_IoU': float(m['mean_IoU']), 'total_accuracy': float(m['total_accuracy']),
            'IoU': [float(x) for x in m['IoU']]}, conf


def evaluate(args):
    data = make_data(args.lanemarkings)
    num_classes = len(data.labelinfo)
    description = SynthiaCityscapes.get_data_description(num_classes=num_classes)
    if args.eval_limit:
        data.testset = data.testset[:args.eval_limit]
        data.measureset = data.measureset[:args.eval_limit]
    print('[eval] measure set {} images, test set {} images'.format(
        len(data.measureset), len(data.testset)))
    weights = {}
    for name in list(MODALITIES) + ['fusion_fcn']:
        step, path = latest_weights(os.path.join(args.out, name))
        if path is None:
            raise IOError('no trained weights for ' + name)
        weights[name] = path
        print('[eval] {}: {} ({} iterations)'.format(name, path, step))
    results, confusion = {}, {}

    # single experts: confusion matrix on the measure set, score on the test set
    for m in MODALITIES:
        with SimpleFCN(prefix=m, modality=m, data_description=description,
                       num_units=args.units, batch_normalization=False,
                       batchsize=args.eval_batch) as net:
            net.import_weights(weights[m], warnings=False)
            _, confusion[m] = score(net, data.get_measureset)
            results[m.upper() if m == 'rgb' else 'Depth'], _ = score(net, data.get_testset)

    fusion_config = dict(data_description=description, expert_model='fcn',
                         num_units=args.units, batchsize=args.eval_batch,
                         prefixes={m: m for m in MODALITIES}, num_channels=CHANNELS)
    with AverageFusion(**fusion_config) as net:
        for m in MODALITIES:
            net.import_weights(weights[m], warnings=False)
        results['Average'], _ = score(net, data.get_testset)
    with BayesFusion(confusion_matrices=confusion, **fusion_config) as net:
        for m in MODALITIES:
            net.import_weights(weights[m], warnings=False)
        results['Bayes'], _ = score(net, data.get_testset)
    dirichlet_config = dict(fusion_config, modalities=list(MODALITIES), sigma=args.sigma,
                            delta=args.delta, beta=args.beta, class_prior='data')
    with DirichletFusionTF(**dirichlet_config) as net:
        for m in MODALITIES:
            net.import_weights(weights[m], warnings=False)
        with net.graph.as_default():
            net.fit(data.get_measureset())
        for m in MODALITIES:
            net.import_weights(weights[m], warnings=False)
        results['Dirichlet'], _ = score(net, data.get_testset)
    with JointFusionFCN(prefixes={'rgb': 'jrgb', 'depth': 'jdepth'},
                        data_description=description, num_units=args.units,
                        batchsize=args.eval_batch) as net:
        net.import_weights(weights['fusion_fcn'], warnings=False)
        results['Fusion_FCN'], _ = score(net, data.get_testset)

    names = [data.labelinfo[i]['name'] for i in sorted(data.labelinfo)]
    order = ['Fusion_FCN', 'Dirichlet', 'Bayes', 'Average', 'RGB', 'Depth']
    print('\n[eval] IoU on {} test images (mean over classes without void)'.format(
        len(data.testset)))
    print('{:>14}'.format('') + ''.join('{:>11}'.format(k) for k in order))
    print('{:>14}'.format('mean') + ''.join(
        '{:>11.4f}'.format(results[k]['mean_IoU']) for k in order))
    print('{:>14}'.format('accuracy') + ''.join(
        '{:>11.4f}'.format(results[k]['total_accuracy']) for k in order))
    for i, label in enumerate(names):
        print('{:>14}'.format(label) + ''.join(
            '{:>11.4f}'.format(results[k]['IoU'][i]) for k in order))
    with open(os.path.join(args.out, 'results.json'), 'w') as f:
        json.dump({'classes': names, 'results': results}, f, indent=1)
    ok = all(np.isfinite(results[k]['mean_IoU']) for k in order)
    best_modular = max(results[k]['mean_IoU'] for k in ('Average', 'Bayes', 'Dirichlet'))
    best_single = max(results['RGB']['mean_IoU'], results['Depth']['mean_IoU'])
    print('[eval] best modular fusion {:.4f} vs best single expert {:.4f} vs joint '
          'FusionFCN {:.4f}'.format(best_modular, best_single,
                                    results['Fusion_FCN']['mean_IoU']))
    print('[demo] RESULT: {}'.format('PASS' if ok else 'FAIL'))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd', required=True)
    for cmd in ('train', 'evaluate'):
        p = sub.add_parser(cmd)
        p.add_argument('--out', default=os.environ.get('MSF_OUT', '/work/msf'))
        p.add_argument('--units', type=int, default=64)
        p.add_argument('--lanemarkings', action='store_true')
        if cmd == 'train':
            p.add_argument('--model', choices=['fcn', 'fusion_fcn'], required=True)
            p.add_argument('--modality', choices=MODALITIES)
            p.add_argument('--iters', type=int, default=20000)
            p.add_argument('--batch', type=int, default=8)
            p.add_argument('--lr', type=float, default=1e-4)
            p.add_argument('--shards', type=int, default=8)
            p.add_argument('--save-every', type=int, default=1000)
        else:
            p.add_argument('--eval-batch', type=int, default=4)
            p.add_argument('--eval-limit', type=int, default=0)
            p.add_argument('--sigma', type=float, default=1.0)
            p.add_argument('--delta', type=float, default=1e-2)
            p.add_argument('--beta', type=float, default=1e-2)
    args = parser.parse_args()
    if args.cmd == 'train':
        train(args)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
