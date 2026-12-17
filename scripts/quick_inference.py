"""Quick inference with the exported ONNX model.

Runs the end-to-end model (label forecaster + long-term pose predictor) on CPU
and prints the output shapes, timing and, for bundled Human3.6M samples, the
mean joint error against ground truth.

Examples (run from the repository root):
    python scripts/quick_inference.py
    python scripts/quick_inference.py --action walking --all-sequences
    python scripts/quick_inference.py --input-npy my_poses.npy --output out.npz
    python scripts/quick_inference.py --noise-seed 0
"""
import argparse
import os
import time
from os.path import abspath, dirname, isfile, join

import numpy as np
import onnxruntime as ort

ROOT = abspath(join(dirname(abspath(__file__)), '..'))
MODEL_PATH = join(ROOT, 'onnx_models', 'long_term_anticipation.onnx')
PRED_DIR = join(ROOT, 'output/files/H36M/3D/clustered/h1024/n_in10/n_out20/99')
ACTIONS = ['discussion', 'eating', 'walking', 'smoking']
N_IN = 10
N_PRED = 280
N_LABELS = 300
NOISE_DIM = 32
DATA_DIM = 96


def load_bundled(action, all_sequences):
    path = join(PRED_DIR, f'{action}_gt.npy')
    if not isfile(path):
        raise SystemExit(f'error: sample file not found: {path}')
    gt = np.load(path).astype(np.float32)
    if not all_sequences:
        gt = gt[:1]
    return gt, path


def load_custom(path):
    if not isfile(path):
        raise SystemExit(f'error: input file not found: {path}')
    poses = np.load(path).astype(np.float32)
    if poses.ndim != 3 or poses.shape[1] < 50 or poses.shape[2] != DATA_DIM:
        raise SystemExit(
            f'error: expected shape [batch, >=50, {DATA_DIM}], got {poses.shape}')
    return poses, path


def mean_joint_error_mm(pred, gt):
    g = gt[:, N_IN:N_IN + pred.shape[1], :].reshape(gt.shape[0], pred.shape[1], 32, 3)
    p = pred.reshape(pred.shape[0], pred.shape[1], 32, 3)
    d = np.sqrt(((g - p) ** 2).sum(axis=3))
    return float(1000.0 * d.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--model', default=MODEL_PATH, help='path to ONNX model')
    ap.add_argument('--action', choices=ACTIONS, default='walking',
                    help='bundled Human3.6M action to use when --input-npy is not given')
    ap.add_argument('--all-sequences', action='store_true',
                    help='use all 8 bundled sequences instead of the first one')
    ap.add_argument('--input-npy', default=None,
                    help='custom pose array with shape [batch, >=50, 96]')
    ap.add_argument('--noise-seed', type=int, default=None,
                    help='use random latent noise with this seed (default: zeros)')
    ap.add_argument('--output', default=None,
                    help='write predictions and labels to this .npz file')
    args = ap.parse_args()

    if not isfile(args.model):
        raise SystemExit(f'error: model file not found: {args.model}')

    if args.input_npy:
        poses, source = load_custom(args.input_npy)
    else:
        poses, source = load_bundled(args.action, args.all_sequences)

    batch = poses.shape[0]
    input_poses = np.ascontiguousarray(poses[:, :N_IN, :], dtype=np.float32)
    intention_poses = np.ascontiguousarray(poses[:, :50:2, :], dtype=np.float32)
    if args.noise_seed is None:
        noise = np.zeros((batch, NOISE_DIM), dtype=np.float32)
    else:
        rng = np.random.RandomState(args.noise_seed)
        noise = rng.randn(batch, NOISE_DIM).astype(np.float32)

    sess = ort.InferenceSession(args.model, providers=['CPUExecutionProvider'])
    feeds = {
        'input_poses': input_poses,
        'intention_poses': intention_poses,
        'noise': noise,
    }
    t0 = time.time()
    prediction, labels = sess.run(None, feeds)
    elapsed = time.time() - t0

    print('source:', os.path.relpath(source, ROOT) if source.startswith(ROOT) else source)
    print('batch size:', batch)
    print('prediction:', prediction.shape, prediction.dtype)
    print('labels:', labels.shape, labels.dtype)
    print(f'CPU inference time: {elapsed * 1000:.1f} ms')
    if args.input_npy is None:
        print(f'mean joint error over {prediction.shape[1]} frames: '
              f'{mean_joint_error_mm(prediction, poses):.2f} mm')
        clusters = labels.argmax(axis=2)
        print('predicted activity clusters per sequence:',
              [sorted(set(row.tolist())) for row in clusters])

    if args.output:
        out_dir = dirname(abspath(args.output))
        os.makedirs(out_dir, exist_ok=True)
        np.savez(
            args.output,
            prediction=prediction,
            labels=labels,
            input_poses=input_poses,
            intention_poses=intention_poses,
            noise=noise,
        )
        print('saved', args.output)


if __name__ == '__main__':
    main()
