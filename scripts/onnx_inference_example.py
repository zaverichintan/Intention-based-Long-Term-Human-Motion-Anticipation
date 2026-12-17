"""Run the exported ONNX models with onnxruntime.

    python scripts/onnx_inference_example.py [--batch-size 2]
"""
import argparse
import time
from os.path import abspath, dirname, join

import numpy as np
import onnxruntime as ort

ROOT = abspath(join(dirname(abspath(__file__)), '..'))
MODEL_DIR = join(ROOT, 'onnx_models')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch-size', type=int, default=2)
    args = ap.parse_args()
    B = args.batch_size
    rng = np.random.RandomState(0)

    input_poses = rng.randn(B, 10, 96).astype(np.float32)
    intention_poses = rng.randn(B, 25, 96).astype(np.float32)  # first 50 frames at 25Hz, every 2nd frame
    noise = rng.randn(B, 32).astype(np.float32)

    sess = ort.InferenceSession(join(MODEL_DIR, 'long_term_anticipation.onnx'),
                                providers=['CPUExecutionProvider'])
    t0 = time.time()
    pred, labels = sess.run(None, {
        'input_poses': input_poses,
        'intention_poses': intention_poses,
        'noise': noise,
    })
    elapsed = time.time() - t0
    print('prediction:', pred.shape, pred.dtype)
    print('labels:', labels.shape, labels.dtype)
    print(f'CPU inference time: {elapsed * 1000:.1f} ms for batch {B}')


if __name__ == '__main__':
    main()
