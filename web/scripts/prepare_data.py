"""Prepare browser sample inputs from the repository's Human3.6M arrays.

Writes web/data/samples.json with the first 50 frames (2 s) of each of
the 8 sampled sequences for the four bundled actions. The browser app uses:
  - frames 0..9   -> input_poses [1, 10, 96]
  - frames 0..49  -> intention_poses [1, 25, 96] (every 2nd frame)

Run from the repository root:
    python web/scripts/prepare_data.py
"""
import json
from os.path import abspath, dirname, join

import numpy as np

ROOT = abspath(join(dirname(abspath(__file__)), '..', '..'))
PRED_DIR = join(ROOT, 'output/files/H36M/3D/clustered/h1024/n_in10/n_out20/99')
OUT_PATH = join(ROOT, 'web/data/samples.json')
ACTIONS = ['discussion', 'eating', 'walking', 'smoking']
DISPLAY = {'discussion': 'Discussion', 'eating': 'Eating', 'walking': 'Walking', 'smoking': 'Smoking'}
N_FRAMES = 50


def main():
    actions = []
    for action in ACTIONS:
        path = join(PRED_DIR, f'{action}_gt.npy')
        arr = np.load(path).astype(np.float32)
        if arr.ndim != 3 or arr.shape[1] < N_FRAMES or arr.shape[2] != 96:
            raise SystemExit(f'Unexpected shape {arr.shape} in {path}')
        sequences = []
        for i in range(arr.shape[0]):
            poses = np.round(arr[i, :N_FRAMES, :], 5).reshape(-1).tolist()
            sequences.append({'id': i, 'poses': poses})
        actions.append({'name': action, 'displayName': DISPLAY[action], 'sequences': sequences})
    payload = {
        'fps': 25,
        'nInputFrames': N_FRAMES,
        'poseDim': 96,
        'nJoints': 32,
        'actions': actions,
    }
    import os
    os.makedirs(dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, 'w') as f:
        json.dump(payload, f, separators=(',', ':'))
    size_mb = os.path.getsize(OUT_PATH) / (1024 * 1024)
    print(f'wrote {OUT_PATH} ({size_mb:.2f} MB, {len(actions)} actions)')


if __name__ == '__main__':
    main()
