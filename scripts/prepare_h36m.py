"""Prepare Human3.6M expmap data for the mocap library.

The original Human3.6M raw release is license-gated. This script works with
the widely used expmap archive (the "h3.6m.zip" layout) that contains:
    dataset/<actor>/<action>_<sid>.txt     # comma separated, 99 values/frame

It links that folder into the mocap data directory and precomputes the Euler
representation for the requested actor/action pairs, so that
`H36M_FixedSkeletonFromRotation` can rebuild the 3D fixed skeleton.

Example (evaluation actor S5, four actions used by visualize/vis_ourgan.py):
    python scripts/prepare_h36m.py --dataset-root ~/Downloads/h3.6m

For all actors and actions:
    python scripts/prepare_h36m.py --dataset-root ~/Downloads/h3.6m --all
"""
import argparse
import os
from os.path import abspath, expanduser, isdir, isfile, join

import numpy as np

import mocap.settings as mocap_settings
import mocap.processing.conversion as conv

S5_ACTIONS = ['discussion', 'eating', 'walking', 'smoking']
ALL_ACTORS = ['S1', 'S5', 'S6', 'S7', 'S8', 'S9', 'S11']
ALL_ACTIONS = [
    'directions', 'discussion', 'eating', 'greeting', 'phoning', 'posing',
    'purchases', 'sitting', 'sittingdown', 'smoking', 'takingphoto', 'waiting',
    'walking', 'walkingdog', 'walkingtogether',
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset-root', default='~/Downloads/h3.6m',
                    help='folder that contains the "dataset" subfolder')
    ap.add_argument('--actors', nargs='+', default=['S5'])
    ap.add_argument('--actions', nargs='+', default=S5_ACTIONS)
    ap.add_argument('--all', action='store_true', help='all actors and actions')
    args = ap.parse_args()

    actors = ALL_ACTORS if args.all else args.actors
    actions = ALL_ACTIONS if args.all else args.actions

    src_root = abspath(expanduser(args.dataset_root))
    src_dataset = join(src_root, 'dataset')
    if not isdir(src_dataset) and isdir(join(src_root, 'h3.6m', 'dataset')):
        src_dataset = join(src_root, 'h3.6m', 'dataset')
    if not isdir(src_dataset):
        raise SystemExit(f'error: could not find dataset folder under {src_root}')

    base = join(mocap_settings.get_data_path(), 'h36m')
    exp_dir = join(base, 'expmap')
    exp_data = join(exp_dir, 'h3.6m')
    os.makedirs(exp_data, exist_ok=True)

    link = join(exp_data, 'dataset')
    if os.path.islink(link) and os.path.realpath(link) == os.path.realpath(src_dataset):
        print('dataset already linked at', link)
    elif os.path.islink(link):
        print('replacing link', link, '->', src_dataset)
        os.unlink(link)
        os.symlink(src_dataset, link)
    elif os.path.exists(link):
        raise RuntimeError(f'{link} exists and is not a symlink')
    else:
        os.symlink(src_dataset, link)
        print('linked', link, '->', src_dataset)

    # avoid the dead Stanford download attempt inside mocap.dataaquisition.h36m
    zip_stub = join(exp_dir, 'h3.6m.zip')
    if not isfile(zip_stub):
        open(zip_stub, 'wb').close()

    euler_dir = join(base, 'euler')
    os.makedirs(euler_dir, exist_ok=True)

    made = 0
    for actor in actors:
        for action in actions:
            for sid in (1, 2):
                src = join(src_dataset, actor, f'{action}_{sid}.txt')
                dst = join(euler_dir, f'{actor}_{action}_{sid}.npy')
                if not isfile(src):
                    print('missing source:', src)
                    continue
                if isfile(dst):
                    continue
                print('converting expmap -> euler:', actor, action, sid, flush=True)
                seq = np.loadtxt(src, delimiter=',', dtype=np.float32)
                euler = conv.expmap2euler(seq).astype('float32')
                np.save(dst, euler)
                made += 1
    print(f'done. wrote {made} euler files, cache dir: {base}')


if __name__ == '__main__':
    main()
