"""Build the output showcase for Intention-based Long-Term Human Motion Anticipation.

Inputs (produced by visualize/vis_ourgan.py):
    output/files/H36M/3D/clustered/h1024/n_in10/n_out20/99/<action>_{gt,pred}.npy

Outputs (in output/showcase/):
    long_term_visualization_1min.mp4   60 s, 1280x720, 20 fps
    preview.gif                        short highlight for the README
    <action>.gif                      one GIF per action (discussion, eating, walking, smoking)
    <action>_keyframes.png            one grid per action: 8 sequences, ground truth vs prediction
    error_curves.png                   error over the prediction horizon
    metrics_chart.png                  dashboard: NDMS, MPJPE, MPJVE curves + bar charts
    metrics.gif                        animated NDMS and MPJPE curves over the horizon
    walking_mesh.gif                   2.5 s preview: walking with a 3D body mesh over the skeleton
    walking_mesh_1min.mp4              60 s walking mesh + skeleton video (4 sequences × 15 s)
    walking_mesh_keyframes.png         walking mesh + skeleton keyframes (GT vs prediction)
    metrics.csv / metrics_summary.csv / metrics.json
                                        evaluation numbers (incl. NDMS and full-rollout metrics)

Run from the repository root:
    python scripts/make_visualization.py
"""
import json
import math
import os
import subprocess
from os.path import abspath, dirname, join

ROOT = abspath(join(dirname(abspath(__file__)), '..'))
PRED_DIR = join(ROOT, 'output/files/H36M/3D/clustered/h1024/n_in10/n_out20/99')
OUT_DIR = join(ROOT, 'output/showcase')

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ACTIONS = ['discussion', 'eating', 'walking', 'smoking']
ITEMS = np.array([1, 3, 7, 9, 13, 15, 17, 24, 49, 74, 99])
N_SEQUENCES = 8
ITEM_MS = [int(round((i + 1) * 1000.0 / 25.0)) for i in ITEMS]  # 80, 160, ..., 4000 ms
NDMS_ITEMS = list(range(9, 100, 10))  # 0.4, 0.8, ..., 4.0 s
NDMS_MS = [int(round((i + 1) * 1000.0 / 25.0)) for i in NDMS_ITEMS]  # 400, 800, ..., 4000 ms
NDMS_LONG_ITEMS = [149, 199, 249, 278]  # 6.0, 8.0, 10.0 s and end of rollout (~11.16 s)
NDMS_LONG_MS = [6000, 8000, 10000, 11160]
NDMS_KERNEL = 8  # motion-word length in frames at 25 fps (paper Sec. 4)
SEQ_INDEX = 0
DATA_FPS = 25.0
VIDEO_FPS = 20
SECONDS_PER_ACTION = 15.0
FRAMES_PER_ACTION = int(VIDEO_FPS * SECONDS_PER_ACTION)  # 300
N_INPUT = 10
N_FUTURE = 280
N_MOTION = N_INPUT + N_FUTURE  # 290 -> last 10 video frames hold

W, H = 1280, 720
SS = 2  # supersampling factor for anti-aliased drawing

# ---------------------------------------------------------------------------
# Skeleton definition (32-joint Human3.6M fixed skeleton)
# ---------------------------------------------------------------------------
BONES = [
    (1, 2), (2, 3), (3, 4), (4, 5),
    (6, 7), (7, 8), (8, 9), (9, 10),
    (0, 1), (0, 6),
    (6, 17), (17, 18), (18, 19), (19, 20), (20, 21), (21, 22),
    (1, 25), (25, 26), (26, 27), (27, 28), (28, 29), (29, 30),
    (24, 25), (24, 17), (24, 14), (14, 15),
]
RIGHT_J = {1, 2, 3, 4, 5, 25, 26, 27, 28, 29, 30}
LEFT_J = {6, 7, 8, 9, 10, 17, 18, 19, 20, 21, 22}

# colors
BG_TOP = (7, 11, 23)
BG_BOTTOM = (15, 25, 48)
PANEL_BG = (12, 21, 43)
PANEL_BORDER = (35, 49, 79)
TEXT = (232, 238, 252)
MUTED = (147, 164, 195)
ACCENT = (251, 191, 36)
INPUT_BLUE = (96, 165, 250)
COL_LEFT = (94, 234, 212)
COL_RIGHT = (251, 113, 133)
COL_BODY = (226, 232, 240)
FLOOR = (31, 45, 76)

ACTION_COLORS = {'discussion': '#60a5fa', 'eating': '#34d399',
                 'walking': '#fbbf24', 'smoking': '#fb7185'}
FIG_HEX = '#0b1224'
AX_HEX = '#0f1930'
TEXT_HEX = '#e8eefc'
MUTED_HEX = '#93a4c3'
GRID_HEX = '#243352'
SPINE_HEX = '#2a3a5e'
LEGEND_HEX = '#111c36'
ACCENT_HEX = '#fbbf24'

matplotlib_fonts = join(matplotlib.get_data_path(), 'fonts', 'ttf')


def font(name, size):
    return ImageFont.truetype(join(matplotlib_fonts, name), int(size * SS))


def project(points, azim_deg, elev_deg, scale, cx, cy):
    """Orthographic camera projection. World: x lateral, y depth, z up."""
    pts = points.reshape(-1, 3).astype(np.float32)
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    xr = pts[:, 0] * math.cos(az) - pts[:, 1] * math.sin(az)
    yr = pts[:, 0] * math.sin(az) + pts[:, 1] * math.cos(az)
    sx = cx + xr * scale
    sy = cy - (pts[:, 2] * math.cos(el) - yr * math.sin(el)) * scale
    return np.stack([sx, sy], axis=1)


def rrect(draw, box, radius, fill=None, outline=None, width=1):
    """Rounded rectangle compatible with older Pillow versions."""
    x0, y0, x1, y1 = box
    r = max(0, min(radius, (x1 - x0) / 2.0, (y1 - y0) / 2.0))
    if outline is not None:
        rrect(draw, [x0, y0, x1, y1], r, fill=outline)
        if fill is not None:
            rrect(draw, [x0 + width, y0 + width, x1 - width, y1 - width], max(0, r - width), fill=fill)
        return
    if fill is None:
        return
    if r <= 0:
        draw.rectangle(box, fill=fill)
        return
    draw.rectangle([x0 + r, y0, x1 - r, y1], fill=fill)
    draw.rectangle([x0, y0 + r, x1, y1 - r], fill=fill)
    draw.ellipse([x0, y0, x0 + 2 * r, y0 + 2 * r], fill=fill)
    draw.ellipse([x1 - 2 * r, y0, x1, y0 + 2 * r], fill=fill)
    draw.ellipse([x0, y1 - 2 * r, x0 + 2 * r, y1], fill=fill)
    draw.ellipse([x1 - 2 * r, y1 - 2 * r, x1, y1], fill=fill)


def text_size(f, text):
    """Text size helper for old and new Pillow versions."""
    if hasattr(f, 'getsize'):
        return f.getsize(text)
    box = f.getbbox(text)
    return box[2] - box[0], box[3] - box[1]


RESAMPLE_LANCZOS = getattr(Image, 'Resampling', Image).LANCZOS
RESAMPLE_BICUBIC = getattr(Image, 'Resampling', Image).BICUBIC


def text_anchor(draw, xy, text, f, fill, anchor='la'):
    """Draw text with anchor support on Pillow versions that lack anchors."""
    w, h = text_size(f, text)
    x, y = xy
    if anchor[0] == 'r':
        x -= w
    elif anchor[0] == 'm':
        x -= w / 2.0
    if anchor[1] == 'm':
        y -= h / 2.0
    elif anchor[1] == 's':
        y -= h
    draw.text((x, y), text, font=f, fill=fill)


def load_sequences():
    data = {}
    for action in ACTIONS:
        gt = np.load(join(PRED_DIR, f'{action}_gt.npy'))
        pred = np.load(join(PRED_DIR, f'{action}_pred.npy'))
        data[action] = (gt, pred)
    return data


def compute_errors(gt, pred):
    """Mean per-joint Euclidean distance in mm, shape [n_frames]. Matches
    mocap.evaluation.h36m.calculate_euclidean_distance."""
    g = gt[:, N_INPUT:N_INPUT + pred.shape[1], :].reshape(gt.shape[0], pred.shape[1], 32, 3)
    p = pred.reshape(pred.shape[0], pred.shape[1], 32, 3)
    d = np.sqrt(np.maximum(((g - p) ** 2).sum(axis=3), 1e-8)).mean(axis=2)  # [sequences, frames]
    return 1000.0 * d.mean(axis=0)


def gradient_base(w=W, h=H):
    top = np.array(BG_TOP, dtype=np.float32)
    bottom = np.array(BG_BOTTOM, dtype=np.float32)
    t = np.linspace(0, 1, h * SS, dtype=np.float32)[:, None, None]
    arr = (top * (1 - t) + bottom * t).astype(np.uint8)
    arr = np.repeat(arr, w * SS, axis=1)
    return Image.fromarray(arr, 'RGB')


def make_video(data, path):
    s = SS
    fonts = {
        'title': font('DejaVuSans-Bold.ttf', 25),
        'sub': font('DejaVuSans.ttf', 12),
        'panel': font('DejaVuSans-Bold.ttf', 16),
        'badge': font('DejaVuSans-Bold.ttf', 13),
        'pill': font('DejaVuSans-Bold.ttf', 10),
        'time': font('DejaVuSans.ttf', 13),
        'small': font('DejaVuSans.ttf', 10),
        'action': font('DejaVuSans-Bold.ttf', 20),
    }
    base = gradient_base()
    d0 = ImageDraw.Draw(base)

    def txt(d, xy, text, f, fill, anchor='la'):
        text_anchor(d, (xy[0] * s, xy[1] * s), text, f, fill, anchor)

    txt(d0, (40, 28), 'Intention-based Long-Term Human Motion Anticipation', fonts['title'], TEXT)
    txt(d0, (42, 62), 'Long-term rollout: 10 input frames → 280 predicted frames (11.2 s) · Human3.6M · pretrained model (epoch 99)',
        fonts['sub'], MUTED)

    # panels
    for x0, x1 in [(40, 620), (660, 1240)]:
        rrect(d0, [x0 * s, 98 * s, x1 * s, 626 * s], 16 * s,
                  fill=PANEL_BG, outline=PANEL_BORDER, width=2 * s)

    # footer
    txt(d0, (42, 694), 'Tanke, Zaveri, Gall · Intention-based Long-Term Human Motion Anticipation · 3DV 2021',
        fonts['small'], (110, 126, 156))

    pipe = subprocess.Popen([
        'ffmpeg', '-y', '-loglevel', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(VIDEO_FPS), '-i', '-',
        '-c:v', 'libx264', '-preset', 'slow', '-crf', '20', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', path,
    ], stdin=subprocess.PIPE)

    def draw_skeleton(draw, pts2d, color_mode, cx_offset=0):
        # pts2d in final-pixel coordinates
        P = pts2d * s
        for a, b in BONES:
            if a in RIGHT_J and b in RIGHT_J:
                col = COL_RIGHT
            elif a in LEFT_J and b in LEFT_J:
                col = COL_LEFT
            else:
                col = COL_BODY
            if color_mode == 'input':
                col = INPUT_BLUE
            draw.line([tuple(P[a]), tuple(P[b])], fill=col, width=int(4.5 * s), joint='curve')
        for j in range(32):
            if color_mode == 'input':
                col = INPUT_BLUE
            elif j in RIGHT_J:
                col = COL_RIGHT
            elif j in LEFT_J:
                col = COL_LEFT
            else:
                col = COL_BODY
            x, y = P[j]
            r = 4.2 * s
            draw.ellipse([x - r, y - r, x + r, y + r], fill=col)

    # floor rings in world coordinates
    ring_pts = []
    for rad in (0.35, 0.55, 0.78):
        th = np.linspace(0, 2 * math.pi, 72)
        ring_pts.append(np.stack([rad * np.cos(th), rad * np.sin(th), np.full_like(th, -0.93)], axis=1))

    frame_idx = 0
    for ai, action in enumerate(ACTIONS):
        gt, pred = data[action]
        gt_seq = gt[SEQ_INDEX].reshape(-1, 32, 3)
        pred_seq = pred[SEQ_INDEX].reshape(-1, 32, 3)

        # per-action static base
        static = base.copy()
        ds = ImageDraw.Draw(static)
        # badges and panel titles
        txt(ds, (1240, 34), f'CLIP {ai + 1} / {len(ACTIONS)}', fonts['badge'], ACCENT, anchor='ra')
        txt(ds, (1240, 58), action.upper(), fonts['action'], TEXT, anchor='ra')
        txt(ds, (64, 116), 'GROUND TRUTH', fonts['panel'], COL_LEFT)
        txt(ds, (684, 116), 'PREDICTION (OURS)', fonts['panel'], ACCENT)
        txt(ds, (598, 121), 'Future motion', fonts['small'], MUTED, anchor='ra')
        txt(ds, (1218, 121), 'Auto-regressive rollout', fonts['small'], MUTED, anchor='ra')

        # progress track
        rrect(ds, [40 * s, 646 * s, 1240 * s, 652 * s], 3 * s, fill=(27, 39, 66))

        for f in range(FRAMES_PER_ACTION):
            motion_f = min(f, N_MOTION - 1)
            img = static.copy()
            draw = ImageDraw.Draw(img)

            # slow camera orbit within each clip
            u = f / max(1, FRAMES_PER_ACTION - 1)
            azim = -28.0 + 56.0 * u
            elev = 10.0
            scale = 230.0
            # ground rings in both panels
            for rings in ring_pts:
                pts = project(rings, azim, elev, scale, 330, 388)
                draw.line([(float(p[0] * s), float(p[1] * s)) for p in pts],
                          fill=FLOOR, width=int(1.6 * s), joint='curve')

            is_input = motion_f < N_INPUT
            gt_pose = gt_seq[motion_f]
            if motion_f < N_INPUT:
                pred_pose = gt_seq[motion_f]
                mode = 'input'
            else:
                pred_pose = pred_seq[motion_f - N_INPUT]
                mode = 'future'

            # left panel (ground truth / input)
            pts_left = project(gt_pose, azim, elev, scale, 330, 388)
            draw_skeleton(draw, pts_left, mode)

            # right panel ground rings + prediction skeleton at center x=950
            for rings in ring_pts:
                pts = project(rings, azim, elev, scale, 950, 388)
                draw.line([(float(p[0] * s), float(p[1] * s)) for p in pts],
                          fill=FLOOR, width=int(1.6 * s), joint='curve')
            pts_right = project(pred_pose, azim, elev, scale, 950, 388)
            draw_skeleton(draw, pts_right, mode)

            # phase pills
            pill_text = 'INPUT FRAME' if is_input else 'FUTURE'
            pill_col = INPUT_BLUE if is_input else ACCENT
            for px in (598, 1218):
                tw = text_size(fonts['pill'], pill_text)[0] / s
                box = [(px - tw - 14) * s, 142 * s, (px + 2) * s, 160 * s]
                rrect(draw, box, 8 * s, fill=(18, 30, 56), outline=pill_col, width=s)
                txt(draw, (px - 6, 145), pill_text, fonts['pill'], pill_col, anchor='ra')

            # progress fill + labels
            prog = f / max(1, FRAMES_PER_ACTION - 1)
            fill_x = 40 + (1240 - 40) * prog
            rrect(draw, [40 * s, 646 * s, max(46.0, fill_x) * s, 652 * s], 3 * s, fill=ACCENT)
            if motion_f < N_INPUT:
                status = f'Input conditioning · frame {motion_f + 1}/{N_INPUT}'
            else:
                step = motion_f - N_INPUT + 1
                ahead_s = step / DATA_FPS
                status = f'Future frame {step:03d}/{N_FUTURE} · {ahead_s:4.1f} s ahead'
            txt(draw, (40, 666), status, fonts['time'], TEXT)
            txt(draw, (1240, 666), f'Clip time {f / VIDEO_FPS:4.1f} s / {SECONDS_PER_ACTION:.0f} s', fonts['time'], MUTED, anchor='ra')

            frame = img.resize((W, H), RESAMPLE_LANCZOS)
            pipe.stdin.write(frame.tobytes())
            frame_idx += 1
            if frame_idx % 100 == 0:
                print(f'  rendered {frame_idx}/{FRAMES_PER_ACTION * len(ACTIONS)} frames', flush=True)

    pipe.stdin.close()
    rc = pipe.wait()
    assert rc == 0, f'ffmpeg failed with exit code {rc}'
    print('wrote', os.path.relpath(path, ROOT))


# ---------------------------------------------------------------------------
# 3D body mesh built from the 32-joint skeleton (capsule mesh)
# ---------------------------------------------------------------------------
MESH_SEG = 8
MESH_LIGHT = np.array([-0.35, -0.55, 0.75], dtype=np.float32)
MESH_LIGHT = MESH_LIGHT / np.linalg.norm(MESH_LIGHT)
MESH_GT_RGB = (92, 150, 216)
MESH_PRED_RGB = (236, 156, 72)


def _body_capsules(pose):
    """Capsules that follow the walking skeleton (joints in meters)."""
    p = pose.reshape(32, 3)
    pelvis = 0.5 * (p[1] + p[6])
    hand_l = p[19:23].mean(axis=0)
    hand_r = p[27:31].mean(axis=0)
    return [
        # torso, pelvis, neck, head
        (pelvis, p[24], 0.125, 0.135),
        (p[1], p[6], 0.095, 0.095),
        (p[24], p[14], 0.052, 0.055),
        (p[14], p[15], 0.095, 0.085),
        # legs
        (p[1], p[2], 0.090, 0.062), (p[6], p[7], 0.090, 0.062),
        (p[2], p[3], 0.062, 0.043), (p[7], p[8], 0.062, 0.043),
        (p[3], p[4], 0.043, 0.038), (p[8], p[9], 0.043, 0.038),
        (p[4], p[5], 0.038, 0.028), (p[9], p[10], 0.038, 0.028),
        # arms
        (p[17], p[18], 0.058, 0.048), (p[25], p[26], 0.058, 0.048),
        (p[18], p[19], 0.048, 0.036), (p[26], p[27], 0.048, 0.036),
        (p[19], hand_l, 0.038, 0.026), (p[27], hand_r, 0.038, 0.026),
    ]


def _capsule_triangles(p0, p1, r0, r1, seg=MESH_SEG):
    """Triangle list for one capsule (rounded ends) in world coordinates."""
    p0 = np.asarray(p0, dtype=np.float32)
    p1 = np.asarray(p1, dtype=np.float32)
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        u = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        axis = np.zeros(3, dtype=np.float32)
    else:
        u = axis / length
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(u[2])) < 0.9 \
        else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v = np.cross(u, ref)
    v = v / max(float(np.linalg.norm(v)), 1e-8)
    w = np.cross(u, v)
    theta = np.linspace(0.0, 2.0 * math.pi, seg, endpoint=False, dtype=np.float32)
    ring_defs = []
    # bottom cap: pole -> equator at p0
    for phi in (0.0, math.pi / 3.0, math.pi / 2.0):
        ring_defs.append((p0 - u * r0 * math.cos(phi), r0 * math.sin(phi)))
    # body
    ring_defs.append((p0 + axis * 0.5, 0.5 * (r0 + r1)))
    ring_defs.append((p1, r1))
    # top cap: equator at p1 -> pole
    for phi in (math.pi / 3.0, 0.0):
        ring_defs.append((p1 + u * r1 * math.cos(phi), r1 * math.sin(phi)))
    rings = []
    for c, rr in ring_defs:
        ring = c[None, :] + rr * (np.cos(theta)[:, None] * v[None, :] + np.sin(theta)[:, None] * w[None, :])
        rings.append(ring)
    rings = np.stack(rings, axis=0)
    tris = []
    for i in range(rings.shape[0] - 1):
        a = rings[i]
        b = rings[i + 1]
        for j in range(seg):
            j2 = (j + 1) % seg
            tris.append((a[j], b[j], b[j2]))
            tris.append((a[j], b[j2], a[j2]))
    return np.asarray(tris, dtype=np.float32)


def build_body_mesh(pose):
    tris = [_capsule_triangles(p0, p1, r0, r1) for p0, p1, r0, r1 in _body_capsules(pose)]
    return np.concatenate(tris, axis=0)


def _view_coords(points, azim_deg, elev_deg):
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    xr = points[..., 0] * math.cos(az) - points[..., 1] * math.sin(az)
    yr = points[..., 0] * math.sin(az) + points[..., 1] * math.cos(az)
    sx = xr
    sy = points[..., 2] * math.cos(el) - yr * math.sin(el)
    depth = yr * math.cos(el) + points[..., 2] * math.sin(el)
    return sx, sy, depth


def draw_mesh(draw, pose, azim, elev, scale, cx, cy, color_rgb, s=SS):
    """Shaded painter's-algorithm render of the body mesh on a PIL canvas."""
    tris = build_body_mesh(pose)
    sx, sy, depth = _view_coords(tris, azim, elev)
    px = (cx + sx * scale) * s
    py = (cy - sy * scale) * s
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nn = np.linalg.norm(n, axis=1, keepdims=True)
    nn[nn < 1e-9] = 1.0
    n = n / nn
    az = math.radians(azim)
    el = math.radians(elev)
    cam_dir = np.array([math.sin(az) * math.cos(el),
                        math.cos(az) * math.cos(el),
                        math.sin(el)], dtype=np.float32)
    # triangle winding gives inward normals; keep faces that point to the camera
    visible = (n @ cam_dir) < 0
    shade = 0.42 + 0.58 * np.abs(n @ MESH_LIGHT)
    order = np.argsort(depth.mean(axis=1))
    base = np.asarray(color_rgb, dtype=np.float32)
    for k in order:
        if not visible[k]:
            continue
        col = np.clip(base * shade[k], 0, 255).astype(int)
        draw.polygon([(float(px[k, 0]), float(py[k, 0])),
                      (float(px[k, 1]), float(py[k, 1])),
                      (float(px[k, 2]), float(py[k, 2]))],
                     fill=(int(col[0]), int(col[1]), int(col[2])))


def draw_skeleton_overlay(draw, pose, azim, elev, scale, cx, cy, s=SS):
    """Skeleton lines and joints drawn on top of the mesh."""
    pts = project(pose, azim, elev, scale, cx, cy) * s
    for a, b in BONES:
        draw.line([tuple(pts[a]), tuple(pts[b])], fill=(8, 12, 22), width=int(5.6 * s), joint='curve')
    for a, b in BONES:
        if a in RIGHT_J and b in RIGHT_J:
            col = COL_RIGHT
        elif a in LEFT_J and b in LEFT_J:
            col = COL_LEFT
        else:
            col = COL_BODY
        draw.line([tuple(pts[a]), tuple(pts[b])], fill=col, width=int(2.6 * s), joint='curve')
    for j in range(32):
        x, y = pts[j]
        r = 4.3 * s
        draw.ellipse([x - r, y - r, x + r, y + r], fill=(8, 12, 22))
        r = 2.9 * s
        if j in RIGHT_J:
            col = COL_RIGHT
        elif j in LEFT_J:
            col = COL_LEFT
        else:
            col = COL_BODY
        draw.ellipse([x - r, y - r, x + r, y + r], fill=col)


def _floor_rings(draw, azim, elev, scale, cx, cy, s=SS):
    th = np.linspace(0, 2 * math.pi, 72)
    for rad in (0.35, 0.55, 0.78):
        ring = np.stack([rad * np.cos(th), rad * np.sin(th), np.full_like(th, -0.93)], axis=1)
        pts = project(ring, azim, elev, scale, cx, cy)
        draw.line([(float(p[0] * s), float(p[1] * s)) for p in pts],
                  fill=FLOOR, width=int(1.6 * s), joint='curve')


def draw_mesh_pair(draw, gt_pose, pred_pose, azim, elev, scale, cx_gt, cx_pred, cy,
                   gt_color=MESH_GT_RGB, pred_color=MESH_PRED_RGB):
    """Ground-truth and prediction mesh + skeleton in two side-by-side panels."""
    _floor_rings(draw, azim, elev, scale, cx_gt, cy)
    _floor_rings(draw, azim, elev, scale, cx_pred, cy)
    draw_mesh(draw, gt_pose, azim, elev, scale, cx_gt, cy, gt_color)
    draw_mesh(draw, pred_pose, azim, elev, scale, cx_pred, cy, pred_color)
    draw_skeleton_overlay(draw, gt_pose, azim, elev, scale, cx_gt, cy)
    draw_skeleton_overlay(draw, pred_pose, azim, elev, scale, cx_pred, cy)


def make_walking_mesh_gif(data, path):
    """2.5 s GIF: walking, GT vs prediction, triangle mesh over the skeleton."""
    gt, pred = data['walking']
    gt_seq = gt[SEQ_INDEX].reshape(-1, 32, 3)
    pred_seq = pred[SEQ_INDEX].reshape(-1, 32, 3)
    mw, mh = 1000, 560
    s = SS
    fonts = {
        'title': font('DejaVuSans-Bold.ttf', 21),
        'sub': font('DejaVuSans.ttf', 11),
        'panel': font('DejaVuSans-Bold.ttf', 14),
        'small': font('DejaVuSans.ttf', 10),
        'time': font('DejaVuSans.ttf', 11),
    }
    base = gradient_base(mw, mh)
    d0 = ImageDraw.Draw(base)

    def txt(d, xy, text, f, fill, anchor='la'):
        text_anchor(d, (xy[0] * s, xy[1] * s), text, f, fill, anchor)

    txt(d0, (32, 18), 'Walking · 3D body mesh over the skeleton', fonts['title'], TEXT)
    txt(d0, (34, 50), 'Capsule mesh built from the 32-joint skeleton · ground truth vs prediction · 280 predicted frames (11.2 s)',
        fonts['sub'], MUTED)
    for x0, x1 in [(28, 490), (510, 972)]:
        rrect(d0, [x0 * s, 82 * s, x1 * s, 506 * s], 14 * s, fill=PANEL_BG, outline=PANEL_BORDER, width=2 * s)
    txt(d0, (54, 96), 'GROUND TRUTH', fonts['panel'], COL_LEFT)
    txt(d0, (536, 96), 'PREDICTION (OURS)', fonts['panel'], ACCENT)
    for px in (468, 950):
        txt(d0, (px, 100), 'mesh + skeleton', fonts['small'], MUTED, anchor='ra')
    rrect(d0, [28 * s, 528 * s, 972 * s, 533 * s], 2.5 * s, fill=(27, 39, 66))
    txt(d0, (32, 542), 'Tanke, Zaveri, Gall · Intention-based Long-Term Human Motion Anticipation · 3DV 2021',
        fonts['small'], (110, 126, 156))

    # same 5.0-7.5 s window of the walking clip as walking.gif (0.1 s steps)
    frames = []
    n_frames = 25
    for fi in range(n_frames):
        motion_f = 100 + fi * 2  # future frames 91..139
        gt_pose = gt_seq[motion_f]
        pred_pose = pred_seq[motion_f - N_INPUT]
        u = fi / max(1, n_frames - 1)
        azim = -24.0 + 48.0 * u
        elev = 10.0
        scale = 208.0
        img = base.copy()
        draw = ImageDraw.Draw(img)
        draw_mesh_pair(draw, gt_pose, pred_pose, azim, elev, scale, 259, 741, 300)
        step = motion_f - N_INPUT + 1
        ahead_s = step / DATA_FPS
        txt(draw, (54, 474), f'Frame {motion_f + 1}', fonts['small'], MUTED)
        txt(draw, (536, 474), f'Future {step:03d}/{N_FUTURE} · {ahead_s:4.1f} s ahead', fonts['small'], MUTED)
        prog = fi / max(1, n_frames - 1)
        fill_x = 28 + (972 - 28) * prog
        rrect(draw, [28 * s, 528 * s, max(34.0, fill_x) * s, 533 * s], 2.5 * s, fill=ACCENT)
        txt(draw, (32, 512), f'Mesh view {fi + 1:02d}/{n_frames} · yaw {azim:+.0f}°', fonts['time'], TEXT)
        frame = img.resize((mw, mh), RESAMPLE_LANCZOS)
        frames.append(frame.convert('P', palette=Image.ADAPTIVE, colors=96))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)
    print('wrote', os.path.relpath(path, ROOT))


def make_walking_mesh_video(data, path):
    """60 s walking mesh video: 4 sequences × 15 s, GT vs prediction, 20 fps."""
    gt, pred = data['walking']
    n_seq = 4
    frames_per_seq = int(VIDEO_FPS * SECONDS_PER_ACTION)  # 300
    fonts = {
        'title': font('DejaVuSans-Bold.ttf', 25),
        'sub': font('DejaVuSans.ttf', 12),
        'panel': font('DejaVuSans-Bold.ttf', 16),
        'badge': font('DejaVuSans-Bold.ttf', 13),
        'pill': font('DejaVuSans-Bold.ttf', 10),
        'time': font('DejaVuSans.ttf', 13),
        'small': font('DejaVuSans.ttf', 10),
        'action': font('DejaVuSans-Bold.ttf', 20),
    }
    base = gradient_base(W, H)
    d0 = ImageDraw.Draw(base)

    def txt(d, xy, text, f, fill, anchor='la'):
        text_anchor(d, (xy[0] * SS, xy[1] * SS), text, f, fill, anchor)

    txt(d0, (40, 28), 'Walking · 3D body mesh over the skeleton', fonts['title'], TEXT)
    txt(d0, (42, 62), '10 input frames → 280 predicted frames (11.2 s) per sequence · 4 walking sequences × 15 s video · Human3.6M S5 · 20 fps',
        fonts['sub'], MUTED)
    for x0, x1 in [(40, 620), (660, 1240)]:
        rrect(d0, [x0 * SS, 98 * SS, x1 * SS, 626 * SS], 16 * SS,
              fill=PANEL_BG, outline=PANEL_BORDER, width=2 * SS)
    txt(d0, (42, 694), 'Tanke, Zaveri, Gall · Intention-based Long-Term Human Motion Anticipation · 3DV 2021',
        fonts['small'], (110, 126, 156))

    pipe = subprocess.Popen([
        'ffmpeg', '-y', '-loglevel', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(VIDEO_FPS), '-i', '-',
        '-c:v', 'libx264', '-preset', 'slow', '-crf', '20', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', path,
    ], stdin=subprocess.PIPE)

    frame_idx = 0
    for si in range(n_seq):
        gt_seq = gt[si].reshape(-1, 32, 3)
        pred_seq = pred[si].reshape(-1, 32, 3)
        static = base.copy()
        ds = ImageDraw.Draw(static)
        txt(ds, (1240, 34), f'CLIP {si + 1} / {n_seq}', fonts['badge'], ACCENT, anchor='ra')
        txt(ds, (1240, 58), f'WALKING · SEQ {si}', fonts['action'], TEXT, anchor='ra')
        txt(ds, (64, 116), 'GROUND TRUTH', fonts['panel'], COL_LEFT)
        txt(ds, (684, 116), 'PREDICTION (OURS)', fonts['panel'], ACCENT)
        txt(ds, (598, 121), '3D mesh + skeleton', fonts['small'], MUTED, anchor='ra')
        txt(ds, (1218, 121), '3D mesh + skeleton', fonts['small'], MUTED, anchor='ra')
        rrect(ds, [40 * SS, 646 * SS, 1240 * SS, 652 * SS], 3 * SS, fill=(27, 39, 66))

        for f in range(frames_per_seq):
            motion_f = min(f, N_MOTION - 1)
            u = f / max(1, frames_per_seq - 1)
            azim = -28.0 + 56.0 * u
            elev = 10.0
            scale = 230.0
            img = static.copy()
            draw = ImageDraw.Draw(img)
            if motion_f < N_INPUT:
                pose = gt_seq[motion_f]
                draw_mesh_pair(draw, pose, pose, azim, elev, scale, 330, 950, 388,
                               INPUT_BLUE, INPUT_BLUE)
                status = f'Input conditioning · frame {motion_f + 1}/{N_INPUT}'
            else:
                step = motion_f - N_INPUT
                gt_pose = gt_seq[motion_f]
                pred_pose = pred_seq[step]
                draw_mesh_pair(draw, gt_pose, pred_pose, azim, elev, scale, 330, 950, 388)
                status = f'Future frame {step + 1:03d}/{N_FUTURE} · {(step + 1) / DATA_FPS:4.1f} s ahead'
            prog = f / max(1, frames_per_seq - 1)
            fill_x = 40 + (1240 - 40) * prog
            rrect(draw, [40 * SS, 646 * SS, max(46.0, fill_x) * SS, 652 * SS], 3 * SS, fill=ACCENT)
            txt(draw, (40, 666), status, fonts['time'], TEXT)
            txt(draw, (1240, 666), f'Clip time {f / VIDEO_FPS:4.1f} s / {SECONDS_PER_ACTION:.0f} s',
                fonts['time'], MUTED, anchor='ra')
            frame = img.resize((W, H), RESAMPLE_LANCZOS)
            pipe.stdin.write(frame.tobytes())
            frame_idx += 1
            if frame_idx % 100 == 0:
                print(f'  rendered mesh frame {frame_idx}/{frames_per_seq * n_seq}', flush=True)

    pipe.stdin.close()
    rc = pipe.wait()
    assert rc == 0, f'ffmpeg failed with exit code {rc}'
    print('wrote', os.path.relpath(path, ROOT))


def make_walking_mesh_keyframes(data, path):
    """Keyframe sheet for walking: GT vs prediction with mesh + skeleton."""
    gt, pred = data['walking']
    gt_seq = gt[SEQ_INDEX].reshape(-1, 32, 3)
    pred_seq = pred[SEQ_INDEX].reshape(-1, 32, 3)
    horizons_s = [0.5, 2.0, 5.0, 10.0]
    gw, gh = 1540, 840
    left, top = 165, 130
    cw, ch = 330, 310
    gap = 14
    s = SS
    img = gradient_base(gw, gh)
    draw = ImageDraw.Draw(img)
    f_title = font('DejaVuSans-Bold.ttf', 24)
    f_sub = font('DejaVuSans.ttf', 12)
    f_head = font('DejaVuSans-Bold.ttf', 15)
    f_row = font('DejaVuSans-Bold.ttf', 13)
    f_cell = font('DejaVuSans.ttf', 10)

    draw.text((32 * s, 18 * s), 'Walking · 3D body mesh over the skeleton', font=f_title, fill=TEXT)
    draw.text((34 * s, 54 * s), 'Human3.6M (S5) · sequence 0 · capsule mesh built from the 32-joint skeleton · blue = ground truth, amber = prediction',
              font=f_sub, fill=MUTED)
    for ci, hz in enumerate(horizons_s):
        cx = left + ci * cw + cw / 2
        text_anchor(draw, (cx * s, (top - 26) * s), f'+{hz:.1f} s', f_head, ACCENT, 'mm')
    for ri, (row_label, seq, color) in enumerate([
            ('Ground truth', gt_seq[N_INPUT:N_INPUT + N_FUTURE], MESH_GT_RGB),
            ('Prediction (ours)', pred_seq, MESH_PRED_RGB)]):
        y0 = top + ri * (ch + gap)
        text_anchor(draw, ((left - 18) * s, (y0 + ch / 2) * s), row_label, f_row, TEXT, 'rm')
        for ci, hz in enumerate(horizons_s):
            x0 = left + ci * cw + gap / 2
            x1 = x0 + cw - gap
            y1 = y0 + ch
            rrect(draw, [x0 * s, y0 * s, x1 * s, y1 * s], 12 * s,
                  fill=PANEL_BG, outline=PANEL_BORDER, width=2 * s)
            step = int(round(hz * DATA_FPS)) - 1
            step = min(max(step, 0), N_FUTURE - 1)
            pose = seq[step]
            cx = (x0 + x1) / 2
            cy = (y0 + y1) / 2 + 12
            azim, elev, scale = -22.0, 10.0, 116.0
            _floor_rings(draw, azim, elev, scale, cx, cy)
            draw_mesh(draw, pose, azim, elev, scale, cx, cy, color)
            draw_skeleton_overlay(draw, pose, azim, elev, scale, cx, cy)
            draw.text(((x0 + 12) * s, (y0 + 10) * s), f'frame {step + 1}', font=f_cell, fill=MUTED)
    ly = 34
    lx = gw - 440
    draw.line([(lx * s, ly * s), ((lx + 26) * s, ly * s)], fill=MESH_GT_RGB, width=int(12 * s))
    text_anchor(draw, ((lx + 38) * s, ly * s), 'Ground truth mesh', f_sub, TEXT, 'lm')
    draw.line([((lx + 190) * s, ly * s), ((lx + 216) * s, ly * s)], fill=MESH_PRED_RGB, width=int(12 * s))
    text_anchor(draw, ((lx + 228) * s, ly * s), 'Prediction mesh', f_sub, TEXT, 'lm')
    img = img.resize((gw, gh), RESAMPLE_LANCZOS)
    img.save(path)
    print('wrote', os.path.relpath(path, ROOT))


def make_preview_gif(video_path, gif_path):
    """10 s highlight: 5.0-7.5 s of each 15 s clip, 10 fps, 600 px wide."""
    clips = []
    for i in range(len(ACTIONS)):
        start = i * SECONDS_PER_ACTION + 5.0
        clips.append(
            f'[0:v]trim=start={start}:duration=2.5,setpts=PTS-STARTPTS,fps=10,scale=600:-1:flags=lanczos[v{i}]')
    filt = ';'.join(clips)
    filt += ';' + ''.join(f'[v{i}]' for i in range(len(ACTIONS))) + f'concat=n={len(ACTIONS)}:v=1:a=0,split[s0][s1];[s0]palettegen=max_colors=160:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle[out]'
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-i', video_path,
           '-filter_complex', filt, '-map', '[out]', '-loop', '0', gif_path]
    subprocess.run(cmd, check=True)
    print('wrote', os.path.relpath(gif_path, ROOT))


def make_action_keyframes(action, gt, pred, path):
    """Grid for one action: one row per sequence, one column per horizon."""
    horizons_s = [0.5, 2.0, 5.0, 10.0]
    gw = 1600
    left, top = 150, 128
    cw, ch = 345, 180
    gap = 10
    gh = top + N_SEQUENCES * (ch + gap) + 20
    s = SS
    img = gradient_base().resize((gw * s, gh * s), RESAMPLE_BICUBIC)
    draw = ImageDraw.Draw(img)
    f_title = font('DejaVuSans-Bold.ttf', 24)
    f_sub = font('DejaVuSans.ttf', 12)
    f_head = font('DejaVuSans-Bold.ttf', 15)
    f_row = font('DejaVuSans.ttf', 11)
    f_cell = font('DejaVuSans.ttf', 11)

    draw.text((30 * s, 18 * s), f'Long-term prediction · {action} · ground truth vs prediction', font=f_title, fill=TEXT)
    draw.text((32 * s, 52 * s), 'Human3.6M (S5) · all 8 sampled sequences · 10 input frames → 280 predicted frames · grey = ground truth, amber = prediction',
              font=f_sub, fill=MUTED)

    for ci, hz in enumerate(horizons_s):
        cx = left + ci * cw + cw / 2
        text_anchor(draw, (cx * s, (top - 26) * s), f'+{hz:.1f} s', f_head, ACCENT, 'mm')

    for ri in range(N_SEQUENCES):
        gt_seq = gt[ri].reshape(-1, 32, 3)
        pred_seq = pred[ri].reshape(-1, 32, 3)
        cy_base = top + ri * (ch + gap)
        text_anchor(draw, ((left - 18) * s, (cy_base + ch / 2) * s), f'Seq {ri}', f_row, TEXT, 'rm')
        for ci, hz in enumerate(horizons_s):
            x0 = left + ci * cw + 6
            y0 = cy_base
            x1 = x0 + cw - 12
            y1 = y0 + ch - 10
            rrect(draw, [x0 * s, y0 * s, x1 * s, y1 * s], 12 * s,
                  fill=PANEL_BG, outline=PANEL_BORDER, width=2 * s)
            step = int(round(hz * DATA_FPS)) - 1
            step = min(max(step, 0), N_FUTURE - 1)
            scale = 74.0
            cx = (x0 + x1) / 2
            cy = (y0 + y1) / 2 + 6
            azim = -22.0
            elev = 10.0
            gt_pose = gt_seq[N_INPUT + step]
            pr_pose = pred_seq[step]

            def skeleton(pose, color, width, joint_r):
                P = project(pose, azim, elev, scale, cx, cy) * s
                for a, b in BONES:
                    draw.line([tuple(P[a]), tuple(P[b])], fill=color, width=int(width * s), joint='curve')
                if joint_r > 0:
                    for j in range(32):
                        x, y = P[j]
                        r = joint_r * s
                        draw.ellipse([x - r, y - r, x + r, y + r], fill=color)

            # GT: muted, slightly thicker; prediction: colored on top
            skeleton(gt_pose, (100, 116, 148), 5.5, 0)
            skeleton(pr_pose, ACCENT, 3.2, 2.4)
            draw.text(((x0 + 12) * s, (y0 + 10) * s), f'frame {step + 1}', font=f_cell, fill=MUTED)

    # legend
    ly = 32
    lx = gw - 360
    draw.line([(lx * s, ly * s), ((lx + 26) * s, ly * s)], fill=(100, 116, 148), width=int(5.5 * s))
    text_anchor(draw, ((lx + 36) * s, ly * s), 'Ground truth', f_sub, TEXT, 'lm')
    draw.line([((lx + 166) * s, ly * s), ((lx + 192) * s, ly * s)], fill=ACCENT, width=int(3.2 * s))
    text_anchor(draw, ((lx + 202) * s, ly * s), 'Prediction', f_sub, TEXT, 'lm')

    img = img.resize((gw, int(gh)), RESAMPLE_LANCZOS)
    img.save(path)
    print('wrote', os.path.relpath(path, ROOT))


def make_error_plot(errors, path):
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)
    fig.patch.set_facecolor(FIG_HEX)
    ax.set_facecolor(AX_HEX)
    t = np.arange(1, N_FUTURE + 1) / DATA_FPS
    avg = []
    for action in ACTIONS:
        e = errors[action]
        avg.append(e)
        ax.plot(t, e, color=ACTION_COLORS[action], lw=2.2, label=action)
    avg = np.mean(avg, axis=0)
    ax.plot(t, avg, color='white', lw=2.6, ls='--', label='average')
    ax.set_xlabel('Prediction horizon (s)', color=TEXT_HEX)
    ax.set_ylabel('Mean joint error (mm)', color=TEXT_HEX)
    ax.set_title('Long-term prediction error over time (all 8 sequences)', color=TEXT_HEX, fontsize=13, pad=12)
    ax.tick_params(colors=MUTED_HEX)
    for sp in ax.spines.values():
        sp.set_color(SPINE_HEX)
    ax.grid(color=GRID_HEX, alpha=0.6, lw=0.8)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0, max(e.max() for e in errors.values()) * 1.08)
    leg = ax.legend(facecolor=LEGEND_HEX, edgecolor=SPINE_HEX, labelcolor=TEXT_HEX, loc='upper left')
    for text in leg.get_texts():
        text.set_color(TEXT_HEX)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print('wrote', os.path.relpath(path, ROOT))


def compute_velocity_errors(gt, pred):
    """Mean per-joint velocity error curve (mm/s) and acceleration error (mm/s^2).

    Velocities use the transitions from the last input frame into the predicted
    horizon (280 transitions for 280 predicted frames). Accelerations use the
    279 differences between consecutive predicted velocities.
    """
    n = pred.shape[1]
    g = gt[:, :N_INPUT + n, :].reshape(gt.shape[0], N_INPUT + n, 32, 3)
    p = np.concatenate([gt[:, :N_INPUT, :], pred], axis=1).reshape(gt.shape[0], N_INPUT + n, 32, 3)
    vg = (np.diff(g, axis=1) * DATA_FPS * 1000.0)[:, N_INPUT - 1:]
    vp = (np.diff(p, axis=1) * DATA_FPS * 1000.0)[:, N_INPUT - 1:]
    d = np.sqrt(np.maximum(((vg - vp) ** 2).sum(axis=3), 1e-8))  # [seqs, frames, joints]
    curve = d.mean(axis=(0, 2))
    ag = np.diff(vg, axis=1) * DATA_FPS
    ap = np.diff(vp, axis=1) * DATA_FPS
    da = np.sqrt(np.maximum(((ag - ap) ** 2).sum(axis=3), 1e-8))
    return curve, float(da.mean())


def compute_ndms(action, gt, pred):
    """Normalized Directional Motion Similarity (paper Sec. 4, higher is better).

    Motion words of length 8 start with the last 7 observed frames. Each word is
    matched to its nearest neighbour in a database built from the test sequences
    of the same action. Returns the cumulative mean score per predicted frame.
    Needs the `mocap` package and the Human3.6M S5 data.
    """
    import sys
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import mocap.datasets.h36m as H36M
    import mocap_metric.math.distances as DIST
    from mocap_metric.database import Database, USEFUL_JOINTS_H36M

    ds = H36M.H36M_FixedSkeletonFromRotation(
        actions=[action], remove_global_Rt=True, actors=['S5'])
    db = Database(ds, framerate=int(DATA_FPS), kernel_size=NDMS_KERNEL, mirror=True,
                  use_velocity=False, distance_function=DIST.directional_distance,
                  useful_joints=USEFUL_JOINTS_H36M)
    scores = []
    for i in range(pred.shape[0]):
        full = np.concatenate([gt[i, :N_INPUT], pred[i]], axis=0).astype(np.float32)
        d, _ = db.rolling_query(full[N_INPUT - (NDMS_KERNEL - 1):])
        d = np.asarray(d, dtype=np.float64)
        scores.append(np.cumsum(d) / np.arange(1, len(d) + 1))
    return np.mean(scores, axis=0)


def make_action_gif(video_path, action_index, gif_path):
    """2.5 s GIF for one action: 5.0-7.5 s of its 15 s clip, 10 fps, 600 px wide."""
    start = action_index * SECONDS_PER_ACTION + 5.0
    filt = (f'[0:v]trim=start={start}:duration=2.5,setpts=PTS-STARTPTS,fps=10,'
            'scale=600:-1:flags=lanczos,split[s0][s1];'
            '[s0]palettegen=max_colors=160:stats_mode=diff[p];'
            '[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle[out]')
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-i', video_path,
           '-filter_complex', filt, '-map', '[out]', '-loop', '0', gif_path]
    subprocess.run(cmd, check=True)
    print('wrote', os.path.relpath(gif_path, ROOT))


def _style_metric_ax(ax, title, xlabel='', ylabel=''):
    ax.set_facecolor(AX_HEX)
    ax.set_title(title, color=TEXT_HEX, fontsize=11, pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_HEX, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_HEX, fontsize=9)
    ax.tick_params(colors=MUTED_HEX, labelsize=8)
    for sp in ax.spines.values():
        sp.set_color(SPINE_HEX)
    ax.grid(color=GRID_HEX, alpha=0.6, lw=0.8)


def _add_legend(ax, loc, fontsize=8):
    leg = ax.legend(facecolor=LEGEND_HEX, edgecolor=SPINE_HEX,
                    labelcolor=TEXT_HEX, loc=loc, fontsize=fontsize)
    for txt in leg.get_texts():
        txt.set_color(TEXT_HEX)


def make_metrics_chart(errors, vel_curves, ndms, summary, path):
    """Dashboard of long-horizon metrics over the full 280-frame rollout."""
    fig = plt.figure(figsize=(16, 9.2), dpi=140)
    fig.patch.set_facecolor(FIG_HEX)
    gs = fig.add_gridspec(2, 3, hspace=0.46, wspace=0.26)
    t = np.arange(1, N_FUTURE + 1) / DATA_FPS
    tn = np.arange(1, len(ndms['average']) + 1) / DATA_FPS
    bar_labels = ACTIONS + ['average']
    bar_colors = [ACTION_COLORS[a] for a in ACTIONS] + ['#cbd5e1']
    bar_x = np.arange(len(bar_labels))

    # --- top row: metric curves over the full rollout ---
    ax_ndms = fig.add_subplot(gs[0, 0])
    ax_err = fig.add_subplot(gs[0, 1])
    ax_vel = fig.add_subplot(gs[0, 2])

    avg_err = np.mean([errors[a] for a in ACTIONS], axis=0)
    avg_vel = np.mean([vel_curves[a] for a in ACTIONS], axis=0)
    for action in ACTIONS:
        ax_ndms.plot(tn, ndms[action], color=ACTION_COLORS[action], lw=1.8, label=action)
        ax_err.plot(t, errors[action], color=ACTION_COLORS[action], lw=1.8, label=action)
        ax_vel.plot(t, vel_curves[action], color=ACTION_COLORS[action], lw=1.5, label=action)
    ax_ndms.plot(tn, ndms['average'], color='white', lw=2.3, ls='--', label='average')
    ax_err.plot(t, avg_err, color='white', lw=2.3, ls='--', label='average')
    ax_vel.plot(t, avg_vel, color='white', lw=2.3, ls='--', label='average')
    ax_ndms.axvline(4.0, color=MUTED_HEX, lw=1.0, ls=':')

    _style_metric_ax(ax_ndms, 'NDMS over the rollout (higher is better)', 'Prediction horizon (s)', 'NDMS')
    _style_metric_ax(ax_err, 'MPJPE over the rollout (mm, lower is better)', 'Prediction horizon (s)', 'Mean joint error (mm)')
    _style_metric_ax(ax_vel, 'MPJVE over the rollout (mm/s, lower is better)', 'Prediction horizon (s)', 'Velocity error (mm/s)')
    for ax in (ax_ndms, ax_err, ax_vel):
        ax.set_xlim(0, max(t[-1], tn[-1]))
    _add_legend(ax_ndms, 'upper right')
    _add_legend(ax_err, 'upper left')

    # --- bottom row: bars ---
    ax_ndms_bar = fig.add_subplot(gs[1, 0])
    ax_fde_bar = fig.add_subplot(gs[1, 1])
    ax_ae_bar = fig.add_subplot(gs[1, 2])

    w = 0.38
    ndms_4 = np.asarray([ndms[a][NDMS_ITEMS[-1]] for a in ACTIONS]
                        + [ndms['average'][NDMS_ITEMS[-1]]], dtype=float)
    ndms_full = np.asarray([ndms[a][-1] for a in ACTIONS]
                           + [ndms['average'][-1]], dtype=float)
    ax_ndms_bar.bar(bar_x - w / 2, ndms_4, w, color=bar_colors, alpha=0.95)
    ax_ndms_bar.bar(bar_x + w / 2, ndms_full, w, color=bar_colors, alpha=0.45,
                    hatch='///', edgecolor=bar_colors)
    finite_ndms = np.concatenate([ndms_4, ndms_full])
    finite_ndms = finite_ndms[np.isfinite(finite_ndms)]
    for x, v in zip(bar_x - w / 2, ndms_4):
        if np.isfinite(v):
            ax_ndms_bar.text(x, v + 0.008, f'{v:.3f}', ha='center', va='bottom', color=TEXT_HEX, fontsize=6)
    for x, v in zip(bar_x + w / 2, ndms_full):
        if np.isfinite(v):
            ax_ndms_bar.text(x, v + 0.008, f'{v:.3f}', ha='center', va='bottom', color=TEXT_HEX, fontsize=6)
    ax_ndms_bar.set_ylim(0, (finite_ndms.max() if len(finite_ndms) else 1.0) * 1.25)

    fde = [summary[a]['fde_mm'] for a in bar_labels]
    ax_fde_bar.bar(bar_x, fde, 0.6, color=bar_colors)
    for x, v in zip(bar_x, fde):
        ax_fde_bar.text(x, v + max(fde) * 0.02, f'{v:.0f}', ha='center', va='bottom', color=TEXT_HEX, fontsize=8)
    ax_fde_bar.set_ylim(0, max(fde) * 1.18)

    mpjae = [summary[a]['mpjae_mm_per_s2'] for a in bar_labels]
    ax_ae_bar.bar(bar_x, mpjae, 0.6, color=bar_colors)
    for x, v in zip(bar_x, mpjae):
        ax_ae_bar.text(x, v + max(mpjae) * 0.02, f'{v:.0f}', ha='center', va='bottom', color=TEXT_HEX, fontsize=8)
    ax_ae_bar.set_ylim(0, max(mpjae) * 1.18)

    for ax, title, ylabel in [
            (ax_ndms_bar, 'NDMS at 4.0 s (solid) and end of rollout (hatched)', 'NDMS'),
            (ax_fde_bar, 'FDE: error at the final predicted frame (mm)', 'mm'),
            (ax_ae_bar, 'MPJAE: mean acceleration error (mm/s²)', 'mm/s²')]:
        _style_metric_ax(ax, title, '', ylabel)
        ax.set_xticks(bar_x)
        ax.set_xticklabels(bar_labels, rotation=18, ha='right')
    fig.suptitle('Long-horizon metrics · Human3.6M S5 · 4 actions × 8 sequences · 280 predicted frames (11.2 s)',
                 color=TEXT_HEX, fontsize=14, y=0.985)
    fig.subplots_adjust(top=0.90, bottom=0.10, left=0.055, right=0.985)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print('wrote', os.path.relpath(path, ROOT))


def make_metrics_gif(errors, ndms, path):
    """Animated chart: NDMS and MPJPE curves with a cursor moving to 11.16 s."""
    fig, (ax_n, ax_e) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=90)
    fig.patch.set_facecolor(FIG_HEX)
    t = np.arange(1, N_FUTURE + 1) / DATA_FPS
    avg_ndms = ndms['average']
    tn = np.arange(1, len(avg_ndms) + 1) / DATA_FPS
    avg_err = np.mean([errors[a] for a in ACTIONS], axis=0)
    ndms_vals = np.concatenate([ndms[a] for a in ACTIONS + ['average']])
    ndms_lo = max(0.0, float(ndms_vals.min()) - 0.05)
    ndms_hi = float(ndms_vals.max()) + 0.05
    err_hi = max(e.max() for e in errors.values()) * 1.08
    frames = []
    steps = np.linspace(NDMS_ITEMS[0], len(avg_ndms) - 1, 40).astype(int)
    for step_i, idx in enumerate(steps):
        t_cur = (idx + 1) / DATA_FPS
        ax_n.clear()
        ax_e.clear()
        for action in ACTIONS:
            col = ACTION_COLORS[action]
            ax_n.plot(tn, ndms[action], color=col, lw=1.2, alpha=0.2)
            ax_n.plot(tn[:idx + 1], ndms[action][:idx + 1], color=col, lw=1.9)
            ax_n.scatter([t_cur], [ndms[action][idx]], color=col, s=22, zorder=4)
            ax_e.plot(t, errors[action], color=col, lw=1.2, alpha=0.2)
            ax_e.plot(t[:idx + 1], errors[action][:idx + 1], color=col, lw=1.9)
            ax_e.scatter([t_cur], [errors[action][idx]], color=col, s=22, zorder=4)
        ax_n.plot(tn, avg_ndms, color='white', lw=1.4, ls='--', alpha=0.25)
        ax_n.plot(tn[:idx + 1], avg_ndms[:idx + 1], color='white', lw=2.2, ls='--')
        ax_n.scatter([t_cur], [avg_ndms[idx]], color='white', s=28, zorder=5)
        ax_e.plot(t, avg_err, color='white', lw=1.4, ls='--', alpha=0.25)
        ax_e.plot(t[:idx + 1], avg_err[:idx + 1], color='white', lw=2.2, ls='--')
        ax_e.scatter([t_cur], [avg_err[idx]], color='white', s=28, zorder=5)
        ax_n.axvline(t_cur, color=ACCENT_HEX, lw=1.2, ls=':')
        ax_e.axvline(t_cur, color=ACCENT_HEX, lw=1.2, ls=':')
        _style_metric_ax(ax_n, 'NDMS (higher is better)', 'Prediction horizon (s)', 'NDMS')
        _style_metric_ax(ax_e, 'MPJPE (mm, lower is better)', 'Prediction horizon (s)', 'Mean joint error (mm)')
        ax_n.set_xlim(0, t[-1])
        ax_e.set_xlim(0, t[-1])
        ax_n.set_ylim(ndms_lo, ndms_hi)
        ax_e.set_ylim(0, err_hi)
        fig.suptitle(f'Long-horizon metrics · {t_cur:4.1f} s / {t[-1]:.1f} s · '
                     f'avg NDMS {avg_ndms[idx]:.3f} · avg MPJPE {avg_err[idx]:.0f} mm',
                     color=TEXT_HEX, fontsize=11, y=0.98)
        fig.subplots_adjust(top=0.82, bottom=0.14, left=0.07, right=0.985, wspace=0.2)
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        img = Image.fromarray(rgba).convert('RGB')
        frames.append(img.convert('P', palette=Image.ADAPTIVE, colors=64))
        if (step_i + 1) % 15 == 0:
            print(f'  metrics gif frame {step_i + 1}/{len(steps)}', flush=True)
    plt.close(fig)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=150, loop=0, optimize=True)
    print('wrote', os.path.relpath(path, ROOT))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = load_sequences()

    # --- metrics: position, velocity and acceleration errors ---
    errors = {}
    rows = {}
    summary = {}
    vel_curves = {}
    mpjae_vals = {}
    for action in ACTIONS:
        gt, pred = data[action]
        e = compute_errors(gt, pred)
        vcurve, mpjae = compute_velocity_errors(gt, pred)
        errors[action] = e
        vel_curves[action] = vcurve
        mpjae_vals[action] = mpjae
        rows[action] = {f't_{ms}ms': round(float(e[i]), 2) for i, ms in zip(ITEMS, ITEM_MS)}
        rows[action]['mean_280_frames_mm'] = round(float(e.mean()), 3)
        rows[action]['last_frame_mm'] = round(float(e[-1]), 2)
        summary[action] = {
            'mpjpe_mm': round(float(e.mean()), 2),
            'fde_mm': round(float(e[-1]), 2),
            'mpjve_mm_per_s': round(float(vcurve.mean()), 2),
            'mpjae_mm_per_s2': round(float(mpjae), 1),
        }
    avg = np.mean([errors[a] for a in ACTIONS], axis=0)
    rows['average'] = {f't_{ms}ms': round(float(avg[i]), 2) for i, ms in zip(ITEMS, ITEM_MS)}
    rows['average']['mean_280_frames_mm'] = round(float(avg.mean()), 3)
    rows['average']['last_frame_mm'] = round(float(avg[-1]), 2)
    summary['average'] = {
        'mpjpe_mm': round(float(avg.mean()), 2),
        'fde_mm': round(float(avg[-1]), 2),
        'mpjve_mm_per_s': round(float(np.mean([vel_curves[a] for a in ACTIONS], axis=0).mean()), 2),
        'mpjae_mm_per_s2': round(float(np.mean([mpjae_vals[a] for a in ACTIONS])), 1),
    }

    # csv
    cols = ['action'] + [f't_{ms}ms' for ms in ITEM_MS] + ['mean_280_frames_mm', 'last_frame_mm']
    with open(join(OUT_DIR, 'metrics.csv'), 'w') as f:
        f.write(','.join(cols) + '\n')
        for name in ACTIONS + ['average']:
            f.write(','.join([name] + [str(rows[name][c]) for c in cols[1:]]) + '\n')
    print('average error at key frames (mm):', [round(float(avg[i]), 1) for i in ITEMS])
    print('average error over all 280 frames (mm):', round(float(avg.mean()), 2))

    # --- NDMS, the paper's main metric (optional: needs mocap + H36M S5 data) ---
    ndms = {}
    try:
        for action in ACTIONS:
            gt, pred = data[action]
            ndms[action] = compute_ndms(action, gt, pred)
        ndms['average'] = np.mean([ndms[a] for a in ACTIONS], axis=0)
        print('NDMS (higher is better) at 0.4-4.0 s:')
        for name in ACTIONS + ['average']:
            print(f'  {name:10s}', [round(float(ndms[name][i]), 3) for i in NDMS_ITEMS])
        print('NDMS at 6.0, 8.0, 10.0 s and end of rollout (~11.16 s):')
        for name in ACTIONS + ['average']:
            print(f'  {name:10s}', [round(float(ndms[name][i]), 3) for i in NDMS_LONG_ITEMS])
        for name in ACTIONS + ['average']:
            summary[name]['ndms_4s'] = round(float(ndms[name][NDMS_ITEMS[-1]]), 3)
            summary[name]['ndms_full_horizon'] = round(float(ndms[name][-1]), 3)
    except Exception as exc:
        print('NDMS skipped:', exc)
        ndms = {}

    print('full-rollout summary (280 frames):')
    for name in ACTIONS + ['average']:
        print(f'  {name:10s}', summary[name])

    summary_cols = ['mpjpe_mm', 'fde_mm', 'mpjve_mm_per_s', 'mpjae_mm_per_s2',
                    'ndms_4s', 'ndms_full_horizon']
    with open(join(OUT_DIR, 'metrics_summary.csv'), 'w') as f:
        f.write('action,' + ','.join(summary_cols) + '\n')
        for name in ACTIONS + ['average']:
            f.write(name + ',' + ','.join(str(summary[name].get(c, '')) for c in summary_cols) + '\n')

    payload = {
        'units': 'mm',
        'sequence_selection': 'mean over 8 sampled S5 sequences per action',
        'sequence_index_visualized': SEQ_INDEX,
        'data_fps': DATA_FPS,
        'evaluation_frame_indices': ITEMS.tolist(),
        'evaluation_times_ms': ITEM_MS,
        'results': rows,
        'full_horizon': {
            'frames': N_FUTURE,
            'horizon_s': N_FUTURE / DATA_FPS,
            'summary': summary,
        },
    }
    if ndms:
        ndms_results = {}
        for name in ACTIONS + ['average']:
            item = {f't_{ms}ms': round(float(ndms[name][i]), 3)
                    for i, ms in zip(NDMS_ITEMS, NDMS_MS)}
            item.update({f't_{ms}ms': round(float(ndms[name][i]), 3)
                         for i, ms in zip(NDMS_LONG_ITEMS, NDMS_LONG_MS)})
            ndms_results[name] = item
        payload['ndms'] = {
            'higher_is_better': True,
            'motion_word_frames': NDMS_KERNEL,
            'evaluation_times_ms': NDMS_MS,
            'long_horizon_times_ms': NDMS_LONG_MS,
            'results': ndms_results,
            'full_horizon_mean': {name: round(float(ndms[name][-1]), 3)
                                  for name in ACTIONS + ['average']},
        }
    with open(join(OUT_DIR, 'metrics.json'), 'w') as f:
        json.dump(payload, f, indent=2)

    make_error_plot(errors, join(OUT_DIR, 'error_curves.png'))
    if ndms:
        chart_ndms = ndms
    else:
        nan_curve = np.full(279, np.nan)
        chart_ndms = {a: nan_curve for a in ACTIONS + ['average']}
        for name in ACTIONS + ['average']:
            summary[name].setdefault('ndms_4s', float('nan'))
            summary[name].setdefault('ndms_full_horizon', float('nan'))
        print('NDMS chart bars are empty because NDMS was skipped')
    make_metrics_chart(errors, vel_curves, chart_ndms, summary,
                       join(OUT_DIR, 'metrics_chart.png'))
    if ndms:
        make_metrics_gif(errors, chart_ndms, join(OUT_DIR, 'metrics.gif'))
    for action in ACTIONS:
        gt, pred = data[action]
        make_action_keyframes(action, gt, pred, join(OUT_DIR, f'{action}_keyframes.png'))
    make_walking_mesh_gif(data, join(OUT_DIR, 'walking_mesh.gif'))
    make_walking_mesh_video(data, join(OUT_DIR, 'walking_mesh_1min.mp4'))
    make_walking_mesh_keyframes(data, join(OUT_DIR, 'walking_mesh_keyframes.png'))

    video_path = join(OUT_DIR, 'long_term_visualization_1min.mp4')
    print('rendering 1-minute video...', flush=True)
    make_video(data, video_path)
    make_preview_gif(video_path, join(OUT_DIR, 'preview.gif'))
    for ai, action in enumerate(ACTIONS):
        make_action_gif(video_path, ai, join(OUT_DIR, f'{action}.gif'))


if __name__ == '__main__':
    main()
