"""Build the output showcase for Intention-based Long-Term Human Motion Anticipation.

Inputs (produced by visualize/vis_ourgan.py):
    output/files/H36M/3D/clustered/h1024/n_in10/n_out20/99/<action>_{gt,pred}.npy

Outputs (in output/showcase/):
    long_term_visualization_1min.mp4   60 s, 1280x720, 20 fps
    preview.gif                        short highlight for the README
    <action>.gif                      one GIF per action (discussion, eating, walking, smoking)
    <action>_keyframes.png            one grid per action: 8 sequences, ground truth vs prediction
    error_curves.png                   error over the prediction horizon
    metrics.csv / metrics.json         evaluation numbers (incl. NDMS, the paper's main metric)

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


def gradient_base():
    top = np.array(BG_TOP, dtype=np.float32)
    bottom = np.array(BG_BOTTOM, dtype=np.float32)
    t = np.linspace(0, 1, H * SS, dtype=np.float32)[:, None, None]
    arr = (top * (1 - t) + bottom * t).astype(np.uint8)
    arr = np.repeat(arr, W * SS, axis=1)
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
    TEXT_HEX = '#e8eefc'
    MUTED_HEX = '#93a4c3'
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)
    fig.patch.set_facecolor('#0b1224')
    ax.set_facecolor('#0f1930')
    t = np.arange(N_FUTURE) / DATA_FPS
    palette = {'discussion': '#60a5fa', 'eating': '#34d399', 'walking': '#fbbf24', 'smoking': '#fb7185'}
    avg = []
    for action in ACTIONS:
        e = errors[action]
        avg.append(e)
        ax.plot(t, e, color=palette[action], lw=2.2, label=action)
    avg = np.mean(avg, axis=0)
    ax.plot(t, avg, color='white', lw=2.6, ls='--', label='average')
    ax.set_xlabel('Prediction horizon (s)', color=TEXT_HEX)
    ax.set_ylabel('Mean joint error (mm)', color=TEXT_HEX)
    ax.set_title('Long-term prediction error over time (all 8 sequences)', color=TEXT_HEX, fontsize=13, pad=12)
    ax.tick_params(colors=MUTED_HEX)
    for sp in ax.spines.values():
        sp.set_color('#2a3a5e')
    ax.grid(color='#243352', alpha=0.6, lw=0.8)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0, max(e.max() for e in errors.values()) * 1.08)
    leg = ax.legend(facecolor='#111c36', edgecolor='#2a3a5e', labelcolor=TEXT_HEX, loc='upper left')
    for text in leg.get_texts():
        text.set_color(TEXT_HEX)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print('wrote', os.path.relpath(path, ROOT))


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


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = load_sequences()

    # --- metrics ---
    errors = {}
    rows = {}
    for action in ACTIONS:
        gt, pred = data[action]
        e = compute_errors(gt, pred)
        errors[action] = e
        rows[action] = {f't_{ms}ms': round(float(e[i]), 2) for i, ms in zip(ITEMS, ITEM_MS)}
        rows[action]['mean_280_frames_mm'] = round(float(e.mean()), 3)
        rows[action]['last_frame_mm'] = round(float(e[-1]), 2)
    avg = np.mean([errors[a] for a in ACTIONS], axis=0)
    rows['average'] = {f't_{ms}ms': round(float(avg[i]), 2) for i, ms in zip(ITEMS, ITEM_MS)}
    rows['average']['mean_280_frames_mm'] = round(float(avg.mean()), 3)
    rows['average']['last_frame_mm'] = round(float(avg[-1]), 2)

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
    except Exception as exc:
        print('NDMS skipped:', exc)
        ndms = {}

    payload = {
        'units': 'mm',
        'sequence_selection': 'mean over 8 sampled S5 sequences per action',
        'sequence_index_visualized': SEQ_INDEX,
        'data_fps': DATA_FPS,
        'evaluation_frame_indices': ITEMS.tolist(),
        'evaluation_times_ms': ITEM_MS,
        'results': rows,
    }
    if ndms:
        payload['ndms'] = {
            'higher_is_better': True,
            'motion_word_frames': NDMS_KERNEL,
            'evaluation_times_ms': NDMS_MS,
            'results': {
                name: {f't_{ms}ms': round(float(ndms[name][i]), 3)
                       for i, ms in zip(NDMS_ITEMS, NDMS_MS)}
                for name in ACTIONS + ['average']
            },
        }
    with open(join(OUT_DIR, 'metrics.json'), 'w') as f:
        json.dump(payload, f, indent=2)

    make_error_plot(errors, join(OUT_DIR, 'error_curves.png'))
    for action in ACTIONS:
        gt, pred = data[action]
        make_action_keyframes(action, gt, pred, join(OUT_DIR, f'{action}_keyframes.png'))

    video_path = join(OUT_DIR, 'long_term_visualization_1min.mp4')
    print('rendering 1-minute video...', flush=True)
    make_video(data, video_path)
    make_preview_gif(video_path, join(OUT_DIR, 'preview.gif'))
    for ai, action in enumerate(ACTIONS):
        make_action_gif(video_path, ai, join(OUT_DIR, f'{action}.gif'))


if __name__ == '__main__':
    main()
