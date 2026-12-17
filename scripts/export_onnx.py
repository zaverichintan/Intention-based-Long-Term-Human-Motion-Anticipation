"""Export the pretrained Intention-based Long-Term Human Motion Anticipation
models to ONNX and validate them against PyTorch.

Exports (to onnx_models/):
  - pose_encoder.onnx           pose encoder GRU (one frame step)
  - pose_decoder.onnx           pose decoder GRU (one frame step)
  - pose_discriminator.onnx     pose discriminator (training / evaluation)
  - label_forecaster.onnx       intention / label forecasting RNN
  - long_term_predictor.onnx    long-term pose prediction given labels
  - long_term_anticipation.onnx end-to-end: intention frames -> 280-frame prediction

Run from the repository root:
    python scripts/export_onnx.py                  # export all, then validate
    python scripts/export_onnx.py --validate-only  # validate existing files only
"""
import argparse
import os
import sys
from os.path import abspath, dirname, isfile, join

ROOT = abspath(join(dirname(abspath(__file__)), '..'))
sys.path.insert(0, ROOT)

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from fcgan.models.forecast_rnn import ForecastRNN
from ourgan.config import config
from ourgan.trainer.ourgan import Ourgan_trainer

EPOCH = int(config.epoch_to_visualize)
OUT_DIR = join(ROOT, 'onnx_models')
WALKING_GT = join(ROOT, 'output/files/H36M/3D/clustered/h1024/n_in10/n_out20/99/walking_gt.npy')

N_IN = config.n_in              # 10 frames
N_OUT = config.n_out            # 20 frames
N_STEPS = config.long_term_auto_regress_vis  # 13 autoregressive steps -> 280 frames
FORECAST = config.forecast      # 10 frames
NOISE_DIM = config.noise_dim    # 32
DATA_DIM = config.data_dim      # 96
LABEL_DIM = config.label_dim    # 8
HIDDEN = config.hidden_units    # 1024
WARMUP = config.warmup_frames   # 3
N_LABELS = N_IN + N_OUT * (N_STEPS + 1) + FORECAST  # 300
N_LABEL_FRAMES = 150            # at 12.5 Hz, doubled to 300 frames


class EncoderStep(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, pose, h):
        return self.encoder(pose, h)


class DecoderStep(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, pose, labels, h):
        return self.decoder(pose, labels, h)


class DiscriminatorWrapper(nn.Module):
    def __init__(self, discriminator):
        super().__init__()
        self.discriminator = discriminator

    def forward(self, poses):
        return self.discriminator(poses)


class LabelForecasterWrapper(nn.Module):
    """Runs the label forecaster and returns logits, probabilities, and the
    doubled one-hot label sequence used by the pose predictor ([B, 300, 8])."""

    def __init__(self, rnn, n_out=N_LABEL_FRAMES):
        super().__init__()
        self.rnn = rnn
        self.n_out = n_out

    def forward(self, poses):
        # poses: [B, 25, 96] (every 2nd frame of the first 50 frames)
        batch_size = poses.shape[0]
        _, h = self.rnn.encoder(poses)
        fcinput = poses.new_zeros((batch_size, self.n_out, 1))
        out, _ = self.rnn.decoder(fcinput, h)
        logits = self.rnn.decode_label(out)  # [B, 150, 8]
        probs = torch.softmax(logits, dim=2)
        idx = torch.argmax(probs, dim=2)  # [B, 150]
        onehot = torch.nn.functional.one_hot(idx, num_classes=LABEL_DIM).float()
        labels = torch.stack([onehot, onehot], dim=2).reshape(batch_size, self.n_out * 2, LABEL_DIM)
        return logits, probs, labels


class LongTermPosePredictor(nn.Module):
    """Long-term auto-regressive pose prediction, matching Ourgan_trainer.predict
    as called from visualize/vis_ourgan.py."""

    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def _predict_step(self, x, labels, noise):
        # x: [B, 10, 96], labels: [B, 30, 8], noise: [B, 32]
        batch_size = x.shape[0]
        hidden = x.new_zeros((1, batch_size, HIDDEN))
        for frame in range(N_IN):
            _, hidden = self.encoder(x[:, frame, :].unsqueeze(1), hidden)
        hidden = torch.cat((hidden, noise.unsqueeze(0)), dim=2)

        for frame in range(N_IN - WARMUP, N_IN - 1):
            pose = x[:, frame, :].unsqueeze(1)
            _, hidden = self.decoder(pose, labels[:, frame:frame + FORECAST, :], hidden)

        pose = x[:, -1, :].unsqueeze(1)
        steps = []
        for frame in range(N_OUT):
            prediction, hidden = self.decoder(pose, labels[:, frame:frame + FORECAST, :], hidden)
            pose = prediction
            steps.append(pose.squeeze(1))
        return torch.stack(steps, dim=1)  # [B, 20, 96]

    def forward(self, x, labels, noise):
        # x: [B, 10, 96], labels: [B, 300, 8], noise: [B, 32]
        outputs = []
        y_prev = self._predict_step(x, labels[:, N_IN:N_IN + N_OUT + FORECAST, :], noise)
        outputs.append(y_prev)
        for i in range(N_STEPS):
            start = N_OUT * i
            start_forecast = (N_OUT - N_IN) * (2 * i + 1)
            end = start_forecast + N_IN
            y_cur = self._predict_step(y_prev[:, N_OUT - N_IN:, :], labels[:, start:end + FORECAST, :], noise)
            outputs.append(y_cur)
            y_prev = y_cur
        return torch.cat(outputs, dim=1)  # [B, 280, 96]


class LongTermAnticipation(nn.Module):
    """End-to-end: intention frames -> label forecast -> long-term poses."""

    def __init__(self, label_forecaster, pose_predictor):
        super().__init__()
        self.label_forecaster = label_forecaster
        self.pose_predictor = pose_predictor

    def forward(self, input_poses, intention_poses, noise):
        # input_poses: [B, 10, 96] input motion
        # intention_poses: [B, 25, 96] first 50 frames sampled every 2nd frame
        # noise: [B, 32]
        _, _, labels = self.label_forecaster(intention_poses)
        prediction = self.pose_predictor(input_poses, labels, noise)
        return prediction, labels


def set_value_shape(proto, name, dims):
    """Set a graph input/output shape; strings are dynamic dimension names."""
    for value in list(proto.graph.input) + list(proto.graph.output):
        if value.name == name:
            shape = value.type.tensor_type.shape
            del shape.dim[:]
            for dim in dims:
                new_dim = shape.dim.add()
                if isinstance(dim, int):
                    new_dim.dim_value = dim
                else:
                    new_dim.dim_param = dim
            return
    raise KeyError(f'Unknown graph tensor: {name}')


def export(model, args, path, input_names, output_names, dynamic_axes, doc, output_shapes):
    model.eval()
    torch.onnx.export(
        model,
        args,
        path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=14,
        do_constant_folding=True,
    )
    proto = onnx.load(path)
    proto.doc_string = doc
    proto.producer_name = 'intention-long-term-motion-anticipation'
    for name, dims in zip(output_names, output_shapes):
        set_value_shape(proto, name, dims)
    onnx.checker.check_model(proto)
    onnx.save(proto, path)
    print('exported', os.path.relpath(path, ROOT))


def build_models():
    print('loading pose models...')
    trainer = Ourgan_trainer(
        n_in=config.n_in, n_out=config.n_out,
        hidden_units=config.hidden_units, device=torch.device('cpu'), label_dim=config.label_dim,
        stacks=config.stacks, txt=config.experiment_name, model_seed=config.model_seed,
        force_new_training=False, dim=config.data_dim)
    E, D, Disc = trainer.models
    E.load_weights_for_epoch(EPOCH)
    D.load_weights_for_epoch(EPOCH)
    Disc.load_weights_for_epoch(EPOCH)
    E.eval(); D.eval(); Disc.eval()

    print('loading label forecaster...')
    rnn = ForecastRNN(
        hidden_units=12, dim=DATA_DIM, label_dim=LABEL_DIM, txt='_cluster',
        stacks=3, n_in=25, n_out=50, model_seed=0, force_new_training=False)
    rnn.load_specific_weights(join(ROOT, 'data/models/rnnweights_cluster.h5'))
    rnn.eval()

    encoder = EncoderStep(E).eval()
    decoder = DecoderStep(D).eval()
    discriminator = DiscriminatorWrapper(Disc).eval()
    labeler = LabelForecasterWrapper(rnn).eval()
    predictor = LongTermPosePredictor(E, D).eval()
    pipeline = LongTermAnticipation(labeler, predictor).eval()
    return encoder, decoder, discriminator, labeler, predictor, pipeline


def export_all(models):
    encoder, decoder, discriminator, labeler, predictor, pipeline = models
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(0)

    B = 2
    dummy_pose = torch.randn(B, 1, DATA_DIM)
    dummy_h_enc = torch.zeros(1, B, HIDDEN)
    dummy_labels = torch.rand(B, FORECAST, LABEL_DIM)
    dummy_h_dec = torch.zeros(1, B, HIDDEN + NOISE_DIM)
    dummy_poses = torch.randn(B, N_OUT, DATA_DIM)
    dummy_x = torch.randn(B, N_IN, DATA_DIM)
    dummy_full_labels = torch.zeros(B, N_LABELS, LABEL_DIM)
    dummy_noise = torch.randn(B, NOISE_DIM)
    dummy_intention = torch.randn(B, 25, DATA_DIM)

    export(encoder, (dummy_pose, dummy_h_enc), join(OUT_DIR, 'pose_encoder.onnx'),
           ['pose', 'hidden'], ['pose_out', 'hidden_out'],
           {'pose': {0: 'batch'}, 'hidden': {1: 'batch'},
            'pose_out': {0: 'batch'}, 'hidden_out': {1: 'batch'}},
           'Pose encoder step: pose [B,1,96], hidden [1,B,1024] -> pose_out [B,1,96], hidden_out [1,B,1024]',
           [('batch', 1, DATA_DIM), (1, 'batch', HIDDEN)])

    export(decoder, (dummy_pose, dummy_labels, dummy_h_dec), join(OUT_DIR, 'pose_decoder.onnx'),
           ['pose', 'labels', 'hidden'], ['pose_out', 'hidden_out'],
           {'pose': {0: 'batch'}, 'labels': {0: 'batch'}, 'hidden': {1: 'batch'},
            'pose_out': {0: 'batch'}, 'hidden_out': {1: 'batch'}},
           'Pose decoder step: pose [B,1,96], labels [B,10,8], hidden [1,B,1056] -> pose_out [B,1,96], hidden_out [1,B,1056]',
           [('batch', 1, DATA_DIM), (1, 'batch', HIDDEN + NOISE_DIM)])

    export(discriminator, (dummy_poses,), join(OUT_DIR, 'pose_discriminator.onnx'),
           ['poses'], ['score'],
           {'poses': {0: 'batch'}, 'score': {0: 'batch'}},
           'Pose discriminator: poses [B,20,96] -> score [B,1]',
           [('batch', 1)])

    export(labeler, (dummy_intention,), join(OUT_DIR, 'label_forecaster.onnx'),
           ['intention_poses'], ['logits', 'probs', 'labels'],
           {'intention_poses': {0: 'batch'}, 'logits': {0: 'batch'},
            'probs': {0: 'batch'}, 'labels': {0: 'batch'}},
           'Label forecaster: intention_poses [B,25,96] -> logits [B,150,8], probs [B,150,8], doubled one-hot labels [B,300,8]',
           [('batch', N_LABEL_FRAMES, LABEL_DIM), ('batch', N_LABEL_FRAMES, LABEL_DIM), ('batch', N_LABELS, LABEL_DIM)])

    export(predictor, (dummy_x, dummy_full_labels, dummy_noise), join(OUT_DIR, 'long_term_predictor.onnx'),
           ['input_poses', 'labels', 'noise'], ['prediction'],
           {'input_poses': {0: 'batch'}, 'labels': {0: 'batch'},
            'noise': {0: 'batch'}, 'prediction': {0: 'batch'}},
           'Long-term pose prediction: input_poses [B,10,96], labels [B,300,8], noise [B,32] -> prediction [B,280,96]',
           [('batch', N_OUT * (N_STEPS + 1), DATA_DIM)])

    export(pipeline, (dummy_x, dummy_intention, dummy_noise), join(OUT_DIR, 'long_term_anticipation.onnx'),
           ['input_poses', 'intention_poses', 'noise'], ['prediction', 'labels'],
           {'input_poses': {0: 'batch'}, 'intention_poses': {0: 'batch'},
            'noise': {0: 'batch'}, 'prediction': {0: 'batch'}, 'labels': {0: 'batch'}},
           'End-to-end long-term anticipation: input_poses [B,10,96], intention_poses [B,25,96], noise [B,32] -> prediction [B,280,96], labels [B,300,8]',
           [('batch', N_OUT * (N_STEPS + 1), DATA_DIM), ('batch', N_LABELS, LABEL_DIM)])


def validate(models):
    encoder, decoder, discriminator, labeler, predictor, pipeline = models
    print('validating with onnxruntime...')

    def run(name, feeds):
        sess = ort.InferenceSession(join(OUT_DIR, name), providers=['CPUExecutionProvider'])
        return sess.run(None, feeds)

    def diff(a, b):
        return float(np.abs(a - b).max())

    B = 3
    rng = np.random.RandomState(1)
    torch.manual_seed(1)
    x = torch.randn(B, N_IN, DATA_DIM)
    intention = torch.randn(B, 25, DATA_DIM)
    noise = torch.randn(B, NOISE_DIM)
    enc_pose = x[:, 0:1, :]
    enc_hidden = torch.zeros(1, B, HIDDEN)
    dec_labels = torch.from_numpy(rng.rand(B, FORECAST, LABEL_DIM).astype(np.float32))
    dec_hidden = torch.zeros(1, B, HIDDEN + NOISE_DIM)
    disc_poses = torch.randn(B, N_OUT, DATA_DIM)

    with torch.no_grad():
        torch_labels = labeler(intention)
        torch_pred = predictor(x, torch_labels[2], noise)
        torch_end2end = pipeline(x, intention, noise)
        torch_enc = encoder(enc_pose, enc_hidden)
        torch_dec = decoder(enc_pose, dec_labels, dec_hidden)
        torch_disc = discriminator(disc_poses)

    ort_labels = run('label_forecaster.onnx', {'intention_poses': intention.numpy()})
    print('  label logits max diff:', diff(ort_labels[0], torch_labels[0].numpy()))
    print('  label probs max diff:', diff(ort_labels[1], torch_labels[1].numpy()))
    print('  labels equal:', bool(np.array_equal(ort_labels[2], torch_labels[2].numpy())))

    ort_pred = run('long_term_predictor.onnx', {
        'input_poses': x.numpy(), 'labels': torch_labels[2].numpy(), 'noise': noise.numpy()})[0]
    print('  predictor (random input, 280-step rollout) max diff:', diff(ort_pred, torch_pred.numpy()))

    ort_e2e = run('long_term_anticipation.onnx', {
        'input_poses': x.numpy(), 'intention_poses': intention.numpy(), 'noise': noise.numpy()})
    print('  end-to-end (random input, 280-step rollout) pred max diff:',
          diff(ort_e2e[0], torch_end2end[0].numpy()))
    print('  end-to-end labels equal:', bool(np.array_equal(ort_e2e[1], torch_end2end[1].numpy())))

    ort_enc = run('pose_encoder.onnx', {'pose': enc_pose.numpy(), 'hidden': enc_hidden.numpy()})
    print('  encoder pose_out max diff:', diff(ort_enc[0], torch_enc[0].numpy()))
    print('  encoder hidden_out max diff:', diff(ort_enc[1], torch_enc[1].numpy()))

    ort_dec = run('pose_decoder.onnx', {'pose': enc_pose.numpy(), 'labels': dec_labels.numpy(),
                                        'hidden': dec_hidden.numpy()})
    print('  decoder pose_out max diff:', diff(ort_dec[0], torch_dec[0].numpy()))
    print('  decoder hidden_out max diff:', diff(ort_dec[1], torch_dec[1].numpy()))

    ort_disc = run('pose_discriminator.onnx', {'poses': disc_poses.numpy()})
    print('  discriminator max diff:', diff(ort_disc[0], torch_disc.numpy()))

    # Full rollouts amplify tiny float differences over 13 autoregressive steps.
    # Check the predictors on real walking inputs from the bundled output arrays.
    if isfile(WALKING_GT):
        gt = np.load(WALKING_GT).astype(np.float32)
        assert gt.ndim == 3 and gt.shape[1] >= 50 and gt.shape[2] == DATA_DIM, gt.shape
        count = min(gt.shape[0], 8)
        real_x = torch.from_numpy(np.ascontiguousarray(gt[:count, :N_IN, :]))
        real_intention = torch.from_numpy(np.ascontiguousarray(gt[:count, :50:2, :]))
        real_noise = torch.zeros(count, NOISE_DIM)
        with torch.no_grad():
            real_torch_pred, real_torch_labels = pipeline(real_x, real_intention, real_noise)
        real_ort_pred, real_ort_labels = run('long_term_anticipation.onnx', {
            'input_poses': real_x.numpy(),
            'intention_poses': real_intention.numpy(),
            'noise': real_noise.numpy()})
        d = np.abs(real_ort_pred - real_torch_pred.numpy())
        print(f'  real walking data ({count} sequences): prediction mean abs diff {d.mean():.3g}, '
              f'max {d.max():.3g}, labels equal {bool(np.array_equal(real_ort_labels, real_torch_labels.numpy()))}')
    else:
        print('  real-data check skipped (missing', os.path.relpath(WALKING_GT, ROOT) + ')')
    print('done.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--validate-only', action='store_true',
                    help='validate existing onnx_models/ without re-exporting')
    args = ap.parse_args()
    models = build_models()
    if not args.validate_only:
        export_all(models)
    validate(models)


if __name__ == '__main__':
    main()
