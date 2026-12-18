import * as ort from '../vendor/ort/ort.wasm.min.mjs'
import {
  N_CLASSES,
  N_INPUT_FRAMES,
  N_INTENTION_FRAMES,
  N_LABEL_FRAMES,
  N_PREDICTED_FRAMES,
  NOISE_DIM,
  POSE_DIM,
} from './constants.js'

let predictor = null
let labeler = null
let queue = Promise.resolve()

function post(message, transfer) {
  if (transfer && transfer.length > 0) {
    self.postMessage(message, transfer)
  } else {
    self.postMessage(message)
  }
}

function progress(file, phase, loaded, total) {
  post({ type: 'progress', file, phase, loaded, total })
}

async function fetchModel(url, file) {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`Failed to load ${url}: HTTP ${response.status}`)
  const total = Number(response.headers.get('content-length') || 0)
  if (!response.body) {
    const buffer = await response.arrayBuffer()
    progress(file, 'download', buffer.byteLength, buffer.byteLength)
    return new Uint8Array(buffer)
  }
  const reader = response.body.getReader()
  const chunks = []
  let loaded = 0
  let lastPost = 0
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    if (!value) continue
    chunks.push(value)
    loaded += value.byteLength
    const now = performance.now()
    if (now - lastPost > 80 || (total > 0 && loaded >= total)) {
      lastPost = now
      progress(file, 'download', loaded, total)
    }
  }
  progress(file, 'download', loaded, total || loaded)
  const out = new Uint8Array(loaded)
  let offset = 0
  for (const chunk of chunks) {
    out.set(chunk, offset)
    offset += chunk.byteLength
  }
  return out
}

async function loadSession(url, file) {
  const bytes = await fetchModel(url, file)
  progress(file, 'compile', bytes.byteLength, bytes.byteLength)
  return ort.InferenceSession.create(bytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  })
}

async function handleInit(message) {
  const start = performance.now()
  ort.env.wasm.wasmPaths = message.wasmPaths
  ort.env.wasm.numThreads = 1
  ort.env.wasm.proxy = false
  ort.env.logLevel = 'error'

  const [labelerSession, predictorSession] = await Promise.all([
    loadSession(message.labelerUrl, 'labeler'),
    loadSession(message.predictorUrl, 'predictor'),
  ])
  labeler = labelerSession
  predictor = predictorSession
  const version = ort.env.versions?.web ?? 'unknown'
  post({ type: 'ready', ortVersion: version, loadMs: performance.now() - start })
}

async function handleAutoLabels(message) {
  if (!labeler) throw new Error('Label forecaster is not loaded')
  if (message.intention.length !== N_INTENTION_FRAMES * POSE_DIM) {
    throw new Error(`Expected ${N_INTENTION_FRAMES * POSE_DIM} intention values`)
  }
  const feeds = {
    intention_poses: new ort.Tensor('float32', message.intention, [1, N_INTENTION_FRAMES, POSE_DIM]),
  }
  const start = performance.now()
  const output = await labeler.run(feeds)
  const ms = performance.now() - start
  const tensor = output.labels
  if (!tensor || tensor.dims.length !== 3 || tensor.dims[1] !== N_LABEL_FRAMES || tensor.dims[2] !== N_CLASSES) {
    throw new Error('Unexpected label forecaster output shape')
  }
  const data = tensor.data
  const labels = new Uint8Array(N_LABEL_FRAMES)
  for (let t = 0; t < N_LABEL_FRAMES; t++) {
    let best = 0
    let bestValue = data[t * N_CLASSES]
    for (let c = 1; c < N_CLASSES; c++) {
      const value = data[t * N_CLASSES + c]
      if (value > bestValue) {
        bestValue = value
        best = c
      }
    }
    labels[t] = best
  }
  post({ type: 'labelsResult', requestId: message.requestId, labels, ms }, [labels.buffer])
}

async function handleForecast(message) {
  if (!predictor) throw new Error('Pose predictor is not loaded')
  if (message.inputPoses.length !== N_INPUT_FRAMES * POSE_DIM) {
    throw new Error(`Expected ${N_INPUT_FRAMES * POSE_DIM} input pose values`)
  }
  if (message.labels.length !== N_LABEL_FRAMES * N_CLASSES) {
    throw new Error(`Expected ${N_LABEL_FRAMES * N_CLASSES} label values`)
  }
  if (message.noise.length !== NOISE_DIM) {
    throw new Error(`Expected ${NOISE_DIM} noise values`)
  }
  const feeds = {
    input_poses: new ort.Tensor('float32', message.inputPoses, [1, N_INPUT_FRAMES, POSE_DIM]),
    labels: new ort.Tensor('float32', message.labels, [1, N_LABEL_FRAMES, N_CLASSES]),
    noise: new ort.Tensor('float32', message.noise, [1, NOISE_DIM]),
  }
  const start = performance.now()
  const output = await predictor.run(feeds)
  const ms = performance.now() - start
  const tensor = output.prediction
  if (!tensor || tensor.dims.length !== 3 || tensor.dims[1] !== N_PREDICTED_FRAMES || tensor.dims[2] !== POSE_DIM) {
    throw new Error('Unexpected predictor output shape')
  }
  const prediction = new Float32Array(tensor.data)
  post({ type: 'forecastResult', requestId: message.requestId, prediction, ms }, [prediction.buffer])
}

async function handle(message) {
  try {
    if (message.type === 'init') {
      await handleInit(message)
    } else if (message.type === 'autolabels') {
      await handleAutoLabels(message)
    } else if (message.type === 'forecast') {
      await handleForecast(message)
    }
  } catch (error) {
    const messageText = error instanceof Error ? error.message : String(error)
    const requestId = 'requestId' in message ? message.requestId : undefined
    post({ type: 'error', message: messageText, requestId, fatal: message.type === 'init' })
  }
}

self.addEventListener('message', (event) => {
  const data = event.data
  queue = queue.then(() => handle(data)).catch(() => undefined)
})
