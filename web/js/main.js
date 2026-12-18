import {
  CLUSTER_INFO,
  FPS,
  LABEL_COLORS,
  N_CLASSES,
  N_INPUT_FRAMES,
  N_INTENTION_FRAMES,
  N_LABEL_FRAMES,
  N_PREDICTED_FRAMES,
  NOISE_DIM,
  POSE_DIM,
} from './constants.js'
import { TimelineEditor } from './timeline.js'
import { MotionViewer } from './viewer.js'

function byId(id) {
  const element = document.getElementById(id)
  if (!element) throw new Error(`Missing element #${id}`)
  return element
}

const actionSelect = byId('action-select')
const sequenceSelect = byId('sequence-select')
const paletteEl = byId('palette')
const autoLabelsBtn = byId('auto-labels-btn')
const fillBtn = byId('fill-btn')
const noiseSeedInput = byId('noise-seed')
const autoRunInput = byId('auto-run')
const forecastBtn = byId('forecast-btn')
const statusText = byId('status-text')
const modelPill = byId('model-pill')
const modelPillText = byId('model-pill-text')
const viewerEl = byId('viewer')
const viewerKindText = byId('viewer-kind-text')
const viewerDot = byId('viewer-dot')
const viewerFrame = byId('viewer-frame')
const loadingOverlay = byId('loading-overlay')
const loadingTitle = byId('loading-title')
const loadingDetail = byId('loading-detail')
const loadingBar = byId('loading-bar')
const playBtn = byId('play-btn')
const frameSlider = byId('frame-slider')
const frameReadout = byId('frame-readout')
const speedSelect = byId('speed-select')
const loopCheck = byId('loop-check')
const timelineCanvas = byId('timeline-canvas')
const timelineHover = byId('timeline-hover')

const viewer = new MotionViewer(viewerEl)

let samples = null
let currentActionIndex = 0
let currentSequenceIndex = 0
let selectedLabel = 4
let modelReady = false
let worker = null
let nextRequestId = 1
const pending = new Map()
const progressState = new Map()

let sequenceData = null
let sequenceFrameCount = 0
let sequenceKind = 'input'
let frameIndex = 0
let playing = false
let playbackSpeed = 1
let loopPlayback = true
let lastTimestamp = 0
let frameAccumulator = 0

let autoLabelsInFlight = false
let autoLabelsRequested = 0
let autoLabelsShouldForecast = false
let forecastInFlight = false
let forecastRequested = 0
let forecastTimer = null
let pendingTimelineChange = false

const paletteButtons = []

const timeline = new TimelineEditor(timelineCanvas, {
  onCommit: () => {
    pendingTimelineChange = true
    scheduleForecast(260)
  },
  onHover: (frame) => updateTimelineHover(frame),
})
timeline.setPaintLabel(selectedLabel)

function messageOf(error) {
  return error instanceof Error ? error.message : String(error)
}

function setStatus(text, kind = 'idle') {
  statusText.textContent = text
  statusText.className = `status ${kind}`
}

function formatMB(bytes) {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function getCurrentSample() {
  if (!samples) return null
  const action = samples.actions[currentActionIndex]
  if (!action) return null
  return action.sequences[currentSequenceIndex] ?? null
}

function buildIntention(sample) {
  const intention = new Float32Array(N_INTENTION_FRAMES * POSE_DIM)
  for (let i = 0; i < N_INTENTION_FRAMES; i++) {
    const sourceFrame = i * 2
    for (let d = 0; d < POSE_DIM; d++) {
      intention[i * POSE_DIM + d] = sample.poses[sourceFrame * POSE_DIM + d]
    }
  }
  return intention
}

function buildInputPoses(sample) {
  const input = new Float32Array(N_INPUT_FRAMES * POSE_DIM)
  for (let i = 0; i < input.length; i++) input[i] = sample.poses[i]
  return input
}

function buildOneHot(labels) {
  const onehot = new Float32Array(N_LABEL_FRAMES * N_CLASSES)
  for (let t = 0; t < N_LABEL_FRAMES; t++) {
    const label = Math.max(0, Math.min(N_CLASSES - 1, labels[t]))
    onehot[t * N_CLASSES + label] = 1
  }
  return onehot
}

function mulberry32(seed) {
  let a = seed | 0
  return () => {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function seededNoise(seed, count) {
  const rng = mulberry32(seed >>> 0)
  const out = new Float32Array(count)
  for (let i = 0; i < count; i += 2) {
    let u = 0
    while (u === 0) u = rng()
    const v = rng()
    const magnitude = Math.sqrt(-2 * Math.log(u))
    out[i] = magnitude * Math.cos(2 * Math.PI * v)
    if (i + 1 < count) out[i + 1] = magnitude * Math.sin(2 * Math.PI * v)
  }
  return out
}

function parseNoiseSeed() {
  const raw = Number(noiseSeedInput.value)
  if (!Number.isFinite(raw)) return 0
  return Math.max(0, Math.min(4294967295, Math.floor(raw)))
}

function updateTimelineHover(frame) {
  if (frame === null) {
    timelineHover.textContent = 'Hover or drag to paint'
    return
  }
  const labels = timeline.getLabels()
  const cluster = labels[frame]
  timelineHover.textContent = `Frame ${frame} · ${(frame / FPS).toFixed(2)} s · Cluster ${cluster} · ${CLUSTER_INFO[cluster].name}`
}

function updatePaletteSelection() {
  for (let i = 0; i < paletteButtons.length; i++) {
    const selected = i === selectedLabel
    paletteButtons[i].classList.toggle('selected', selected)
    paletteButtons[i].setAttribute('aria-pressed', selected ? 'true' : 'false')
  }
}

function selectLabel(label) {
  selectedLabel = Math.max(0, Math.min(N_CLASSES - 1, label))
  timeline.setPaintLabel(selectedLabel)
  updatePaletteSelection()
}

function buildPalette() {
  paletteEl.innerHTML = ''
  paletteButtons.length = 0
  for (let i = 0; i < N_CLASSES; i++) {
    const info = CLUSTER_INFO[i]
    const button = document.createElement('button')
    button.type = 'button'
    button.className = 'swatch'
    button.title = `Cluster ${i} — ${info.name}\n${info.evidence}\nRough hint from Human3.6M S5 labels; lower-body motion only. (key ${i + 1})`
    button.setAttribute('aria-label', `Select motion cluster ${i}: ${info.name}`)
    button.setAttribute('aria-pressed', i === selectedLabel ? 'true' : 'false')

    const dot = document.createElement('span')
    dot.className = 'dot'
    dot.style.background = LABEL_COLORS[i]

    const text = document.createElement('span')
    text.className = 'swatch-text'
    const title = document.createElement('span')
    title.className = 'swatch-title'
    title.textContent = `Cluster ${i}`
    const subtitle = document.createElement('span')
    subtitle.className = 'swatch-sub'
    subtitle.textContent = info.name
    text.append(title, subtitle)

    button.append(dot, text)
    button.addEventListener('click', () => selectLabel(i))
    paletteEl.appendChild(button)
    paletteButtons.push(button)
  }
  updatePaletteSelection()
}

function scheduleForecast(delay = 260) {
  if (!modelReady) return
  if (!autoRunInput.checked) {
    setStatus('Timeline changed — press Run forecast', 'idle')
    return
  }
  if (forecastTimer !== null) {
    window.clearTimeout(forecastTimer)
  }
  setStatus('Timeline changed — updating prediction…', 'loading')
  forecastTimer = window.setTimeout(() => {
    forecastTimer = null
    void runForecast()
  }, delay)
}

function requestAutoLabelsWorker(intention) {
  if (!worker) return Promise.reject(new Error('Inference worker is not ready'))
  const requestId = nextRequestId++
  return new Promise((resolve, reject) => {
    pending.set(requestId, { resolveLabels: resolve, reject })
    worker.postMessage({ type: 'autolabels', requestId, intention })
  })
}

function requestForecastWorker(inputPoses, labels, noise) {
  if (!worker) return Promise.reject(new Error('Inference worker is not ready'))
  const requestId = nextRequestId++
  return new Promise((resolve, reject) => {
    pending.set(requestId, { resolveForecast: resolve, reject })
    worker.postMessage({ type: 'forecast', requestId, inputPoses, labels, noise })
  })
}

async function runAutoLabels(forecastAfter) {
  if (!modelReady) return
  autoLabelsShouldForecast = forecastAfter
  autoLabelsRequested++
  if (autoLabelsInFlight) return
  autoLabelsInFlight = true
  autoLabelsBtn.disabled = true
  try {
    while (true) {
      const want = autoLabelsRequested
      const sample = getCurrentSample()
      if (!sample) break
      const intention = buildIntention(sample)
      setStatus('Forecasting action labels from input motion…', 'loading')
      let response
      try {
        response = await requestAutoLabelsWorker(intention)
      } catch (error) {
        if (want === autoLabelsRequested) {
          setStatus(`Label forecaster error: ${messageOf(error)}`, 'error')
          autoLabelsShouldForecast = false
          break
        }
        continue
      }
      if (want !== autoLabelsRequested) continue
      timeline.setLabels(response.labels)
      pendingTimelineChange = true
      const shouldForecast = autoLabelsShouldForecast
      autoLabelsShouldForecast = false
      if (shouldForecast) {
        void runForecast()
      } else {
        setStatus(`Labels updated · ${response.ms.toFixed(0)} ms. Press Run forecast when ready.`, 'ready')
      }
      break
    }
  } finally {
    autoLabelsInFlight = false
    autoLabelsBtn.disabled = !modelReady
  }
}

async function runForecast() {
  forecastRequested++
  if (!modelReady || !getCurrentSample()) return
  if (forecastInFlight) return
  forecastInFlight = true
  forecastBtn.disabled = true
  forecastBtn.textContent = 'Running…'
  if (forecastTimer !== null) {
    window.clearTimeout(forecastTimer)
    forecastTimer = null
  }
  try {
    while (true) {
      const want = forecastRequested
      const sample = getCurrentSample()
      if (!sample) break
      const inputPoses = buildInputPoses(sample)
      const labels = buildOneHot(timeline.getLabels())
      const seed = parseNoiseSeed()
      const noise = seed === 0 ? new Float32Array(NOISE_DIM) : seededNoise(seed, NOISE_DIM)
      setStatus('Running the 280-frame rollout in your browser…', 'loading')
      let response
      try {
        response = await requestForecastWorker(inputPoses, labels, noise)
      } catch (error) {
        if (want === forecastRequested) {
          setStatus(`Forecast error: ${messageOf(error)}`, 'error')
          break
        }
        continue
      }
      if (want !== forecastRequested) continue
      setSequence(response.prediction, N_PREDICTED_FRAMES, 'prediction')
      pendingTimelineChange = false
      setStatus(`Prediction ready · ${response.ms.toFixed(0)} ms in your browser · 280 frames`, 'ready')
      setPlaying(true)
      break
    }
  } finally {
    forecastInFlight = false
    forecastBtn.disabled = !modelReady
    forecastBtn.textContent = 'Run forecast'
  }
}

function setSequence(data, frameCount, kind) {
  sequenceData = data
  sequenceFrameCount = frameCount
  sequenceKind = kind
  frameIndex = 0
  frameAccumulator = 0
  lastTimestamp = 0
  viewer.setPoseData(data)
  frameSlider.min = '0'
  frameSlider.max = String(Math.max(0, frameCount - 1))
  frameSlider.value = '0'
  frameSlider.disabled = false
  playBtn.disabled = false
  viewerKindText.textContent = kind === 'prediction' ? 'Prediction · 280 frames' : 'Input preview · 10 frames'
  viewerDot.className = `dot ${kind}`
  updateFrame(0)
}

function updateFrame(index) {
  if (!sequenceData || sequenceFrameCount <= 0) return
  const wrapped = ((Math.trunc(index) % sequenceFrameCount) + sequenceFrameCount) % sequenceFrameCount
  frameIndex = wrapped
  viewer.setFrame(frameIndex)
  frameSlider.value = String(frameIndex)
  const time = (frameIndex / FPS).toFixed(2)
  const text = `Frame ${frameIndex + 1} / ${sequenceFrameCount} · ${time} s`
  frameReadout.textContent = text
  viewerFrame.textContent = text
  const playhead = sequenceKind === 'prediction' ? N_INPUT_FRAMES + frameIndex : frameIndex
  timeline.setPlayhead(playhead)
}

function setPlaying(value) {
  if (value && !sequenceData) return
  playing = value
  lastTimestamp = 0
  frameAccumulator = 0
  playBtn.textContent = playing ? '❚❚ Pause' : '▶ Play'
  playBtn.setAttribute('aria-pressed', playing ? 'true' : 'false')
}

function playbackTick(timestamp) {
  if (playing && sequenceData) {
    if (lastTimestamp === 0) lastTimestamp = timestamp
    const dt = Math.min(0.1, (timestamp - lastTimestamp) / 1000)
    lastTimestamp = timestamp
    frameAccumulator += dt * FPS * playbackSpeed
    if (frameAccumulator >= 1) {
      const step = Math.floor(frameAccumulator)
      frameAccumulator -= step
      let next = frameIndex + step
      if (next >= sequenceFrameCount) {
        if (loopPlayback) {
          next = next % sequenceFrameCount
        } else {
          next = sequenceFrameCount - 1
          setPlaying(false)
        }
      }
      updateFrame(next)
    }
  } else {
    lastTimestamp = 0
  }
  requestAnimationFrame(playbackTick)
}

function populateSequences() {
  if (!samples) return
  const action = samples.actions[currentActionIndex]
  sequenceSelect.innerHTML = ''
  if (!action) return
  for (let i = 0; i < action.sequences.length; i++) {
    const option = document.createElement('option')
    option.value = String(i)
    option.textContent = `Sequence ${i + 1}`
    sequenceSelect.appendChild(option)
  }
  currentSequenceIndex = 0
  sequenceSelect.value = '0'
}

function previewCurrentSample() {
  const sample = getCurrentSample()
  if (!sample) return
  setPlaying(false)
  setSequence(buildInputPoses(sample), N_INPUT_FRAMES, 'input')
}

function onSampleChanged() {
  previewCurrentSample()
  pendingTimelineChange = true
  if (modelReady) {
    void runAutoLabels(autoRunInput.checked)
  }
}

async function loadSamples() {
  const url = new URL('data/samples.json', document.baseURI).href
  const response = await fetch(url)
  if (!response.ok) throw new Error(`Could not load samples.json (HTTP ${response.status})`)
  samples = await response.json()
  actionSelect.innerHTML = ''
  samples.actions.forEach((action, index) => {
    const option = document.createElement('option')
    option.value = String(index)
    option.textContent = action.displayName
    actionSelect.appendChild(option)
  })
  actionSelect.disabled = false
  currentActionIndex = 0
  actionSelect.value = '0'
  populateSequences()
  sequenceSelect.disabled = false
  previewCurrentSample()
  if (modelReady) {
    void runAutoLabels(autoRunInput.checked)
  }
}

function updateLoadingProgress(file, phase, loaded, total) {
  progressState.set(file, { loaded, total, phase })
  const values = Array.from(progressState.values())
  const totalBytes = values.reduce((sum, value) => sum + (value.total > 0 ? value.total : 0), 0)
  const loadedBytes = values.reduce((sum, value) => sum + Math.min(value.loaded, value.total > 0 ? value.total : value.loaded), 0)
  let percent = totalBytes > 0 ? Math.round((loadedBytes / totalBytes) * 94) : 0
  if (phase === 'compile') percent = Math.max(percent, 90)
  loadingBar.style.width = `${Math.min(percent, 96)}%`
  const fileName = file === 'predictor' ? 'long_term_predictor.onnx' : 'label_forecaster.onnx'
  if (phase === 'download') {
    loadingTitle.textContent = 'Downloading ONNX models'
    const size = total > 0 ? `${formatMB(loaded)} / ${formatMB(total)}` : formatMB(loaded)
    loadingDetail.textContent = `${fileName} — ${size}`
  } else {
    loadingTitle.textContent = 'Compiling ONNX models'
    loadingDetail.textContent = `${fileName} in WebAssembly…`
  }
}

function onWorkerMessage(message) {
  if (message.type === 'progress') {
    updateLoadingProgress(message.file, message.phase, message.loaded, message.total)
    return
  }
  if (message.type === 'ready') {
    modelReady = true
    loadingBar.style.width = '100%'
    loadingTitle.textContent = 'Ready'
    loadingDetail.textContent = 'Models compiled in WebAssembly'
    modelPill.classList.add('ready')
    modelPillText.textContent = `Model ready · ONNX Runtime Web ${message.ortVersion} · WASM`
    if (forecastTimer === null) {
      setStatus(`Models loaded in ${(message.loadMs / 1000).toFixed(1)} s — analyzing input motion…`, 'ready')
    }
    window.setTimeout(() => loadingOverlay.classList.add('hidden'), 180)
    autoLabelsBtn.disabled = false
    forecastBtn.disabled = false
    if (getCurrentSample()) {
      void runAutoLabels(autoRunInput.checked)
    }
    return
  }
  if (message.type === 'labelsResult') {
    const entry = pending.get(message.requestId)
    if (entry) {
      pending.delete(message.requestId)
      entry.resolveLabels?.(message)
    }
    return
  }
  if (message.type === 'forecastResult') {
    const entry = pending.get(message.requestId)
    if (entry) {
      pending.delete(message.requestId)
      entry.resolveForecast?.(message)
    }
    return
  }
  if (message.type === 'error') {
    if (message.requestId !== undefined) {
      const entry = pending.get(message.requestId)
      if (entry) {
        pending.delete(message.requestId)
        entry.reject(new Error(message.message))
        return
      }
    }
    if (message.fatal) {
      showFatal(message.message)
    } else {
      setStatus(`Inference error: ${message.message}`, 'error')
    }
  }
}

function showFatal(message) {
  modelReady = false
  modelPill.classList.remove('ready')
  modelPill.classList.add('error')
  modelPillText.textContent = 'Model load failed'
  loadingOverlay.classList.remove('hidden')
  loadingTitle.textContent = 'Could not load the models'
  loadingDetail.textContent = message
  loadingBar.style.width = '0%'
  setStatus(`Error: ${message}`, 'error')
  forecastBtn.disabled = true
  autoLabelsBtn.disabled = true
}

function setupWorker() {
  worker = new Worker(new URL('./inference.worker.js', import.meta.url), { type: 'module' })
  worker.addEventListener('message', (event) => onWorkerMessage(event.data))
  worker.addEventListener('error', (event) => {
    showFatal(event.message || 'Inference worker crashed')
  })
  worker.postMessage({
    type: 'init',
    predictorUrl: new URL('models/long_term_predictor.onnx', document.baseURI).href,
    labelerUrl: new URL('models/label_forecaster.onnx', document.baseURI).href,
    wasmPaths: new URL('vendor/ort/', document.baseURI).href,
  })
}

function bindUi() {
  buildPalette()
  actionSelect.addEventListener('change', () => {
    if (!samples) return
    currentActionIndex = Number(actionSelect.value)
    populateSequences()
    onSampleChanged()
  })
  sequenceSelect.addEventListener('change', () => {
    currentSequenceIndex = Number(sequenceSelect.value)
    onSampleChanged()
  })
  autoLabelsBtn.addEventListener('click', () => {
    void runAutoLabels(true)
  })
  fillBtn.addEventListener('click', () => {
    timeline.fillAll(selectedLabel)
  })
  forecastBtn.addEventListener('click', () => {
    void runForecast()
  })
  autoRunInput.addEventListener('change', () => {
    if (autoRunInput.checked && modelReady && (pendingTimelineChange || sequenceKind === 'input')) {
      void runForecast()
    }
  })
  noiseSeedInput.addEventListener('change', () => {
    if (!modelReady) return
    pendingTimelineChange = true
    if (autoRunInput.checked) {
      scheduleForecast(0)
    } else {
      setStatus('Noise seed changed — press Run forecast', 'idle')
    }
  })
  playBtn.addEventListener('click', () => {
    setPlaying(!playing)
  })
  frameSlider.addEventListener('input', () => {
    const value = Number(frameSlider.value)
    if (!Number.isFinite(value)) return
    frameAccumulator = 0
    lastTimestamp = 0
    updateFrame(value)
  })
  speedSelect.addEventListener('change', () => {
    const value = Number(speedSelect.value)
    playbackSpeed = Number.isFinite(value) && value > 0 ? value : 1
  })
  loopCheck.addEventListener('change', () => {
    loopPlayback = loopCheck.checked
  })
  document.addEventListener('keydown', (event) => {
    const target = event.target
    if (target && ['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON', 'A'].includes(target.tagName)) return
    if (event.metaKey || event.ctrlKey || event.altKey) return
    if (/^[1-8]$/.test(event.key)) {
      selectLabel(Number(event.key) - 1)
    } else if (event.key === ' ') {
      event.preventDefault()
      setPlaying(!playing)
    }
  })
}

async function init() {
  bindUi()
  requestAnimationFrame(playbackTick)
  setupWorker()
  try {
    await loadSamples()
  } catch (error) {
    showFatal(messageOf(error))
  }
}

void init()
