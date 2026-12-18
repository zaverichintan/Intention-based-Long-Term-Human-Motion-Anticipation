import { FPS, LABEL_COLORS, N_CLASSES, N_INPUT_FRAMES, N_LABEL_FRAMES } from './constants.js'

const PAD_X = 10
const BRACKET_Y = 4
const BRACKET_LABELS_Y = 17
const BAR_Y = 26
const TICK_GAP = 4
const FONT = 'Inter, system-ui, -apple-system, sans-serif'

function roundedRect(ctx, x, y, w, h, r) {
  const radius = Math.min(r, w / 2, h / 2)
  ctx.beginPath()
  ctx.moveTo(x + radius, y)
  ctx.lineTo(x + w - radius, y)
  ctx.quadraticCurveTo(x + w, y, x + w, y + radius)
  ctx.lineTo(x + w, y + h - radius)
  ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h)
  ctx.lineTo(x + radius, y + h)
  ctx.quadraticCurveTo(x, y + h, x, y + h - radius)
  ctx.lineTo(x, y + radius)
  ctx.quadraticCurveTo(x, y, x + radius, y)
  ctx.closePath()
}

export class TimelineEditor {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas
    this.callbacks = callbacks
    this.labels = new Uint8Array(N_LABEL_FRAMES)
    const ctx = canvas.getContext('2d')
    if (!ctx) throw new Error('Canvas 2D context is not available')
    this.ctx = ctx
    this.labels.fill(4)

    this.cssWidth = 0
    this.cssHeight = 0
    this.paintLabel = 0
    this.painting = false
    this.lastPaintFrame = 0
    this.hoverFrame = null
    this.playheadFrame = null

    this.resizeObserver = new ResizeObserver(() => this.resize())
    this.resizeObserver.observe(canvas)
    this.resize()

    this.onPointerDown = (event) => {
      if (event.button !== 0) return
      event.preventDefault()
      this.canvas.setPointerCapture(event.pointerId)
      this.painting = true
      const frame = this.frameFromClientX(event.clientX)
      this.lastPaintFrame = frame
      this.hoverFrame = frame
      this.callbacks.onHover?.(frame)
      this.paintRange(frame, frame)
      this.draw()
    }

    this.onPointerMove = (event) => {
      const frame = this.frameFromClientX(event.clientX)
      if (this.hoverFrame !== frame) {
        this.hoverFrame = frame
        this.callbacks.onHover?.(frame)
      }
      if (this.painting) {
        this.paintRange(this.lastPaintFrame, frame)
        this.lastPaintFrame = frame
      }
      this.draw()
    }

    this.onPointerUp = (event) => {
      if (!this.painting) return
      if (this.canvas.hasPointerCapture(event.pointerId)) {
        this.canvas.releasePointerCapture(event.pointerId)
      }
      this.painting = false
      this.draw()
      this.callbacks.onCommit?.()
    }

    this.onPointerLeave = () => {
      if (this.painting) return
      this.hoverFrame = null
      this.callbacks.onHover?.(null)
      this.draw()
    }

    canvas.addEventListener('pointerdown', this.onPointerDown)
    canvas.addEventListener('pointermove', this.onPointerMove)
    canvas.addEventListener('pointerup', this.onPointerUp)
    canvas.addEventListener('pointercancel', this.onPointerUp)
    canvas.addEventListener('pointerleave', this.onPointerLeave)
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect()
    const width = rect.width
    const height = rect.height
    if (width < 2 || height < 2) return
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    this.cssWidth = width
    this.cssHeight = height
    this.canvas.width = Math.round(width * dpr)
    this.canvas.height = Math.round(height * dpr)
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    this.draw()
  }

  setPaintLabel(label) {
    this.paintLabel = Math.max(0, Math.min(N_CLASSES - 1, label))
  }

  setLabels(labels) {
    for (let i = 0; i < N_LABEL_FRAMES; i++) {
      this.labels[i] = Math.max(0, Math.min(N_CLASSES - 1, labels[i] ?? 0))
    }
    this.draw()
  }

  getLabels() {
    return Uint8Array.from(this.labels)
  }

  fillAll(label) {
    this.labels.fill(label)
    this.draw()
    this.callbacks.onChange?.(this.labels)
    this.callbacks.onCommit?.()
  }

  setPlayhead(frame) {
    if (this.playheadFrame === frame) return
    this.playheadFrame = frame
    this.draw()
  }

  frameFromClientX(clientX) {
    const rect = this.canvas.getBoundingClientRect()
    const trackWidth = Math.max(1, rect.width - 2 * PAD_X)
    const x = Math.min(Math.max(clientX - rect.left - PAD_X, 0), trackWidth - 0.001)
    return Math.max(0, Math.min(N_LABEL_FRAMES - 1, Math.floor((x / trackWidth) * N_LABEL_FRAMES)))
  }

  paintRange(from, to) {
    const start = Math.min(from, to)
    const end = Math.max(from, to)
    let changed = false
    for (let t = start; t <= end; t++) {
      if (this.labels[t] !== this.paintLabel) {
        this.labels[t] = this.paintLabel
        changed = true
      }
    }
    if (changed) {
      this.draw()
      this.callbacks.onChange?.(this.labels)
    }
    return changed
  }

  draw() {
    const ctx = this.ctx
    const width = this.cssWidth
    const height = this.cssHeight
    if (width <= 0 || height <= 0) return

    ctx.clearRect(0, 0, width, height)
    const trackWidth = Math.max(1, width - 2 * PAD_X)
    const barHeight = Math.max(38, height - BAR_Y - 30)
    const barBottom = BAR_Y + barHeight
    const xForFrame = (frame) => PAD_X + (trackWidth * frame) / N_LABEL_FRAMES

    const brackets = [
      { start: 0, end: N_INPUT_FRAMES, color: 'rgba(96,165,250,0.85)', label: 'input' },
      { start: N_INPUT_FRAMES, end: N_INPUT_FRAMES + 280, color: 'rgba(251,191,36,0.75)', label: 'forecast window · 280 frames' },
      { start: N_INPUT_FRAMES + 280, end: N_LABEL_FRAMES, color: 'rgba(147,164,195,0.5)', label: 'context' },
    ]
    ctx.font = `600 10px ${FONT}`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'alphabetic'
    for (const bracket of brackets) {
      const x0 = xForFrame(bracket.start)
      const x1 = xForFrame(bracket.end)
      ctx.fillStyle = bracket.color
      ctx.fillRect(x0, BRACKET_Y, Math.max(1, x1 - x0), 4)
      if (x1 - x0 >= 30) {
        ctx.fillStyle = bracket.color
        ctx.fillText(bracket.label, (x0 + x1) / 2, BRACKET_LABELS_Y)
      }
    }

    ctx.save()
    roundedRect(ctx, PAD_X, BAR_Y, trackWidth, barHeight, 8)
    ctx.clip()
    for (let t = 0; t < N_LABEL_FRAMES; t++) {
      const x0 = xForFrame(t)
      const x1 = xForFrame(t + 1)
      ctx.fillStyle = LABEL_COLORS[this.labels[t]]
      ctx.fillRect(x0, BAR_Y, Math.ceil(x1 - x0) + 0.5, barHeight)
    }

    ctx.font = `700 11px ${FONT}`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillStyle = '#07111f'
    let runStart = 0
    for (let t = 1; t <= N_LABEL_FRAMES; t++) {
      if (t === N_LABEL_FRAMES || this.labels[t] !== this.labels[runStart]) {
        const runEnd = t
        const x0 = xForFrame(runStart)
        const x1 = xForFrame(runEnd)
        if (x1 - x0 >= 16) {
          ctx.fillText(String(this.labels[runStart]), (x0 + x1) / 2, BAR_Y + barHeight / 2)
        }
        runStart = t
      }
    }
    ctx.restore()

    ctx.strokeStyle = 'rgba(148,163,184,0.35)'
    ctx.lineWidth = 1
    roundedRect(ctx, PAD_X + 0.5, BAR_Y + 0.5, trackWidth - 1, barHeight - 1, 8)
    ctx.stroke()

    if (this.hoverFrame !== null) {
      const x0 = xForFrame(this.hoverFrame)
      const x1 = xForFrame(this.hoverFrame + 1)
      ctx.fillStyle = 'rgba(255,255,255,0.16)'
      ctx.fillRect(x0, BAR_Y, Math.max(1, x1 - x0), barHeight)
      ctx.strokeStyle = 'rgba(255,255,255,0.8)'
      ctx.strokeRect(x0 + 0.5, BAR_Y + 0.5, Math.max(1, x1 - x0) - 1, barHeight - 1)
    }

    const labelStep = trackWidth < 520 ? 2 : 1
    ctx.font = `500 10px ${FONT}`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'top'
    for (let s = 0; s <= 12; s++) {
      const x = xForFrame(s * FPS)
      const isLabeled = s % labelStep === 0 || s === 12
      ctx.strokeStyle = isLabeled ? 'rgba(147,164,195,0.6)' : 'rgba(147,164,195,0.28)'
      ctx.beginPath()
      ctx.moveTo(x, barBottom + TICK_GAP)
      ctx.lineTo(x, barBottom + TICK_GAP + (isLabeled ? 5 : 3))
      ctx.stroke()
      if (isLabeled) {
        ctx.fillStyle = '#93a4c3'
        ctx.fillText(`${s}s`, x, barBottom + TICK_GAP + 8)
      }
    }

    if (this.playheadFrame !== null) {
      const frame = ((this.playheadFrame % N_LABEL_FRAMES) + N_LABEL_FRAMES) % N_LABEL_FRAMES
      const x = xForFrame(frame + 0.5)
      ctx.fillStyle = 'rgba(255,255,255,0.92)'
      ctx.fillRect(x - 1, BAR_Y - 2, 2, barHeight + 4)
      ctx.beginPath()
      ctx.moveTo(x - 5, BAR_Y - 2)
      ctx.lineTo(x + 5, BAR_Y - 2)
      ctx.lineTo(x, BAR_Y + 5)
      ctx.closePath()
      ctx.fill()
    }
  }
}
