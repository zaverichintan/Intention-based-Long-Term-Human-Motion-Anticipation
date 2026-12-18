import * as THREE from '../vendor/three/three.module.js'
import { OrbitControls } from '../vendor/three/OrbitControls.js'
import { BONES, N_JOINTS, POSE_DIM } from './constants.js'

const RIGHT_J = new Set([1, 2, 3, 4, 5, 25, 26, 27, 28, 29, 30])
const LEFT_J = new Set([6, 7, 8, 9, 10, 17, 18, 19, 20, 21, 22])

const COLOR_RIGHT = 0xfb7185
const COLOR_LEFT = 0x5eead4
const COLOR_BODY = 0xe2e8f0
const UP = new THREE.Vector3(0, 1, 0)

function boneColor(a, b) {
  if (RIGHT_J.has(a) && RIGHT_J.has(b)) return COLOR_RIGHT
  if (LEFT_J.has(a) && LEFT_J.has(b)) return COLOR_LEFT
  return COLOR_BODY
}

function jointColor(j) {
  if (RIGHT_J.has(j)) return COLOR_RIGHT
  if (LEFT_J.has(j)) return COLOR_LEFT
  return COLOR_BODY
}

export class MotionViewer {
  constructor(container) {
    this.container = container
    this.joints = []
    this.bones = []
    this.jointPoints = []
    this.tmpDir = new THREE.Vector3()
    this.tmpMid = new THREE.Vector3()
    this.poseData = null
    this.frame = 0

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true })
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    this.renderer.outputColorSpace = THREE.SRGBColorSpace
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping
    this.renderer.toneMappingExposure = 1.05
    this.renderer.domElement.setAttribute('aria-label', '3D skeleton preview')
    container.appendChild(this.renderer.domElement)

    this.scene = new THREE.Scene()
    this.scene.fog = new THREE.FogExp2(0x070b16, 0.045)

    this.camera = new THREE.PerspectiveCamera(34, 1, 0.05, 40)
    this.camera.position.set(2.1, 0.75, 3.1)

    this.controls = new OrbitControls(this.camera, this.renderer.domElement)
    this.controls.target.set(0, -0.14, 0)
    this.controls.enableDamping = true
    this.controls.dampingFactor = 0.08
    this.controls.enablePan = false
    this.controls.minDistance = 1.3
    this.controls.maxDistance = 7.5
    this.controls.minPolarAngle = 0.18
    this.controls.maxPolarAngle = Math.PI * 0.54
    this.controls.update()

    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x0b1326, 1.25)
    this.scene.add(hemi)

    const key = new THREE.DirectionalLight(0xfff1d6, 2.1)
    key.position.set(3.2, 4.6, 3.4)
    this.scene.add(key)

    const fill = new THREE.DirectionalLight(0x93c5fd, 0.95)
    fill.position.set(-3.2, 1.8, -2.6)
    this.scene.add(fill)

    const floorY = -0.95
    const grid = new THREE.GridHelper(3.2, 32, 0x35507f, 0x1a2b4a)
    grid.material.transparent = true
    grid.material.opacity = 0.48
    grid.position.y = floorY
    this.scene.add(grid)

    const shadow = new THREE.Mesh(
      new THREE.CircleGeometry(0.5, 48),
      new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.16, depthWrite: false }),
    )
    shadow.rotation.x = -Math.PI / 2
    shadow.position.set(0, floorY + 0.002, 0)
    this.scene.add(shadow)

    this.skeleton = new THREE.Group()
    this.scene.add(this.skeleton)

    const jointGeometry = new THREE.SphereGeometry(1, 16, 12)
    for (let j = 0; j < N_JOINTS; j++) {
      const color = jointColor(j)
      const material = new THREE.MeshStandardMaterial({
        color,
        roughness: 0.36,
        metalness: 0.12,
        emissive: color,
        emissiveIntensity: 0.12,
      })
      const mesh = new THREE.Mesh(jointGeometry, material)
      const radius = j === 15 ? 0.052 : (j === 0 || j === 14 ? 0.035 : 0.028)
      mesh.scale.setScalar(radius)
      this.skeleton.add(mesh)
      this.joints.push(mesh)
      this.jointPoints.push(new THREE.Vector3())
    }

    const boneGeometry = new THREE.CylinderGeometry(1, 1, 1, 8, 1)
    for (const [a, b] of BONES) {
      const color = boneColor(a, b)
      const material = new THREE.MeshStandardMaterial({
        color,
        roughness: 0.4,
        metalness: 0.15,
        emissive: color,
        emissiveIntensity: 0.08,
      })
      const mesh = new THREE.Mesh(boneGeometry, material)
      mesh.scale.set(0.015, 1, 0.015)
      this.skeleton.add(mesh)
      this.bones.push(mesh)
    }

    this.resizeObserver = new ResizeObserver(() => this.resize())
    this.resizeObserver.observe(container)
    this.resize()
    this.animate = () => {
      requestAnimationFrame(this.animate)
      this.controls.update()
      this.renderer.render(this.scene, this.camera)
    }
    this.animate()
  }

  resize() {
    const width = this.container.clientWidth
    const height = this.container.clientHeight
    if (width < 2 || height < 2) return
    this.renderer.setSize(width, height, false)
    this.camera.aspect = width / height
    this.camera.updateProjectionMatrix()
  }

  updatePose() {
    if (!this.poseData) {
      this.skeleton.visible = false
      return
    }
    const frameCount = Math.floor(this.poseData.length / POSE_DIM)
    if (frameCount <= 0) {
      this.skeleton.visible = false
      return
    }
    this.skeleton.visible = true
    const frame = ((this.frame % frameCount) + frameCount) % frameCount
    const offset = frame * POSE_DIM
    const data = this.poseData

    // Data is z-up; Three.js is y-up. Map (x, y, z) -> (x, z, y).
    for (let j = 0; j < N_JOINTS; j++) {
      const x = data[offset + j * 3]
      const y = data[offset + j * 3 + 1]
      const z = data[offset + j * 3 + 2]
      this.jointPoints[j].set(x, z, y)
      this.joints[j].position.set(x, z, y)
    }

    for (let i = 0; i < BONES.length; i++) {
      const [a, b] = BONES[i]
      const p0 = this.jointPoints[a]
      const p1 = this.jointPoints[b]
      const bone = this.bones[i]
      this.tmpDir.subVectors(p1, p0)
      const length = this.tmpDir.length()
      if (!Number.isFinite(length) || length < 1e-5) {
        bone.visible = false
        continue
      }
      bone.visible = true
      this.tmpMid.addVectors(p0, p1).multiplyScalar(0.5)
      bone.position.copy(this.tmpMid)
      bone.quaternion.setFromUnitVectors(UP, this.tmpDir.normalize())
      bone.scale.set(0.015, length, 0.015)
    }
  }

  setPoseData(data) {
    this.poseData = data
    this.frame = 0
    this.updatePose()
  }

  setFrame(frame) {
    this.frame = frame
    this.updatePose()
  }
}
