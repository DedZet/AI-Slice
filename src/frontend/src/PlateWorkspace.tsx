import { useEffect, useRef, useState } from 'react'
import * as T from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { STLLoader } from 'three/addons/loaders/STLLoader.js'

type Plate = { id: number; instance_count: number; preview_parts?: { id: string; faces: number }[] }
export type Move = { instance_id: string; plate_id?: number; x_mm: number; y_mm: number; rotation_deg: number }
type Props = {
  url: string; plates: Plate[]; bedSize?: number[]; origin?: number[]
  selected?: string; busy: boolean
  onSelect: (plate: number, id?: string) => void
  onMove?: (change: Move) => Promise<void>
}

export default function PlateWorkspace(props: Props) {
  const host = useRef<HTMLDivElement>(null)
  const actions = useRef(props)
  const paint = useRef<() => void>(() => {})
  const [mode, setMode] = useState<'move' | 'rotate'>('move')
  const tool = useRef(mode)
  const [error, setError] = useState('')
  const [originX, originY] = props.origin ?? [0, 0]
  const [width, depth] = props.bedSize ?? [220, 220]
  const { url } = props
  const layout = JSON.stringify(props.plates.map(({ id, instance_count, preview_parts }) => ({ id, instance_count, preview_parts })))
  useEffect(() => { actions.current = props; tool.current = mode; paint.current() }, [props, mode])

  useEffect(() => {
    const element = host.current
    if (!element) return
    const plates: Plate[] = JSON.parse(layout)
    if (!plates.length) return
    const abort = new AbortController()
    let renderer: T.WebGLRenderer
    try { renderer = new T.WebGLRenderer({ antialias: true }) }
    catch {
      const timer = window.setTimeout(() => setError('Не удалось открыть WebGL. Используйте список деталей и поля координат.'))
      return () => window.clearTimeout(timer)
    }
    const canvas = renderer.domElement
    element.append(canvas)
    canvas.setAttribute('aria-label', 'Общий 3D-редактор печатных столов')
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    const scene = new T.Scene()
    scene.background = new T.Color(0x192a3a)
    const columns = Math.ceil(Math.sqrt(plates.length))
    const rows = Math.ceil(plates.length / columns)
    const gap = Math.max(width, depth) * .17
    const spanX = columns * (width + gap), spanY = rows * (depth + gap)
    const span = Math.max(spanX, spanY)
    const camera = new T.OrthographicCamera(-span, span, span, -span, .1, span * 14)
    camera.up.set(0, 0, 1)
    camera.position.set(0, -span * .95, span * 2.8)
    const controls = new OrbitControls(camera, canvas)
    controls.maxPolarAngle = Math.PI * .44
    controls.minZoom = .3
    controls.maxZoom = 24
    controls.update()
    scene.add(new T.HemisphereLight(0xffffff, 0xb9cbd6, 2))
    const light = new T.DirectionalLight(0xffffff, 2.6)
    light.position.set(-1, -2, 4)
    scene.add(light)
    const beds = plates.map((plate, i) => {
      const x = (i % columns - (columns - 1) / 2) * (width + gap)
      const y = ((rows - 1) / 2 - Math.floor(i / columns)) * (depth + gap)
      const floor = new T.Mesh(new T.PlaneGeometry(width, depth), new T.MeshBasicMaterial({ color: 0x324958 }))
      floor.position.set(x, y, -.12)
      scene.add(floor)
      const grid = new T.GridHelper(1, 20, 0x78949d, 0x4c6774)
      grid.scale.set(width, 1, depth)
      grid.rotation.x = Math.PI / 2
      grid.position.set(x, y, -.04)
      scene.add(grid)
      const label = document.createElement('span')
      label.className = 'bed-label'
      label.textContent = 'Стол ' + plate.id
      element.append(label)
      return { plate, x, y, label }
    })
    const meshes: T.Mesh<T.BufferGeometry, T.MeshStandardMaterial>[] = []
    function draw() {
      if (!element || abort.signal.aborted) return
      for (const mesh of meshes) mesh.material.color.setHex(mesh.userData.id && mesh.userData.id === actions.current.selected ? 0xffb565 : 0x5aded1)
      for (const bed of beds) {
        const pos = new T.Vector3(bed.x, bed.y + depth * .54, 0).project(camera)
        bed.label.style.left = ((pos.x + 1) * 50) + '%'
        bed.label.style.top = ((1 - pos.y) * 50) + '%'
      }
      renderer.render(scene, camera)
    }
    paint.current = draw
    controls.addEventListener('change', draw)
    const resize = new ResizeObserver(() => {
      const w = element.clientWidth, h = element.clientHeight
      if (!w || !h) return
      const half = Math.max(spanY, spanX * h / w) * .58
      camera.top = half; camera.bottom = -half
      camera.left = -half * w / h; camera.right = -camera.left
      camera.updateProjectionMatrix()
      renderer.setSize(w, h)
      draw()
    })
    resize.observe(element)
    async function load() {
      await Promise.resolve()
      if (abort.signal.aborted) return
      setError('')
      for (const { plate, x, y } of beds) {
        if (!plate.instance_count) continue
        const response = await fetch(url + '?plate=' + plate.id, { signal: abort.signal })
        if (!response.ok) throw Error('Предпросмотр недоступен для стола ' + plate.id)
        const buffer = await response.arrayBuffer()
        if (abort.signal.aborted) return
        const full = new STLLoader().parse(buffer)
        const count = full.getAttribute('position').count
        const ranges = plate.preview_parts ?? []
        const valid = ranges.length && ranges.reduce((n, r) => n + r.faces * 3, 0) === count
        let offset = 0
        for (const range of valid ? ranges : [{ id: '', faces: count / 3 }]) {
          const geometry = new T.BufferGeometry()
          const end = offset + range.faces * 9
          for (const key of ['position', 'normal']) {
            const array = full.getAttribute(key).array
            geometry.setAttribute(key, new T.BufferAttribute(array.subarray(offset, end), 3))
          }
          offset = end
          geometry.computeBoundingBox()
          const center = geometry.boundingBox!.getCenter(new T.Vector3())
          geometry.translate(-center.x, -center.y, 0)
          const mesh = new T.Mesh(geometry, new T.MeshStandardMaterial({ roughness: .65 }))
          mesh.position.set(x + center.x - originX - width / 2, y + center.y - originY - depth / 2, 0)
          mesh.userData = { id: range.id, plate: plate.id }
          meshes.push(mesh)
          scene.add(mesh)
        }
        full.dispose()
        draw()
      }
    }
    void load().catch(e => { if (!abort.signal.aborted) setError(e.message) })
    const ray = new T.Raycaster()
    const plane = new T.Plane(new T.Vector3(0, 0, 1), 0)
    function point(event: PointerEvent) {
      const rect = canvas.getBoundingClientRect()
      ray.setFromCamera(new T.Vector2((event.clientX - rect.left) / rect.width * 2 - 1, 1 - (event.clientY - rect.top) / rect.height * 2), camera)
      return ray.ray.intersectPlane(plane, new T.Vector3())
    }
    let drag: { mesh: typeof meshes[number]; initial: T.Vector3; start: T.Vector3; screenX: number; screenY: number; id: number; rotate: boolean } | undefined
    let saving = false
    function down(event: PointerEvent) {
      if (event.button !== 0 || drag || saving || actions.current.busy) return
      const start = point(event)
      if (!start) return
      const hit = ray.intersectObjects(meshes, false)[0]?.object
      if (!hit?.userData.id) return
      const mesh = hit as typeof meshes[number]
      actions.current.onSelect(mesh.userData.plate, mesh.userData.id)
      if (!actions.current.onMove) return
      setError('')
      event.stopImmediatePropagation()
      controls.enabled = false
      canvas.setPointerCapture(event.pointerId)
      drag = { mesh, start, screenX: event.clientX, screenY: event.clientY, initial: mesh.position.clone(), id: event.pointerId, rotate: tool.current === 'rotate' || event.shiftKey }
    }
    function move(event: PointerEvent) {
      if (!drag || drag.id !== event.pointerId) return
      const at = point(event)
      if (!at) return
      if (drag.rotate) drag.mesh.rotation.z = T.MathUtils.degToRad(T.MathUtils.clamp(event.clientX - drag.screenX, -360, 360))
      else drag.mesh.position.copy(drag.initial).add(at.sub(drag.start))
      draw()
    }
    async function finish(event: PointerEvent) {
      if (!drag || event.pointerId !== drag.id) return
      const { mesh, initial, screenX, screenY } = drag
      const commit = event.type === 'pointerup' && Math.hypot(event.clientX - screenX, event.clientY - screenY) > 2
      if (commit) move(event)
      drag = undefined
      controls.enabled = true
      if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId)
      const center = new T.Box3().setFromObject(mesh, true).getCenter(new T.Vector3())
      const angle = T.MathUtils.radToDeg(mesh.rotation.z)
      const target = beds.find(b => Math.abs(center.x - b.x) <= width / 2 && Math.abs(center.y - b.y) <= depth / 2)
      try {
        if (!commit) return
        if (!target) throw Error('Перетащите деталь внутрь одного из столов.')
        saving = true
        await actions.current.onMove?.({ instance_id: mesh.userData.id, plate_id: target.plate.id,
          x_mm: center.x - target.x + width / 2 + originX, y_mm: center.y - target.y + depth / 2 + originY, rotation_deg: angle })
        if (!abort.signal.aborted) actions.current.onSelect(target.plate.id, mesh.userData.id)
      } catch (e) {
        if (!abort.signal.aborted) setError((e as Error).message)
      } finally {
        saving = false
        mesh.position.copy(initial); mesh.rotation.z = 0
        draw()
      }
    }
    canvas.addEventListener('pointerdown', down, true)
    canvas.addEventListener('pointermove', move)
    for (const type of ['pointerup', 'pointercancel', 'lostpointercapture'] as const) canvas.addEventListener(type, finish)
    return () => {
      abort.abort(); resize.disconnect(); controls.dispose()
      canvas.removeEventListener('pointerdown', down, true)
      canvas.removeEventListener('pointermove', move)
      for (const type of ['pointerup', 'pointercancel', 'lostpointercapture'] as const) canvas.removeEventListener(type, finish)
      scene.traverse(obj => {
        if (obj instanceof T.Mesh || obj instanceof T.LineSegments) {
          obj.geometry.dispose()
          for (const m of Array.isArray(obj.material) ? obj.material : [obj.material]) m.dispose()
        }
      })
      renderer.dispose(); canvas.remove()
      for (const b of beds) b.label.remove()
      paint.current = () => {}
    }
  }, [url, layout, width, depth, originX, originY])
  return <figure className="scene-panel">
    <div className="scene-tools"><strong>Рабочее поле</strong>
      {props.onMove && <div className="preview-tabs">{(['move', 'rotate'] as const).map(m =>
        <button type="button" className="secondary" key={m} aria-pressed={mode === m} onClick={() => setMode(m)}>
          {m === 'move' ? 'Перемещение' : 'Поворот'}
        </button>)}</div>}
    </div>
    <div className="shared-scene" ref={host} />
    <figcaption>Тяните деталь для переноса. Для поворота тяните с Shift или выберите «Поворот». Тяните фон для обзора, колесо меняет масштаб.</figcaption>
    {error && <p role="alert">{error}</p>}
  </figure>
}
