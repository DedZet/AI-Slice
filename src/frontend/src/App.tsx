import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import './App.css'
import ModelExplanation from './ModelExplanation'
const ModelPreview = lazy(() => import('./ModelPreview'))
const PlateWorkspace = lazy(() => import('./PlateWorkspace'))
const ToolpathPreview = lazy(() => import('./ToolpathPreview'))

type Profile = { id: string; printer: string; material: string }
type Status = 'queued' | 'running' | 'awaiting_complexity' | 'review' | 'slicing' | 'approved' | 'failed' | 'cancelled'
type ChatMessage = { role: 'user' | 'assistant'; content: string }
type Metrics = { estimated_seconds: number | null; filament_g: number | null; filament_mm: number | null }
type Plate = {
  id: number; instance_count: number; metrics?: Metrics; reused_from_revision?: number
  processing_seconds?: number
  preview_parts?: { id: string; faces: number }[]
}
type Instance = {
  model_id: number; name: string; instance_id?: string; copy_number?: number; plate_id?: number
  bounds_xy_mm?: [number, number, number, number]; manual_position?: boolean
}
type PlacementChange = { instance_id: string; plate_id?: number; x_mm: number; y_mm: number; rotation_deg: number }
type RevisionChange = {
  prompt: string; profile_id?: string; model_counts?: number[]; remove_model_id?: number
  plate_assignments?: Record<string, number>; excluded_instances?: string[]
}
const MAX_FILES = 80
const MAX_INSTANCES = 120
type Result = {
  revision?: number
  plan_number?: number
  message: string
  mode: 'local' | 'api' | 'local-api'
  risks: string[]
  warnings?: { title: string; severity: 'info' | 'warning'; reason: string; consequence: string; action: string }[]
  execution?: { api_requests: number; stage_seconds: Record<string, number> }
  geometry: {
    min_sampled_wall_mm: number | null
    wall_faces_probed?: number
    wall_faces_measured?: number
  }
  bridge: { max_sampled_bridge_mm: number | null }
  project: {
    printer?: string
    material?: string
    bed_type?: string | null
    orientation: Partial<Instance> & {
      id: string; contact_mm2: number; overhang_mm2: number
      minimum_gap_mm?: number
      parts?: Instance[]
      unplaced?: (Instance & { reason: string })[]
    }
    bed_origin_mm?: [number, number]
    bed_size_mm?: [number, number, number]
    variant: { id: string; infill_pct: number; supports: 'none' | 'tree' }
    settings?: {
      layer_height?: string | null
      wall_loops?: string | null
      sparse_infill_pattern?: string | null
      outer_wall_speed?: string | string[] | null
    }
  }
  explanation_warning?: string
  slice_warning?: string
  metrics?: Metrics
  plates?: Plate[]
}
type Job = {
  job_id: string
  profile_id: string
  removed_model_ids?: number[]
  models?: string[]
  model_counts?: number[]
  plate_assignments?: Record<string, number>
  excluded_instances?: string[]
  revision: number
  history?: ChatMessage[]
  status: Status
  step?: string
  prompt: string
  layout_editable?: boolean
  activity?: string
  reserved_plate_ids?: number[]
  complexity_warning?: { model_id: number; name: string; faces: number }[]
  error?: { code: string; message: string; step?: string; failed_revision?: number }
  result?: Result
  artifacts?: string[]
}

const stages: Record<string, string> = {
  configure_llm: 'Подключение к LLM',
  explain_plan: 'Объяснение плана',
  check_complexity: 'Проверка количества треугольников',
  inspect_model: 'Анализ сетки',
  analyze_orientations: 'Подбор ориентации',
  set_parameters: 'Выбор настроек печати',
  slice_model: 'Нарезка в OrcaSlicer',
  preview_model: 'Подготовка 3D-предпросмотра',
}

async function api<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options)
  const body = await response.json()
  if (!response.ok) {
    const detail = body.detail
    throw new Error(typeof detail === 'string' ? detail : detail?.message ?? `Ошибка HTTP ${response.status}`)
  }
  return body as T
}

function Measure({ value, unit }: { value: number | null; unit: string }) {
  return value === null ? '—' : `${value.toLocaleString('ru-RU', { maximumFractionDigits: 2 })} ${unit}`
}

function ProfileOptions({ profiles }: { profiles: Profile[] }) {
  const printers = new Map<string, Profile[]>()
  for (const profile of profiles) {
    const group = printers.get(profile.printer)
    if (group) group.push(profile)
    else printers.set(profile.printer, [profile])
  }
  return Array.from(printers, ([printer, values]) => (
    <optgroup label={printer} key={printer}>
      {values.map(profile => <option key={profile.id} value={profile.id}>{profile.material} · {printer}</option>)}
    </optgroup>
  ))
}

function PlacementEditor({ part, center, busy, onSave }: {
  part: Instance & { instance_id: string }; center: [number, number]; busy: boolean
  onSave: (change: PlacementChange) => Promise<void>
}) {
  const [error, setError] = useState('')
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setError('')
    const form = new FormData(event.currentTarget)
    try {
      await onSave({
        instance_id: part.instance_id, x_mm: Number(form.get('x_mm')),
        y_mm: Number(form.get('y_mm')), rotation_deg: Number(form.get('rotation_deg')),
      })
    } catch (reason) {
      setError((reason as Error).message)
    }
  }
  return (
    <form className="placement-form" onSubmit={submit}>
      <h3>Положение детали · {part.name}{part.copy_number ? ` № ${part.copy_number}` : ''}</h3>
      <p>Координаты центра габаритов детали на столе. Поворот выполняется вокруг оси Z.</p>
      <div className="placement-fields">
        <label>X, мм<input name="x_mm" type="number" step="any" required defaultValue={Number(center[0].toFixed(4))} disabled={busy} /></label>
        <label>Y, мм<input name="y_mm" type="number" step="any" required defaultValue={Number(center[1].toFixed(4))} disabled={busy} /></label>
        <label>Доворот, °<input name="rotation_deg" type="number" step="any" min={-360} max={360} required defaultValue={0} disabled={busy} /></label>
      </div>
      <button disabled={busy}>{busy ? 'Проверяем положение…' : 'Применить положение'}</button>
      {error && <p role="alert">{error}</p>}
    </form>
  )
}

function projectPlates(result: Result, reserved: number[] = []): Plate[] {
  const occupied = result.plates ?? [{ id: 1, instance_count: result.project.orientation.parts?.length ?? 1 }]
  return [...occupied, ...reserved.filter(id => !occupied.some(plate => plate.id === id))
    .map(id => ({ id, instance_count: 0 }))].sort((a, b) => a.id - b.id)
}

function instanceCounts(job: Job) {
  return (job.models ?? []).map((_, index) =>
    (job.model_counts?.[index] ?? 1) - (job.excluded_instances ?? []).filter(id => id.startsWith(index + '-')).length)
}

// Preserve surviving instance IDs when editing counts after a selective removal.
function resizeCopies(job: Job, desired: number[]) {
  const excluded = new Set(job.excluded_instances)
  const counts = desired.map((target, index) => {
    const limit = job.model_counts?.[index] ?? 1
    const active = Array.from({ length: limit }, (_, i) => i).filter(i => !excluded.has(index + '-' + i))
    const keep = new Set(active.slice(0, target))
    for (let i = 0; keep.size < target; i++) keep.add(i)
    const size = keep.size ? Math.max(...keep) + 1 : 0
    for (let i = 0; i < Math.max(limit, size); i++) {
      const id = index + '-' + i
      if (i < size && !keep.has(i)) excluded.add(id)
      else excluded.delete(id)
    }
    return size
  })
  return { model_counts: counts, excluded_instances: [...excluded] }
}

function PrintReport({ result, jobId, busy, stale, reserved, onMove, onRemove, onPosition, onEmptyPlate, onAssign, job, onRevise }: {
  result: Result; jobId: string; assignments?: Record<string, number>
  reserved?: number[]
  busy: boolean
  stale: boolean
  onMove?: (instance: string, plate: number | null, label: string) => void
  onAssign?: (instance: string, plate: number) => void
  job: Job
  onRevise?: (change: RevisionChange) => void
  onRemove?: (instances: string[]) => void
  onPosition?: (change: PlacementChange) => Promise<void>
  onEmptyPlate?: (id: number, add: boolean) => Promise<boolean>
}) {
  const { metrics, project, geometry } = result
  const { unplaced, model_id, name } = project.orientation
  const parts = project.orientation.parts ?? (model_id !== undefined && name ? [{ ...project.orientation, model_id, name }] : [])
  const plates = projectPlates(result, reserved)
  const [selected, setSelected] = useState(plates[0]?.id)
  const [highlighted, setHighlighted] = useState<string | undefined>(parts[0]?.instance_id)
  const [layoutRevision, setLayoutRevision] = useState<number>()
  const [collapsed, setCollapsed] = useState<number[]>([])
  const [selection, setSelection] = useState<{ revision?: number; ids: string[] }>({ ids: [] })
  const checked = selection.revision === result.revision ? selection.ids : []
  const allParts = [...parts, ...(unplaced ?? [])]
  const quantities = instanceCounts(job)
  const total = quantities.reduce((sum, n) => sum + n, 0)
  function checkbox(item: Instance) {
    const id = item.instance_id
    return onRemove && id && <input type="checkbox" aria-label={`Отметить ${item.name} № ${item.copy_number ?? 1}`}
      checked={checked.includes(id)} onChange={event => setSelection({ revision: result.revision,
        ids: event.target.checked ? [...checked, id] : checked.filter(value => value !== id) })} />
  }
  const current = plates.find(plate => plate.id === selected) ?? plates[0]
  const part = parts.find(item => item.instance_id && item.instance_id === highlighted)
  const bounds = part?.bounds_xy_mm
  const [bedX, bedY] = project.bed_origin_mm ?? [0, 0]
  const [bedWidth, bedDepth] = project.bed_size_mm ?? [0, 0]
  const center: [number, number] = bounds
    ? [(bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2]
    : [bedX + bedWidth / 2, bedY + bedDepth / 2]
  const showToolpaths = !stale && !!current?.metrics && layoutRevision !== result.revision
  const newPlate = Array.from({ length: MAX_INSTANCES }, (_, index) => index + 1)
    .find(id => !plates.some(plate => plate.id === id))
  return (
    <section className="report" aria-label="Отчёт подготовки">
      <h2>{result.revision ? `Рабочая раскладка №${result.plan_number ?? result.revision}` : 'Результат подготовки'}</h2>
      {project.printer && <p>{project.printer} · {project.material}</p>}
      {result.mode === 'local' && <p>Локальный режим. Параметры выбраны по геометрии и распознанным пожеланиям.</p>}
      {result.message && <details><summary>Обоснование настроек</summary><ModelExplanation text={result.message} /></details>}
      {unplaced && unplaced.length > 0 && <div role="alert">
        <strong>Детали без стола</strong>
        <ul>{unplaced.map(item => <li key={item.instance_id}>{item.name} · № {item.copy_number}. {item.reason} {checkbox(item)}
          {onAssign && item.instance_id && <select aria-label={`Назначить стол для ${item.name}`} value=""
            onChange={event => item.instance_id && onAssign(item.instance_id, Number(event.target.value))}>
            <option value="" disabled>Выберите стол</option>
            {plates.map(p => <option value={p.id} key={p.id}>Стол {p.id}</option>)}
            {newPlate !== undefined && <option value={newPlate}>Новый стол</option>}
          </select>}
          {onRemove && item.instance_id && <button type="button" className="secondary"
            onClick={() => item.instance_id && onRemove([item.instance_id])}>Исключить</button>}
        </li>)}</ul>
        <p>Измените профиль, количество экземпляров или размещение перед нарезкой.</p>
      </div>}
      <div className="plate-workspace">
        {(plates.length > 0 || onEmptyPlate) && <nav className="plate-tree" aria-label="Столы печати">
          <strong>Столы · {plates.length}</strong>
          {onEmptyPlate && <button className="secondary plate-action" type="button" disabled={busy || newPlate === undefined}
            onClick={async () => {
              if (newPlate !== undefined && await onEmptyPlate(newPlate, true)) {
                setSelected(newPlate)
                setHighlighted(undefined)
              }
            }}>Добавить пустой стол</button>}
          {onRevise && <details className="source-list"><summary>Модели и копии</summary>
            {job.models?.map((name, i) => !job.removed_model_ids?.includes(i) && <form key={`${result.revision}:${i}`}
              onSubmit={event => {
                event.preventDefault()
                const desired = [...quantities]
                desired[i] = Number(new FormData(event.currentTarget).get('copies'))
                if (desired[i] !== quantities[i]) onRevise({ prompt: job.prompt, ...resizeCopies(job, desired) })
              }}>
              <label>{name}<span>Экземпляров в проекте</span>
                <input type="number" name="copies" required min={total === quantities[i] ? 1 : 0}
                  max={MAX_INSTANCES - total + quantities[i]} defaultValue={quantities[i]} /></label>
              <button className="secondary">Применить количество</button>
              <button type="button" className="secondary" disabled={total === quantities[i]} onClick={() => {
                const beds = new Set(parts.filter(p => p.model_id === i).map(p => p.plate_id ?? 1))
                if (window.confirm(`Удалить «${name}» из проекта? Экземпляров: ${quantities[i]}, занято столов: ${beds.size}.`))
                  onRevise({ prompt: job.prompt, remove_model_id: i })
              }}>Удалить модель целиком</button>
            </form>)}
          </details>}
          {onRevise && <button className="secondary plate-action" onClick={() => onRevise({ prompt: job.prompt })}>Повторить анализ</button>}
          {onRemove && checked.length > 0 && <div className="selection-bar">
            <button type="button" disabled={checked.length >= allParts.length}
              onClick={() => onRemove(checked)}>Убрать выбранные ({checked.length})</button>
            <button type="button" className="secondary" onClick={() => setSelection({ ids: [] })}>Снять выделение</button>
            {checked.length >= allParts.length && <small>Оставьте в проекте хотя бы одну деталь.</small>}
          </div>}
          {plates.map(plate => <section key={plate.id} className="plate-group">
            <div className="bed-row"><button type="button" className="secondary" aria-expanded={!collapsed.includes(plate.id)}
              aria-label={`${collapsed.includes(plate.id) ? 'Развернуть' : 'Свернуть'} стол ${plate.id}`}
              onClick={() => setCollapsed(collapsed.includes(plate.id) ? collapsed.filter(id => id !== plate.id) : [...collapsed, plate.id])}>
              {collapsed.includes(plate.id) ? '▸' : '▾'}</button>
            <button type="button" className="bed-selector" aria-pressed={plate.id === current?.id}
              onClick={() => { setSelected(plate.id); setHighlighted(parts.find(item => (item.plate_id ?? 1) === plate.id)?.instance_id) }}>
              Стол {plate.id} · {plate.instance_count || 'пустой'}</button></div>
            {!plate.instance_count && onEmptyPlate && <button className="secondary" type="button" disabled={busy}
              onClick={() => void onEmptyPlate(plate.id, false)}>Удалить пустой стол</button>}
            <ul hidden={collapsed.includes(plate.id)}>{parts.filter(item => (item.plate_id ?? 1) === plate.id).map(item => (
              <li key={item.instance_id ?? item.model_id}>
                <div className="instance-row">{checkbox(item)}{item.instance_id ? <button type="button" className="part-selector"
                  aria-pressed={highlighted === item.instance_id} onClick={() => {
                    setSelected(plate.id)
                    setLayoutRevision(current?.metrics ? result.revision : undefined)
                    setHighlighted(item.instance_id)
                  }}>{item.name}{item.copy_number ? ` · № ${item.copy_number}` : ''}</button>
                  : item.name}</div>
                {item.manual_position && <small className="manual-position">Ручное положение</small>}
                {onMove && item.instance_id && <select aria-label={`Переместить ${item.name} №${item.copy_number}`}
                  value={item.plate_id ?? 1}
                  onChange={event => {
                    if (!item.instance_id) return
                    const target = event.target.value ? Number(event.target.value) : null
                    onMove(item.instance_id, target, `Перенос «${item.name}» (экз. ${item.copy_number ?? 1}) на ${target === newPlate ? 'новый стол' : 'стол'} № ${target}.`)
                  }}>
                  <option value="">Автоматически</option>
                  {plates.map(target => <option key={target.id} value={target.id}>Стол {target.id}</option>)}
                  {newPlate !== undefined && <option value={newPlate}>Перенести на новый стол</option>}
                </select>}
                {onRemove && item.instance_id && <button type="button" className="secondary" disabled={total <= 1}
                  onClick={() => item.instance_id && onRemove([item.instance_id])}>Убрать экземпляр</button>}
              </li>
            ))}</ul>
          </section>)}
        </nav>}
        <div className="plate-preview">
          {current && <div className="preview-tabs" aria-label="Режим предпросмотра">
            <button type="button" className="secondary" aria-pressed={!showToolpaths} onClick={() => setLayoutRevision(current?.metrics ? result.revision : undefined)}>Раскладка 3D</button>
            <button type="button" className="secondary" disabled={stale || !current.metrics} title={current.metrics ? undefined : "Слои появятся после нарезки этого стола"} aria-pressed={showToolpaths} onClick={() => setLayoutRevision(undefined)}>Слои G-code</button>
          </div>}
          {current?.instance_count === 0 && <p>Стол {current.id} пуст. Перенесите на него экземпляр или выберите его при добавлении файлов.</p>}
          {result.revision && plates.length > 0 && <Suspense fallback={<p>Загрузка предпросмотра…</p>}>
            {showToolpaths ? <ToolpathPreview key={`${result.revision}-${current.id}`} plate={current.id} url={`/api/jobs/${jobId}/toolpaths/${result.revision}/${current.id}`}
              bedOrigin={project.bed_origin_mm} bedSize={project.bed_size_mm} />
              : <PlateWorkspace url={`/api/jobs/${jobId}/preview/${result.revision}.stl`} plates={plates}
                origin={project.bed_origin_mm} bedSize={project.bed_size_mm} selected={highlighted} busy={busy}
                onSelect={(plate, id) => { setSelected(plate); setHighlighted(id); setCollapsed(closed => closed.filter(value => value !== plate)) }} onMove={onPosition} />}
          </Suspense>}
          {!showToolpaths && onPosition && part?.instance_id && <PlacementEditor key={`${result.revision}:${part.instance_id}`}
            part={{ ...part, instance_id: part.instance_id }} center={center} busy={busy} onSave={onPosition} />}
          {current?.metrics && <p>Стол {current.id} · <Measure value={current.metrics.estimated_seconds === null ? null : current.metrics.estimated_seconds / 60} unit="мин" />
            {' · '}<Measure value={current.metrics.filament_g} unit="г" /></p>}
          {current?.reused_from_revision && <p>Использован G-code из попытки №{current.reused_from_revision}.</p>}
        </div>
      </div>
      <dl className="metrics">
        {metrics && <><div><dt>Время печати</dt><dd><Measure value={metrics.estimated_seconds === null ? null : metrics.estimated_seconds / 60} unit="мин" /></dd></div>
        <div><dt>Расход материала</dt><dd>{metrics.filament_g === null
          ? <Measure value={metrics.filament_mm} unit="мм" />
          : <Measure value={metrics.filament_g} unit="г" />}</dd></div></>}
        {project.bed_type && <div><dt>Пластина</dt><dd>{project.bed_type}</dd></div>}
        {project.settings?.layer_height && <div><dt>Высота слоя</dt><dd>{project.settings.layer_height} мм</dd></div>}
        {project.settings?.wall_loops && <div><dt>Периметры</dt><dd>{project.settings.wall_loops}</dd></div>}
        <div><dt>Заполнение</dt><dd>{project.variant.infill_pct}%</dd></div>
        {project.settings?.sparse_infill_pattern && <div><dt>Рисунок заполнения</dt><dd>{project.settings.sparse_infill_pattern}</dd></div>}
        <div><dt>Поддержки</dt><dd>{project.variant.supports === 'tree' ? 'Древовидные' : 'Выключены'}</dd></div>
        <div><dt>Контакт со столом</dt><dd><Measure value={project.orientation.contact_mm2} unit="мм²" /></dd></div>
        <div><dt>Площадь нависаний</dt><dd><Measure value={project.orientation.overhang_mm2} unit="мм²" /></dd></div>
        <div><dt>Мин. измеренная толщина</dt><dd><Measure value={geometry.min_sampled_wall_mm} unit="мм" /></dd></div>
        {geometry.wall_faces_probed !== undefined && <div><dt>Грани с замером толщины</dt>
          <dd>{geometry.wall_faces_measured?.toLocaleString('ru-RU')} из {geometry.wall_faces_probed.toLocaleString('ru-RU')}</dd>
        </div>}
        {result.bridge.max_sampled_bridge_mm !== null && <div><dt>Пролёт моста в выборке</dt><dd><Measure value={result.bridge.max_sampled_bridge_mm} unit="мм" /></dd></div>}
      </dl>
      {result.explanation_warning && <p role="status" className="notice notice-warning">{result.explanation_warning}</p>}
      {result.slice_warning && <p>{result.slice_warning}</p>}
      {result.warnings && result.warnings.length > 0 && <section aria-label="Замечания к печати">
        <h3>Замечания к печати</h3>
        <p>Нарезка доступна, когда все детали размещены.</p>
        {result.warnings.map(warning => <details className={`notice notice-${warning.severity}`} key={warning.title}>
          <summary>{warning.severity === 'warning' ? 'Предупреждение' : 'Информация'} · {warning.title}</summary>
          <p>{warning.reason} {warning.consequence} {warning.action}</p>
        </details>)}
      </section>}
      {!result.warnings && result.risks.length > 0 && <ul>{result.risks.map(risk => <li key={risk}>{risk}</li>)}</ul>}
      {result.execution && <details>
        <summary>Время обработки</summary>
        <ul>
          {Object.entries(result.execution.stage_seconds).map(([step, seconds]) =>
            <li key={step}>{stages[step] ?? step} · <Measure value={seconds} unit="с" /></li>)}
          <li>Запросов к нейросети · {result.execution.api_requests}</li>
          {current?.processing_seconds !== undefined &&
            <li>Подготовка G-code стола {current.id} · <Measure value={current.processing_seconds} unit="с" /></li>}
        </ul>
      </details>}
    </section>
  )
}

export default function App() {
  const [profiles, setProfiles] = useState<Profile[]>([])
  const [profileId, setProfileId] = useState('')
  const [job, setJob] = useState<Job>()
  const [error, setError] = useState('')
  const [pending, setPending] = useState(false)
  const [moving, setMoving] = useState('')
  const [files, setFiles] = useState<{ file: File; count: number }[]>([])
  const [previewUrl, setPreviewUrl] = useState<string>()
  const [previewing, setPreviewing] = useState(false)
  const [loadingProfiles, setLoadingProfiles] = useState(true)
  const [savedJobId] = useState(() => new URLSearchParams(location.search).get('job'))
  const [restoring, setRestoring] = useState(!!savedJobId)
  const composer = useRef<HTMLFormElement>(null)
  const [addFiles, setAddFiles] = useState<File[]>([])
  const uploadedRevision = useRef<number | null>(null)
  const [uploadPlate, setUploadPlate] = useState<string>()
  const live = job?.status === 'queued' || job?.status === 'running' || job?.status === 'slicing'
  const jobId = job?.job_id
  const editable = !!job && ['review', 'approved'].includes(job.status)
  const layoutEditable = editable || !!(job?.status === 'failed' && job.layout_editable)
  const canEdit = editable && !pending
  const awaitingComplexity = job?.status === 'awaiting_complexity'
  const lastPlan = job?.result && (job.status === 'failed' || awaitingComplexity || live) && job.result.revision !== job.revision
  const uploadPlates = job?.result ? projectPlates(job.result, job.reserved_plate_ids) : []
  const uploadTarget = uploadPlate === '' || uploadPlates.some(plate => String(plate.id) === uploadPlate)
    ? uploadPlate : String(uploadPlates.find(plate => !plate.instance_count)?.id ?? '')

  useEffect(() => {
    if (job?.status === 'review' && job.result?.revision === uploadedRevision.current) {
      uploadedRevision.current = null
      setAddFiles([])
    }
  }, [job?.result?.revision, job?.status])

  useEffect(() => () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl)
  }, [previewUrl])

  function chooseFiles(incoming: FileList) {
    const next = [...files, ...Array.from(incoming, file => ({ file, count: 1 }))]
    if (next.length > MAX_FILES) {
      setError(`За один раз можно загрузить до ${MAX_FILES} файлов.`)
      return
    }
    setFiles(next)
    setPreviewUrl(undefined)
    setError('')
  }

  async function showUpload(file: File) {
    setPreviewing(true)
    setError('')
    try {
      const body = new FormData()
      body.append('model', file)
      const response = await fetch('/api/model-preview', { method: 'POST', body })
      if (!response.ok) {
        const failure = await response.json()
        throw new Error(failure.detail?.message ?? failure.detail ?? 'Предпросмотр недоступен.')
      }
      setPreviewUrl(URL.createObjectURL(await response.blob()))
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setPreviewing(false)
    }
  }

  useEffect(() => {
    const request = new AbortController()
    api<Profile[]>('/api/profiles', { signal: request.signal }).then(items => {
      setProfiles(items)
      setProfileId(items[0]?.id ?? '')
    }).catch((err: Error) => {
      if (!request.signal.aborted) setError(err.message)
    }).finally(() => {
      if (!request.signal.aborted) setLoadingProfiles(false)
    })
    return () => request.abort()
  }, [])

  useEffect(() => {
    if (!savedJobId) return
    const request = new AbortController()
    api<Job>(`/api/jobs/${encodeURIComponent(savedJobId)}`, { signal: request.signal })
      .then(setJob)
      .catch((err: Error) => {
        if (!request.signal.aborted) setError(err.message)
      }).finally(() => {
        if (!request.signal.aborted) setRestoring(false)
      })
    return () => request.abort()
  }, [savedJobId])

  useEffect(() => {
    if (!live || !jobId) return
    const request = new AbortController()
    let timer: number
    async function refresh() {
      try {
        const current = await api<Job>(`/api/jobs/${jobId}`, { signal: request.signal })
        setJob(current)
        setError('')
        if (!['queued', 'running', 'slicing'].includes(current.status)) return
      } catch (err) {
        if (request.signal.aborted) return
        setError((err as Error).message)
      }
      if (!request.signal.aborted) timer = window.setTimeout(refresh, 1200)
    }
    timer = window.setTimeout(refresh, 500)
    return () => {
      request.abort()
      window.clearTimeout(timer)
    }
  }, [jobId, live])

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    if (!files.length || files.some(item => !Number.isInteger(item.count) || item.count < 1) ||
      files.reduce((total, item) => total + item.count, 0) > MAX_INSTANCES) {
      setError(`Выберите файлы и укажите от 1 до ${MAX_INSTANCES} деталей в проекте.`)
      return
    }
    form.delete('model')
    files.forEach(({ file }) => form.append('model', file))
    form.set('model_counts', JSON.stringify(files.map(item => item.count)))
    setPending(true)
    setError('')
    try {
      const current = await api<Job>('/api/jobs', { method: 'POST', body: form })
      const url = new URL(location.href)
      url.searchParams.set('job', current.job_id)
      history.replaceState(null, '', url)
      setJob(current)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setPending(false)
    }
  }

  async function update(action: 'approve' | 'revise' | 'complexity', change?: RevisionChange | { accept: boolean }) {
    if (!job) return
    setPending(true)
    setError('')
    try {
      setJob(await api<Job>(`/api/jobs/${jobId}/${action}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ revision: job.revision, ...change }),
      }))
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setPending(false)
    }
  }

  async function savePlacement(change: PlacementChange | { instance_id: string; plate_id: number }) {
    if (!job) return
    setPending(true)
    setError('')
    try {
      setJob(await api<Job>(`/api/jobs/${job.job_id}/placement`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ revision: job.revision, ...change }),
      }))
    } finally {
      setPending(false)
    }
  }

  async function transferPart(instance_id: string, plate_id: number, label: string) {
    setMoving(label)
    try {
      await savePlacement({ instance_id, plate_id })
    } catch (reason) {
      setError((reason as Error).message)
    } finally {
      setMoving('')
    }
  }

  async function addModels(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!job) return
    const form = new FormData(event.currentTarget)
    if (!addFiles.length) return
    form.delete('model')
    for (const file of addFiles) form.append('model', file)
    form.set('revision', String(job.revision))
    if (!form.get('plate_id')) form.delete('plate_id')
    setPending(true)
    setError('')
    try {
      const current = await api<Job>(`/api/jobs/${job.job_id}/models`, { method: 'POST', body: form })
      uploadedRevision.current = current.revision
      setJob(current)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setPending(false)
    }
  }

  async function changeEmptyPlate(plate_id: number, add: boolean) {
    if (!job) return false
    setPending(true)
    setError('')
    try {
      setJob(await api<Job>(`/api/jobs/${job.job_id}/plates`, {
        method: add ? 'POST' : 'DELETE',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ revision: job.revision, plate_id }),
      }))
      if (add) setUploadPlate(String(plate_id))
      return true
    } catch (reason) {
      setError((reason as Error).message)
      return false
    } finally {
      setPending(false)
    }
  }

  return (
    <main className="workspace">
      <header className="app-header"><div className="brand-mark" aria-hidden="true">▱</div><div><h1>AI-SLICE</h1><p>Студия подготовки к 3D-печати</p></div>
        {job && !pending && !live && !awaitingComplexity && <button type="button" className="secondary" onClick={() => {
          const url = new URL(location.href)
          url.searchParams.delete('job')
          history.replaceState(null, '', url)
          setAddFiles([])
          setJob(undefined)
          setFiles([])
          setPreviewUrl(undefined)
          setError('')
          setUploadPlate(undefined)
          composer.current?.reset()
        }}>Новый проект</button>}
      </header>
      {restoring && <p role="status">Открываем проект…</p>}
      {job && <section className="conversation" aria-label="Диалог">
        {!!job.history?.length && <details className="revision-history"><summary>История правок</summary>{job.history.map((message, index) => (
          message.role === 'user' ? <p className="user-message" key={index}>{message.content}</p>
            : <ModelExplanation key={index} text={message.content} />
        ))}</details>}
        <p className="user-message">{job.activity ?? job.prompt}</p>
        {moving && <><p className="user-message">{moving}</p><p role="status">Переносим деталь…</p></>}
        {job.models && job.models.length > 1 && <p>Файлы моделей · {job.models.filter((_, i) => !job.removed_model_ids?.includes(i)).join(', ')}</p>}
        {live && <p role="status">{job.status !== 'slicing' && <>Попытка №{job.revision} · </>}{job.step ? stages[job.step] : 'Задача в очереди'}</p>}
        {job.error && <p role="alert">{job.status === 'failed' && !job.error.failed_revision && <>Попытка №{job.revision} завершилась ошибкой. </>}{job.error.failed_revision && <>Попытка №{job.error.failed_revision} завершилась ошибкой. Открыта последняя рабочая раскладка №{job.result?.plan_number ?? job.result?.revision}. </>}{job.error.step && <strong>{stages[job.error.step] ?? job.error.step}. </strong>}{job.error.message} ({job.error.code})</p>}
        {awaitingComplexity && <section className="notice notice-warning" aria-label="Подтверждение сложности сетки">
          <h3>Большое количество треугольников</h3>
          <p>Подготовка этих моделей может занять больше времени и памяти.</p>
          <ul>{job.complexity_warning?.map(model =>
            <li key={model.model_id}>{model.name} · {model.faces.toLocaleString('ru-RU')} треугольников</li>)}</ul>
          <div className="preview-tabs">
            <button type="button" disabled={pending} onClick={() => void update('complexity', { accept: true })}>
              Продолжить подготовку
            </button>
            <button type="button" className="secondary" disabled={pending}
              onClick={() => void update('complexity', { accept: false })}>
              {job.result ? 'Вернуться к рабочей раскладке' : 'Вернуться к загрузке'}
            </button>
          </div>
        </section>}
        {lastPlan && <p>Показана последняя рабочая раскладка.</p>}
        {job.result && (job.result.revision === job.revision || lastPlan) && <PrintReport
          key={`report:${job.job_id}`} result={job.result} jobId={job.job_id} job={job}
          onRevise={canEdit ? change => void update('revise', change) : undefined}
          stale={!!lastPlan}
          reserved={job.reserved_plate_ids} onEmptyPlate={layoutEditable ? changeEmptyPlate : undefined}
          busy={pending} onPosition={layoutEditable ? savePlacement : undefined}
          onMove={!pending && layoutEditable ? (instance, plate, label) => {
            if (plate !== null) {
              void transferPart(instance, plate, label)
              return
            }
            const plate_assignments = { ...job.plate_assignments }
            delete plate_assignments[instance]
            void update('revise', { prompt: job.prompt, plate_assignments })
          } : undefined}
          onAssign={canEdit ? (instance, plate) => void update('revise', { prompt: job.prompt,
            plate_assignments: { ...job.plate_assignments, [instance]: plate } }) : undefined}
          onRemove={canEdit ? instances => {
            void update('revise', { prompt: job.prompt,
              excluded_instances: [...new Set([...(job.excluded_instances ?? []), ...instances])] })
          } : undefined} />}
        {job.status === 'review' && job.result?.revision === job.revision && <button type="button"
          disabled={pending || !!job.result?.project.orientation.unplaced?.length}
          onClick={() => void update('approve')}>Подтвердить и нарезать</button>}
          <form className="revision-form" key={`revision:${job.job_id}:${job.result?.revision ?? 0}`} hidden={!(
          ((job.status === 'review' || job.status === 'approved') && job.result?.revision === job.revision) ||
          (job.status === 'failed' && (job.revision > 1 ||
            ['DOES_NOT_FIT', 'PLATE_LAYOUT_NOT_FOUND', 'SUPPORT_REQUIRED'].includes(job.error?.code ?? '')))
        )} onSubmit={event => {
            event.preventDefault()
            const form = new FormData(event.currentTarget)
            const prompt = String(form.get('revision_prompt') ?? '').trim() || job.prompt
            const profile_id = String(form.get('revision_profile') ?? '') || undefined
            const model_counts = form.getAll('revision_count').map(Number)
            void update('revise', { prompt, profile_id, ...(model_counts.length ? resizeCopies(job, model_counts) : {}) })
          }}>
            <label>Что изменить?
              <textarea name="revision_prompt" rows={2} maxLength={4000} placeholder="Например, увеличь заполнение до 40%." />
            </label>
            <details>
              <summary>Количество экземпляров</summary>
              {job.models?.map((name, index) => job.removed_model_ids?.includes(index) ? <input key={index} type="hidden" name="revision_count" value="0" /> : <label key={index}>{name}
                <input type="number" name="revision_count" min={0} max={MAX_INSTANCES} required defaultValue={instanceCounts(job)[index]} />
              </label>)}
            </details>
            <label>Профиль для следующей раскладки
              <select name="revision_profile" defaultValue="">
                <option value="">Сохранить текущий профиль</option>
                <ProfileOptions profiles={profiles.filter(profile => profile.id !== job.profile_id)} />
              </select>
            </label>
            <button disabled={pending}>Отправить правки</button>
          </form>
        {job.artifacts && <div className="downloads">{job.artifacts.map(name =>
          <a key={name} href={`/api/jobs/${job.job_id}/artifacts/${name}`}>Скачать {name}</a>,
        )}</div>}
        {job.result && <form key={job.job_id} className="revision-form" onSubmit={addModels}
          hidden={!editable && job.status !== 'failed'}>
          <h3>Добавить детали в проект</h3>
          <label className="upload-zone" onDragOver={e => e.preventDefault()} onDrop={e => {
            e.preventDefault()
            if (!pending) setAddFiles([...addFiles, ...Array.from(e.dataTransfer.files)])
          }}>
            Выбрать или перетащить модели
            <input className="upload-input" type="file" name="model" accept=".stl,.3mf,.step,.stp" multiple disabled={pending}
              onChange={e => {
                setAddFiles([...addFiles, ...Array.from(e.target.files ?? [])])
                e.target.value = ''
              }} />
          </label>
          {addFiles.length > 0 && <ul className="upload-list">{addFiles.map((file, i) => <li key={i}>
            <span>{file.name}</span><button type="button" className="secondary" disabled={pending}
              onClick={() => setAddFiles(addFiles.filter((_, n) => n !== i))}>Убрать</button>
          </li>)}</ul>}
          <label>Стол для новых моделей<select name="plate_id" value={uploadTarget}
            onChange={event => setUploadPlate(event.target.value)}>
            <option value="">Автоматически</option>
            {uploadPlates.map(plate =>
              <option value={plate.id} key={plate.id}>Стол {plate.id}{plate.instance_count ? '' : ' · пустой'}</option>)}
          </select></label>
          <button type="submit" className="secondary" disabled={pending || !addFiles.length}>Добавить файлы</button>
        </form>}
      </section>}
      <form ref={composer} onSubmit={submit} className="composer"
        hidden={restoring || (!!job && ((job.status !== 'failed' && job.status !== 'cancelled') || !!job.result))}>
        <fieldset disabled={pending || live}>
          <h2>Новый проект печати</h2>
          <label>Профиль принтера и материала
            <select name="profile_id" required value={profileId} onChange={event => setProfileId(event.target.value)}>
              {!profiles.length && <option value="">{loadingProfiles ? 'Загрузка профилей…' : 'Нет доступных профилей'}</option>}
              <ProfileOptions profiles={profiles} />
            </select>
          </label>
          <label className="upload-zone" onDragOver={event => event.preventDefault()} onDrop={event => {
            event.preventDefault()
            if (!pending && !live && !previewing) chooseFiles(event.dataTransfer.files)
          }}>
            Модели STL, 3MF или STEP
            <span>Перетащите файлы сюда или выберите их</span>
            <input className="upload-input" type="file" name="model" accept=".stl,.3mf,.step,.stp" multiple disabled={previewing}
              aria-label="Выбрать файлы" onChange={event => {
                if (event.target.files?.length) chooseFiles(event.target.files)
                event.target.value = ''
              }} />
            <span className="upload-choice">Выбрать файлы</span>
            <span aria-live="polite">{files.length ? `Добавлено файлов: ${files.length}` : 'Файлы пока не добавлены'}</span>
          </label>
          {files.length > 0 && <ul className="upload-list">{files.map(({ file, count }, index) => <li key={index}>
            <span>{file.name}</span>
            <label>Копий <input type="number" min={1} max={MAX_INSTANCES} required value={count} onChange={event => {
              const next = event.target.valueAsNumber
              setFiles(current => current.map((item, position) => position === index ? { ...item, count: next } : item))
            }} /></label>
            <button type="button" className="secondary" disabled={previewing} onClick={() => void showUpload(file)}>Предпросмотр</button>
            <button type="button" className="secondary" disabled={previewing} onClick={() => {
              setFiles(current => current.filter((_, position) => position !== index))
              setPreviewUrl(undefined)
            }}>Убрать</button>
          </li>)}</ul>}
          {previewing && <p role="status">Подготовка предпросмотра модели…</p>}
          {previewUrl && <Suspense fallback={<p>Загрузка 3D-предпросмотра…</p>}>
            <ModelPreview key={previewUrl} url={previewUrl} />
          </Suspense>}
          <label>Пожелания к печати
            <textarea name="prompt" rows={3} maxLength={4000} required
              placeholder="Например, нужна прочность вдоль оси X. Предпочтительное заполнение — 25%." />
          </label>
          <button disabled={!profileId || previewing}>Подготовить проект</button>
        </fieldset>
      </form>
      {error && <p role="alert">{error}</p>}
    </main>
  )
}
