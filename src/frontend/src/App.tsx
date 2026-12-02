import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import './App.css'
const ModelPreview = lazy(() => import('./ModelPreview'))

type Profile = { id: string; printer: string; material: string }
type Status = 'queued' | 'running' | 'review' | 'slicing' | 'approved' | 'failed'
type ChatMessage = { role: 'user' | 'assistant'; content: string }
type Metrics = { estimated_seconds: number | null; filament_g: number | null; filament_mm: number | null }
type Plate = {
  id: number; instance_count: number; metrics?: Metrics; reused_from_revision?: number
  processing_seconds?: number
  preview_parts?: { id: string; faces: number }[]
}
type Instance = { model_id: number; name: string; instance_id?: string; copy_number?: number; plate_id?: number }
type RevisionChange = {
  prompt: string; profile_id?: string; model_counts?: number[]
  plate_assignments?: Record<string, number>; excluded_instances?: string[]
}
const MAX_FILES = 80
const MAX_INSTANCES = 120
type Result = {
  revision?: number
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
  slice_warning?: string
  metrics?: Metrics
  plates?: Plate[]
}
type Job = {
  job_id: string
  profile_id: string
  models?: string[]
  model_counts?: number[]
  plate_assignments?: Record<string, number>
  excluded_instances?: string[]
  revision: number
  history?: ChatMessage[]
  status: Status
  step?: string
  prompt: string
  error?: { code: string; message: string }
  result?: Result
  artifacts?: string[]
}

const stages: Record<string, string> = {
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

function PrintReport({ result, jobId, assignments, onMove, onRemove }: {
  result: Result; jobId: string; assignments?: Record<string, number>
  onMove?: (instance: string, plate: number | null) => void
  onRemove?: (instance: string) => void
}) {
  const { metrics, project, geometry } = result
  const { unplaced, model_id, name } = project.orientation
  const parts = project.orientation.parts ?? (model_id !== undefined && name ? [{ ...project.orientation, model_id, name }] : [])
  const plates: Plate[] = result.plates ?? [{ id: 1, instance_count: parts.length || 1 }]
  const [selected, setSelected] = useState(plates[0]?.id)
  const [highlighted, setHighlighted] = useState<string>()
  const current = plates.find(plate => plate.id === selected) ?? plates[0]
  const newPlate = Array.from({ length: MAX_INSTANCES }, (_, index) => index + 1)
    .find(id => !plates.some(plate => plate.id === id))
  return (
    <section className="report" aria-label="Отчёт подготовки">
      <h2>{result.revision ? `План печати · версия ${result.revision}` : 'Результат подготовки'}</h2>
      {project.printer && <p>{project.printer} · {project.material}</p>}
      {result.mode === 'local' && <p>Локальный режим. Параметры выбраны по геометрии и распознанным пожеланиям.</p>}
      {result.message && <details><summary>Обоснование настроек</summary><p>{result.message}</p></details>}
      {unplaced && unplaced.length > 0 && <div role="alert">
        <strong>Детали без стола</strong>
        <ul>{unplaced.map(item => <li key={item.instance_id}>{item.name} · № {item.copy_number}. {item.reason}
          {onRemove && item.instance_id && <button type="button" className="secondary"
            onClick={() => item.instance_id && onRemove(item.instance_id)}>Исключить</button>}
        </li>)}</ul>
        <p>Измените профиль, количество экземпляров или размещение перед нарезкой.</p>
      </div>}
      <div className="plate-workspace">
        {plates.length > 0 && <nav className="plate-tree" aria-label="Столы печати">
          <strong>Столы · {plates.length}</strong>
          {plates.map(plate => <details key={plate.id} open={plate.id === current?.id}>
            <summary onClick={() => { setSelected(plate.id); setHighlighted(undefined) }}>Стол {plate.id} · {plate.instance_count}</summary>
            <ul>{parts.filter(part => (part.plate_id ?? 1) === plate.id).map(part => (
              <li key={part.instance_id ?? part.model_id}>
                {part.instance_id && plate.preview_parts ? <button type="button" className="part-selector"
                  aria-pressed={highlighted === part.instance_id} onClick={() => {
                    setSelected(plate.id)
                    setHighlighted(highlighted === part.instance_id ? undefined : part.instance_id)
                  }}>{part.name}{part.copy_number ? ` · № ${part.copy_number}` : ''}</button>
                  : part.name}
                {onMove && part.instance_id && <select aria-label={`Переместить ${part.name} №${part.copy_number}`}
                  value={assignments?.[part.instance_id] ?? ''}
                  onChange={event => part.instance_id && onMove(part.instance_id, event.target.value ? Number(event.target.value) : null)}>
                  <option value="">Автоматически</option>
                  {plates.map(target => <option key={target.id} value={target.id}>Стол {target.id}</option>)}
                  {newPlate !== undefined && <option value={newPlate}>Новый стол</option>}
                </select>}
                {onRemove && part.instance_id && <button type="button" className="secondary"
                  onClick={() => part.instance_id && onRemove(part.instance_id)}>Убрать экземпляр</button>}
              </li>
            ))}</ul>
          </details>)}
        </nav>}
        <div className="plate-preview">
          {result.revision && current && <Suspense fallback={<p>Загрузка 3D-предпросмотра…</p>}>
            <ModelPreview key={`${result.revision}-${current.id}`} url={`/api/jobs/${jobId}/preview/${result.revision}.stl?plate=${current.id}`}
              bedOrigin={project.bed_origin_mm} bedSize={project.bed_size_mm}
              parts={current.preview_parts} highlighted={highlighted} />
          </Suspense>}
          {current?.metrics && <p>Стол {current.id} · <Measure value={current.metrics.estimated_seconds === null ? null : current.metrics.estimated_seconds / 60} unit="мин" />
            {' · '}<Measure value={current.metrics.filament_g} unit="г" /></p>}
          {current?.reused_from_revision && <p>Использован G-code версии {current.reused_from_revision}.</p>}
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
  const [files, setFiles] = useState<{ file: File; count: number }[]>([])
  const [previewUrl, setPreviewUrl] = useState<string>()
  const [previewing, setPreviewing] = useState(false)
  const [loadingProfiles, setLoadingProfiles] = useState(true)
  const [savedJobId] = useState(() => new URLSearchParams(location.search).get('job'))
  const [restoring, setRestoring] = useState(!!savedJobId)
  const composer = useRef<HTMLFormElement>(null)
  const live = job?.status === 'queued' || job?.status === 'running' || job?.status === 'slicing'
  const jobId = job?.job_id
  const canEdit = !!job && !pending && ['review', 'approved'].includes(job.status)

  useEffect(() => () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl)
  }, [previewUrl])

  function chooseFiles(incoming: FileList, append = false) {
    const next = [...(append ? files : []), ...Array.from(incoming, file => ({ file, count: 1 }))]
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

  async function update(action: 'approve' | 'revise', change?: RevisionChange) {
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

  async function addModels(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!job) return
    const form = new FormData(event.currentTarget)
    form.set('revision', String(job.revision))
    setPending(true)
    setError('')
    try {
      setJob(await api<Job>(`/api/jobs/${job.job_id}/models`, { method: 'POST', body: form }))
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setPending(false)
    }
  }

  return (
    <main className="workspace">
      <header><h1>AI-SLICE</h1><p>Подготовка модели к FDM-печати</p>
        {job && !pending && !live && <button type="button" className="secondary" onClick={() => {
          const url = new URL(location.href)
          url.searchParams.delete('job')
          history.replaceState(null, '', url)
          setJob(undefined)
          setFiles([])
          setPreviewUrl(undefined)
          setError('')
          composer.current?.reset()
        }}>Новый проект</button>}
      </header>
      {restoring && <p role="status">Открываем проект…</p>}
      {job && <section className="conversation" aria-label="Диалог">
        {job.history?.map((message, index) => (
          <p className={message.role === 'user' ? 'user-message' : 'assistant-message'} key={index}>{message.content}</p>
        ))}
        <p className="user-message">{job.prompt}</p>
        {job.models && job.models.length > 1 && <p>Файлы моделей · {job.models.join(', ')}</p>}
        {live && <p role="status">{job.step ? stages[job.step] : 'Задача в очереди'}</p>}
        {job.error && <p role="alert">{job.error.message} ({job.error.code})</p>}
        {job.result && (job.result.revision === job.revision || job.status === 'approved') && <PrintReport
          key={`report:${job.job_id}:${job.result.revision}`} result={job.result} jobId={job.job_id} assignments={job.plate_assignments}
          onMove={canEdit ? (instance, plate) => {
            const plate_assignments = { ...job.plate_assignments }
            if (plate === null) delete plate_assignments[instance]
            else plate_assignments[instance] = plate
            void update('revise', { prompt: job.prompt, plate_assignments })
          } : undefined}
          onRemove={canEdit ? instance => {
            const plate_assignments = { ...job.plate_assignments }
            delete plate_assignments[instance]
            void update('revise', { prompt: job.prompt, plate_assignments,
              excluded_instances: [...(job.excluded_instances ?? []), instance] })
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
            void update('revise', { prompt, profile_id, model_counts: model_counts.length ? model_counts : undefined })
          }}>
            <label>Что изменить?
              <textarea name="revision_prompt" rows={2} maxLength={4000} placeholder="Например, увеличь заполнение до 40%." />
            </label>
            <details>
              <summary>Количество экземпляров</summary>
              {job.models?.map((name, index) => <label key={index}>{name}
                <input type="number" name="revision_count" min={0} max={MAX_INSTANCES} required defaultValue={job.model_counts?.[index] ?? 1} />
              </label>)}
            </details>
            <label>Профиль для новой версии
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
        {canEdit && <form className="revision-form" onSubmit={addModels}>
          <label>Добавить файлы в проект<input type="file" name="model" accept=".stl,.3mf,.step,.stp" multiple required /></label>
          <button type="submit" className="secondary">Добавить и переразместить</button>
        </form>}
      </section>}
      <form ref={composer} onSubmit={submit} className="composer" hidden={restoring || (!!job && !(
        job.status === 'approved' || job.status === 'failed' || (job.status === 'review' && !job.result?.revision)
      ))}>
        <fieldset disabled={pending || live}>
          <label>Профиль принтера и материала
            <select name="profile_id" required value={profileId} onChange={event => setProfileId(event.target.value)}>
              {!profiles.length && <option value="">{loadingProfiles ? 'Загрузка профилей…' : 'Нет доступных профилей'}</option>}
              <ProfileOptions profiles={profiles} />
            </select>
          </label>
          <label className="upload-zone" onDragOver={event => event.preventDefault()} onDrop={event => {
            event.preventDefault()
            if (!pending && !live && !previewing) chooseFiles(event.dataTransfer.files, true)
          }}>
            Модели STL, 3MF или STEP
            <span>Перетащите файлы сюда или выберите их</span>
            <input type="file" name="model" accept=".stl,.3mf,.step,.stp" multiple disabled={previewing}
              onChange={event => event.target.files && chooseFiles(event.target.files)} />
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
