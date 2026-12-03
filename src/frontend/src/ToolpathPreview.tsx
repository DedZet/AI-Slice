import { useEffect, useRef, useState } from 'react'

type Props = {
  plate: number
  url: string
  bedOrigin?: [number, number]
  bedSize?: [number, number, number]
}

type ToolpathLayer = { extrusion: number[]; support: number[]; travel: number[] }

async function load<T>(url: string, signal: AbortSignal): Promise<T> {
  const response = await fetch(url, { signal })
  const data = await response.json()
  if (!response.ok) {
    throw new Error(typeof data.detail === 'string' ? data.detail : data.detail?.message ?? 'Траектории недоступны.')
  }
  return data as T
}

export default function ToolpathPreview({ plate, url, bedOrigin, bedSize }: Props) {
  const [layers, setLayers] = useState<(number | null)[]>()
  const [selected, setSelected] = useState(1)
  const [renderedLayer, setRenderedLayer] = useState<{ index: number; paths: ToolpathLayer }>()
  const [fit, setFit] = useState(true)
  const [travel, setTravel] = useState(false)
  const [error, setError] = useState('')
  const canvas = useRef<HTMLCanvasElement>(null)
  const [bedX, bedY] = bedOrigin ?? [0, 0]
  const [bedWidth, bedDepth] = bedSize ?? [220, 220, 0]

  useEffect(() => {
    const request = new AbortController()
    load<{ layers: (number | null)[] }>(url, request.signal).then(data => setLayers(data.layers)).catch((reason: Error) => {
      if (!request.signal.aborted) setError(reason.message)
    })
    return () => request.abort()
  }, [url])

  useEffect(() => {
    if (!layers) return
    const request = new AbortController()
    load<ToolpathLayer>(`${url}?layer=${selected}`, request.signal).then(paths => {
      setRenderedLayer({ index: selected, paths })
      setError('')
    }).catch((reason: Error) => {
      if (!request.signal.aborted) setError(reason.message)
    })
    return () => request.abort()
  }, [url, layers, selected])

  useEffect(() => {
    const element = canvas.current
    const context = element?.getContext('2d')
    if (!element || !context) return
    if (renderedLayer?.index !== selected) {
      context.clearRect(0, 0, element.width, element.height)
      return
    }
    const { paths } = renderedLayer

    let minX = bedX, minY = bedY, plotWidth = bedWidth, plotDepth = bedDepth
    if (fit) {
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity
      for (const lines of [paths.extrusion, paths.support]) {
        for (let i = 0; i < lines.length; i += 2) {
          x0 = Math.min(x0, lines[i]); x1 = Math.max(x1, lines[i])
          y0 = Math.min(y0, lines[i + 1]); y1 = Math.max(y1, lines[i + 1])
        }
      }
      if (Number.isFinite(x0)) {
        const pad = Math.max(1, Math.max(x1 - x0, y1 - y0) * .06)
        minX = x0 - pad; minY = y0 - pad
        plotWidth = x1 - x0 + 2 * pad; plotDepth = y1 - y0 + 2 * pad
      }
    }

    function draw() {
      if (!element || !context) return
      const { width, height } = element.getBoundingClientRect()
      if (!width || !height) return
      const density = Math.min(window.devicePixelRatio || 1, 2)
      element.width = Math.round(width * density)
      element.height = Math.round(height * density)
      context.scale(density, density)
      const scale = Math.min((width - 48) / plotWidth, (height - 44) / plotDepth)
      if (scale <= 0) return
      const left = (width - plotWidth * scale) / 2
      const top = (height - plotDepth * scale) / 2
      const x = (mm: number) => left + (mm - minX) * scale
      const y = (mm: number) => top + (plotDepth - mm + minY) * scale
      context.fillStyle = '#16263a'
      context.fillRect(left, top, plotWidth * scale, plotDepth * scale)
      context.strokeStyle = '#536b87'
      context.strokeRect(left, top, plotWidth * scale, plotDepth * scale)
      context.fillStyle = '#bdcde1'
      context.font = '12px system-ui'
      context.fillText('X →', left + plotWidth * scale - 23, top + plotDepth * scale + 15)
      context.fillText('Y ↑', left, top - 4)
      context.save()
      context.beginPath()
      context.rect(left, top, plotWidth * scale, plotDepth * scale)
      context.clip()
      context.strokeStyle = '#2c4058'
      const step = 10 ** Math.ceil(Math.log10(20 / scale))
      context.beginPath()
      for (let v = Math.ceil(minX / step) * step; v < minX + plotWidth; v += step) {
        context.moveTo(x(v), top); context.lineTo(x(v), top + plotDepth * scale)
      }
      for (let v = Math.ceil(minY / step) * step; v < minY + plotDepth; v += step) {
        context.moveTo(left, y(v)); context.lineTo(left + plotWidth * scale, y(v))
      }
      context.stroke()
      const stroke = (values: number[], color: string, weight: number) => {
        context.beginPath()
        for (let index = 0; index < values.length; index += 4) {
          context.moveTo(x(values[index]), y(values[index + 1]))
          context.lineTo(x(values[index + 2]), y(values[index + 3]))
        }
        context.strokeStyle = color
        context.lineWidth = weight
        context.stroke()
      }
      if (travel) {
        context.setLineDash([4, 3])
        stroke(paths.travel, '#a8bbdc', 1)
        context.setLineDash([])
      }
      stroke(paths.extrusion, '#72e1d3', 1.35)
      stroke(paths.support, '#ffbe72', 1.5)
      context.restore()
    }

    const resize = new ResizeObserver(draw)
    resize.observe(element)
    draw()
    return () => resize.disconnect()
  }, [bedX, bedY, bedWidth, bedDepth, renderedLayer, selected, fit, travel])

  const height = layers?.[selected - 1]
  return (
    <figure className="preview toolpaths">
      <h3>Слои печати · стол {plate}</h3>
      {error && <p role="alert">{error}</p>}
      {!layers && !error && <p role="status">Читаем траектории из G-code…</p>}
      {layers && <>
        <label>Слой {selected} из {layers.length}{height != null && ` · Z ${height.toLocaleString('ru-RU')} мм`}
          <input type="range" min={1} max={layers.length} value={selected} onChange={event => setSelected(event.target.valueAsNumber)} />
        </label>
        <div className="layer-tools"><div>
          <button type="button" className="secondary" disabled={selected <= 1} onClick={() => setSelected(selected - 1)}>Предыдущий слой</button>
          <button type="button" className="secondary" disabled={selected >= layers.length} onClick={() => setSelected(selected + 1)}>Следующий слой</button>
        </div><button type="button" className="secondary" onClick={() => setFit(!fit)}>{fit ? 'Показать весь стол' : 'Приблизить слой'}</button></div>
        <label className="travel-toggle"><input type="checkbox" checked={travel} onChange={event => setTravel(event.target.checked)} />
          Показывать перемещения без экструзии
        </label>
        <canvas ref={canvas} className="toolpath-canvas" aria-label="Траектории выбранного слоя" />
        <div className="path-key"><span><i />Печать</span><span><i className="support-line" />Поддержки</span>
          {travel && <span><i className="travel-line" />Холостой ход</span>}</div>
        <figcaption>{renderedLayer?.index === selected ? 'Вид сверху · траектории OrcaSlicer.'
          : error ? 'Слой недоступен.' : 'Загружаем слой…'}</figcaption>
      </>}
    </figure>
  )
}
