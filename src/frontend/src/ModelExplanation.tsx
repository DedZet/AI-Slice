import { Fragment } from 'react'

function inline(text: string) {
  return text.split(/(\*\*[^*\n]+\*\*|`[^`\n]+`)/g).map((part, index) => {
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4)
      return <strong key={index}>{part.slice(2, -2)}</strong>
    if (part.startsWith('`') && part.endsWith('`') && part.length > 2)
      return <code key={index}>{part.slice(1, -1)}</code>
    return part
  })
}

export default function ModelExplanation({ text }: { text: string }) {
  const blocks: { kind: 'heading' | 'paragraph' | 'ol' | 'ul'; lines: string[]; start?: number }[] = []
  let separated = true
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim()
    if (!line) { separated = true; continue }
    const heading = /^#{1,6}\s+(.+)$/.exec(line)
    const item = /^(?:[-*+]\s+|(\d{1,6})[.)]\s+)(.+)$/.exec(line)
    const kind = heading ? 'heading' : item ? (item[1] ? 'ol' : 'ul') : 'paragraph'
    const content = heading?.[1] ?? item?.[2] ?? line
    const previous = blocks.at(-1)
    if (previous?.kind === kind && kind !== 'heading' && (!separated || kind === 'ul' || kind === 'ol')) {
      previous.lines.push(content)
    } else {
      blocks.push({ kind, lines: [content], start: item?.[1] ? Number(item[1]) : undefined })
    }
    separated = false
  }
  return <div className="model-explanation">{blocks.map(({ kind, lines, start }, index) => {
    if (kind === 'heading') return <h3 key={index}>{inline(lines[0])}</h3>
    if (kind === 'paragraph') return <p key={index}>{lines.map((line, i) =>
      <Fragment key={i}>{i > 0 && <br />}{inline(line)}</Fragment>)}</p>
    const List = kind
    return <List key={index} start={start}>{lines.map((line, i) => <li key={i}>{inline(line)}</li>)}</List>
  })}</div>
}
