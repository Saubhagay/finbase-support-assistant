import { useEffect } from 'react'
import { pdfLink } from '../api'
import { sourceTitle } from '../sources'

export default function SourcePanel({ source, onClose }) {
  useEffect(() => {
    const onKey = (event) => event.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <aside aria-label="Source">
      <button type="button" className="link close" onClick={onClose}>
        Close
      </button>
      <h2>{source.document}</h2>
      <p>{sourceTitle(source)}</p>
      {source.note && <p className="note">{source.note}</p>}
      <div className="excerpt">
        {source.excerpt.split('\n').map((line, index) => (
          <p key={index}>{line}</p>
        ))}
      </div>
      <dl>
        {source.clause && (
          <>
            <dt>Clause</dt>
            <dd>{source.clause}</dd>
          </>
        )}
        <dt>Match with question</dt>
        <dd>{Math.round(source.similarity * 100)}%</dd>
      </dl>
      <a href={pdfLink(source)} target="_blank" rel="noreferrer">
        Open {source.file} at page {source.page}
      </a>
    </aside>
  )
}
