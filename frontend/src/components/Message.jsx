import { sourceTitle } from '../sources'

/** The model may only use plain sentences and "- " lists, so this is all we need. */
function AnswerText({ text }) {
  const blocks = []
  for (const line of text.split('\n').map((l) => l.trim()).filter(Boolean)) {
    if (line.startsWith('- ')) {
      if (!Array.isArray(blocks.at(-1))) blocks.push([])
      blocks.at(-1).push(line.slice(2))
    } else {
      blocks.push(line)
    }
  }
  return blocks.map((block, index) =>
    Array.isArray(block) ? (
      <ul key={index}>
        {block.map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ul>
    ) : (
      <p key={index}>{block}</p>
    ),
  )
}

export default function Message({ message, openSource, onOpenSource }) {
  if (message.role === 'user') return <p className="question">{message.content}</p>

  return (
    <article className={`answer ${message.status}`}>
      {message.searchQuery && <p className="searched">Searched for: {message.searchQuery}</p>}
      <AnswerText text={message.content} />
      {message.sources.length > 0 && (
        <ol className="sources" aria-label="Sources">
          {message.sources.map((source) => (
            <li key={`${source.section}${source.faq}${source.excerpt}`}>
              <button
                type="button"
                aria-pressed={source === openSource}
                onClick={() => onOpenSource(source)}
              >
                <strong>{source.document}</strong> {sourceTitle(source)}
              </button>
            </li>
          ))}
        </ol>
      )}
    </article>
  )
}
