import { useEffect, useRef, useState } from 'react'
import { askQuestion } from './api'
import Composer from './components/Composer'
import Message from './components/Message'
import SourcePanel from './components/SourcePanel'
import Topics from './components/Topics'

export default function App() {
  const [messages, setMessages] = useState([])
  const [pending, setPending] = useState(false)
  const [error, setError] = useState(null)
  const [openSource, setOpenSource] = useState(null)
  const request = useRef(null)
  const end = useRef(null)

  useEffect(() => {
    if (messages.length > 0) end.current?.scrollIntoView({ block: 'end' })
  }, [messages, pending, error])

  async function send(question, earlier = messages) {
    const history = earlier.slice(-6).map(({ role, content }) => ({ role, content }))
    setMessages([...earlier, { role: 'user', content: question }])
    setError(null)
    setPending(true)
    request.current = new AbortController()
    try {
      const reply = await askQuestion(question, history, request.current.signal)
      setMessages((current) => [
        ...current,
        {
          role: 'assistant',
          content: reply.answer,
          status: reply.status,
          sources: reply.sources,
          searchQuery: reply.search_query === question ? '' : reply.search_query,
        },
      ])
    } catch (failure) {
      if (failure.name === 'AbortError') return
      setError(failure.message)
    }
    setPending(false)
  }

  function retry() {
    send(messages.at(-1).content, messages.slice(0, -1))
  }

  function reset() {
    request.current?.abort()
    setMessages([])
    setError(null)
    setPending(false)
    setOpenSource(null)
  }

  return (
    <div className={openSource ? 'app with-panel' : 'app'}>
      <header>
        <span className="brand">FinBase</span> Support
        {messages.length > 0 && (
          <button type="button" className="link" onClick={reset}>
            New conversation
          </button>
        )}
      </header>

      <main>
        <div className="conversation" aria-live="polite">
          {messages.length === 0 ? (
            <Topics onPick={(question) => send(question)} />
          ) : (
            messages.map((message, index) => (
              <Message
                key={index}
                message={message}
                openSource={openSource}
                onOpenSource={setOpenSource}
              />
            ))
          )}
          {pending && <p className="pending">Checking the policy documents…</p>}
          {error && (
            <p className="error" role="alert">
              {error}{' '}
              <button type="button" className="link" onClick={retry}>
                Try again
              </button>
            </p>
          )}
          <div ref={end} />
        </div>
        <Composer disabled={pending} onSend={(question) => send(question)} />
      </main>

      {openSource && <SourcePanel source={openSource} onClose={() => setOpenSource(null)} />}
    </div>
  )
}
