import { useEffect, useRef, useState } from 'react'

export default function Composer({ disabled, onSend }) {
  const [text, setText] = useState('')
  const input = useRef(null)

  useEffect(() => {
    if (!disabled) input.current.focus()
  }, [disabled])

  function submit(event) {
    event.preventDefault()
    const question = text.trim()
    if (question.length < 2 || disabled) return
    onSend(question)
    setText('')
  }

  return (
    <form className="composer" onSubmit={submit}>
      <input
        ref={input}
        value={text}
        maxLength={500}
        onChange={(event) => setText(event.target.value)}
        placeholder="Type your question"
        aria-label="Your question"
      />
      <button type="submit" disabled={disabled || text.trim().length < 2}>
        Ask
      </button>
    </form>
  )
}
