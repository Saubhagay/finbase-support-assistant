// Empty when the backend serves the built frontend, or through the dev proxy.
const BASE = import.meta.env.VITE_API_URL ?? ''

export async function askQuestion(question, history, signal) {
  let response
  try {
    response = await fetch(`${BASE}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, history }),
      signal,
    })
  } catch (error) {
    if (error.name === 'AbortError') throw error
    throw new Error('Could not reach the server. Check your connection and try again.')
  }
  if (!response.ok) {
    throw new Error(
      response.status === 422
        ? 'Please enter a question of up to 500 characters.'
        : 'Something went wrong on our side. Please try again.',
    )
  }
  return response.json()
}

export const pdfLink = (source) => `${BASE}/documents/${source.file}#page=${source.page}`
