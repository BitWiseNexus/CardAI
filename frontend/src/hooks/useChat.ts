import { useState, useCallback, useRef } from 'react'

export interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  isStreaming?: boolean
  isError?: boolean
  /** Set when the stream broke after some text arrived — shown under the answer. */
  errorNote?: string
}

export type Region = 'US' | 'IN' | 'BOTH'

const API_BASE = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'
const API_URL = `${API_BASE}/api/chat`

function uid() {
  return Math.random().toString(36).slice(2, 10)
}

export function useChat(region: Region = 'US') {
  const [messages, setMessages] = useState<Message[]>([])
  const [isLoading, setIsLoading] = useState(false)
  /** Pipeline stage from the server ("Checking live card data…"). */
  const [status, setStatus] = useState<string | null>(null)

  const abortRef = useRef<AbortController | null>(null)
  // sendMessage reads history through a ref so its identity stays stable —
  // depending on `messages` re-created it on every streamed token, which
  // re-rendered the whole input tree hundreds of times per answer.
  const messagesRef = useRef<Message[]>([])
  const sessionRef = useRef<string>(`session-${uid()}`)

  const setMessagesSynced = useCallback(
    (updater: (prev: Message[]) => Message[]) => {
      setMessages(prev => {
        const next = updater(prev)
        messagesRef.current = next
        return next
      })
    },
    [],
  )

  const sendMessage = useCallback(async (content: string) => {
    const trimmed = content.trim()
    if (!trimmed || isLoading) return

    const userMsg: Message = { id: uid(), role: 'user', content: trimmed }
    const assistantId = uid()
    const assistantMsg: Message = { id: assistantId, role: 'assistant', content: '', isStreaming: true }

    // The server treats the transcript we send as authoritative, so history
    // must be captured before the placeholder bubble is added.
    const history = [...messagesRef.current, userMsg].map(m => ({ role: m.role, content: m.content }))

    setMessagesSynced(prev => [...prev, userMsg, assistantMsg])
    setIsLoading(true)
    setStatus(null)

    const controller = new AbortController()
    abortRef.current = controller

    let accumulated = ''
    let streamError: string | null = null

    const handleEvent = (raw: string): boolean => {
      const line = raw.trim()
      if (!line.startsWith('data:')) return false

      const payload = line.slice(5).trim()
      if (payload === '[DONE]') return true

      let parsed: {
        token?: string
        stage?: string
        message?: string
        error?: string
        partial?: boolean
      }
      try {
        parsed = JSON.parse(payload)
      } catch {
        // A malformed frame is not worth destroying a good answer over.
        console.warn('CardAI: skipping unparseable SSE frame', payload.slice(0, 120))
        return false
      }

      if (parsed.stage) {
        setStatus(parsed.message ?? null)
        return false
      }

      if (parsed.error) {
        streamError = parsed.error
        // `partial` means tokens already reached the user; keep them and
        // append a note rather than replacing the answer with the error.
        if (parsed.partial && accumulated) {
          setMessagesSynced(prev =>
            prev.map(m => (m.id === assistantId ? { ...m, errorNote: parsed.error } : m)),
          )
        }
        return false
      }

      if (parsed.token) {
        accumulated += parsed.token
        setStatus(null)
        setMessagesSynced(prev =>
          prev.map(m => (m.id === assistantId ? { ...m, content: accumulated } : m)),
        )
      }
      return false
    }

    try {
      const response = await fetch(API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ messages: history, session_id: sessionRef.current, region }),
        signal: controller.signal,
      })

      if (!response.ok || !response.body) {
        throw new Error(`Server error: ${response.status}`)
      }

      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      // SSE frames do not align with network chunks. Without carrying the
      // trailing partial line over to the next read, any event split across
      // two chunks parsed as invalid JSON and blew up the whole message.
      let buffer = ''
      let done = false

      while (!done) {
        const { done: streamDone, value } = await reader.read()
        if (streamDone) break

        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop() ?? ''  // last element is an incomplete line

        for (const line of lines) {
          if (handleEvent(line)) { done = true; break }
        }
      }

      buffer += decoder.decode()
      if (buffer.trim()) handleEvent(buffer)

      if (streamError && !accumulated) throw new Error(streamError)

      setMessagesSynced(prev =>
        prev.map(m => (m.id === assistantId ? { ...m, isStreaming: false } : m)),
      )
    } catch (err) {
      if ((err as Error).name === 'AbortError') {
        setMessagesSynced(prev =>
          prev.map(m => (m.id === assistantId ? { ...m, isStreaming: false } : m)),
        )
        return
      }

      const errorText = (err as Error).message || 'Something went wrong. Please try again.'
      setMessagesSynced(prev =>
        prev.map(m =>
          m.id === assistantId
            ? accumulated
              // Never discard text the user already read.
              ? { ...m, isStreaming: false, errorNote: errorText }
              : { ...m, content: errorText, isStreaming: false, isError: true }
            : m,
        ),
      )
    } finally {
      setIsLoading(false)
      setStatus(null)
      abortRef.current = null
    }
  }, [isLoading, region, setMessagesSynced])

  const stopStreaming = useCallback(() => {
    abortRef.current?.abort()
    setIsLoading(false)
    setStatus(null)
    setMessagesSynced(prev => prev.map(m => (m.isStreaming ? { ...m, isStreaming: false } : m)))
  }, [setMessagesSynced])

  const clearChat = useCallback(() => {
    abortRef.current?.abort()
    setIsLoading(false)
    setStatus(null)
    // A new session id is what actually resets the conversation: the old one
    // kept every prior turn alive in the server's memory, so "New chat" only
    // ever cleared the screen.
    sessionRef.current = `session-${uid()}`
    messagesRef.current = []
    setMessages([])
  }, [])

  return { messages, isLoading, status, sendMessage, stopStreaming, clearChat }
}
