const TOKEN_KEY = 'athletiq_access_token'
const REFRESH_KEY = 'athletiq_refresh_token'

export function getAccessToken(): string | null {
  return localStorage.getItem(TOKEN_KEY)
}

export function setTokens(access: string, refresh: string): void {
  localStorage.setItem(TOKEN_KEY, access)
  localStorage.setItem(REFRESH_KEY, refresh)
}

export function clearTokens(): void {
  localStorage.removeItem(TOKEN_KEY)
  localStorage.removeItem(REFRESH_KEY)
}

export async function apiFetch<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const token = getAccessToken()
  const headers = new Headers(options.headers || {})
  if (token) {
    headers.set('Authorization', `Bearer ${token}`)
  }
  if (!(options.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }

  const res = await fetch(`/api/v1${path}`, {
    ...options,
    headers,
  })

  if (!res.ok) {
    let detail = `Request failed (${res.status})`
    try {
      const err = await res.json()
      detail = err.detail || detail
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail)
  }
  if (res.status === 204) {
    return undefined as T
  }
  return res.json() as Promise<T>
}

export function streamVideoUrl(videoId: string, kind: 'original' | 'annotated' | 'thumbnail' = 'original'): string {
  const token = getAccessToken() || ''
  return `/api/v1/videos/${videoId}/stream?kind=${kind}&token=${encodeURIComponent(token)}`
}

export function downloadReportUrl(reportId: string): string {
  const token = getAccessToken() || ''
  return `/api/v1/reports/${reportId}/download?token=${encodeURIComponent(token)}`
}

