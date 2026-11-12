import React, { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useAuth } from '@/hooks/useAuth'
import { Button, Card } from '@/components/ui'

const DEMO_ACCOUNTS = [
  { label: 'Coach', email: 'coach@athletiq.ai' },
  { label: 'Admin', email: 'admin@athletiq.ai' },
  { label: 'Athlete', email: 'athlete@athletiq.ai' },
  { label: 'Viewer', email: 'viewer@athletiq.ai' },
]

export function LoginPage() {
  const { login } = useAuth()
  const navigate = useNavigate()
  const [email, setEmail] = useState('coach@athletiq.ai')
  const [password, setPassword] = useState('AthletiQ2026!')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError(null)
    setBusy(true)
    try {
      await login(email, password)
      navigate('/')
    } catch (err: any) {
      setError(err?.message || 'Sign in failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-[#172554] px-4 py-12">
      <div className="w-full max-w-md space-y-6">
        <div className="text-center text-white">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl bg-[#3B82F6] text-lg font-bold">
            AQ
          </div>
          <h1 className="mt-4 text-2xl font-bold tracking-tight">AthletiQ AI</h1>
          <p className="mt-1 text-sm text-blue-200">
            Understand Movement. Improve Performance.
          </p>
          <p className="mt-1 text-xs text-blue-300/80">
            Haverkie AI Sports Biomechanics Platform
          </p>
        </div>

        <Card className="p-6">
          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label className="block text-xs font-semibold text-[#172554]">
                Workspace Email
              </label>
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-[#3B82F6] focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-semibold text-[#172554]">
                Password
              </label>
              <input
                type="password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-[#3B82F6] focus:outline-none"
              />
            </div>

            {error && (
              <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
                {error}
              </div>
            )}

            <Button type="submit" disabled={busy} className="w-full">
              {busy ? 'Signing in...' : 'Sign In to Workspace'}
            </Button>
          </form>

          <div className="mt-5 border-t border-slate-100 pt-4">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              Demo Environment Accounts
            </p>
            <div className="mt-2 grid grid-cols-2 gap-2">
              {DEMO_ACCOUNTS.map((acc) => (
                <button
                  key={acc.email}
                  type="button"
                  onClick={() => {
                    setEmail(acc.email)
                    setPassword('AthletiQ2026!')
                  }}
                  className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-left text-xs hover:border-[#3B82F6] hover:bg-blue-50/40"
                >
                  <span className="font-semibold text-[#172554]">{acc.label}</span>
                  <span className="block truncate text-[10px] text-slate-500">{acc.email}</span>
                </button>
              ))}
            </div>
          </div>
        </Card>
      </div>
    </div>
  )
}

