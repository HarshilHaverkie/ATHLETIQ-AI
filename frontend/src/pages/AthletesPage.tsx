import React, { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useNavigate } from 'react-router-dom'
import { Plus, TrendingUp } from 'lucide-react'
import { apiFetch } from '@/api/client'
import { Badge, Button, Card, CardHeader } from '@/components/ui'
import { useAuth } from '@/hooks/useAuth'
import type { Athlete } from '@/types'

export function AthletesPage() {
  const { user } = useAuth()
  const navigate = useNavigate()
  const qc = useQueryClient()
  const [showForm, setShowForm] = useState(false)
  const [fullName, setFullName] = useState('')
  const [primarySport, setPrimarySport] = useState('Strength & Conditioning')
  const [dominantSide, setDominantSide] = useState('right')
  const [heightCm, setHeightCm] = useState('')
  const [isMinor, setIsMinor] = useState(false)
  const [guardianName, setGuardianName] = useState('')
  const [consentStatus, setConsentStatus] = useState('not_required')
  const [err, setErr] = useState<string | null>(null)

  const { data: athletes = [], isLoading } = useQuery({
    queryKey: ['athletes'],
    queryFn: () => apiFetch<Athlete[]>('/athletes'),
  })

  const createMut = useMutation({
    mutationFn: () =>
      apiFetch<Athlete>('/athletes', {
        method: 'POST',
        body: JSON.stringify({
          full_name: fullName,
          primary_sport: primarySport,
          dominant_side: dominantSide,
          height_cm: heightCm ? Number(heightCm) : null,
          is_minor: isMinor,
          guardian_name: isMinor ? guardianName : null,
          guardian_consent_status: isMinor ? consentStatus : 'not_required',
        }),
      }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['athletes'] })
      qc.invalidateQueries({ queryKey: ['dashboard'] })
      setShowForm(false)
      setFullName('')
      setErr(null)
    },
    onError: (e: any) => setErr(e?.message || 'Failed to create athlete'),
  })

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-[#172554]">Athletes</h1>
          <p className="text-xs text-slate-500">
            Manage workspace athletes, guardian consent compliance, and progression tracking.
          </p>
        </div>
        {(user?.role === 'admin' || user?.role === 'coach') && (
          <Button onClick={() => setShowForm((v) => !v)}>
            <Plus className="h-4 w-4" />
            {showForm ? 'Close Form' : 'Register Athlete'}
          </Button>
        )}
      </div>

      {showForm && (
        <Card className="p-5">
          <h2 className="text-sm font-semibold text-[#172554]">New Athlete Profile</h2>
          <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-3">
            <div>
              <label className="block text-xs font-medium text-slate-700">Full Name</label>
              <input
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                placeholder="e.g. Jordan Patel"
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-700">Primary Sport</label>
              <input
                value={primarySport}
                onChange={(e) => setPrimarySport(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-700">Dominant Side</label>
              <select
                value={dominantSide}
                onChange={(e) => setDominantSide(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              >
                <option value="right">Right</option>
                <option value="left">Left</option>
                <option value="ambidextrous">Ambidextrous</option>
                <option value="unknown">Unknown</option>
              </select>
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-700">Height (cm, optional)</label>
              <input
                type="number"
                value={heightCm}
                onChange={(e) => setHeightCm(e.target.value)}
                placeholder="176"
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>
            <div className="flex items-center gap-2 pt-5">
              <input
                id="is_minor"
                type="checkbox"
                checked={isMinor}
                onChange={(e) => {
                  setIsMinor(e.target.checked)
                  setConsentStatus(e.target.checked ? 'granted' : 'not_required')
                }}
              />
              <label htmlFor="is_minor" className="text-xs font-medium text-slate-700">
                Minor Athlete (Requires Guardian Consent)
              </label>
            </div>
            {isMinor && (
              <div>
                <label className="block text-xs font-medium text-slate-700">Guardian Name &amp; Status</label>
                <div className="mt-1 flex gap-2">
                  <input
                    value={guardianName}
                    onChange={(e) => setGuardianName(e.target.value)}
                    placeholder="Guardian full name"
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                  />
                  <select
                    value={consentStatus}
                    onChange={(e) => setConsentStatus(e.target.value)}
                    className="rounded-lg border border-slate-300 px-2 py-2 text-xs"
                  >
                    <option value="granted">Granted</option>
                    <option value="pending">Pending</option>
                  </select>
                </div>
              </div>
            )}
          </div>
          {err && <p className="mt-3 text-xs text-red-600">{err}</p>}
          <div className="mt-4 flex justify-end gap-2">
            <Button variant="outline" onClick={() => setShowForm(false)}>Cancel</Button>
            <Button
              disabled={createMut.isPending || fullName.trim().length < 2}
              onClick={() => createMut.mutate()}
            >
              {createMut.isPending ? 'Saving...' : 'Save Athlete'}
            </Button>
          </div>
        </Card>
      )}

      <Card>
        <CardHeader title={`Athlete Roster (${athletes.length})`} />
        {isLoading ? (
          <p className="p-5 text-xs text-slate-500">Loading athletes...</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-[11px] uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-2.5">Name</th>
                  <th className="px-4 py-2.5">Sport</th>
                  <th className="px-4 py-2.5">Dominant Side</th>
                  <th className="px-4 py-2.5">Consent</th>
                  <th className="px-4 py-2.5">Type</th>
                  <th className="px-4 py-2.5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {athletes.map((a) => (
                  <tr key={a.id} className="hover:bg-slate-50">
                    <td className="px-4 py-3 font-semibold text-[#172554]">{a.full_name}</td>
                    <td className="px-4 py-3 text-slate-600">{a.primary_sport}</td>
                    <td className="px-4 py-3 capitalize text-slate-600">{a.dominant_side}</td>
                    <td className="px-4 py-3">
                      <Badge tone={a.is_minor ? 'blue' : 'neutral'}>
                        {a.is_minor ? `Minor: ${a.guardian_consent_status}` : 'Adult'}
                      </Badge>
                    </td>
                    <td className="px-4 py-3">
                      {a.is_demo ? <Badge tone="demo">Demo</Badge> : <Badge tone="blue">Live</Badge>}
                    </td>
                    <td className="px-4 py-3 text-right">
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={() => navigate(`/performance/progress?athlete=${a.id}`)}
                      >
                        <TrendingUp className="h-3.5 w-3.5" />
                        Progress
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  )
}

