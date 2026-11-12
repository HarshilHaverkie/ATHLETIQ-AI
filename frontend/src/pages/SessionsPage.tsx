import React, { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useNavigate } from 'react-router-dom'
import { ArrowUpRight, PlusCircle } from 'lucide-react'
import { apiFetch } from '@/api/client'
import { Badge, Button, Card, CardHeader, EmptyState } from '@/components/ui'
import { useAuth } from '@/hooks/useAuth'
import type { SessionSummary } from '@/types'

export function SessionsPage() {
  const { user } = useAuth()
  const navigate = useNavigate()
  const [activityFilter, setActivityFilter] = useState('')
  const [statusFilter, setStatusFilter] = useState('')

  const { data: sessions = [], isLoading } = useQuery({
    queryKey: ['sessions', activityFilter, statusFilter],
    queryFn: () => {
      const qs = new URLSearchParams()
      if (activityFilter) qs.set('activity_slug', activityFilter)
      if (statusFilter) qs.set('status', statusFilter)
      const q = qs.toString()
      return apiFetch<SessionSummary[]>(`/sessions${q ? `?${q}` : ''}`)
    },
    refetchInterval: (query) => {
      const rows = query.state.data
      if (!rows) return false
      return rows.some((r) => r.status === 'queued' || r.status === 'processing') ? 2500 : false
    },
  })

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-[#172554]">Analysis Sessions</h1>
          <p className="text-xs text-slate-500">
            Browse live video analyses and precomputed sample sessions across sports.
          </p>
        </div>
        {(user?.role === 'admin' || user?.role === 'coach') && (
          <Button onClick={() => navigate('/analysis/new')}>
            <PlusCircle className="h-4 w-4" />
            New Analysis
          </Button>
        )}
      </div>

      <Card className="p-4">
        <div className="flex flex-wrap items-center gap-3">
          <select
            value={activityFilter}
            onChange={(e) => setActivityFilter(e.target.value)}
            className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs"
          >
            <option value="">All Activities</option>
            <option value="squat">Squat Analysis</option>
            <option value="running">Running Analysis</option>
            <option value="cricket_batting">Cricket Batting</option>
            <option value="badminton_overhead">Badminton Overhead</option>
            <option value="jump_landing">Jump &amp; Landing</option>
          </select>
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs"
          >
            <option value="">All Statuses</option>
            <option value="completed">Completed</option>
            <option value="partially_completed">Partially Completed</option>
            <option value="processing">Processing</option>
            <option value="failed">Failed</option>
          </select>
        </div>
      </Card>

      <Card>
        <CardHeader title={`Sessions (${sessions.length})`} />
        {isLoading ? (
          <p className="p-5 text-xs text-slate-500">Loading sessions...</p>
        ) : sessions.length === 0 ? (
          <div className="p-6">
            <EmptyState
              title="No sessions match current filters"
              description="Clear filters or upload a sports video to run a new biomechanical analysis."
            />
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-[11px] uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-2.5">Session</th>
                  <th className="px-4 py-2.5">Athlete</th>
                  <th className="px-4 py-2.5">Activity</th>
                  <th className="px-4 py-2.5">View</th>
                  <th className="px-4 py-2.5">Pose</th>
                  <th className="px-4 py-2.5">Status</th>
                  <th className="px-4 py-2.5 text-right">Open</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {sessions.map((s) => (
                  <tr
                    key={s.id}
                    onClick={() => navigate(`/sessions/${s.id}`)}
                    className="cursor-pointer hover:bg-slate-50"
                  >
                    <td className="px-4 py-3">
                      <div className="flex items-center gap-2">
                        <span className="font-semibold text-[#172554]">{s.title}</span>
                        {s.is_demo && <Badge tone="demo">Demo Sample</Badge>}
                      </div>
                      <span className="text-[11px] text-slate-500">
                        {new Date(s.recorded_at).toLocaleDateString()}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-slate-700">{s.athlete_name}</td>
                    <td className="px-4 py-3 text-slate-700">{s.activity_name}</td>
                    <td className="px-4 py-3 capitalize text-slate-600">{s.camera_angle}</td>
                    <td className="px-4 py-3">
                      <Badge tone={s.has_3d_pose ? 'blue' : 'neutral'}>
                        {s.has_3d_pose ? '2D + 3D' : '2D'}
                      </Badge>
                    </td>
                    <td className="px-4 py-3">
                      <Badge tone={s.status === 'failed' ? 'warn' : 'neutral'}>
                        {s.status} {s.status === 'processing' ? `(${s.job_progress_pct}%)` : ''}
                      </Badge>
                    </td>
                    <td className="px-4 py-3 text-right">
                      <Button size="sm" variant="outline">
                        Workspace <ArrowUpRight className="h-3.5 w-3.5" />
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

