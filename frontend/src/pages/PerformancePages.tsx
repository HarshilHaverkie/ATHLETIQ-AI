import React, { useEffect, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useSearchParams } from 'react-router-dom'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Download } from 'lucide-react'
import { apiFetch, downloadReportUrl } from '@/api/client'
import { Badge, Button, Card, CardHeader } from '@/components/ui'
import type { Athlete } from '@/types'

export function AnalyticsPage() {
  const { data } = useQuery({
    queryKey: ['dashboard-analytics-page'],
    queryFn: () => apiFetch<any>('/analytics/dashboard'),
  })

  if (!data) return <div className="p-6 text-xs text-slate-500">Loading analytics...</div>

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-[#172554]">Performance Analytics</h1>
        <p className="text-xs text-slate-500">
          Aggregated session confidence, model execution throughput, and quality distribution.
        </p>
      </div>
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader title="Quality Breakdown" subtitle="Completed sessions by landmark quality" />
          <div className="h-64 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.quality_breakdown}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="quality" tick={{ fontSize: 11, fill: '#475569' }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#475569' }} />
                <Tooltip />
                <Bar dataKey="count" name="Sessions" fill="#172554" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card>
          <CardHeader title="Model Usage" subtitle="Production & demo pose models executed" />
          <div className="h-64 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.model_processing_stats.model_usage}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="model" tick={{ fontSize: 10, fill: '#475569' }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#475569' }} />
                <Tooltip />
                <Bar dataKey="sessions" name="Sessions" fill="#3B82F6" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>
    </div>
  )
}

export function ProgressTrackingPage() {
  const [params] = useSearchParams()
  const { data: athletes = [] } = useQuery({
    queryKey: ['athletes'],
    queryFn: () => apiFetch<Athlete[]>('/athletes'),
  })
  const [selectedId, setSelectedId] = useState(params.get('athlete') || '')

  useEffect(() => {
    if (!selectedId && athletes.length > 0) setSelectedId(athletes[0].id)
  }, [athletes, selectedId])

  const { data: progress } = useQuery({
    queryKey: ['athlete-progress', selectedId],
    queryFn: () => apiFetch<any>(`/analytics/progress/${selectedId}`),
    enabled: !!selectedId,
  })

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-[#172554]">Athlete Progress Tracking</h1>
          <p className="text-xs text-slate-500">
            Track longitudinal joint ROM, squat depth, and symmetry changes across sessions.
          </p>
        </div>
        <select
          value={selectedId}
          onChange={(e) => setSelectedId(e.target.value)}
          className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs"
        >
          {athletes.map((a) => (
            <option key={a.id} value={a.id}>
              {a.full_name} ({a.primary_sport})
            </option>
          ))}
        </select>
      </div>

      {progress && (
        <Card>
          <CardHeader
            title={`Longitudinal Kinematics — ${progress.athlete.full_name}`}
            subtitle={`${progress.timeline.length} completed sessions`}
          />
          <div className="h-72 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={progress.timeline}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="recorded_at" tick={{ fontSize: 11, fill: '#475569' }} />
                <YAxis unit="°" tick={{ fontSize: 11, fill: '#475569' }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="left_knee_rom" name="Left Knee ROM (°)" stroke="#172554" strokeWidth={2} />
                <Line type="monotone" dataKey="right_knee_rom" name="Right Knee ROM (°)" stroke="#3B82F6" strokeWidth={2} />
                <Line type="monotone" dataKey="symmetry_diff" name="L/R Symmetry Diff (°)" stroke="#64748B" strokeDasharray="4 4" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      )}
    </div>
  )
}

export function ReportsPage() {
  const { data: reports = [], isLoading } = useQuery({
    queryKey: ['reports'],
    queryFn: () => apiFetch<any[]>('/reports'),
  })

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-[#172554]">PDF Performance Reports</h1>
        <p className="text-xs text-slate-500">
          Downloadable branded biomechanics reports generated from session measurements and keyframes.
        </p>
      </div>

      <Card>
        <CardHeader title={`Generated Reports (${reports.length})`} />
        {isLoading ? (
          <p className="p-5 text-xs text-slate-500">Loading reports...</p>
        ) : reports.length === 0 ? (
          <p className="p-5 text-xs text-slate-500">
            No PDF reports generated yet. Open any session workspace and click Export PDF Report.
          </p>
        ) : (
          <div className="divide-y divide-slate-100">
            {reports.map((r) => (
              <div key={r.id} className="flex items-center justify-between px-5 py-3 text-xs">
                <div>
                  <p className="font-semibold text-[#172554]">{r.session_title}</p>
                  <p className="text-slate-500">
                    {new Date(r.generated_at).toLocaleString()} • {(r.file_size_bytes / 1024).toFixed(1)} KB
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <Badge tone="blue">{r.format.toUpperCase()}</Badge>
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={() => window.open(downloadReportUrl(r.id), '_blank')}
                  >
                    <Download className="h-3.5 w-3.5" />
                    Download PDF
                  </Button>
                </div>
              </div>
            ))}
          </div>
        )}
      </Card>
    </div>
  )
}

