import React from 'react'
import { useQuery } from '@tanstack/react-query'
import { useNavigate } from 'react-router-dom'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { ArrowUpRight, PlusCircle } from 'lucide-react'
import { apiFetch } from '@/api/client'
import { Badge, Button, Card, CardHeader } from '@/components/ui'
import { useAuth } from '@/hooks/useAuth'

interface DashboardData {
  counts: {
    total_athletes: number
    total_sessions: number
    completed_sessions: number
    videos_processed: number
  }
  activity_breakdown: { activity: string; count: number }[]
  quality_breakdown: { quality: string; count: number }[]
  model_processing_stats: {
    jobs_executed: number
    avg_pipeline_ms: number | null
    model_usage: { model: string; sessions: number }[]
  }
  performance_trends: {
    session_id: string
    date: string
    title: string
    activity: string
    mean_confidence_pct: number | null
    is_demo: boolean
  }[]
  recent_sessions: {
    id: string
    title: string
    athlete_name: string
    activity_name: string
    status: string
    analysis_quality: string
    has_3d_pose: boolean
    is_demo: boolean
    demo_label: string | null
    recorded_at: string
  }[]
  recent_athletes: {
    id: string
    full_name: string
    primary_sport: string
    dominant_side: string
    is_demo: boolean
  }[]
}

export function OverviewPage() {
  const navigate = useNavigate()
  const { user } = useAuth()
  const { data, isLoading } = useQuery({
    queryKey: ['dashboard'],
    queryFn: () => apiFetch<DashboardData>('/analytics/dashboard'),
  })

  if (isLoading || !data) {
    return <div className="p-6 text-sm text-slate-500">Loading workspace analytics...</div>
  }

  const statCards = [
    { label: 'Total Athletes', value: data.counts.total_athletes },
    { label: 'Completed Sessions', value: data.counts.completed_sessions },
    { label: 'Videos Processed', value: data.counts.videos_processed },
    {
      label: 'Avg Pipeline Time',
      value: data.model_processing_stats.avg_pipeline_ms
        ? `${(data.model_processing_stats.avg_pipeline_ms / 1000).toFixed(1)}s`
        : 'Demo / Instant',
    },
  ]

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-[#172554]">Movement Intelligence Overview</h1>
          <p className="text-xs text-slate-500">
            Live database metrics across athletes, pose sessions, and biomechanics pipelines.
          </p>
        </div>
        {(user?.role === 'admin' || user?.role === 'coach') && (
          <Button onClick={() => navigate('/analysis/new')}>
            <PlusCircle className="h-4 w-4" />
            New Analysis
          </Button>
        )}
      </div>

      {/* KPI Row */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {statCards.map((card) => (
          <Card key={card.label} className="p-4">
            <p className="text-xs font-medium text-slate-500">{card.label}</p>
            <p className="mt-1 text-2xl font-bold text-[#172554]">{card.value}</p>
          </Card>
        ))}
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader
            title="Activity Breakdown"
            subtitle="Sessions analyzed by sport movement configuration"
          />
          <div className="h-60 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.activity_breakdown}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="activity" tick={{ fontSize: 11, fill: '#475569' }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#475569' }} />
                <Tooltip />
                <Bar dataKey="count" name="Sessions" fill="#3B82F6" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <CardHeader
            title="Landmark Confidence Trend"
            subtitle="Mean keypoint confidence across recent completed analyses"
          />
          <div className="h-60 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.performance_trends}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="date" tick={{ fontSize: 11, fill: '#475569' }} />
                <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: '#475569' }} />
                <Tooltip />
                <Line
                  type="monotone"
                  dataKey="mean_confidence_pct"
                  name="Mean Confidence (%)"
                  stroke="#172554"
                  strokeWidth={2.2}
                  dot={{ fill: '#3B82F6', r: 3 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* Recent Sessions & Athletes */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <Card className="xl:col-span-2">
          <CardHeader
            title="Recent Analysis Sessions"
            subtitle="Precomputed demo sessions are clearly marked"
            action={
              <Button variant="outline" size="sm" onClick={() => navigate('/sessions')}>
                View all
              </Button>
            }
          />
          <div className="divide-y divide-slate-100">
            {data.recent_sessions.map((s) => (
              <div
                key={s.id}
                onClick={() => navigate(`/sessions/${s.id}`)}
                className="flex cursor-pointer items-center justify-between gap-3 px-5 py-3 hover:bg-slate-50"
              >
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <p className="truncate text-sm font-semibold text-[#172554]">{s.title}</p>
                    {s.is_demo && <Badge tone="demo">Demo Sample</Badge>}
                  </div>
                  <p className="mt-0.5 text-xs text-slate-500">
                    {s.athlete_name} • {s.activity_name} • {new Date(s.recorded_at).toLocaleDateString()}
                  </p>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <Badge tone={s.has_3d_pose ? 'blue' : 'neutral'}>
                    {s.has_3d_pose ? '2D + 3D' : '2D Only'}
                  </Badge>
                  <Badge tone="neutral">{s.status}</Badge>
                  <ArrowUpRight className="h-4 w-4 text-slate-400" />
                </div>
              </div>
            ))}
          </div>
        </Card>

        <Card>
          <CardHeader
            title="Recent Athletes"
            subtitle="Active roster in workspace"
            action={
              <Button variant="outline" size="sm" onClick={() => navigate('/athletes')}>
                Roster
              </Button>
            }
          />
          <div className="divide-y divide-slate-100">
            {data.recent_athletes.map((a) => (
              <div
                key={a.id}
                onClick={() => navigate(`/performance/progress?athlete=${a.id}`)}
                className="flex cursor-pointer items-center justify-between px-5 py-3 hover:bg-slate-50"
              >
                <div>
                  <p className="text-sm font-medium text-[#172554]">{a.full_name}</p>
                  <p className="text-xs text-slate-500">
                    {a.primary_sport} • Dominant: {a.dominant_side}
                  </p>
                </div>
                {a.is_demo && <Badge tone="neutral">Demo</Badge>}
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  )
}

