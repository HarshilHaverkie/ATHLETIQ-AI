import React, { useEffect, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useSearchParams } from 'react-router-dom'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { apiFetch, streamVideoUrl } from '@/api/client'
import { Badge, Button, Card, CardHeader } from '@/components/ui'
import { Pose2DCanvas } from '@/viewers/pose2d/Pose2DCanvas'
import { useAuth } from '@/hooks/useAuth'
import type { Pose2DArtifact, SessionSummary } from '@/types'

interface ComparisonListItem {
  id: string
  primary_session_id: string
  primary_title: string
  reference_session_id: string | null
  reference_title: string
  alignment_method: string
  similarity_score: number | null
  summary_diffs: {
    weighted_mae_deg?: number
    per_joint_aligned_mae_deg?: Record<string, number>
    rom_diffs_deg?: Record<string, number>
    warnings?: string[]
  }
}

interface ComparisonDetail {
  id: string
  alignment_method: string
  similarity_score: number | null
  similarity_methodology: {
    features_used?: string[]
    weights?: Record<string, number>
    normalization?: string
    missing_data_handling?: string
    limitations?: string[]
  }
  summary_diffs: {
    weighted_mae_deg?: number
    per_joint_aligned_mae_deg?: Record<string, number>
    rom_diffs_deg?: Record<string, number>
    warnings?: string[]
    similarity_label?: string
  }
  warping_path: [number, number][]
  primary_session: {
    id: string
    title: string
    athlete_name: string
    uploaded_video_id: string | null
    camera_angle: string
    joints: Record<string, { label: string; rom_value: number; min_value: number; max_value: number; series: (number | null)[] }>
  } | null
  reference_session: {
    id: string
    title: string
    athlete_name: string
    uploaded_video_id: string | null
    camera_angle: string
    joints: Record<string, { label: string; rom_value: number; min_value: number; max_value: number; series: (number | null)[] }>
  } | null
}

export function TechniqueComparisonPage() {
  const { user } = useAuth()
  const [params] = useSearchParams()
  const qc = useQueryClient()

  const { data: sessions = [] } = useQuery({
    queryKey: ['sessions'],
    queryFn: () => apiFetch<SessionSummary[]>('/sessions'),
  })
  const { data: comparisons = [] } = useQuery({
    queryKey: ['comparisons'],
    queryFn: () => apiFetch<ComparisonListItem[]>('/comparisons'),
  })

  const completed = sessions.filter((s) => s.status === 'completed' || s.status === 'partially_completed')
  const [primaryId, setPrimaryId] = useState(params.get('primary') || '')
  const [refId, setRefId] = useState('')
  const [activeCompId, setActiveCompId] = useState<string | null>(null)
  const [warpIdx, setWarpIdx] = useState(0)
  const [selectedJoint, setSelectedJoint] = useState('left_knee_flexion')

  useEffect(() => {
    if (!primaryId && completed.length > 0) setPrimaryId(completed[0].id)
    if (!refId && completed.length > 1) setRefId(completed[1].id)
  }, [completed, primaryId, refId])

  useEffect(() => {
    if (!activeCompId && comparisons.length > 0) {
      setActiveCompId(comparisons[0].id)
    }
  }, [comparisons, activeCompId])

  const createMut = useMutation({
    mutationFn: () =>
      apiFetch<ComparisonDetail>('/comparisons', {
        method: 'POST',
        body: JSON.stringify({ primary_session_id: primaryId, reference_session_id: refId }),
      }),
    onSuccess: (res) => {
      qc.invalidateQueries({ queryKey: ['comparisons'] })
      setActiveCompId(res.id)
      setWarpIdx(0)
    },
  })

  const { data: comp } = useQuery({
    queryKey: ['comparison-detail', activeCompId],
    queryFn: () => apiFetch<ComparisonDetail>(`/comparisons/${activeCompId}`),
    enabled: !!activeCompId,
  })

  const { data: poseA } = useQuery({
    queryKey: ['pose2d', comp?.primary_session?.id],
    queryFn: () => apiFetch<Pose2DArtifact>(`/sessions/${comp!.primary_session!.id}/pose-2d`),
    enabled: !!comp?.primary_session?.id,
  })

  const { data: poseB } = useQuery({
    queryKey: ['pose2d', comp?.reference_session?.id],
    queryFn: () => apiFetch<Pose2DArtifact>(`/sessions/${comp!.reference_session!.id}/pose-2d`),
    enabled: !!comp?.reference_session?.id,
  })

  const path = comp?.warping_path || []
  const maxWarp = Math.max(path.length - 1, 0)
  const pair = path[Math.min(warpIdx, maxWarp)] || [0, 0]
  const frameA = pair[0]
  const frameB = pair[1]

  const jointKeys = comp?.primary_session
    ? Object.keys(comp.primary_session.joints).filter((k) => comp.reference_session?.joints[k])
    : []

  const chartData = path.map(([ia, ib], idx) => ({
    step: idx,
    athlete: comp?.primary_session?.joints[selectedJoint]?.series[ia] ?? null,
    reference: comp?.reference_session?.joints[selectedJoint]?.series[ib] ?? null,
  }))

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-[#172554]">Technique Comparison (DTW Aligned)</h1>
        <p className="text-xs text-slate-500">
          Align athlete and reference sessions temporally with Dynamic Time Warping before comparing joint curves.
        </p>
      </div>

      {(user?.role === 'admin' || user?.role === 'coach') && (
        <Card className="p-4">
          <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
            <div>
              <label className="block text-[11px] font-semibold text-slate-600">Athlete Session</label>
              <select
                value={primaryId}
                onChange={(e) => setPrimaryId(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
              >
                {completed.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.title} ({s.athlete_name})
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-[11px] font-semibold text-slate-600">Reference / Previous Session</label>
              <select
                value={refId}
                onChange={(e) => setRefId(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
              >
                {completed.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.title} ({s.athlete_name})
                  </option>
                ))}
              </select>
            </div>
            <div className="flex items-end gap-2">
              <Button
                className="w-full"
                disabled={!primaryId || !refId || createMut.isPending}
                onClick={() => createMut.mutate()}
              >
                {createMut.isPending ? 'Aligning via DTW...' : 'Run DTW Comparison'}
              </Button>
            </div>
          </div>
          {comparisons.length > 0 && (
            <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-3">
              <span className="text-[11px] font-medium text-slate-500">Saved Comparisons:</span>
              {comparisons.map((c) => (
                <Button
                  key={c.id}
                  size="sm"
                  variant={activeCompId === c.id ? 'primary' : 'outline'}
                  onClick={() => {
                    setActiveCompId(c.id)
                    setWarpIdx(0)
                  }}
                >
                  {c.primary_title.slice(0, 18)} vs {c.reference_title.slice(0, 18)}
                </Button>
              ))}
            </div>
          )}
        </Card>
      )}

      {comp && (
        <>
          {comp.summary_diffs.warnings?.map((w, i) => (
            <div key={i} className="rounded-lg border border-amber-200 bg-amber-50 px-4 py-2 text-xs text-amber-800">
              {w}
            </div>
          ))}

          {/* Side-by-Side Synchronized View */}
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {[
              { title: 'Athlete Session', s: comp.primary_session, pose: poseA, frame: frameA },
              { title: 'Reference Session', s: comp.reference_session, pose: poseB, frame: frameB },
            ].map((side) => (
              <Card key={side.title} className="overflow-hidden">
                <CardHeader
                  title={`${side.title}: ${side.s?.title || ''}`}
                  subtitle={`${side.s?.athlete_name} • Frame ${side.frame} • ${side.s?.camera_angle} view`}
                />
                <div className="relative flex h-72 items-center justify-center bg-slate-950">
                  {side.s?.uploaded_video_id && (
                    <video
                      src={streamVideoUrl(side.s.uploaded_video_id, 'original')}
                      className="h-full w-full object-contain opacity-60"
                      muted
                    />
                  )}
                  {side.pose && (
                    <Pose2DCanvas
                      pose2d={side.pose}
                      frameIndex={side.frame}
                      showSkeleton
                      showLandmarks
                      useSmoothed
                      selectedJointIndex={null}
                      onSelectJoint={() => {}}
                      className="absolute inset-0 h-full w-full object-contain"
                    />
                  )}
                </div>
              </Card>
            ))}
          </div>

          <Card className="p-4">
            <div className="flex items-center justify-between text-xs text-slate-600">
              <span>DTW Warped Phase Alignment Step: {warpIdx} / {maxWarp}</span>
              <span className="font-mono">
                Matched Frames: Athlete #{frameA} ↔ Reference #{frameB}
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={maxWarp}
              value={warpIdx}
              onChange={(e) => setWarpIdx(Number(e.target.value))}
              className="mt-2 w-full accent-[#3B82F6]"
            />
          </Card>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            <Card className="p-5">
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Movement Similarity Score
              </p>
              <p className="mt-2 text-3xl font-bold text-[#172554]">
                {comp.similarity_score ?? 'N/A'} <span className="text-sm font-normal text-slate-500">/ 100</span>
              </p>
              <p className="mt-1 text-[11px] text-slate-500">
                Experimental DTW Curve Similarity (weighted MAE: {comp.summary_diffs.weighted_mae_deg}°). Not a measure of athletic ability.
              </p>
              <div className="mt-4 space-y-1.5 border-t border-slate-100 pt-3 text-xs">
                {Object.entries(comp.summary_diffs.per_joint_aligned_mae_deg || {}).map(([k, v]) => (
                  <div key={k} className="flex justify-between">
                    <span className="text-slate-600">{k}</span>
                    <span className="font-mono font-semibold text-[#172554]">{v}° MAE</span>
                  </div>
                ))}
              </div>
            </Card>

            <Card className="lg:col-span-2">
              <CardHeader
                title="DTW-Aligned Joint Angle Curve Comparison"
                action={
                  <select
                    value={selectedJoint}
                    onChange={(e) => setSelectedJoint(e.target.value)}
                    className="rounded border border-slate-300 px-2 py-1 text-xs"
                  >
                    {jointKeys.map((k) => (
                      <option key={k} value={k}>
                        {k}
                      </option>
                    ))}
                  </select>
                }
              />
              <div className="h-64 p-4">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="step" tick={{ fontSize: 11, fill: '#475569' }} />
                    <YAxis domain={[0, 190]} unit="°" tick={{ fontSize: 11, fill: '#475569' }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <ReferenceLine x={warpIdx} stroke="#3B82F6" strokeDasharray="3 3" />
                    <Line type="monotone" dataKey="athlete" name="Athlete (°)" stroke="#3B82F6" strokeWidth={2.2} dot={false} />
                    <Line type="monotone" dataKey="reference" name="Reference (°)" stroke="#172554" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Card>
          </div>
        </>
      )}
    </div>
  )
}

