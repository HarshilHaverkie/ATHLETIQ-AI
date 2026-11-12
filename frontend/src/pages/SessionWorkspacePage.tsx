import React, { useEffect, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useNavigate, useParams } from 'react-router-dom'
import {
  ChevronLeft,
  ChevronRight,
  Download,
  Eye,
  GitCompare,
  Maximize2,
  Minimize2,
  Pause,
  Play,
  Sparkles,
} from 'lucide-react'
import { apiFetch, downloadReportUrl, streamVideoUrl } from '@/api/client'
import { Badge, Button, Card, CardHeader, EmptyState } from '@/components/ui'
import {
  BilateralSymmetryChart,
  JointAngleTimelineChart,
  PhaseTimelineBar,
} from '@/charts/BiomechanicsCharts'
import { Pose2DCanvas } from '@/viewers/pose2d/Pose2DCanvas'
import { Pose3DViewer } from '@/viewers/pose3d/Pose3DViewer'
import type { Pose2DArtifact, Pose3DArtifact, SessionDetail, SessionSummary } from '@/types'

export function SessionWorkspacePage({
  defaultPanel = 'all',
}: {
  defaultPanel?: 'all' | '2d' | '3d'
}) {
  const { sessionId: paramId } = useParams()
  const navigate = useNavigate()
  const qc = useQueryClient()

  const { data: allSessions = [] } = useQuery({
    queryKey: ['sessions-picker'],
    queryFn: () => apiFetch<SessionSummary[]>('/sessions'),
  })

  const activeSessionId = paramId || allSessions[0]?.id || null

  const { data: session, isLoading } = useQuery({
    queryKey: ['session-detail', activeSessionId],
    queryFn: () => apiFetch<SessionDetail>(`/sessions/${activeSessionId}`),
    enabled: !!activeSessionId,
  })

  const { data: pose2d } = useQuery({
    queryKey: ['pose2d', activeSessionId],
    queryFn: () => apiFetch<Pose2DArtifact>(`/sessions/${activeSessionId}/pose-2d`),
    enabled: !!session?.has_2d_pose,
  })

  const { data: pose3d } = useQuery({
    queryKey: ['pose3d', activeSessionId],
    queryFn: () => apiFetch<Pose3DArtifact>(`/sessions/${activeSessionId}/pose-3d`),
    enabled: !!session?.has_3d_pose,
  })

  const videoRef = useRef<HTMLVideoElement | null>(null)
  const [frameIndex, setFrameIndex] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [playbackRate, setPlaybackRate] = useState(1)
  const [videoKind, setVideoKind] = useState<'original' | 'annotated'>('original')
  const [showSkeleton, setShowSkeleton] = useState(true)
  const [showLandmarks, setShowLandmarks] = useState(true)
  const [useSmoothed, setUseSmoothed] = useState(true)
  const [selectedJointIndex, setSelectedJointIndex] = useState<number | null>(null)
  const [show3D, setShow3D] = useState(defaultPanel !== '2d')
  const [expand3D, setExpand3D] = useState(defaultPanel === '3d')
  const [aiQuestion, setAiQuestion] = useState('')

  const totalFrames = pose2d?.timestamps_ms?.length || 90

  // Sync HTML5 video time -> frameIndex
  useEffect(() => {
    const vid = videoRef.current
    if (!vid || !pose2d?.timestamps_ms?.length) return
    const handleTime = () => {
      const ms = vid.currentTime * 1000
      const ts = pose2d.timestamps_ms
      let best = 0
      for (let i = 0; i < ts.length; i++) {
        if (ts[i] <= ms) best = i
        else break
      }
      setFrameIndex(best)
    }
    vid.addEventListener('timeupdate', handleTime)
    return () => vid.removeEventListener('timeupdate', handleTime)
  }, [pose2d])

  // Fallback timer playback when session has no video (precomputed demo)
  useEffect(() => {
    if (!playing || session?.video?.id) return
    const intervalMs = Math.max(16, Math.round(33.3 / playbackRate))
    const timer = setInterval(() => {
      setFrameIndex((prev) => (prev + 1 >= totalFrames ? 0 : prev + 1))
    }, intervalMs)
    return () => clearInterval(timer)
  }, [playing, session?.video?.id, totalFrames, playbackRate])

  const seekToFrame = (idx: number) => {
    const clamped = Math.max(0, Math.min(idx, totalFrames - 1))
    setFrameIndex(clamped)
    const vid = videoRef.current
    if (vid && pose2d?.timestamps_ms?.[clamped] !== undefined) {
      vid.currentTime = pose2d.timestamps_ms[clamped] / 1000.0
    }
  }

  const togglePlay = () => {
    const vid = videoRef.current
    if (vid && session?.video?.id) {
      if (vid.paused) {
        vid.playbackRate = playbackRate
        vid.play()
        setPlaying(true)
      } else {
        vid.pause()
        setPlaying(false)
      }
    } else {
      setPlaying((p) => !p)
    }
  }

  const aiMut = useMutation({
    mutationFn: (q?: string) =>
      apiFetch('/ai/explain', {
        method: 'POST',
        body: JSON.stringify({ session_id: activeSessionId, question: q || null }),
      }),
    onSuccess: () => {
      setAiQuestion('')
      qc.invalidateQueries({ queryKey: ['session-detail', activeSessionId] })
    },
  })

  const pdfMut = useMutation({
    mutationFn: () =>
      apiFetch<{ id: string }>('/reports/generate', {
        method: 'POST',
        body: JSON.stringify({ session_id: activeSessionId, include_ai_explanation: true }),
      }),
    onSuccess: (rep) => {
      qc.invalidateQueries({ queryKey: ['session-detail', activeSessionId] })
      window.open(downloadReportUrl(rep.id), '_blank')
    },
  })

  if (!activeSessionId) {
    return (
      <EmptyState
        title="No analysis sessions available"
        description="Upload a sports video to start your first movement analysis."
      />
    )
  }

  if (isLoading || !session) {
    return <div className="p-6 text-sm text-slate-500">Loading movement analysis workspace...</div>
  }

  const activeTimestampMs = pose2d?.timestamps_ms?.[frameIndex] ?? frameIndex * 33.3
  const currentPhase = session.phases.find(
    (p) => frameIndex >= p.start_frame && frameIndex <= p.end_frame,
  )
  const selectedJointName =
    selectedJointIndex !== null ? pose2d?.names?.[selectedJointIndex] : null
  const selectedJointConf =
    selectedJointIndex !== null ? pose2d?.scores?.[frameIndex]?.[selectedJointIndex] : null

  return (
    <div className="space-y-5">
      {/* Header & Session Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-xl font-bold text-[#172554]">{session.title}</h1>
            {session.is_demo && (
              <Badge tone="demo">{session.demo_label || 'Precomputed Sample Analysis'}</Badge>
            )}
            <Badge tone="blue">{session.activity?.name}</Badge>
            <Badge tone="neutral">Angle: {session.camera_angle}</Badge>
            <Badge tone="neutral">Quality: {session.analysis_quality}</Badge>
          </div>
          <p className="mt-0.5 text-xs text-slate-500">
            Athlete: {session.athlete?.full_name} • 2D Model: {session.models.pose_2d?.name || 'N/A'}{' '}
            {session.models.pose_2d?.variant || ''}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {!paramId && allSessions.length > 1 && (
            <select
              value={activeSessionId}
              onChange={(e) => navigate(`/sessions/${e.target.value}`)}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
            >
              {allSessions.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.title}
                </option>
              ))}
            </select>
          )}
          <Button
            variant="outline"
            size="sm"
            onClick={() => navigate(`/analysis/compare?primary=${session.id}`)}
          >
            <GitCompare className="h-3.5 w-3.5" />
            Compare
          </Button>
          <Button
            size="sm"
            onClick={() => pdfMut.mutate()}
            disabled={pdfMut.isPending}
          >
            <Download className="h-3.5 w-3.5" />
            {pdfMut.isPending ? 'Generating PDF...' : 'Export PDF Report'}
          </Button>
        </div>
      </div>

      {/* Main Split Workspace: Video + 2D Canvas + Right Live Panel */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        {/* Left/Center Main Video + 2D Skeleton */}
        {!expand3D && (
          <Card className="overflow-hidden xl:col-span-8">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 bg-[#172554] px-4 py-2 text-white">
              <div className="flex items-center gap-2 text-xs font-semibold">
                <Eye className="h-4 w-4 text-[#3B82F6]" />
                <span>Synchronized 2D Pose &amp; Video Player</span>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                {session.video?.has_annotated && (
                  <button
                    onClick={() => setVideoKind((k) => (k === 'original' ? 'annotated' : 'original'))}
                    className="rounded border border-blue-700 px-2 py-0.5 text-[11px] hover:bg-blue-900"
                  >
                    Stream: {videoKind === 'original' ? 'Original' : 'Annotated MP4'}
                  </button>
                )}
                <button
                  onClick={() => setShowSkeleton((s) => !s)}
                  className={`rounded px-2 py-0.5 text-[11px] ${showSkeleton ? 'bg-[#3B82F6]' : 'bg-slate-700'}`}
                >
                  Skeleton
                </button>
                <button
                  onClick={() => setShowLandmarks((s) => !s)}
                  className={`rounded px-2 py-0.5 text-[11px] ${showLandmarks ? 'bg-[#3B82F6]' : 'bg-slate-700'}`}
                >
                  Landmarks
                </button>
                <button
                  onClick={() => setUseSmoothed((s) => !s)}
                  className="rounded border border-blue-700 px-2 py-0.5 text-[11px] hover:bg-blue-900"
                >
                  {useSmoothed ? 'Smoothed' : 'Raw'}
                </button>
              </div>
            </div>

            <div className="relative flex min-h-[360px] items-center justify-center bg-slate-950">
              {session.video?.id ? (
                <div
                  className="relative w-full max-w-[680px]"
                  style={{
                    aspectRatio: `${pose2d?.width || 16} / ${pose2d?.height || 9}`,
                  }}
                >
                  <video
                    ref={videoRef}
                    src={streamVideoUrl(session.video.id, videoKind)}
                    className="h-full w-full object-contain"
                    playsInline
                    onEnded={() => setPlaying(false)}
                  />
                  {pose2d && videoKind === 'original' && (
                    <Pose2DCanvas
                      pose2d={pose2d}
                      frameIndex={frameIndex}
                      showSkeleton={showSkeleton}
                      showLandmarks={showLandmarks}
                      useSmoothed={useSmoothed}
                      selectedJointIndex={selectedJointIndex}
                      onSelectJoint={setSelectedJointIndex}
                      className="absolute inset-0 h-full w-full"
                    />
                  )}
                </div>
              ) : (
                pose2d && (
                  <div
                    className="relative w-full max-w-[360px] bg-slate-900"
                    style={{ aspectRatio: `${pose2d.width} / ${pose2d.height}` }}
                  >
                    <Pose2DCanvas
                      pose2d={pose2d}
                      frameIndex={frameIndex}
                      showSkeleton={showSkeleton}
                      showLandmarks={showLandmarks}
                      useSmoothed={useSmoothed}
                      selectedJointIndex={selectedJointIndex}
                      onSelectJoint={setSelectedJointIndex}
                      className="h-full w-full"
                    />
                    <span className="absolute top-2 left-2 rounded bg-slate-950/80 px-2 py-0.5 text-[10px] text-slate-300">
                      Precomputed Demo Skeleton Sequence
                    </span>
                  </div>
                )
              )}
            </div>

            {/* Playback & Frame Scrub Controls */}
            <div className="space-y-2 border-t border-slate-200 bg-white px-4 py-3">
              <input
                type="range"
                min={0}
                max={Math.max(totalFrames - 1, 0)}
                value={frameIndex}
                onChange={(e) => seekToFrame(Number(e.target.value))}
                className="w-full accent-[#3B82F6]"
              />
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5">
                  <Button size="sm" variant="outline" onClick={() => seekToFrame(frameIndex - 1)}>
                    <ChevronLeft className="h-4 w-4" />
                  </Button>
                  <Button size="sm" onClick={togglePlay}>
                    {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
                    {playing ? 'Pause' : 'Play'}
                  </Button>
                  <Button size="sm" variant="outline" onClick={() => seekToFrame(frameIndex + 1)}>
                    <ChevronRight className="h-4 w-4" />
                  </Button>
                </div>

                <div className="flex items-center gap-3 text-xs text-slate-600">
                  <span className="font-mono">
                    Frame {frameIndex} / {Math.max(totalFrames - 1, 0)} ({(activeTimestampMs / 1000).toFixed(2)}s)
                  </span>
                  <select
                    value={playbackRate}
                    onChange={(e) => {
                      const r = Number(e.target.value)
                      setPlaybackRate(r)
                      if (videoRef.current) videoRef.current.playbackRate = r
                    }}
                    className="rounded border border-slate-200 px-2 py-1 text-xs"
                  >
                    {[0.25, 0.5, 1, 1.5, 2].map((r) => (
                      <option key={r} value={r}>
                        {r}x
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            </div>
          </Card>
        )}

        {/* Right Live Telemetry & Observations Panel */}
        <div className={`space-y-4 ${expand3D ? 'xl:col-span-4' : 'xl:col-span-4'}`}>
          <Card className="p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Current Frame Telemetry
            </h3>
            <div className="mt-2.5 flex items-center justify-between">
              <span className="text-xs text-slate-600">Movement Phase</span>
              <Badge tone="blue">
                {currentPhase
                  ? `${currentPhase.phase_name}${currentPhase.repetition_number ? ` (Rep ${currentPhase.repetition_number})` : ''}`
                  : 'Transition'}
              </Badge>
            </div>
            {selectedJointName && (
              <div className="mt-2 flex items-center justify-between rounded bg-blue-50 px-2.5 py-1.5 text-xs">
                <span className="font-medium text-[#172554]">Selected: {selectedJointName}</span>
                <span className="font-mono text-[#3B82F6]">
                  conf {selectedJointConf !== null && selectedJointConf !== undefined ? selectedJointConf.toFixed(2) : 'N/A'}
                </span>
              </div>
            )}
            <div className="mt-3 space-y-1.5 border-t border-slate-100 pt-2.5">
              {session.joint_measurements.map((j) => {
                const val = j.series[frameIndex]
                return (
                  <div key={j.id} className="flex items-center justify-between text-xs">
                    <span className="text-slate-600">{j.label}</span>
                    <span className="font-mono font-semibold text-[#172554]">
                      {val !== null && val !== undefined ? `${val.toFixed(1)}°` : 'Low Conf'}
                    </span>
                  </div>
                )
              })}
            </div>
          </Card>

          <Card className="p-4">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Traceable Observations
              </h3>
              <Badge tone="neutral">{session.observations.length}</Badge>
            </div>
            <div className="mt-2.5 max-h-60 space-y-2 overflow-y-auto pr-1">
              {session.observations.map((o) => (
                <div
                  key={o.id}
                  onClick={() => {
                    if (o.start_frame !== null) seekToFrame(o.start_frame)
                  }}
                  className={`rounded-lg border p-2.5 text-xs ${
                    o.start_frame !== null ? 'cursor-pointer hover:border-[#3B82F6]' : ''
                  } border-slate-200 bg-slate-50/60`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-[#172554]">{o.title}</span>
                    <Badge tone={o.severity === 'review' ? 'warn' : 'neutral'}>{o.severity}</Badge>
                  </div>
                  <p className="mt-1 text-[11px] leading-relaxed text-slate-600">{o.description}</p>
                  {o.start_frame !== null && (
                    <p className="mt-1 text-[10px] font-medium text-[#3B82F6]">
                      Click to jump to frame {o.start_frame}
                    </p>
                  )}
                </div>
              ))}
            </div>
          </Card>
        </div>

        {/* Interactive 3D Skeleton Viewer Panel */}
        {(show3D || expand3D) && (
          <div className={expand3D ? 'xl:col-span-8' : 'xl:col-span-12'}>
            <div className="mb-2 flex items-center justify-between">
              <span className="text-xs font-semibold text-[#172554]">
                3D Movement Reconstruction (Synchronized to Frame {frameIndex})
              </span>
              <div className="flex gap-2">
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => setExpand3D((v) => !v)}
                >
                  {expand3D ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
                  {expand3D ? 'Split View' : 'Expand 3D'}
                </Button>
                {!expand3D && (
                  <Button size="sm" variant="ghost" onClick={() => setShow3D(false)}>
                    Hide 3D
                  </Button>
                )}
              </div>
            </div>
            <Pose3DViewer
              pose3d={pose3d || null}
              frameIndex={frameIndex}
              activePhase={currentPhase?.phase_name}
              selectedJointIndex={selectedJointIndex}
              onSelectJoint={setSelectedJointIndex}
            />
          </div>
        )}
        {!show3D && !expand3D && (
          <div className="xl:col-span-12">
            <Button size="sm" variant="outline" onClick={() => setShow3D(true)}>
              Show Optional 3D Skeleton Panel
            </Button>
          </div>
        )}
      </div>

      {/* Key Metrics Row */}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4 xl:grid-cols-6">
        {session.metrics.map((m) => (
          <Card key={m.id} className="p-3.5">
            <div className="flex items-center justify-between gap-1">
              <p className="truncate text-[11px] font-medium text-slate-500">{m.label}</p>
              {m.is_estimate && <Badge tone="warn">Est.</Badge>}
            </div>
            <p className="mt-1 text-lg font-bold text-[#172554]">
              {m.value} <span className="text-xs font-normal text-slate-500">{m.unit}</span>
            </p>
          </Card>
        ))}
      </div>

      {/* Bottom Interactive Charts & Phase Timeline */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader
            title="Joint Angle Over Time"
            subtitle="Click anywhere on the curve to scrub video & 3D skeleton"
          />
          <div className="p-4">
            <JointAngleTimelineChart
              joints={session.joint_measurements}
              activeFrame={frameIndex}
              onSelectFrame={seekToFrame}
            />
          </div>
        </Card>

        <Card>
          <CardHeader title="Left vs Right ROM Symmetry" subtitle="Measured angular excursion (°)" />
          <div className="p-4">
            <BilateralSymmetryChart joints={session.joint_measurements} />
          </div>
        </Card>
      </div>

      <Card>
        <CardHeader title="Movement Phase Timeline" subtitle="Segmented deterministic phases" />
        <div className="p-4">
          <PhaseTimelineBar
            phases={session.phases}
            totalFrames={totalFrames}
            activeFrame={frameIndex}
            onSelectFrame={seekToFrame}
          />
        </div>
      </Card>

      {/* Optional AI Explanation Layer */}
      <Card>
        <CardHeader
          title="AI Performance Explanation (Optional Narrative Layer)"
          subtitle="Grounded strictly in Python measurements above; never alters quantitative metrics"
          action={
            <Button size="sm" onClick={() => aiMut.mutate(undefined)} disabled={aiMut.isPending}>
              <Sparkles className="h-3.5 w-3.5" />
              {aiMut.isPending ? 'Generating...' : 'Generate Coach Summary'}
            </Button>
          }
        />
        <div className="space-y-4 p-5">
          <div className="flex gap-2">
            <input
              value={aiQuestion}
              onChange={(e) => setAiQuestion(e.target.value)}
              placeholder="Ask a coach question about measured angles, symmetry, or phases..."
              className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-xs"
            />
            <Button
              size="sm"
              variant="navy"
              disabled={!aiQuestion.trim() || aiMut.isPending}
              onClick={() => aiMut.mutate(aiQuestion)}
            >
              Ask AI
            </Button>
          </div>
          {session.ai_explanations.length === 0 ? (
            <p className="text-xs text-slate-500">
              No AI explanation generated yet. All numerical biomechanics remain active independently.
            </p>
          ) : (
            <div className="space-y-3">
              {session.ai_explanations.map((e) => (
                <div key={e.id} className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs">
                  <div className="mb-2 flex items-center justify-between">
                    <Badge tone="blue">{e.model_id}</Badge>
                    <span className="text-[10px] text-slate-500">
                      {new Date(e.created_at).toLocaleString()}
                    </span>
                  </div>
                  <pre className="whitespace-pre-wrap font-sans leading-relaxed text-slate-700">
                    {e.response_markdown}
                  </pre>
                </div>
              ))}
            </div>
          )}
        </div>
      </Card>
    </div>
  )
}

