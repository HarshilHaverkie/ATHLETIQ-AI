import React, { useEffect, useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import { useNavigate } from 'react-router-dom'
import { AlertTriangle, CheckCircle2, UploadCloud, Users } from 'lucide-react'
import { apiFetch, getAccessToken, streamVideoUrl } from '@/api/client'
import { Badge, Button, Card, CardHeader } from '@/components/ui'
import type { Activity, Athlete, SessionDetail } from '@/types'

interface UploadedVideoResponse {
  id: string
  filename: string
  metadata: {
    duration_seconds: number
    width: number
    height: number
    fps: number
    is_variable_fps: boolean
    codec: string
    file_size_bytes: number
    quality_warnings: string[]
  }
}

interface PeopleDetectResponse {
  frame_width: number
  frame_height: number
  people_detected: number
  requires_selection: boolean
  candidates: {
    person_index: number
    bbox_xyxy: number[]
    bbox_norm: number[]
    area_ratio: number
  }[]
}

export function NewAnalysisPage() {
  const navigate = useNavigate()
  const { data: athletes = [] } = useQuery({
    queryKey: ['athletes'],
    queryFn: () => apiFetch<Athlete[]>('/athletes'),
  })
  const { data: activities = [] } = useQuery({
    queryKey: ['activities'],
    queryFn: () => apiFetch<Activity[]>('/activities'),
  })

  const [dragActive, setDragActive] = useState(false)
  const [uploadProgress, setUploadProgress] = useState<string | null>(null)
  const [uploadedVideo, setUploadedVideo] = useState<UploadedVideoResponse | null>(null)
  const [peopleResult, setPeopleResult] = useState<PeopleDetectResponse | null>(null)
  const [selectedBbox, setSelectedBbox] = useState<number[] | null>(null)

  const [athleteId, setAthleteId] = useState('')
  const [activitySlug, setActivitySlug] = useState('squat')
  const [cameraAngle, setCameraAngle] = useState('side')
  const [title, setTitle] = useState('')
  const [model2d, setModel2d] = useState('rtmpose_m_coco')
  const [temporalFilter, setTemporalFilter] = useState('one_euro')
  const [sampleFps, setSampleFps] = useState(30)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null)

  useEffect(() => {
    if (!athleteId && athletes.length > 0) setAthleteId(athletes[0].id)
  }, [athletes, athleteId])

  const { data: liveSession } = useQuery({
    queryKey: ['session-poll', activeSessionId],
    queryFn: () => apiFetch<SessionDetail>(`/sessions/${activeSessionId}`),
    enabled: !!activeSessionId,
    refetchInterval: (q) => {
      const st = q.state.data?.status
      if (st && ['completed', 'partially_completed', 'failed', 'cancelled'].includes(st)) {
        return false
      }
      return 1500
    },
  })

  useEffect(() => {
    if (
      liveSession &&
      (liveSession.status === 'completed' || liveSession.status === 'partially_completed')
    ) {
      const t = setTimeout(() => navigate(`/sessions/${liveSession.id}`), 800)
      return () => clearTimeout(t)
    }
  }, [liveSession, navigate])

  const handleFileUpload = async (file: File) => {
    setErrorMsg(null)
    setUploadProgress(`Uploading & probing ${file.name}...`)
    setPeopleResult(null)
    setSelectedBbox(null)

    try {
      const form = new FormData()
      form.append('file', file)
      const token = getAccessToken()
      const res = await fetch('/api/v1/videos/upload', {
        method: 'POST',
        headers: token ? { Authorization: `Bearer ${token}` } : undefined,
        body: form,
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({}))
        throw new Error(err.detail || `Upload failed (${res.status})`)
      }
      const uploaded = (await res.json()) as UploadedVideoResponse
      setUploadedVideo(uploaded)
      setTitle(
        `${activities.find((a) => a.slug === activitySlug)?.name || 'Movement'} — ${uploaded.filename.replace(/\.[^.]+$/, '')}`,
      )
      setUploadProgress('Checking scene for multiple people...')
      const det = await apiFetch<PeopleDetectResponse>(`/videos/${uploaded.id}/detect-people`).catch(
        () => null,
      )
      setPeopleResult(det)
      if (det?.candidates?.length) {
        setSelectedBbox(det.candidates[0].bbox_xyxy)
      }
      setUploadProgress(null)
    } catch (e: any) {
      setUploadProgress(null)
      setErrorMsg(e?.message || 'Upload failed')
    }
  }

  const startMut = useMutation({
    mutationFn: () =>
      apiFetch<{ session_id: string }>('/sessions', {
        method: 'POST',
        body: JSON.stringify({
          athlete_id: athleteId,
          activity_slug: activitySlug,
          uploaded_video_id: uploadedVideo!.id,
          title: title || 'New Analysis Session',
          camera_angle: cameraAngle,
          target_person_bbox: selectedBbox,
          model_2d_key: model2d,
          model_3d_key: model2d.startsWith('mediapipe') ? model2d : 'posemamba_l',
          temporal_filter: temporalFilter,
          sample_fps: sampleFps,
        }),
      }),
    onSuccess: (res) => setActiveSessionId(res.session_id),
    onError: (e: any) => setErrorMsg(e?.message || 'Failed to start analysis job'),
  })

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-[#172554]">New Movement Analysis</h1>
        <p className="text-xs text-slate-500">
          Upload an athlete video, confirm camera angle &amp; target athlete, and run the CV biomechanics pipeline.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
        {/* Upload & Configuration */}
        <div className="space-y-6 xl:col-span-2">
          <Card className="p-5">
            <h2 className="text-sm font-semibold text-[#172554]">1. Video Upload &amp; Validation</h2>
            <div
              onDragOver={(e) => {
                e.preventDefault()
                setDragActive(true)
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={(e) => {
                e.preventDefault()
                setDragActive(false)
                const file = e.dataTransfer.files?.[0]
                if (file) handleFileUpload(file)
              }}
              className={`mt-3 flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition-colors ${
                dragActive ? 'border-[#3B82F6] bg-blue-50/40' : 'border-slate-300 bg-slate-50'
              }`}
            >
              <UploadCloud className="h-8 w-8 text-[#3B82F6]" />
              <p className="mt-2 text-sm font-medium text-[#172554]">
                Drag &amp; drop athlete video (MP4, MOV, AVI, WebM)
              </p>
              <p className="mt-1 text-xs text-slate-500">
                FFmpeg validates codec, duration, resolution, FPS, and lighting automatically.
              </p>
              <label className="mt-4 cursor-pointer rounded-lg bg-[#3B82F6] px-4 py-2 text-xs font-medium text-white hover:bg-blue-600">
                Choose Video File
                <input
                  type="file"
                  accept=".mp4,.mov,.avi,.webm,video/*"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0]
                    if (f) handleFileUpload(f)
                  }}
                />
              </label>
              {uploadProgress && (
                <p className="mt-3 text-xs font-medium text-[#3B82F6]">{uploadProgress}</p>
              )}
            </div>

            {uploadedVideo && (
              <div className="mt-4 grid grid-cols-1 gap-4 rounded-lg border border-slate-200 bg-white p-4 md:grid-cols-3">
                <img
                  src={streamVideoUrl(uploadedVideo.id, 'thumbnail')}
                  alt="Preview"
                  className="h-32 w-full rounded-lg bg-slate-900 object-contain"
                />
                <div className="space-y-1.5 md:col-span-2">
                  <div className="flex items-center gap-2">
                    <CheckCircle2 className="h-4 w-4 text-[#3B82F6]" />
                    <span className="text-sm font-semibold text-[#172554]">
                      {uploadedVideo.filename}
                    </span>
                  </div>
                  <p className="text-xs text-slate-600">
                    Resolution: {uploadedVideo.metadata.width}×{uploadedVideo.metadata.height} • FPS:{' '}
                    {uploadedVideo.metadata.fps} • Duration: {uploadedVideo.metadata.duration_seconds}s •
                    Codec: {uploadedVideo.metadata.codec}
                  </p>
                  {uploadedVideo.metadata.quality_warnings.length > 0 && (
                    <div className="space-y-1 pt-1">
                      {uploadedVideo.metadata.quality_warnings.map((w, idx) => (
                        <div
                          key={idx}
                          className="flex items-start gap-1.5 rounded bg-amber-50 px-2 py-1 text-[11px] text-amber-800"
                        >
                          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                          <span>{w}</span>
                        </div>
                      ))}
                    </div>
                  )}
                  {peopleResult && peopleResult.people_detected > 1 && (
                    <div className="rounded-lg border border-blue-200 bg-blue-50/50 p-2.5">
                      <p className="flex items-center gap-1.5 text-xs font-semibold text-[#172554]">
                        <Users className="h-3.5 w-3.5 text-[#3B82F6]" />
                        {peopleResult.people_detected} people detected — Select Target Athlete
                      </p>
                      <div className="mt-2 flex flex-wrap gap-2">
                        {peopleResult.candidates.map((c) => {
                          const active =
                            selectedBbox && selectedBbox[0] === c.bbox_xyxy[0]
                          return (
                            <Button
                              key={c.person_index}
                              size="sm"
                              variant={active ? 'primary' : 'outline'}
                              onClick={() => setSelectedBbox(c.bbox_xyxy)}
                            >
                              Person #{c.person_index + 1} ({(c.area_ratio * 100).toFixed(0)}% area)
                            </Button>
                          )
                        })}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}
          </Card>

          <Card className="p-5">
            <h2 className="text-sm font-semibold text-[#172554]">
              2. Activity, Camera Angle &amp; Pipeline Configuration
            </h2>
            <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <label className="block text-xs font-medium text-slate-700">Athlete</label>
                <select
                  value={athleteId}
                  onChange={(e) => setAthleteId(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                >
                  {athletes.map((a) => (
                    <option key={a.id} value={a.id}>
                      {a.full_name} ({a.primary_sport})
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700">Sport Activity</label>
                <select
                  value={activitySlug}
                  onChange={(e) => setActivitySlug(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                >
                  {activities.map((a) => (
                    <option key={a.slug} value={a.slug}>
                      {a.name} ({a.sport_name})
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700">Camera Angle</label>
                <select
                  value={cameraAngle}
                  onChange={(e) => setCameraAngle(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                >
                  <option value="side">Side (Sagittal — Best for Depth/Flexion)</option>
                  <option value="front">Front (Frontal — Best for Symmetry)</option>
                  <option value="diagonal">Diagonal (45° Composite View)</option>
                  <option value="rear">Rear</option>
                  <option value="unknown">Unknown</option>
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700">2D/3D Pose Model</label>
                <select
                  value={model2d}
                  onChange={(e) => setModel2d(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                >
                  <option value="rtmpose_m_coco">RTMPose-M + PoseMamba-L (Selected Primary — 2D + 3D)</option>
                  <option value="rtmpose_s_coco">RTMPose-S + PoseMamba-L (Lightweight 2D + 3D)</option>
                  <option value="mediapipe_heavy">MediaPipe Heavy (Rollback Baseline — 2D + 3D)</option>
                  <option value="mediapipe_full">MediaPipe Full (Rollback Fast CPU — 2D + 3D)</option>
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700">Temporal Filter</label>
                <select
                  value={temporalFilter}
                  onChange={(e) => setTemporalFilter(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                >
                  <option value="one_euro">One Euro Filter (Recommended Adaptive)</option>
                  <option value="kalman">Kalman Filter (Occlusion Smoothing)</option>
                  <option value="savgol">Savitzky-Golay Filter</option>
                  <option value="ema">Exponential Moving Average</option>
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700">
                  Target Sampling FPS ({sampleFps} FPS)
                </label>
                <input
                  type="range"
                  min={10}
                  max={60}
                  step={5}
                  value={sampleFps}
                  onChange={(e) => setSampleFps(Number(e.target.value))}
                  className="mt-3 w-full accent-[#3B82F6]"
                />
              </div>
              <div className="sm:col-span-2">
                <label className="block text-xs font-medium text-slate-700">Session Title</label>
                <input
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder="e.g. Side-View Squat Session"
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                />
              </div>
            </div>

            {errorMsg && (
              <div className="mt-4 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
                {errorMsg}
              </div>
            )}

            <div className="mt-5 flex justify-end">
              <Button
                disabled={!uploadedVideo || !athleteId || startMut.isPending || !!activeSessionId}
                onClick={() => startMut.mutate()}
              >
                {startMut.isPending ? 'Starting Pipeline...' : 'Run Biomechanics Analysis'}
              </Button>
            </div>
          </Card>

          {liveSession && (
            <Card className="border-[#3B82F6] p-5">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-semibold text-[#172554]">
                    Processing Job Progress
                  </h3>
                  <p className="text-xs text-slate-500">
                    Stage: <span className="font-semibold text-[#3B82F6]">{liveSession.job?.stage || liveSession.status}</span>
                  </p>
                </div>
                <Badge tone="blue">{liveSession.job?.progress_pct ?? 0}%</Badge>
              </div>
              <div className="mt-3 h-2.5 w-full overflow-hidden rounded-full bg-slate-200">
                <div
                  className="h-full bg-[#3B82F6] transition-all duration-300"
                  style={{ width: `${liveSession.job?.progress_pct ?? 10}%` }}
                />
              </div>
              {liveSession.status === 'failed' && (
                <p className="mt-2 text-xs text-red-700">
                  Error ({liveSession.job?.error_stage}): {liveSession.job?.error_message}
                </p>
              )}
            </Card>
          )}
        </div>

        {/* Recording Guidelines Sidebar */}
        <Card className="h-fit p-5">
          <CardHeader title="Recording Guidelines" subtitle="Ensure accurate landmark geometry" />
          <ul className="mt-4 space-y-2.5 text-xs text-slate-600">
            <li>• Keep the full body from head to shoes visible across the entire movement.</li>
            <li>• Use a stationary tripod; avoid excessive handheld camera pan or zoom.</li>
            <li>• Record in bright, even lighting so ankles, knees, and wrists stay clear.</li>
            <li>• Avoid loose baggy garments or heavy barbell/rack occlusion where possible.</li>
            <li>• Record at ≥30 FPS for squats and ≥60 FPS for sprinting/cricket swings.</li>
            <li>• Match camera angle (`Side` vs `Front`) to the selected measurements.</li>
          </ul>
        </Card>
      </div>
    </div>
  )
}

