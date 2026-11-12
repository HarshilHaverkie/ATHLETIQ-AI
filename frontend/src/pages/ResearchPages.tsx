import React from 'react'
import { useQuery } from '@tanstack/react-query'
import { apiFetch } from '@/api/client'
import { Badge, Card, CardHeader } from '@/components/ui'

export function BenchmarksPage() {
  const { data } = useQuery({
    queryKey: ['research-benchmarks'],
    queryFn: () => apiFetch<any>('/research/benchmarks'),
  })

  if (!data) return <div className="p-6 text-xs text-slate-500">Loading Phase 2 benchmark measurements...</div>

  const clips = Object.entries(data.local_benchmark_clips || {}) as [string, any][]

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-[#172554]">Model Benchmarking Results (Phase 2)</h1>
        <p className="text-xs text-slate-500">
          Actual local Apple M2 measurements across standardized online sports video clips. No fabricated scores.
        </p>
      </div>

      {clips.map(([clipName, clipData]) => (
        <Card key={clipName}>
          <CardHeader
            title={`Clip: ${clipName}`}
            subtitle={`${clipData.video_meta?.width}×${clipData.video_meta?.height} • Source ${clipData.video_meta?.source_fps} FPS • ${clipData.video_meta?.frames_sampled} sampled frames`}
          />
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-[11px] uppercase text-slate-500">
                <tr>
                  <th className="px-3 py-2">Model</th>
                  <th className="px-3 py-2">Det Rate</th>
                  <th className="px-3 py-2">FPS</th>
                  <th className="px-3 py-2">Mean ms</th>
                  <th className="px-3 py-2">RSS (MB)</th>
                  <th className="px-3 py-2">Mean Conf</th>
                  <th className="px-3 py-2">Core Miss %</th>
                  <th className="px-3 py-2">2D Jitter</th>
                  <th className="px-3 py-2">3D Bone CV</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {(clipData.results || []).map((r: any) => (
                  <tr key={r.model_id}>
                    <td className="px-3 py-2 font-semibold text-[#172554]">{r.model_id}</td>
                    <td className="px-3 py-2">{r.detection_success_rate}</td>
                    <td className="px-3 py-2 font-mono">{r.effective_fps}</td>
                    <td className="px-3 py-2 font-mono">{r.mean_inference_ms}</td>
                    <td className="px-3 py-2">{r.peak_rss_mb}</td>
                    <td className="px-3 py-2">{r.mean_keypoint_confidence}</td>
                    <td className="px-3 py-2">{r.core_joint_missing_pct}%</td>
                    <td className="px-3 py-2 font-mono">{r.normalized_rms_jitter_2d}</td>
                    <td className="px-3 py-2 font-mono">
                      {r.bone_length_cv_3d !== null ? r.bone_length_cv_3d : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      ))}

      <Card>
        <CardHeader title="3D Candidate Feasibility & License Gate" />
        <div className="divide-y divide-slate-100">
          {(data.assessments_3d || []).map((a: any) => (
            <div key={a.model_id} className="px-5 py-3 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-semibold text-[#172554]">{a.model_id}</span>
                <Badge tone={a.commercial_eligible ? 'blue' : 'warn'}>
                  {a.commercial_eligible ? 'Commercial Eligible' : 'Deferred / Non-Commercial'}
                </Badge>
                <Badge tone="neutral">{a.runnable_locally ? 'Local M2 OK' : 'GPU / Deferred'}</Badge>
              </div>
              <p className="mt-1 text-slate-600">{a.reason}</p>
            </div>
          ))}
        </div>
      </Card>
    </div>
  )
}

export function ModelRegistryPage() {
  const { data: models = [] } = useQuery({
    queryKey: ['research-models'],
    queryFn: () => apiFetch<any[]>('/research/models'),
  })

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-[#172554]">Model Registry &amp; Licensing</h1>
        <p className="text-xs text-slate-500">
          Code license, pretrained weight provenance, keypoint schemas, and selection status.
        </p>
      </div>
      <Card>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-[11px] uppercase text-slate-500">
              <tr>
                <th className="px-3 py-2.5">Model</th>
                <th className="px-3 py-2.5">Task</th>
                <th className="px-3 py-2.5">Schema</th>
                <th className="px-3 py-2.5">Code License</th>
                <th className="px-3 py-2.5">Commercial Gate</th>
                <th className="px-3 py-2.5">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {models.map((m) => (
                <tr key={m.id}>
                  <td className="px-3 py-2.5">
                    <span className="font-semibold text-[#172554]">{m.name} {m.variant}</span>
                    <p className="text-[11px] text-slate-500">{m.notes}</p>
                  </td>
                  <td className="px-3 py-2.5">{m.task_type}</td>
                  <td className="px-3 py-2.5 font-mono">{m.keypoint_schema}</td>
                  <td className="px-3 py-2.5">{m.code_license}</td>
                  <td className="px-3 py-2.5">
                    <Badge tone={m.commercial_status === 'cleared' ? 'blue' : 'warn'}>
                      {m.commercial_status}
                    </Badge>
                  </td>
                  <td className="px-3 py-2.5">
                    <Badge tone="neutral">{m.selection_status}</Badge>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  )
}

export function DatasetsPage() {
  const { data: datasets = [] } = useQuery({
    queryKey: ['research-datasets'],
    queryFn: () => apiFetch<any[]>('/research/datasets'),
  })

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-[#172554]">Dataset Licensing &amp; Governance</h1>
        <p className="text-xs text-slate-500">
          Legal audit of public pose datasets prior to commercial training or weight redistribution.
        </p>
      </div>
      <Card>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-[11px] uppercase text-slate-500">
              <tr>
                <th className="px-4 py-2.5">Dataset</th>
                <th className="px-4 py-2.5">Format</th>
                <th className="px-4 py-2.5">License</th>
                <th className="px-4 py-2.5">Commercial Use</th>
                <th className="px-4 py-2.5">Governance Notes</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {datasets.map((d) => (
                <tr key={d.name}>
                  <td className="px-4 py-2.5 font-semibold text-[#172554]">{d.name}</td>
                  <td className="px-4 py-2.5 text-slate-600">{d.type}</td>
                  <td className="px-4 py-2.5 text-slate-600">{d.license}</td>
                  <td className="px-4 py-2.5">
                    <Badge tone={d.commercial_use ? 'blue' : 'warn'}>
                      {d.commercial_use ? 'Permitted' : 'Prohibited'}
                    </Badge>
                  </td>
                  <td className="px-4 py-2.5 text-slate-600">{d.notes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  )
}

