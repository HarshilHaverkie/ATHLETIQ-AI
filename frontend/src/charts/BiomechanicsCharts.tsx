import React from 'react'
import {
  Bar,
  BarChart,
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
import type { JointMeasurement, MovementPhase } from '@/types'

export function JointAngleTimelineChart({
  joints,
  activeFrame,
  onSelectFrame,
}: {
  joints: JointMeasurement[]
  activeFrame: number
  onSelectFrame: (frame: number) => void
}) {
  if (!joints.length) {
    return <p className="py-6 text-center text-xs text-slate-500">No joint angle curves recorded.</p>
  }

  const maxLen = Math.max(...joints.map((j) => j.series.length), 0)
  const data = Array.from({ length: maxLen }, (_, idx) => {
    const row: Record<string, number | null> = { frame: idx }
    for (const j of joints) {
      row[j.joint_name] = j.series[idx] ?? null
    }
    return row
  })

  const lineColors = ['#3B82F6', '#172554', '#64748B', '#0EA5E9', '#1E40AF', '#94A3B8']
  const visibleJoints = joints.slice(0, 5)

  return (
    <div className="h-64 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart
          data={data}
          onClick={(state) => {
            if (state && typeof state.activeTooltipIndex === 'number') {
              onSelectFrame(state.activeTooltipIndex)
            }
          }}
        >
          <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
          <XAxis dataKey="frame" tick={{ fontSize: 11, fill: '#475569' }} label={{ value: 'Frame Index', position: 'insideBottom', offset: -2, fontSize: 11, fill: '#475569' }} />
          <YAxis tick={{ fontSize: 11, fill: '#475569' }} domain={[0, 190]} label={{ value: 'Degrees (°)', angle: -90, position: 'insideLeft', fontSize: 11, fill: '#475569' }} />
          <Tooltip
            contentStyle={{ borderColor: '#CBD5E1', borderRadius: 8, fontSize: 12 }}
            formatter={(val: any) => (val !== null ? `${Number(val).toFixed(1)}°` : 'N/A')}
          />
          <Legend wrapperStyle={{ fontSize: 11 }} />
          <ReferenceLine x={activeFrame} stroke="#3B82F6" strokeWidth={2} strokeDasharray="3 3" />
          {visibleJoints.map((j, i) => (
            <Line
              key={j.joint_name}
              type="monotone"
              dataKey={j.joint_name}
              name={j.label}
              stroke={lineColors[i % lineColors.length]}
              strokeWidth={i === 0 ? 2.4 : 1.8}
              dot={false}
              connectNulls={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

export function BilateralSymmetryChart({ joints }: { joints: JointMeasurement[] }) {
  const pairs: { joint: string; left: number; right: number }[] = []
  const byName = Object.fromEntries(joints.map((j) => [j.joint_name, j]))
  const defs = [
    ['Knee ROM', 'left_knee_flexion', 'right_knee_flexion'],
    ['Hip ROM', 'left_hip_flexion', 'right_hip_flexion'],
    ['Elbow ROM', 'left_elbow_angle', 'right_elbow_angle'],
    ['Shoulder ROM', 'left_shoulder_angle', 'right_shoulder_angle'],
    ['Ankle ROM', 'left_ankle_angle', 'right_ankle_angle'],
  ]
  for (const [label, lk, rk] of defs) {
    if (byName[lk] && byName[rk]) {
      pairs.push({
        joint: label,
        left: byName[lk].rom_value,
        right: byName[rk].rom_value,
      })
    }
  }

  if (!pairs.length) {
    return <p className="py-6 text-center text-xs text-slate-500">No bilateral L/R ROM pairs available.</p>
  }

  return (
    <div className="h-56 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={pairs}>
          <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
          <XAxis dataKey="joint" tick={{ fontSize: 11, fill: '#475569' }} />
          <YAxis tick={{ fontSize: 11, fill: '#475569' }} unit="°" />
          <Tooltip contentStyle={{ borderColor: '#CBD5E1', borderRadius: 8, fontSize: 12 }} />
          <Legend wrapperStyle={{ fontSize: 11 }} />
          <Bar dataKey="left" name="Left Side (°)" fill="#172554" radius={[4, 4, 0, 0]} />
          <Bar dataKey="right" name="Right Side (°)" fill="#3B82F6" radius={[4, 4, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

export function PhaseTimelineBar({
  phases,
  totalFrames,
  activeFrame,
  onSelectFrame,
}: {
  phases: MovementPhase[]
  totalFrames: number
  activeFrame: number
  onSelectFrame: (frame: number) => void
}) {
  if (!phases.length || totalFrames <= 0) {
    return <p className="py-3 text-xs text-slate-500">No movement phases segmented.</p>
  }

  const palette: Record<string, string> = {
    standing: 'bg-slate-200 text-slate-800',
    return_to_standing: 'bg-slate-200 text-slate-800',
    descent: 'bg-[#172554] text-white',
    bottom: 'bg-[#3B82F6] text-white',
    ascent: 'bg-blue-200 text-[#172554]',
    foot_strike: 'bg-[#3B82F6] text-white',
    stance: 'bg-[#172554] text-white',
    push_off: 'bg-blue-200 text-[#172554]',
    swing: 'bg-slate-200 text-slate-800',
  }

  return (
    <div className="space-y-2">
      <div className="relative flex h-8 w-full overflow-hidden rounded-lg border border-slate-200 bg-slate-100">
        {phases.map((ph) => {
          const span = Math.max(1, ph.end_frame - ph.start_frame)
          const pct = (span / Math.max(totalFrames, 1)) * 100
          const cls = palette[ph.phase_name] || 'bg-slate-300 text-slate-900'
          return (
            <button
              key={ph.id}
              type="button"
              onClick={() => onSelectFrame(ph.start_frame)}
              style={{ width: `${Math.max(pct, 2)}%` }}
              title={`${ph.phase_name} (Rep ${ph.repetition_number ?? '-'}): frames ${ph.start_frame}-${ph.end_frame} (${ph.duration_ms}ms)`}
              className={`flex h-full items-center justify-center truncate border-r border-white/40 px-1 text-[10px] font-medium ${cls} hover:opacity-90`}
            >
              {pct > 7 ? ph.phase_name.replace('_', ' ') : ''}
            </button>
          )
        })}
        <div
          className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-red-500"
          style={{ left: `${Math.min(100, (activeFrame / Math.max(totalFrames - 1, 1)) * 100)}%` }}
        />
      </div>
      <div className="flex flex-wrap gap-2 text-[10px] text-slate-500">
        <span>Click any phase segment to jump video &amp; 3D skeleton to its start frame.</span>
      </div>
    </div>
  )
}

