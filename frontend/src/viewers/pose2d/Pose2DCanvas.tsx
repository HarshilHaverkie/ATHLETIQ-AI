import React, { useEffect, useRef } from 'react'
import type { Pose2DArtifact } from '@/types'

interface Pose2DCanvasProps {
  pose2d: Pose2DArtifact
  frameIndex: number
  showSkeleton: boolean
  showLandmarks: boolean
  useSmoothed: boolean
  selectedJointIndex: number | null
  onSelectJoint: (index: number | null) => void
  className?: string
}

export function Pose2DCanvas({
  pose2d,
  frameIndex,
  showSkeleton,
  showLandmarks,
  useSmoothed,
  selectedJointIndex,
  onSelectJoint,
  className = '',
}: Pose2DCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const clampedFrame = Math.max(
    0,
    Math.min(frameIndex, Math.max((pose2d.smoothed_2d_norm?.length ?? 1) - 1, 0)),
  )

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const w = canvas.width
    const h = canvas.height
    ctx.clearRect(0, 0, w, h)

    if (!showSkeleton && !showLandmarks) return

    const frames = useSmoothed ? pose2d.smoothed_2d_norm : pose2d.raw_2d_norm
    const pts = frames?.[clampedFrame]
    const scores = pose2d.scores?.[clampedFrame]
    if (!pts || !scores) return

    const leftSet = new Set(pose2d.left_indices || [])
    const rightSet = new Set(pose2d.right_indices || [])
    const confThr = 0.25

    if (showSkeleton) {
      for (const [a, b] of pose2d.edges || []) {
        if (a >= pts.length || b >= pts.length) continue
        if (scores[a] < confThr || scores[b] < confThr) continue
        const x1 = pts[a][0] * w
        const y1 = pts[a][1] * h
        const x2 = pts[b][0] * w
        const y2 = pts[b][1] * h
        const avgConf = Math.min(1, Math.max(0.35, (scores[a] + scores[b]) * 0.5))

        ctx.save()
        ctx.globalAlpha = avgConf
        ctx.lineWidth = 3
        ctx.lineCap = 'round'
        if (rightSet.has(a) || rightSet.has(b)) {
          ctx.strokeStyle = '#3B82F6' // Electric Blue for right side
        } else if (leftSet.has(a) || leftSet.has(b)) {
          ctx.strokeStyle = '#FFFFFF' // Crisp White for left side
        } else {
          ctx.strokeStyle = '#94A3B8' // Neutral slate for torso/midline
        }
        ctx.beginPath()
        ctx.moveTo(x1, y1)
        ctx.lineTo(x2, y2)
        ctx.stroke()
        ctx.restore()
      }
    }

    if (showLandmarks) {
      pts.forEach((pt, idx) => {
        if (idx >= 23 && pose2d.schema === 'coco_wholebody_133') return
        const sc = scores[idx] ?? 0
        if (sc < confThr) return
        const cx = pt[0] * w
        const cy = pt[1] * h
        const isSelected = selectedJointIndex === idx

        ctx.save()
        ctx.globalAlpha = Math.min(1, Math.max(0.4, sc))
        ctx.beginPath()
        ctx.arc(cx, cy, isSelected ? 7 : 4.5, 0, Math.PI * 2)
        ctx.fillStyle = isSelected
          ? '#3B82F6'
          : rightSet.has(idx)
            ? '#3B82F6'
            : '#FFFFFF'
        ctx.fill()
        ctx.lineWidth = isSelected ? 2.5 : 1.5
        ctx.strokeStyle = '#172554'
        ctx.stroke()
        ctx.restore()
      })
    }
  }, [pose2d, clampedFrame, showSkeleton, showLandmarks, useSmoothed, selectedJointIndex])

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current
    if (!canvas) return
    const rect = canvas.getBoundingClientRect()
    const clickX = (e.clientX - rect.left) / Math.max(rect.width, 1)
    const clickY = (e.clientY - rect.top) / Math.max(rect.height, 1)

    const frames = useSmoothed ? pose2d.smoothed_2d_norm : pose2d.raw_2d_norm
    const pts = frames?.[clampedFrame]
    const scores = pose2d.scores?.[clampedFrame]
    if (!pts || !scores) return

    let bestIdx: number | null = null
    let bestDist = 0.045
    pts.forEach((pt, idx) => {
      if ((scores[idx] ?? 0) < 0.25) return
      const d = Math.hypot(pt[0] - clickX, pt[1] - clickY)
      if (d < bestDist) {
        bestDist = d
        bestIdx = idx
      }
    })
    onSelectJoint(bestIdx)
  }

  return (
    <canvas
      ref={canvasRef}
      width={pose2d.width || 720}
      height={pose2d.height || 1280}
      onClick={handleClick}
      className={`cursor-crosshair ${className}`}
    />
  )
}

