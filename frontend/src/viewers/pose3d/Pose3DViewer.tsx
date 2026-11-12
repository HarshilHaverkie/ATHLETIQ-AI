import React, { useMemo, useRef, useState } from 'react'
import { Canvas, useThree } from '@react-three/fiber'
import { Grid, Line, OrbitControls, Text } from '@react-three/drei'
import * as THREE from 'three'
import type { Pose3DArtifact } from '@/types'
import { Badge, Button } from '@/components/ui'

type CameraPreset = 'free' | 'front' | 'side' | 'rear'

const PRESET_POSITIONS: Record<Exclude<CameraPreset, 'free'>, [number, number, number]> = {
  front: [0, 0.2, 2.6],
  side: [2.6, 0.2, 0],
  rear: [0, 0.2, -2.6],
}

function CameraController({ preset }: { preset: CameraPreset }) {
  const { camera } = useThree()
  const controlsRef = useRef<any>(null)

  React.useEffect(() => {
    if (preset === 'free') return
    const pos = PRESET_POSITIONS[preset]
    camera.position.set(pos[0], pos[1], pos[2])
    camera.lookAt(0, 0, 0)
    if (controlsRef.current) {
      controlsRef.current.target.set(0, 0, 0)
      controlsRef.current.update()
    }
  }, [preset, camera])

  return <OrbitControls ref={controlsRef} enableDamping dampingFactor={0.08} />
}

function SkeletonScene({
  pose3d,
  frameIndex,
  selectedJointIndex,
  onSelectJoint,
  preset,
}: {
  pose3d: Pose3DArtifact
  frameIndex: number
  selectedJointIndex: number | null
  onSelectJoint: (idx: number | null) => void
  preset: CameraPreset
}) {
  const clamped = Math.max(
    0,
    Math.min(frameIndex, Math.max((pose3d.smoothed_3d?.length ?? 1) - 1, 0)),
  )

  const joints3D = useMemo(() => {
    const rawPts = pose3d.smoothed_3d?.[clamped] || pose3d.raw_3d?.[clamped] || []
    // MediaPipe world coordinates have +y downward; invert y so head is up in Three.js
    return rawPts.map(([x, y, z]) => new THREE.Vector3(x, -y, -z))
  }, [pose3d, clamped])

  const leftSet = useMemo(() => new Set(pose3d.left_indices || []), [pose3d])
  const rightSet = useMemo(() => new Set(pose3d.right_indices || []), [pose3d])

  const minFloorY = useMemo(() => {
    if (!joints3D.length) return -0.9
    return Math.min(...joints3D.map((v) => v.y)) - 0.04
  }, [joints3D])

  return (
    <>
      <color attach="background" args={['#0F172A']} />
      <ambientLight intensity={0.7} />
      <directionalLight position={[3, 5, 4]} intensity={0.9} />
      <CameraController preset={preset} />

      <Grid
        position={[0, minFloorY, 0]}
        args={[4, 4]}
        cellSize={0.25}
        cellColor="#1E293B"
        sectionSize={1.0}
        sectionColor="#334155"
        fadeDistance={7}
      />

      {/* Coordinate Axis Indicators */}
      <Line points={[[0, minFloorY, 0], [0.45, minFloorY, 0]]} color="#3B82F6" lineWidth={2} />
      <Line points={[[0, minFloorY, 0], [0, minFloorY + 0.45, 0]]} color="#FFFFFF" lineWidth={2} />
      <Line points={[[0, minFloorY, 0], [0, minFloorY, 0.45]]} color="#64748B" lineWidth={2} />
      <Text position={[0.52, minFloorY, 0]} fontSize={0.07} color="#3B82F6">
        X
      </Text>
      <Text position={[0, minFloorY + 0.52, 0]} fontSize={0.07} color="#FFFFFF">
        Y
      </Text>
      <Text position={[0, minFloorY, 0.52]} fontSize={0.07} color="#94A3B8">
        Z
      </Text>

      {/* Bone Segments */}
      {(pose3d.edges || []).map(([a, b], edgeIdx) => {
        const pa = joints3D[a]
        const pb = joints3D[b]
        if (!pa || !pb) return null
        if (pa.lengthSq() < 1e-6 && pb.lengthSq() < 1e-6) return null
        const isSelected = selectedJointIndex === a || selectedJointIndex === b
        const color = isSelected
          ? '#60A5FA'
          : rightSet.has(a) || rightSet.has(b)
            ? '#3B82F6'
            : leftSet.has(a) || leftSet.has(b)
              ? '#FFFFFF'
              : '#94A3B8'
        return (
          <Line
            key={`${a}-${b}-${edgeIdx}`}
            points={[
              [pa.x, pa.y, pa.z],
              [pb.x, pb.y, pb.z],
            ]}
            color={color}
            lineWidth={isSelected ? 4.5 : 2.8}
          />
        )
      })}

      {/* Joint Spheres */}
      {joints3D.map((pos, idx) => {
        if (pos.lengthSq() < 1e-6 && idx !== 0) return null
        const isSel = selectedJointIndex === idx
        const color = isSel
          ? '#3B82F6'
          : rightSet.has(idx)
            ? '#3B82F6'
            : '#FFFFFF'
        return (
          <mesh
            key={idx}
            position={[pos.x, pos.y, pos.z]}
            onClick={(e) => {
              e.stopPropagation()
              onSelectJoint(isSel ? null : idx)
            }}
          >
            <sphereGeometry args={[isSel ? 0.036 : 0.024, 16, 16]} />
            <meshStandardMaterial
              color={color}
              emissive={isSel ? '#3B82F6' : '#172554'}
              emissiveIntensity={isSel ? 0.6 : 0.2}
            />
          </mesh>
        )
      })}
    </>
  )
}

export function Pose3DViewer({
  pose3d,
  frameIndex,
  activePhase,
  selectedJointIndex,
  onSelectJoint,
}: {
  pose3d: Pose3DArtifact | null
  frameIndex: number
  activePhase?: string | null
  selectedJointIndex: number | null
  onSelectJoint: (idx: number | null) => void
}) {
  const [preset, setPreset] = useState<CameraPreset>('front')

  if (!pose3d || !pose3d.smoothed_3d?.length) {
    return (
      <div className="flex h-full min-h-[340px] flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-50 p-6 text-center">
        <Badge tone="warn">3D Skeleton Unavailable</Badge>
        <p className="mt-2 text-sm font-semibold text-[#172554]">
          2D Biomechanics Active (3D Pose Not Available)
        </p>
        <p className="mt-1 max-w-sm text-xs text-slate-500">
          This session uses 2D pose estimation only or 3D estimation did not produce valid world
          landmarks. All 2D joint angles, phases, symmetry, and charts remain active.
        </p>
      </div>
    )
  }

  const clamped = Math.max(0, Math.min(frameIndex, pose3d.smoothed_3d.length - 1))
  const selCoords =
    selectedJointIndex !== null ? pose3d.smoothed_3d[clamped]?.[selectedJointIndex] : null
  const selName =
    selectedJointIndex !== null ? pose3d.names?.[selectedJointIndex] : null

  return (
    <div className="flex flex-col overflow-hidden rounded-xl border border-slate-200 bg-[#0F172A] text-white">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-[#172554] px-3 py-2">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold tracking-wide text-white">
            3D Pose Viewer
          </span>
          <Badge tone="blue">{pose3d.coordinate_system}</Badge>
          {activePhase && <Badge tone="navy">{activePhase}</Badge>}
        </div>
        <div className="flex items-center gap-1">
          {(['front', 'side', 'rear', 'free'] as CameraPreset[]).map((p) => (
            <Button
              key={p}
              size="sm"
              variant={preset === p ? 'primary' : 'outline'}
              className={
                preset === p
                  ? 'h-7 px-2 text-[11px]'
                  : 'h-7 border-slate-700 bg-slate-900 px-2 text-[11px] text-slate-200 hover:bg-slate-800'
              }
              onClick={() => setPreset(p)}
            >
              {p.toUpperCase()}
            </Button>
          ))}
        </div>
      </div>

      <div className="relative h-[340px] w-full">
        <Canvas camera={{ position: [0, 0.2, 2.6], fov: 45 }}>
          <SkeletonScene
            pose3d={pose3d}
            frameIndex={clamped}
            selectedJointIndex={selectedJointIndex}
            onSelectJoint={onSelectJoint}
            preset={preset}
          />
        </Canvas>
        <div className="pointer-events-none absolute bottom-2 left-2 right-2 flex flex-wrap items-center justify-between gap-2">
          <span className="rounded bg-slate-950/80 px-2 py-1 text-[10px] text-slate-300">
            Uncalibrated monocular root-relative estimate ({pose3d.is_calibrated_world ? 'calibrated' : 'relative scale'})
          </span>
          {selName && selCoords && (
            <span className="rounded border border-[#3B82F6] bg-[#172554]/90 px-2 py-1 font-mono text-[10px] text-white">
              {selName}: ({selCoords[0].toFixed(3)}, {selCoords[1].toFixed(3)}, {selCoords[2].toFixed(3)})
            </span>
          )}
        </div>
      </div>
    </div>
  )
}

