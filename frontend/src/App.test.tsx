import React from 'react'
import { describe, expect, it, vi, beforeEach } from 'vitest'
import '@testing-library/jest-dom/vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { LoginPage } from '@/pages/LoginPage'
import { OverviewPage } from '@/pages/OverviewPage'
import { Pose2DCanvas } from '@/viewers/pose2d/Pose2DCanvas'
import { Pose3DViewer } from '@/viewers/pose3d/Pose3DViewer'
import { JointAngleTimelineChart } from '@/charts/BiomechanicsCharts'
import type { JointMeasurement, Pose2DArtifact } from '@/types'

const mockLogin = vi.fn()
const mockUser = {
  id: 'u1',
  email: 'coach@athletiq.ai',
  full_name: 'Coach Elena Vance',
  role: 'coach' as const,
  workspace_id: 'w1',
  workspace_name: 'Haverkie Performance Lab',
}

vi.mock('@/hooks/useAuth', () => ({
  useAuth: () => ({
    user: mockUser,
    loading: false,
    login: mockLogin,
    logout: vi.fn(),
  }),
}))

describe('AthletiQ AI Frontend Suite', () => {
  beforeEach(() => {
    cleanup()
    vi.restoreAllMocks()
    mockLogin.mockReset()
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe() {}
        unobserve() {}
        disconnect() {}
      },
    )
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      clearRect: vi.fn(),
      save: vi.fn(),
      restore: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      stroke: vi.fn(),
      arc: vi.fn(),
      fill: vi.fn(),
      fillText: vi.fn(),
    } as unknown as CanvasRenderingContext2D)
  })

  it('renders branded LoginPage with tagline and demo account quick-fill buttons', () => {
    render(
      <MemoryRouter>
        <LoginPage />
      </MemoryRouter>,
    )

    expect(screen.getByText('AthletiQ AI')).toBeInTheDocument()
    expect(screen.getByText('Understand Movement. Improve Performance.')).toBeInTheDocument()
    expect(screen.getByText('Demo Environment Accounts')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Coach/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Admin/i })).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /Athlete/i }))
    const emailInput = document.querySelector('input[type="email"]') as HTMLInputElement
    expect(emailInput.value).toBe('athlete@athletiq.ai')
  })

  it('renders OverviewPage KPI cards, demo labels, and charts from API response', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({
        counts: {
          total_athletes: 6,
          total_sessions: 16,
          completed_sessions: 16,
          videos_processed: 1,
        },
        activity_breakdown: [{ activity: 'Squat Analysis', count: 6 }],
        quality_breakdown: [{ quality: 'high', count: 16 }],
        model_processing_stats: {
          jobs_executed: 1,
          avg_pipeline_ms: 4200,
          model_usage: [{ model: 'mediapipe_heavy', sessions: 16 }],
        },
        performance_trends: [
          {
            session_id: 's1',
            date: '2026-11-01',
            title: 'Baseline Barbell Back Squat',
            activity: 'Squat Analysis',
            mean_confidence_pct: 94.2,
            is_demo: true,
          },
        ],
        recent_sessions: [
          {
            id: 's1',
            title: 'Baseline Barbell Back Squat',
            athlete_name: 'Liam Mercer',
            activity_name: 'Squat Analysis',
            status: 'completed',
            analysis_quality: 'high',
            has_3d_pose: true,
            is_demo: true,
            demo_label: 'Precomputed Sample Analysis',
            recorded_at: '2026-11-01T00:00:00Z',
          },
        ],
        recent_athletes: [
          {
            id: 'a1',
            full_name: 'Liam Mercer',
            primary_sport: 'Strength & Conditioning',
            dominant_side: 'right',
            is_demo: true,
          },
        ],
      }),
    } as Response)

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter>
          <OverviewPage />
        </MemoryRouter>
      </QueryClientProvider>,
    )

    await waitFor(() => {
      expect(screen.getByText('Movement Intelligence Overview')).toBeInTheDocument()
    })
    expect(screen.getByText('Total Athletes')).toBeInTheDocument()
    expect(screen.getByText('4.2s')).toBeInTheDocument()
    expect(screen.getByText('Demo Sample')).toBeInTheDocument()
    expect(fetchMock).toHaveBeenCalled()
  })

  it('renders Pose3DViewer graceful fallback when 3D skeleton is unavailable', () => {
    render(
      <Pose3DViewer
        pose3d={null}
        frameIndex={0}
        selectedJointIndex={null}
        onSelectJoint={() => {}}
      />,
    )
    expect(screen.getByText('3D Skeleton Unavailable')).toBeInTheDocument()
    expect(screen.getByText('2D Biomechanics Active (3D Pose Not Available)')).toBeInTheDocument()
  })

  it('renders Pose2DCanvas element and JointAngleTimelineChart without crashing', () => {
    const pose2d: Pose2DArtifact = {
      schema: 'blazepose_33',
      names: ['nose', 'left_knee', 'right_knee'],
      edges: [[0, 1], [1, 2]],
      left_indices: [1],
      right_indices: [2],
      width: 720,
      height: 1280,
      timestamps_ms: [0, 33.3],
      raw_2d_norm: [[[0.5, 0.2], [0.45, 0.6], [0.55, 0.6]], [[0.5, 0.21], [0.45, 0.62], [0.55, 0.62]]],
      smoothed_2d_norm: [[[0.5, 0.2], [0.45, 0.6], [0.55, 0.6]], [[0.5, 0.21], [0.45, 0.62], [0.55, 0.62]]],
      scores: [[0.95, 0.92, 0.91], [0.94, 0.91, 0.90]],
    }
    const joints: JointMeasurement[] = [
      {
        id: 'j1',
        joint_name: 'left_knee_flexion',
        label: 'Left Knee Angle',
        side: 'left',
        unit: 'degrees',
        coordinate_basis: '2d_image_plane',
        min_value: 82.5,
        max_value: 171.2,
        mean_value: 124.0,
        rom_value: 88.7,
        min_frame: 1,
        max_frame: 0,
        valid_frame_pct: 100.0,
        series: [171.2, 82.5],
      },
    ]

    const { container } = render(
      <div>
        <Pose2DCanvas
          pose2d={pose2d}
          frameIndex={0}
          showSkeleton={true}
          showLandmarks={true}
          useSmoothed={true}
          selectedJointIndex={null}
          onSelectJoint={() => {}}
        />
        <JointAngleTimelineChart joints={joints} activeFrame={0} onSelectFrame={() => {}} />
      </div>,
    )

    expect(container.querySelector('canvas')).not.toBeNull()
  })
})
