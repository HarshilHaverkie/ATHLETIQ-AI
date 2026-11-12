import React, { useState } from 'react'
import { NavLink, Outlet, useNavigate } from 'react-router-dom'
import {
  Activity,
  BarChart3,
  BookOpen,
  Boxes,
  ChevronRight,
  Database,
  FileBarChart2,
  Film,
  FlaskConical,
  GitCompare,
  LayoutDashboard,
  LogOut,
  Menu,
  PlusCircle,
  ScanLine,
  Settings,
  ShieldCheck,
  TrendingUp,
  UserCog,
  Users,
  X,
} from 'lucide-react'
import { useAuth } from '@/hooks/useAuth'
import { Badge, Button } from '@/components/ui'
import type { UserRole } from '@/types'

interface NavItem {
  label: string
  to: string
  icon: React.ComponentType<{ className?: string }>
  roles: UserRole[]
}

interface NavGroup {
  heading: string
  items: NavItem[]
}

const NAV_GROUPS: NavGroup[] = [
  {
    heading: 'Workspace',
    items: [
      { label: 'Overview', to: '/', icon: LayoutDashboard, roles: ['admin', 'coach', 'athlete', 'viewer'] },
      { label: 'Athletes', to: '/athletes', icon: Users, roles: ['admin', 'coach', 'viewer'] },
      { label: 'Sessions', to: '/sessions', icon: Activity, roles: ['admin', 'coach', 'athlete', 'viewer'] },
      { label: 'Video Library', to: '/videos', icon: Film, roles: ['admin', 'coach', 'viewer'] },
    ],
  },
  {
    heading: 'Analysis',
    items: [
      { label: 'New Analysis', to: '/analysis/new', icon: PlusCircle, roles: ['admin', 'coach'] },
      { label: 'Movement Analysis', to: '/analysis/workspace', icon: ScanLine, roles: ['admin', 'coach', 'athlete', 'viewer'] },
      { label: '2D Pose Viewer', to: '/analysis/pose-2d', icon: ScanLine, roles: ['admin', 'coach', 'athlete', 'viewer'] },
      { label: '3D Pose Viewer', to: '/analysis/pose-3d', icon: Boxes, roles: ['admin', 'coach', 'athlete', 'viewer'] },
      { label: 'Technique Comparison', to: '/analysis/compare', icon: GitCompare, roles: ['admin', 'coach', 'viewer'] },
    ],
  },
  {
    heading: 'Performance',
    items: [
      { label: 'Analytics', to: '/performance/analytics', icon: BarChart3, roles: ['admin', 'coach', 'athlete', 'viewer'] },
      { label: 'Progress Tracking', to: '/performance/progress', icon: TrendingUp, roles: ['admin', 'coach', 'athlete', 'viewer'] },
      { label: 'Reports', to: '/performance/reports', icon: FileBarChart2, roles: ['admin', 'coach', 'athlete', 'viewer'] },
    ],
  },
  {
    heading: 'Research',
    items: [
      { label: 'Model Benchmarking', to: '/research/benchmarks', icon: FlaskConical, roles: ['admin', 'coach', 'viewer'] },
      { label: 'Model Registry', to: '/research/models', icon: BookOpen, roles: ['admin', 'coach', 'viewer'] },
      { label: 'Dataset Information', to: '/research/datasets', icon: Database, roles: ['admin', 'coach', 'viewer'] },
    ],
  },
  {
    heading: 'Administration',
    items: [
      { label: 'Users', to: '/admin/users', icon: UserCog, roles: ['admin'] },
      { label: 'Roles', to: '/admin/roles', icon: ShieldCheck, roles: ['admin'] },
      { label: 'Settings', to: '/admin/settings', icon: Settings, roles: ['admin'] },
      { label: 'Integrations', to: '/admin/integrations', icon: Boxes, roles: ['admin'] },
      { label: 'Audit Logs', to: '/admin/audit-logs', icon: FileBarChart2, roles: ['admin'] },
    ],
  },
]

export function AppShell() {
  const { user, logout } = useAuth()
  const navigate = useNavigate()
  const [mobileOpen, setMobileOpen] = useState(false)

  if (!user) return null

  const renderSidebar = () => (
    <div className="flex h-full flex-col bg-[#172554] text-white">
      <div className="flex items-center justify-between border-b border-blue-900/60 px-5 py-4">
        <div>
          <div className="flex items-center gap-2">
            <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-[#3B82F6] text-xs font-bold text-white">
              AQ
            </div>
            <span className="text-base font-bold tracking-tight">AthletiQ AI</span>
          </div>
          <p className="mt-0.5 text-[10px] tracking-wide text-blue-200">
            Haverkie AI Biomechanics
          </p>
        </div>
        <button
          className="lg:hidden text-blue-200 hover:text-white"
          onClick={() => setMobileOpen(false)}
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      {(user.role === 'admin' || user.role === 'coach') && (
        <div className="px-4 pt-4">
          <Button
            variant="primary"
            className="w-full justify-center shadow-sm"
            onClick={() => {
              setMobileOpen(false)
              navigate('/analysis/new')
            }}
          >
            <PlusCircle className="h-4 w-4" />
            New Analysis
          </Button>
        </div>
      )}

      <nav className="flex-1 space-y-5 overflow-y-auto px-3 py-4">
        {NAV_GROUPS.map((group) => {
          const visible = group.items.filter((it) => it.roles.includes(user.role))
          if (!visible.length) return null
          return (
            <div key={group.heading}>
              <p className="px-2.5 pb-1.5 text-[10px] font-semibold uppercase tracking-wider text-blue-300/80">
                {group.heading}
              </p>
              <div className="space-y-0.5">
                {visible.map((item) => {
                  const Icon = item.icon
                  return (
                    <NavLink
                      key={item.to}
                      to={item.to}
                      end={item.to === '/'}
                      onClick={() => setMobileOpen(false)}
                      className={({ isActive }) =>
                        `flex items-center justify-between rounded-lg px-2.5 py-2 text-xs font-medium transition-colors ${
                          isActive
                            ? 'bg-[#3B82F6] text-white'
                            : 'text-blue-100/85 hover:bg-white/10 hover:text-white'
                        }`
                      }
                    >
                      <span className="flex items-center gap-2.5">
                        <Icon className="h-4 w-4 shrink-0" />
                        {item.label}
                      </span>
                      <ChevronRight className="h-3.5 w-3.5 opacity-40" />
                    </NavLink>
                  )
                })}
              </div>
            </div>
          )
        })}
      </nav>

      <div className="border-t border-blue-900/60 p-4">
        <div className="flex items-center justify-between gap-2">
          <div className="min-w-0">
            <p className="truncate text-xs font-semibold text-white">{user.full_name}</p>
            <p className="truncate text-[11px] text-blue-200">{user.workspace_name}</p>
          </div>
          <Badge tone="blue" className="uppercase">
            {user.role}
          </Badge>
        </div>
        <button
          onClick={logout}
          className="mt-3 flex w-full items-center justify-center gap-1.5 rounded-lg border border-blue-800/70 py-1.5 text-xs text-blue-100 hover:bg-white/10"
        >
          <LogOut className="h-3.5 w-3.5" />
          Sign out
        </button>
      </div>
    </div>
  )

  return (
    <div className="flex min-h-screen bg-slate-50">
      {/* Desktop Sidebar */}
      <aside className="hidden w-64 shrink-0 lg:block">{renderSidebar()}</aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="w-64">{renderSidebar()}</div>
          <div className="flex-1 bg-slate-900/50" onClick={() => setMobileOpen(false)} />
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 items-center justify-between border-b border-slate-200 bg-white px-4 lg:px-6">
          <div className="flex items-center gap-3">
            <button
              className="rounded-lg border border-slate-200 p-1.5 text-[#172554] lg:hidden"
              onClick={() => setMobileOpen(true)}
            >
              <Menu className="h-5 w-5" />
            </button>
            <span className="text-xs font-medium text-slate-500">
              Understand Movement. Improve Performance.
            </span>
          </div>
          <div className="flex items-center gap-2">
            <Badge tone="neutral">2D + Optional 3D Pipeline</Badge>
            <Badge tone="navy">{user.workspace_name}</Badge>
          </div>
        </header>

        <main className="flex-1 p-4 lg:p-6">
          <Outlet />
        </main>
      </div>
    </div>
  )
}

