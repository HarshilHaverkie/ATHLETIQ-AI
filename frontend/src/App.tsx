import React from 'react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { AuthProvider, useAuth } from '@/hooks/useAuth'
import { AppShell } from '@/layouts/AppShell'
import { LoginPage } from '@/pages/LoginPage'
import { OverviewPage } from '@/pages/OverviewPage'
import { AthletesPage } from '@/pages/AthletesPage'
import { SessionsPage } from '@/pages/SessionsPage'
import { VideoLibraryPage } from '@/pages/VideoLibraryPage'
import { NewAnalysisPage } from '@/pages/NewAnalysisPage'
import { SessionWorkspacePage } from '@/pages/SessionWorkspacePage'
import { TechniqueComparisonPage } from '@/pages/TechniqueComparisonPage'
import { AnalyticsPage, ProgressTrackingPage, ReportsPage } from '@/pages/PerformancePages'
import { BenchmarksPage, DatasetsPage, ModelRegistryPage } from '@/pages/ResearchPages'
import {
  AdminAuditLogsPage,
  AdminIntegrationsPage,
  AdminRolesPage,
  AdminSettingsPage,
  AdminUsersPage,
} from '@/pages/AdminPages'

const queryClient = new QueryClient()

function ProtectedRoutes() {
  const { user, loading } = useAuth()
  if (loading) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-50 text-sm text-[#172554]">
        Loading AthletiQ AI...
      </div>
    )
  }
  if (!user) return <Navigate to="/login" replace />

  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route path="/" element={<OverviewPage />} />
        <Route path="/athletes" element={<AthletesPage />} />
        <Route path="/sessions" element={<SessionsPage />} />
        <Route path="/sessions/:sessionId" element={<SessionWorkspacePage />} />
        <Route path="/videos" element={<VideoLibraryPage />} />
        <Route path="/analysis/new" element={<NewAnalysisPage />} />
        <Route path="/analysis/workspace" element={<SessionWorkspacePage defaultPanel="all" />} />
        <Route path="/analysis/pose-2d" element={<SessionWorkspacePage defaultPanel="2d" />} />
        <Route path="/analysis/pose-3d" element={<SessionWorkspacePage defaultPanel="3d" />} />
        <Route path="/analysis/compare" element={<TechniqueComparisonPage />} />
        <Route path="/performance/analytics" element={<AnalyticsPage />} />
        <Route path="/performance/progress" element={<ProgressTrackingPage />} />
        <Route path="/performance/reports" element={<ReportsPage />} />
        <Route path="/research/benchmarks" element={<BenchmarksPage />} />
        <Route path="/research/models" element={<ModelRegistryPage />} />
        <Route path="/research/datasets" element={<DatasetsPage />} />
        <Route path="/admin/users" element={<AdminUsersPage />} />
        <Route path="/admin/roles" element={<AdminRolesPage />} />
        <Route path="/admin/settings" element={<AdminSettingsPage />} />
        <Route path="/admin/integrations" element={<AdminIntegrationsPage />} />
        <Route path="/admin/audit-logs" element={<AdminAuditLogsPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  )
}

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <AuthProvider>
        <BrowserRouter>
          <Routes>
            <Route path="/login" element={<LoginPage />} />
            <Route path="/*" element={<ProtectedRoutes />} />
          </Routes>
        </BrowserRouter>
      </AuthProvider>
    </QueryClientProvider>
  )
}

export default App

