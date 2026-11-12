import React, { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { apiFetch } from '@/api/client'
import { Badge, Button, Card, CardHeader } from '@/components/ui'

export function AdminUsersPage() {
  const qc = useQueryClient()
  const { data: users = [] } = useQuery({
    queryKey: ['admin-users'],
    queryFn: () => apiFetch<any[]>('/admin/users'),
  })
  const [email, setEmail] = useState('')
  const [fullName, setFullName] = useState('')
  const [password, setPassword] = useState('AthletiQ2026!')
  const [roleName, setRoleName] = useState('coach')

  const createMut = useMutation({
    mutationFn: () =>
      apiFetch('/admin/users', {
        method: 'POST',
        body: JSON.stringify({ email, full_name: fullName, password, role_name: roleName }),
      }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['admin-users'] })
      setEmail('')
      setFullName('')
    },
  })

  const roleMut = useMutation({
    mutationFn: ({ userId, role }: { userId: string; role: string }) =>
      apiFetch(`/admin/users/${userId}/role`, {
        method: 'PATCH',
        body: JSON.stringify({ role_name: role }),
      }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['admin-users'] }),
  })

  return (
    <div className="space-y-6">
      <h1 className="text-xl font-bold text-[#172554]">Workspace Users</h1>
      <Card className="p-4">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-5">
          <input value={fullName} onChange={(e) => setFullName(e.target.value)} placeholder="Full Name" className="rounded border border-slate-300 px-3 py-1.5 text-xs" />
          <input value={email} onChange={(e) => setEmail(e.target.value)} placeholder="Email" className="rounded border border-slate-300 px-3 py-1.5 text-xs" />
          <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} placeholder="Password" className="rounded border border-slate-300 px-3 py-1.5 text-xs" />
          <select value={roleName} onChange={(e) => setRoleName(e.target.value)} className="rounded border border-slate-300 px-2 py-1.5 text-xs">
            <option value="coach">Coach</option>
            <option value="athlete">Athlete</option>
            <option value="viewer">Viewer</option>
            <option value="admin">Admin</option>
          </select>
          <Button size="sm" onClick={() => createMut.mutate()} disabled={!email || !fullName || createMut.isPending}>
            Add User
          </Button>
        </div>
      </Card>
      <Card>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-[11px] uppercase text-slate-500">
              <tr>
                <th className="px-4 py-2.5">Name</th>
                <th className="px-4 py-2.5">Email</th>
                <th className="px-4 py-2.5">Role</th>
                <th className="px-4 py-2.5">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {users.map((u) => (
                <tr key={u.user_id}>
                  <td className="px-4 py-2.5 font-semibold text-[#172554]">{u.full_name}</td>
                  <td className="px-4 py-2.5 text-slate-600">{u.email}</td>
                  <td className="px-4 py-2.5">
                    <select
                      value={u.role}
                      onChange={(e) => roleMut.mutate({ userId: u.user_id, role: e.target.value })}
                      className="rounded border border-slate-300 px-2 py-1 text-xs"
                    >
                      <option value="admin">admin</option>
                      <option value="coach">coach</option>
                      <option value="athlete">athlete</option>
                      <option value="viewer">viewer</option>
                    </select>
                  </td>
                  <td className="px-4 py-2.5"><Badge tone="blue">{u.status}</Badge></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  )
}

export function AdminRolesPage() {
  const { data: roles = [] } = useQuery({
    queryKey: ['admin-roles'],
    queryFn: () => apiFetch<any[]>('/admin/roles'),
  })
  return (
    <div className="space-y-4">
      <h1 className="text-xl font-bold text-[#172554]">RBAC Roles</h1>
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {roles.map((r) => (
          <Card key={r.id} className="p-4">
            <div className="flex items-center justify-between">
              <span className="text-sm font-bold uppercase text-[#172554]">{r.name}</span>
              <Badge tone="neutral">{r.is_system ? 'System Role' : 'Custom'}</Badge>
            </div>
            <p className="mt-1.5 text-xs text-slate-600">{r.description}</p>
          </Card>
        ))}
      </div>
    </div>
  )
}

export function AdminSettingsPage() {
  const qc = useQueryClient()
  const { data } = useQuery({
    queryKey: ['admin-settings'],
    queryFn: () => apiFetch<any>('/admin/settings'),
  })
  const [maxSize, setMaxSize] = useState(250)
  const [maxDur, setMaxDur] = useState(120)
  const [fps, setFps] = useState(30)

  React.useEffect(() => {
    if (data?.settings) {
      setMaxSize(data.settings.max_video_size_mb ?? 250)
      setMaxDur(data.settings.max_video_duration_seconds ?? 120)
      setFps(data.settings.frame_sampling_fps ?? 30)
    }
  }, [data])

  const saveMut = useMutation({
    mutationFn: () =>
      apiFetch('/admin/settings', {
        method: 'PATCH',
        body: JSON.stringify({
          max_video_size_mb: maxSize,
          max_video_duration_seconds: maxDur,
          frame_sampling_fps: fps,
        }),
      }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['admin-settings'] }),
  })

  return (
    <div className="space-y-6">
      <h1 className="text-xl font-bold text-[#172554]">Workspace Settings</h1>
      <Card className="max-w-xl p-5 space-y-4">
        <div>
          <label className="block text-xs font-medium text-slate-700">Max Video Size (MB)</label>
          <input type="number" value={maxSize} onChange={(e) => setMaxSize(Number(e.target.value))} className="mt-1 w-full rounded border border-slate-300 px-3 py-2 text-sm" />
        </div>
        <div>
          <label className="block text-xs font-medium text-slate-700">Max Video Duration (seconds)</label>
          <input type="number" value={maxDur} onChange={(e) => setMaxDur(Number(e.target.value))} className="mt-1 w-full rounded border border-slate-300 px-3 py-2 text-sm" />
        </div>
        <div>
          <label className="block text-xs font-medium text-slate-700">Default Frame Sampling Rate (FPS)</label>
          <input type="number" value={fps} onChange={(e) => setFps(Number(e.target.value))} className="mt-1 w-full rounded border border-slate-300 px-3 py-2 text-sm" />
        </div>
        <Button onClick={() => saveMut.mutate()} disabled={saveMut.isPending}>
          {saveMut.isPending ? 'Saving...' : 'Save Configuration'}
        </Button>
      </Card>
    </div>
  )
}

export function AdminIntegrationsPage() {
  return (
    <div className="space-y-4">
      <h1 className="text-xl font-bold text-[#172554]">Integrations &amp; Inference Backends</h1>
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <Card className="p-4">
          <Badge tone="blue">Active</Badge>
          <h3 className="mt-2 text-sm font-semibold text-[#172554]">MediaPipe Pose Landmarker</h3>
          <p className="mt-1 text-xs text-slate-600">Apache-2.0 local 2D + root-relative 3D inference via Heavy/Full bundles.</p>
        </Card>
        <Card className="p-4">
          <Badge tone="neutral">Optional</Badge>
          <h3 className="mt-2 text-sm font-semibold text-[#172554]">Google Gemini (google-genai)</h3>
          <p className="mt-1 text-xs text-slate-600">Optional structured explanation layer; falls back deterministically when key is unset.</p>
        </Card>
        <Card className="p-4">
          <Badge tone="neutral">S3 / Local</Badge>
          <h3 className="mt-2 text-sm font-semibold text-[#172554]">Object Storage Abstraction</h3>
          <p className="mt-1 text-xs text-slate-600">Local filesystem in development, S3-compatible bucket in production.</p>
        </Card>
      </div>
    </div>
  )
}

export function AdminAuditLogsPage() {
  const { data: logs = [] } = useQuery({
    queryKey: ['admin-audit-logs'],
    queryFn: () => apiFetch<any[]>('/admin/audit-logs'),
  })
  return (
    <div className="space-y-4">
      <h1 className="text-xl font-bold text-[#172554]">Audit Logs</h1>
      <Card>
        <CardHeader title="Recent Security & Workspace Events" />
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-[11px] uppercase text-slate-500">
              <tr>
                <th className="px-4 py-2">Timestamp</th>
                <th className="px-4 py-2">Action</th>
                <th className="px-4 py-2">Resource</th>
                <th className="px-4 py-2">Details</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {logs.map((l) => (
                <tr key={l.id}>
                  <td className="px-4 py-2 font-mono text-[11px] text-slate-500">{new Date(l.created_at).toLocaleString()}</td>
                  <td className="px-4 py-2 font-semibold text-[#172554]">{l.action}</td>
                  <td className="px-4 py-2 text-slate-600">{l.resource_type}</td>
                  <td className="px-4 py-2 font-mono text-[10px] text-slate-500">{JSON.stringify(l.metadata)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  )
}

