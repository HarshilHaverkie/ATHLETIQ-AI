import React from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Trash2 } from 'lucide-react'
import { apiFetch, streamVideoUrl } from '@/api/client'
import { Badge, Button, Card, EmptyState } from '@/components/ui'
import { useAuth } from '@/hooks/useAuth'

interface VideoItem {
  id: string
  filename: string
  mime_type: string
  has_thumbnail: boolean
  has_annotated: boolean
  created_at: string
  metadata: {
    duration_seconds: number
    width: number
    height: number
    fps: number
    codec: string
    file_size_bytes: number
    quality_warnings: string[]
  } | null
}

export function VideoLibraryPage() {
  const { user } = useAuth()
  const qc = useQueryClient()
  const { data: videos = [], isLoading } = useQuery({
    queryKey: ['videos'],
    queryFn: () => apiFetch<VideoItem[]>('/videos'),
  })

  const delMut = useMutation({
    mutationFn: (id: string) => apiFetch(`/videos/${id}`, { method: 'DELETE' }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['videos'] })
      qc.invalidateQueries({ queryKey: ['dashboard'] })
    },
  })

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-[#172554]">Video Library</h1>
        <p className="text-xs text-slate-500">
          Uploaded athlete recordings stored with sanitized UUID object keys and probed metadata.
        </p>
      </div>

      {isLoading ? (
        <p className="text-xs text-slate-500">Loading uploaded videos...</p>
      ) : videos.length === 0 ? (
        <EmptyState
          title="No live uploaded videos yet"
          description="Upload a video under New Analysis to store, validate, probe, and process footage."
        />
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {videos.map((v) => (
            <Card key={v.id} className="overflow-hidden">
              {v.has_thumbnail ? (
                <img
                  src={streamVideoUrl(v.id, 'thumbnail')}
                  alt={v.filename}
                  className="h-44 w-full bg-slate-900 object-contain"
                />
              ) : (
                <div className="flex h-44 items-center justify-center bg-[#172554] text-xs text-blue-200">
                  No thumbnail
                </div>
              )}
              <div className="space-y-2 p-4">
                <div className="flex items-start justify-between gap-2">
                  <p className="truncate text-sm font-semibold text-[#172554]">{v.filename}</p>
                  {v.has_annotated && <Badge tone="blue">Annotated MP4</Badge>}
                </div>
                {v.metadata && (
                  <p className="text-xs text-slate-500">
                    {v.metadata.width}×{v.metadata.height} • {v.metadata.fps} FPS •{' '}
                    {v.metadata.duration_seconds}s • {v.metadata.codec}
                  </p>
                )}
                {v.metadata?.quality_warnings?.map((w, i) => (
                  <p key={i} className="rounded bg-amber-50 px-2 py-1 text-[11px] text-amber-800">
                    {w}
                  </p>
                ))}
                {(user?.role === 'admin' || user?.role === 'coach') && (
                  <div className="pt-2 text-right">
                    <Button
                      size="sm"
                      variant="danger"
                      onClick={() => delMut.mutate(v.id)}
                      disabled={delMut.isPending}
                    >
                      <Trash2 className="h-3.5 w-3.5" /> Delete
                    </Button>
                  </div>
                )}
              </div>
            </Card>
          ))}
        </div>
      )}
    </div>
  )
}

