/**
 * MarkdownView — renders course markdown with rigor filtering, course callout
 * boxes, syntax highlighting, and heading anchors.
 */
import { useMemo } from 'react'
import { renderMarkdown } from '../lib/content'
import { useRigor } from '../lib/rigor'

export function MarkdownView({ markdown, className }: { markdown: string; className?: string }) {
  const { rigor } = useRigor()
  const html = useMemo(() => renderMarkdown(markdown, { rigor }), [markdown, rigor])
  return (
    <div
      className={`prose-course ${className ?? ''}`}
      // content is repo-authored markdown; escaped/normalized by the renderer
      dangerouslySetInnerHTML={{ __html: html }}
    />
  )
}
