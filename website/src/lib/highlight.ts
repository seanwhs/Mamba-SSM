/**
 * tokenizer.ts — tiny code/syntax highlighter for the website readers.
 * Zero-dependency, regex-based; supports ts/js, python, bash, json, css.
 * Output is HTML with span classes; input is HTML-escaped first.
 */

const ESCAPE: Record<string, string> = {
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&#39;',
}

export function escapeHtml(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ESCAPE[c])
}

type Rule = { re: RegExp; cls: string }

const SHARED: Rule[] = [
  { re: /\/\/[^\n]*/g, cls: 'tok-comment' },
  { re: /#[^\n]*/g, cls: 'tok-comment' },
  { re: /\/\*[\s\S]*?\*\//g, cls: 'tok-comment' },
  { re: /"""[\s\S]*?"""/g, cls: 'tok-string' },
  { re: /'''[\s\S]*?'''/g, cls: 'tok-string' },
  { re: /"(?:[^"\\\n]|\\.)*"/g, cls: 'tok-string' },
  { re: /'(?:[^'\\\n]|\\.)*'/g, cls: 'tok-string' },
  { re: /`(?:[^`\\]|\\.)*`/g, cls: 'tok-string' },
  { re: /\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b/gi, cls: 'tok-number' },
]

const KEYWORDS: Record<string, string[]> = {
  ts: ['const', 'let', 'var', 'function', 'return', 'if', 'else', 'for', 'while', 'switch', 'case', 'break', 'continue', 'new', 'class', 'extends', 'import', 'export', 'from', 'default', 'try', 'catch', 'finally', 'throw', 'typeof', 'instanceof', 'await', 'async', 'yield', 'interface', 'type', 'enum', 'implements', 'public', 'private', 'protected', 'readonly', 'static', 'get', 'set', 'this', 'super', 'null', 'undefined', 'true', 'false', 'as', 'in', 'of', 'void', 'never', 'unknown', 'any', 'string', 'number', 'boolean'],
  python: ['def', 'return', 'if', 'elif', 'else', 'for', 'while', 'break', 'continue', 'import', 'from', 'as', 'class', 'try', 'except', 'finally', 'raise', 'with', 'lambda', 'yield', 'pass', 'global', 'nonlocal', 'assert', 'del', 'in', 'is', 'not', 'and', 'or', 'None', 'True', 'False', 'self', 'async', 'await'],
  bash: ['if', 'then', 'else', 'fi', 'for', 'while', 'do', 'done', 'case', 'esac', 'function', 'return', 'export', 'local', 'echo', 'cd', 'npm', 'node', 'git', 'cp', 'mv', 'mkdir', 'rm', 'ls', 'cat', 'set'],
  json: ['true', 'false', 'null'],
  css: [],
}

const KEYWORD_RE: Record<string, RegExp> = Object.fromEntries(
  Object.entries(KEYWORDS).map(([lang, words]) => [
    lang,
    new RegExp(`\\b(?:${words.join('|')})\\b`, 'g'),
  ]),
)

/**
 * Highlight a code snippet. Returns HTML string with <span class="tok-*"> wraps.
 * @param code raw code (already escaped? no — raw; we escape here)
 */
export function highlight(code: string, lang: string): string {
  const l = lang.toLowerCase()
  const escaped = escapeHtml(code)
  if (l === 'text' || l === '' || l === 'plaintext') return escaped
  const kw = KEYWORD_RE[l === 'js' ? 'ts' : l]
  if (!kw && !SHARED.some((r) => ['tok-comment', 'tok-string'].includes(r.cls))) return escaped
  if (!KEYWORDS[l === 'js' ? 'ts' : l]) return highlightSharedOnly(escaped)

  // mask strings/comments first so keywords inside them are not highlighted
  const masks: string[] = []
  let masked = escaped
  const maskRules = SHARED.filter((r) => ['tok-comment', 'tok-string'].includes(r.cls))
  for (const rule of maskRules) {
    masked = masked.replace(rule.re, (m) => {
      masks.push(`<span class="${rule.cls}">${m}</span>`)
      return `\u0000${masks.length - 1}\u0000`
    })
  }
  let out = masked.replace(kw, (m) => `<span class="tok-keyword">${m}</span>`)
  out = out.replace(/\u0000(\d+)\u0000/g, (_, i) => masks[Number(i)])
  // numbers (outside masks already restored — keep simple: highlight remaining bare numbers)
  out = out.replace(/(?<![\w&])(\d+(?:\.\d+)?)(?![\w;])/g, '<span class="tok-number">$1</span>')
  return out
}

function highlightSharedOnly(escaped: string): string {
  let out = escaped
  const masks: string[] = []
  for (const rule of SHARED.filter((r) => ['tok-comment', 'tok-string'].includes(r.cls))) {
    out = out.replace(rule.re, (m) => {
      masks.push(`<span class="${rule.cls}">${m}</span>`)
      return `\u0000${masks.length - 1}\u0000`
    })
  }
  return out.replace(/\u0000(\d+)\u0000/g, (_, i) => masks[Number(i)])
}
