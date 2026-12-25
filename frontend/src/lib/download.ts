/** Shared browser file download utilities (eliminates 6+ ad-hoc Blob/anchor copies). */

export function downloadTextBlob(
  filename: string,
  content: string,
  mime = 'text/plain;charset=utf-8',
): void {
  const blob = new Blob([content], { type: mime })
  downloadBinaryBlob(filename, blob)
}

export function downloadBinaryBlob(filename: string, blob: Blob): void {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  document.body.removeChild(a)
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function downloadBase64Blob(
  filename: string,
  base64: string,
  mime = 'application/octet-stream',
): void {
  const binStr = window.atob(base64)
  const bytes = new Uint8Array(binStr.length)
  for (let i = 0; i < binStr.length; i += 1) {
    bytes[i] = binStr.charCodeAt(i)
  }
  downloadBinaryBlob(filename, new Blob([bytes], { type: mime }))
}
