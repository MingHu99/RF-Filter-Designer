/**
 * Fast zero-copy Float32 / Uint16 / Uint32 Base64 mesh buffer decoder for Three.js.
 * Seamlessly supports both compact binary (`f32_b64`) payloads and legacy JSON number arrays.
 */

export interface EncodedMeshPartBuffers {
  positions?: number[]
  normals?: number[]
  indices?: number[]
  positions_f32_b64?: string
  normals_f32_b64?: string
  indices_u16_b64?: string
  indices_u32_b64?: string
}

export interface DecodedMeshPartBuffers {
  positions: Float32Array
  normals: Float32Array
  indices: Uint16Array | Uint32Array
}

function decodeBase64ToBytes(b64: string): Uint8Array {
  const binStr = atob(b64)
  const len = binStr.length
  const bytes = new Uint8Array(len)
  for (let i = 0; i < len; i++) {
    bytes[i] = binStr.charCodeAt(i)
  }
  return bytes
}

export function decodeFloat32Base64(b64: string): Float32Array {
  const bytes = decodeBase64ToBytes(b64)
  if (bytes.byteLength % 4 !== 0) {
    throw new Error(`Invalid Float32 Base64 buffer length: ${bytes.byteLength} bytes`)
  }
  return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)
}

export function decodeUint16Base64(b64: string): Uint16Array {
  const bytes = decodeBase64ToBytes(b64)
  if (bytes.byteLength % 2 !== 0) {
    throw new Error(`Invalid Uint16 Base64 buffer length: ${bytes.byteLength} bytes`)
  }
  return new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2)
}

export function decodeUint32Base64(b64: string): Uint32Array {
  const bytes = decodeBase64ToBytes(b64)
  if (bytes.byteLength % 4 !== 0) {
    throw new Error(`Invalid Uint32 Base64 buffer length: ${bytes.byteLength} bytes`)
  }
  return new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)
}

export function decodeMeshPartBuffers(part: EncodedMeshPartBuffers): DecodedMeshPartBuffers {
  const positions = part.positions_f32_b64
    ? decodeFloat32Base64(part.positions_f32_b64)
    : Float32Array.from(part.positions ?? [])

  const normals = part.normals_f32_b64
    ? decodeFloat32Base64(part.normals_f32_b64)
    : Float32Array.from(part.normals ?? [])

  let indices: Uint16Array | Uint32Array
  if (part.indices_u16_b64) {
    indices = decodeUint16Base64(part.indices_u16_b64)
  } else if (part.indices_u32_b64) {
    indices = decodeUint32Base64(part.indices_u32_b64)
  } else {
    const raw = part.indices ?? []
    let maxIdx = 0
    for (let i = 0; i < raw.length; i++) {
      if (raw[i] > maxIdx) maxIdx = raw[i]
    }
    indices = maxIdx < 65536 ? Uint16Array.from(raw) : Uint32Array.from(raw)
  }

  return { positions, normals, indices }
}
