import { describe, expect, it } from 'vitest'
import {
  decodeFloat32Base64,
  decodeMeshPartBuffers,
  decodeUint16Base64,
  decodeUint32Base64,
} from '../lib/meshBuffers'

function encodeTypedArrayBase64(view: ArrayBufferView): string {
  const bytes = new Uint8Array(view.buffer, view.byteOffset, view.byteLength)
  let bin = ''
  for (let i = 0; i < bytes.length; i++) {
    bin += String.fromCharCode(bytes[i])
  }
  return btoa(bin)
}

describe('meshBuffers binary f32_b64 decoder', () => {
  it('decodes little-endian Float32, Uint16, and Uint32 Base64 buffers accurately', () => {
    const pos = new Float32Array([0.0, -12.5, 42.25, 1.5, 2.5, 3.5])
    const nrm = new Float32Array([0, 0, 1, 0, 1, 0])
    const u16 = new Uint16Array([0, 1, 2, 2, 1, 0])
    const u32 = new Uint32Array([0, 65535, 70000])

    const decPos = decodeFloat32Base64(encodeTypedArrayBase64(pos))
    const decNrm = decodeFloat32Base64(encodeTypedArrayBase64(nrm))
    const decU16 = decodeUint16Base64(encodeTypedArrayBase64(u16))
    const decU32 = decodeUint32Base64(encodeTypedArrayBase64(u32))

    expect(Array.from(decPos)).toEqual(Array.from(pos))
    expect(Array.from(decNrm)).toEqual(Array.from(nrm))
    expect(Array.from(decU16)).toEqual(Array.from(u16))
    expect(Array.from(decU32)).toEqual(Array.from(u32))
  })

  it('decodes binary f32_b64 mesh parts with u16 and u32 indices', () => {
    const pos = new Float32Array([1, 2, 3, 4, 5, 6, 7, 8, 9])
    const nrm = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1])
    const u16 = new Uint16Array([0, 1, 2])
    const u32 = new Uint32Array([0, 1, 70001])

    const decoded16 = decodeMeshPartBuffers({
      positions_f32_b64: encodeTypedArrayBase64(pos),
      normals_f32_b64: encodeTypedArrayBase64(nrm),
      indices_u16_b64: encodeTypedArrayBase64(u16),
    })
    expect(decoded16.positions).toBeInstanceOf(Float32Array)
    expect(decoded16.normals).toBeInstanceOf(Float32Array)
    expect(decoded16.indices).toBeInstanceOf(Uint16Array)
    expect(Array.from(decoded16.positions)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9])
    expect(Array.from(decoded16.indices)).toEqual([0, 1, 2])

    const decoded32 = decodeMeshPartBuffers({
      positions_f32_b64: encodeTypedArrayBase64(pos),
      normals_f32_b64: encodeTypedArrayBase64(nrm),
      indices_u32_b64: encodeTypedArrayBase64(u32),
    })
    expect(decoded32.indices).toBeInstanceOf(Uint32Array)
    expect(Array.from(decoded32.indices)).toEqual([0, 1, 70001])
  })

  it('falls back seamlessly to legacy JSON number arrays', () => {
    const small = decodeMeshPartBuffers({
      positions: [0, 1, 2],
      normals: [0, 0, 1],
      indices: [0, 1, 2],
    })
    expect(small.positions).toBeInstanceOf(Float32Array)
    expect(small.indices).toBeInstanceOf(Uint16Array)
    expect(Array.from(small.positions)).toEqual([0, 1, 2])

    const large = decodeMeshPartBuffers({
      positions: [0, 1, 2],
      normals: [0, 0, 1],
      indices: [0, 1, 65536],
    })
    expect(large.indices).toBeInstanceOf(Uint32Array)
    expect(Array.from(large.indices)).toEqual([0, 1, 65536])
  })

  it('throws on misaligned binary buffer byte lengths', () => {
    const bad3Bytes = btoa('\x01\x02\x03')
    expect(() => decodeFloat32Base64(bad3Bytes)).toThrow(/Invalid Float32 Base64 buffer length/)
    expect(() => decodeUint16Base64(bad3Bytes)).toThrow(/Invalid Uint16 Base64 buffer length/)
    expect(() => decodeUint32Base64(bad3Bytes)).toThrow(/Invalid Uint32 Base64 buffer length/)
  })
})
