import { expect, it } from 'vitest'
import { parseTouchstonePreview } from '../lib/touchstonePreview'

it('reads only network rows and respects reversed two-port ordering', () => {
  const data = [
    '[Version] 2.0', '# GHz S DB R 50', '[Number of Ports] 2',
    '[Two-Port Data Order] 12_21', '[Number of Frequencies] 2',
    '[Reference]', '50 50', '[Network Data]',
    '1 -12 0 -40 0', '-2 0 -15 0', '2 -13 0 -41 0 -3 0 -16 0',
    '[Noise Data]', '1 2 3 4 5', '[End]',
  ].join('\n')
  expect(parseTouchstonePreview(data, 'test.ts')).toEqual({
    numPorts: 2, freqMhz: [1000, 2000], s11Db: [-12, -13], s21Db: [-2, -3],
  })
})

it('preserves legacy S21 order and rejects truncated rows', () => {
  const text = '# MHz S RI R 50\n1 0 0 1 0 0 0 0 0\n2 0 0 0.5 0 0 0 0 0'
  expect(parseTouchstonePreview(text)?.s21Db).toEqual([0, -6.021])
  expect(parseTouchstonePreview(text + '\n3 0')).toBeNull()
})
