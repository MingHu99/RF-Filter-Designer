import { beforeEach, describe, expect, it } from 'vitest'
import { useFilterStore } from '../store/useFilterStore'

describe('useFilterStore 3D focus & local sensitivity linkage', () => {
  beforeEach(() => {
    useFilterStore.setState({
      activeStage: 'synth',
      activeTab: 'sparam',
      selectedCell: [1, 4],
      hoveredResonatorIdx: null,
      hoveredCouplingPair: null,
      hoveredPortIdx: null,
      linked3DFocusTarget: null,
      linked3DFocusSeq: 0,
      localSensitivity: null,
      localSensitivityLoading: false,
    })
  })

  it('syncs selectedCell, hover target, and sequence for resonator, coupling, and port targets', () => {
    const store = useFilterStore.getState()

    store.focus3DTarget({ kind: 'resonator', index: 2 })
    let s = useFilterStore.getState()
    expect(s.selectedCell).toEqual([2, 2])
    expect(s.hoveredResonatorIdx).toBe(2)
    expect(s.hoveredCouplingPair).toBeNull()
    expect(s.hoveredPortIdx).toBeNull()
    expect(s.linked3DFocusTarget).toEqual({ kind: 'resonator', index: 2 })
    expect(s.linked3DFocusSeq).toBe(1)
    expect(s.activeStage).toBe('synth')

    store.focus3DTarget({ kind: 'coupling', pair: [4, 1] }, { jumpToEm: true })
    s = useFilterStore.getState()
    expect(s.selectedCell).toEqual([1, 4])
    expect(s.hoveredCouplingPair).toEqual([1, 4])
    expect(s.hoveredResonatorIdx).toBeNull()
    expect(s.linked3DFocusSeq).toBe(2)
    expect(s.activeStage).toBe('em')
    expect(s.activeTab).toBe('em_3d')
    expect(s.physViewportMode).toBe('assembly3d')

    store.focus3DTarget({ kind: 'port', index: 2 })
    s = useFilterStore.getState()
    expect(s.hoveredPortIdx).toBe(2)
    expect(s.selectedCell).toEqual([s.spec.order, s.spec.order + 1])

    store.clearLinked3DFocus()
    s = useFilterStore.getState()
    expect(s.linked3DFocusTarget).toBeNull()
    expect(s.hoveredResonatorIdx).toBeNull()
    expect(s.hoveredCouplingPair).toBeNull()
    expect(s.hoveredPortIdx).toBeNull()
  })
})
