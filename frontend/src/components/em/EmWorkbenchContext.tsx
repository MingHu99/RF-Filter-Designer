import { createContext, useContext } from 'react'
import type { EmWorkbenchController } from './useEmWorkbenchController'

const EmWorkbenchContext = createContext<EmWorkbenchController | null>(null)

export const EmWorkbenchProvider = EmWorkbenchContext.Provider

export function useEmWorkbench(): EmWorkbenchController {
  const ctx = useContext(EmWorkbenchContext)
  if (!ctx) {
    throw new Error('useEmWorkbench must be used inside EmWorkbenchProvider')
  }
  return ctx
}
