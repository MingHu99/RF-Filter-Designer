import { useRef } from 'react'
import { AlertTriangle, X, Zap } from 'lucide-react'
import { useDialogFocusTrap } from '../../lib/useDialogFocusTrap'

export interface ScrewWriteBackRow {
  index: number
  label: string
  pairedWith?: number | null
  curMm: number
  nextMm: number
  deltaMm: number
  clearanceMm: number
  tight: boolean
}

export type ScrewWriteBackPostAction = 'apply_only' | 'sync_hfss' | 'sync_and_solve'

export interface ScrewWriteBackModalProps {
  open: boolean
  converged: boolean
  isRefMatrixSymmetric?: boolean
  applySymmetric: boolean
  onApplySymmetricChange: (val: boolean) => void
  applyPostAction: ScrewWriteBackPostAction
  onApplyPostActionChange: (val: ScrewWriteBackPostAction) => void
  rows: ScrewWriteBackRow[]
  minSafeClearanceMm?: number
  onClose: () => void
  onConfirm: () => void
}

/** 1-Click CME -> 3D / HFSS screw write-back diff & safety preview modal. */
export function ScrewWriteBackModal({
  open,
  converged,
  isRefMatrixSymmetric = true,
  applySymmetric,
  onApplySymmetricChange,
  applyPostAction,
  onApplyPostActionChange,
  rows,
  minSafeClearanceMm = 0.7,
  onClose,
  onConfirm,
}: ScrewWriteBackModalProps) {
  const modalRef = useRef<HTMLDivElement | null>(null)
  useDialogFocusTrap(open, modalRef, onClose)

  if (!open) return null

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <div
        className="fixed inset-0 backdrop-blur-[2px]"
        style={{ background: 'var(--s-backdrop)' }}
        onClick={onClose}
      />
      <div
        ref={modalRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="screw-writeback-modal-title"
        className="rf-glass-pop relative z-10 w-full max-w-lg rounded-xl overflow-hidden text-xs"
        style={{
          background: 'var(--s2)',
          border: '1px solid var(--ln3)',
          boxShadow: 'var(--shadow-lg)',
          color: 'var(--t0)',
        }}
      >
        <div
          className="px-4 py-3 flex items-center justify-between"
          style={{ background: 'var(--s3)', borderBottom: '1px solid var(--ln)' }}
        >
          <div className="flex items-center gap-2 font-semibold" style={{ color: 'var(--t0)' }}>
            <Zap className="h-4 w-4" style={{ color: 'var(--ok)' }} />
            <span id="screw-writeback-modal-title">回写 CME 建议螺钉深度至 3D / HFSS 模型</span>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rf-btn sm icon ghost"
            aria-label="关闭弹窗"
            title="关闭 (Esc)"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="p-4 space-y-3">
          {!converged && (
            <div
              className="rounded px-3 py-2 text-[11px] flex items-start gap-2"
              style={{
                background: 'var(--wa-s)',
                border: '1px solid var(--wa-l)',
                color: 'var(--wa-tx)',
              }}
            >
              <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" style={{ color: 'var(--wa)' }} />
              <span>当前 CME 提取未达到紧收敛，请确认差异预览合理后再执行写入。</span>
            </div>
          )}

          <label
            className={`flex items-center justify-between rounded px-3 py-2 ${
              isRefMatrixSymmetric ? 'cursor-pointer' : 'cursor-not-allowed opacity-60'
            }`}
            style={{ background: 'var(--s0)', border: '1px solid var(--ln)' }}
            title={
              !isRefMatrixSymmetric
                ? '当前参考耦合矩阵非镜像对称（如非对称零点或非对称耦合拓扑），不可启用对称对均值写入'
                : '开启后对称腔体（如 R1↔R6）自动取均值写入，与 ② 窗与螺钉 对称锁及 HFSS 半模型保持一致'
            }
          >
            <div>
              <div className="font-medium" style={{ color: 'var(--t0)' }}>
                对称对取均值同步写入
              </div>
              <div className="text-[11px]" style={{ color: 'var(--t2)' }}>
                {isRefMatrixSymmetric
                  ? '开启后对称腔体（如 R1↔R6）自动取均值写入，与 ② 窗与螺钉 对称锁及 HFSS 半模型保持一致'
                  : '当前参考耦合矩阵非镜像对称，仅支持逐腔独立回写以防破坏非对称调谐'}
              </div>
            </div>
            <input
              type="checkbox"
              disabled={!isRefMatrixSymmetric}
              checked={isRefMatrixSymmetric && applySymmetric}
              onChange={(e) => onApplySymmetricChange(e.target.checked)}
              title={
                !isRefMatrixSymmetric
                  ? '当前参考耦合矩阵非镜像对称，无法启用对称对均值同步写入'
                  : '启用或关闭对称对均值同步写入'
              }
              className="accent-cyan-500 h-4 w-4 disabled:cursor-not-allowed"
            />
          </label>

          {/* Diff Preview Table */}
          <div
            className="rounded max-h-48 overflow-y-auto"
            style={{ background: 'var(--s0)', border: '1px solid var(--ln)' }}
          >
            <table className="w-full text-left font-mono text-[11px]">
              <thead
                className="sticky top-0"
                style={{
                  background: 'var(--s3)',
                  borderBottom: '1px solid var(--ln)',
                  color: 'var(--t2)',
                }}
              >
                <tr>
                  <th className="px-2.5 py-1.5">腔体</th>
                  <th className="px-2.5 py-1.5">当前 (mm)</th>
                  <th className="px-2.5 py-1.5">目标 (mm)</th>
                  <th className="px-2.5 py-1.5">变化量</th>
                  <th className="px-2.5 py-1.5">写后间隙</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.index} style={{ borderBottom: '1px solid var(--ln)' }}>
                    <td className="px-2.5 py-1.5 font-semibold" style={{ color: 'var(--ac-tx)' }}>
                      {r.label}
                      {r.pairedWith && (
                        <span className="ml-1 text-[10px]" style={{ color: 'var(--t3)' }}>
                          ↔R{r.pairedWith}
                        </span>
                      )}
                    </td>
                    <td className="px-2.5 py-1.5" style={{ color: 'var(--t2)' }}>
                      {r.curMm.toFixed(2)}
                    </td>
                    <td className="px-2.5 py-1.5 font-semibold" style={{ color: 'var(--t0)' }}>
                      {r.nextMm.toFixed(2)}
                    </td>
                    <td
                      className="px-2.5 py-1.5 font-semibold"
                      style={{ color: r.deltaMm >= 0 ? 'var(--er-tx)' : 'var(--wa-tx)' }}
                    >
                      {r.deltaMm >= 0 ? '+' : ''}
                      {r.deltaMm.toFixed(2)}
                    </td>
                    <td
                      className="px-2.5 py-1.5 font-semibold"
                      style={{ color: r.tight ? 'var(--er-tx)' : 'var(--ok-tx)' }}
                    >
                      {r.clearanceMm.toFixed(2)} mm {r.tight ? '⚠' : ''}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {rows.some((r) => r.tight) && (
            <div
              className="rounded px-3 py-1.5 text-[11px]"
              style={{
                background: 'var(--er-s)',
                border: '1px solid var(--er-l)',
                color: 'var(--er-tx)',
              }}
            >
              ⚠ 存在写后螺钉间隙小于 {minSafeClearanceMm.toFixed(2)} mm 的腔体，高功率场景请注意击穿风险。
            </div>
          )}

          {/* Post-Write Execution Mode */}
          <div className="space-y-1.5">
            <div className="text-[11px] font-medium" style={{ color: 'var(--t1)' }}>
              回写后动作
            </div>
            <div className="grid grid-cols-3 gap-2">
              {(
                [
                  ['apply_only', '回写至 ② 窗与螺钉', '更新 3D 与滑块'],
                  ['sync_hfss', '同步 HFSS 变量', '原地更新不重开'],
                  ['sync_and_solve', '同步并立即求解', '更新变量并跑仿真'],
                ] as const
              ).map(([val, title, sub]) => {
                const active = applyPostAction === val
                return (
                  <button
                    key={val}
                    type="button"
                    onClick={() => onApplyPostActionChange(val)}
                    className="rounded-lg p-2 text-left transition cursor-pointer"
                    style={
                      active
                        ? {
                            background: 'var(--ok-s)',
                            border: '1px solid var(--ok-l)',
                            color: 'var(--ok-tx)',
                          }
                        : {
                            background: 'var(--s0)',
                            border: '1px solid var(--ln)',
                            color: 'var(--t1)',
                          }
                    }
                  >
                    <div className="font-semibold text-[11px]">{title}</div>
                    <div className="text-[10px] mt-0.5" style={{ color: 'var(--t2)' }}>
                      {sub}
                    </div>
                  </button>
                )
              })}
            </div>
          </div>
        </div>

        <div
          className="px-4 py-2.5 flex items-center justify-end gap-2"
          style={{ background: 'var(--s3)', borderTop: '1px solid var(--ln)' }}
        >
          <button type="button" onClick={onClose} className="rf-btn px-3 h-7">
            取消
          </button>
          <button
            type="button"
            disabled={rows.length === 0}
            onClick={onConfirm}
            className="rf-btn pri px-3.5 h-7"
          >
            <Zap className="h-3.5 w-3.5 fill-current" />
            确认回写 ({rows.length} 腔)
          </button>
        </div>
      </div>
    </div>
  )
}
