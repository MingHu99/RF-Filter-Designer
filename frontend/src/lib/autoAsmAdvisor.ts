import type { AutoAsmIterRecord, AutoAsmJobStatus } from '../components/em/emTypes'

export type AutoAsmAdviceKind =
  | 'idle'
  | 'running'
  | 'converged'
  | 'target_rl_unverified'
  | 'screw_locked_stuck'
  | 'improving_continue'
  | 'design_off_band'
  | 'failed'
  | 'stopped'

export interface AutoAsmAdvice {
  kind: AutoAsmAdviceKind
  tone: 'info' | 'ok' | 'warn' | 'bad'
  title: string
  detail: string
  /** Recommended next step badge shown on the 4-step workflow bar (1..4). */
  activeStep: 1 | 2 | 3 | 4
  /** Primary actionable fix CTA if applicable. */
  primaryAction?:
    | 'switch_to_design_and_restart'
    | 'resume_more_iters'
    | 'apply_best'
    | 'back_to_stage2'
  secondaryAction?: 'apply_best' | 'pull_cme' | 'back_to_stage2' | 'resume_more_iters'
  recommendedExtraIters?: number
}

export interface AutoAsmAdvisorInput {
  job: AutoAsmJobStatus | null
  history: AutoAsmIterRecord[]
  isActive: boolean
  mode: 'design_screwless' | 'screw_tune'
  targetRlDb: number
  maxIters: number
  fixedScrewMm: number
  centerFreqMhz: number
  bandwidthMhz: number
  cavityWidthMm: number
  cavityHeightMm: number
}

function getIterRl(rec: AutoAsmIterRecord | undefined): number | null {
  if (!rec) return null
  const v = rec.passband_rl_db ?? rec.pb_rl_db ?? rec.rl_db
  return typeof v === 'number' && Number.isFinite(v) ? v : null
}

function getIterFmid(rec: AutoAsmIterRecord | undefined): number | null {
  if (!rec) return null
  const v = rec.measured_f0_mhz ?? rec.f_mid_mhz
  return typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : null
}

function getIterErr(rec: AutoAsmIterRecord | undefined): number | null {
  if (!rec) return null
  const v = rec.parameter_error_norm ?? rec.err_norm ?? rec.residual_norm
  return typeof v === 'number' && Number.isFinite(v) ? v : null
}

export function evaluateAutoAsmAdvice(input: AutoAsmAdvisorInput): AutoAsmAdvice {
  const {
    job,
    history,
    isActive,
    mode,
    targetRlDb,
    maxIters,
    fixedScrewMm,
    centerFreqMhz,
    bandwidthMhz,
    cavityWidthMm,
    cavityHeightMm,
  } = input

  if (!job) {
    if (mode === 'screw_tune') {
      return {
        kind: 'idle',
        tone: 'warn',
        title: '当前选择了「实物螺钉精修 (锁CNC尺寸)」',
        detail:
          '该模式会锁死杆长、窗宽与端口抽头，仅调螺钉。首次全波优化请先切回「纯结构设计 (调杆/窗/抽头)」，待通带对准后再用螺钉精修。',
        activeStep: 1,
        primaryAction: 'switch_to_design_and_restart',
      }
    }
    return {
      kind: 'idle',
      tone: 'info',
      title: '准备就绪：推荐直接启动「纯结构设计」全波闭环',
      detail: `将自动以两阶段粗精网格（0.025→0.012）联合优化杆长、窗宽与抽头，目标回波 ${targetRlDb.toFixed(1)} dB（建议 ${Math.max(8, maxIters)} 轮）。`,
      activeStep: 2,
    }
  }

  const rawState = String(job.status ?? job.stage ?? job.state ?? '').toLowerCase()
  const effMode = job.mode ?? mode
  const itersDone = history.length
  const iterCap = job.max_iterations ?? maxIters
  const lastRec = history[history.length - 1]
  const firstRec = history[0]
  const bestRl =
    typeof job.best_rl_db === 'number' && Number.isFinite(job.best_rl_db)
      ? job.best_rl_db
      : (history.reduce<number | null>((acc, r) => {
          const rl = getIterRl(r)
          if (rl == null) return acc
          return acc == null || rl > acc ? rl : acc
        }, null) ?? 0)
  const measuredF0 = getIterFmid(lastRec) ?? getIterFmid(firstRec)
  const freqOffsetMhz =
    measuredF0 != null && centerFreqMhz > 0 ? measuredF0 - centerFreqMhz : null
  const firstErr = getIterErr(firstRec)
  const lastErr = getIterErr(lastRec)

  if (isActive) {
    const stageLbl = String(lastRec?.stage ?? lastRec?.mesh_stage ?? job.stage ?? '').toLowerCase()
    const stageHint =
      stageLbl === 'fine'
        ? '细网格精修阶段 (ΔS=0.012)'
        : stageLbl === 'coarse'
          ? '粗网格快速拉频阶段 (ΔS=0.025)'
          : stageLbl === 'verify_full'
            ? '全模型终检阶段'
            : 'HFSS 建模与求解中'
    return {
      kind: 'running',
      tone: 'info',
      title: `Auto-ASM 运行中 · 第 ${Math.max(1, itersDone)}/${iterCap} 轮（${stageHint}）`,
      detail:
        job.message ||
        `当前历史最优 RL = ${bestRl.toFixed(2)} dB（目标 ${targetRlDb.toFixed(1)} dB），可随时点击「停止」并自动回写最优尺寸。`,
      activeStep: 2,
    }
  }

  if (rawState === 'failed' || rawState === 'error') {
    return {
      kind: 'failed',
      tone: 'bad',
      title: '全波闭环执行异常中止',
      detail: job.message || '请检查本机 HFSS 会话是否就绪，或确认端口/路径配置后重试。',
      activeStep: 2,
    }
  }

  if (rawState === 'stopped' || rawState === 'cancelled') {
    return {
      kind: 'stopped',
      tone: 'warn',
      title: `已手动停止（历史最优 RL = ${bestRl.toFixed(2)} dB）`,
      detail:
        '已自动保留历史最优物理尺寸，可直接点击「应用最优尺寸至 3D」或随时「断点续跑」继续优化。',
      activeStep: 3,
      primaryAction: 'apply_best',
      secondaryAction: 'resume_more_iters',
    }
  }

  // Converged — strictly trust backend final convergence verdict (fine mesh + residual + RL)!
  if (Boolean(job.converged)) {
    return {
      kind: 'converged',
      tone: 'ok',
      title: `已通过终检收敛（最优 RL = ${bestRl.toFixed(2)} dB ≥ 目标 ${targetRlDb.toFixed(1)} dB）`,
      detail:
        '下一步：① 点击「应用最优尺寸至 3D」写回当前设计；② 可点击「拉取 → ④ CME」核验耦合矩阵，或在下方导出 STEP / 加工 BOM / 验收报告。',
      activeStep: 4,
      primaryAction: 'apply_best',
      secondaryAction: 'pull_cme',
    }
  }

  // Passband RL met target (e.g. on coarse mesh or before matrix residual / fine-mesh verification passed)
  if (bestRl >= targetRlDb - 0.05) {
    return {
      kind: 'target_rl_unverified',
      tone: 'warn',
      title: `通带 RL 已达标（${bestRl.toFixed(2)} dB），但尚未通过终检收敛`,
      detail:
        '该最优 RL 可能来自粗网格阶段，或耦合矩阵残差 / 细网格终检尚未满足收敛判据。建议先「断点续跑」完成细网格终检验证；若确需提前采用，也可先应用最优尺寸后手动拉取全波复核。',
      activeStep: 3,
      primaryAction: 'resume_more_iters',
      secondaryAction: 'apply_best',
      recommendedExtraIters: 2,
    }
  }

  // Reached max_iterations without reaching target RL — diagnose WHY!
  const fOffText =
    freqOffsetMhz != null && Math.abs(freqOffsetMhz) >= 15
      ? `（实测通带中心 ≈ ${measuredF0!.toFixed(0)} MHz，相对目标 ${centerFreqMhz.toFixed(0)} MHz ${freqOffsetMhz < 0 ? '偏低' : '偏高'} ${Math.abs(freqOffsetMhz).toFixed(0)} MHz）`
      : ''

  if (effMode === 'screw_tune' && (bestRl < 10.0 || (freqOffsetMhz != null && Math.abs(freqOffsetMhz) > Math.max(30, 0.25 * bandwidthMhz)))) {
    const shallowHint =
      fixedScrewMm < 1.0
        ? `且预留螺钉仅 ${fixedScrewMm.toFixed(2)} mm，往高频退螺钉行程已顶死`
        : '螺钉调节行程有限'
    return {
      kind: 'screw_locked_stuck',
      tone: 'warn',
      title: `已跑满 ${itersDone}/${iterCap} 轮自动停止（未收敛：RL = ${bestRl.toFixed(2)} dB）`,
      detail: `当前为「实物螺钉精修」模式，杆长 / 窗宽 / 端口抽头全部锁死${fOffText}，${shallowHint}，单靠螺钉无法把通带拉回目标频段。请先切回「纯结构设计 (调杆/窗/抽头)」跑 10 轮！`,
      activeStep: 1,
      primaryAction: 'switch_to_design_and_restart',
      secondaryAction: 'back_to_stage2',
      recommendedExtraIters: 10,
    }
  }

  const errDropped = firstErr != null && lastErr != null && lastErr < firstErr * 0.92
  if (bestRl >= 5.0 || errDropped) {
    return {
      kind: 'improving_continue',
      tone: 'warn',
      title: `已跑满 ${itersDone}/${iterCap} 轮自动停止（当前最优 RL = ${bestRl.toFixed(2)} dB，目标 ${targetRlDb.toFixed(1)} dB）`,
      detail: `模型仍在收敛区间${fOffText}，无需重头开始——直接点「断点续跑」从本次最优尺寸热启动再跑几轮，即可继续推高 RL。`,
      activeStep: 3,
      primaryAction: 'resume_more_iters',
      secondaryAction: 'apply_best',
      recommendedExtraIters: Math.min(20, Math.max(iterCap, 8)),
    }
  }

  return {
    kind: 'design_off_band',
    tone: 'warn',
    title: `已跑满 ${itersDone}/${iterCap} 轮自动停止（通带仍未对准，RL = ${bestRl.toFixed(2)} dB）`,
    detail: `结构优化仍存在较大初始偏频或耦合失配${fOffText}。建议：先点「断点续跑」增加迭代轮次；若多次迭代带内仍出现深凹坑，可返回 ② 检查当前腔体截面（${cavityWidthMm}×${cavityHeightMm} mm）与初始杆长是否偏大。`,
    activeStep: 3,
    primaryAction: 'resume_more_iters',
    secondaryAction: 'back_to_stage2',
    recommendedExtraIters: Math.min(20, Math.max(iterCap + 4, 10)),
  }
}
