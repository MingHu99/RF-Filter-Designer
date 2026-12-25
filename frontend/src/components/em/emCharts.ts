import type { EChartsOption } from 'echarts'
import type {
  AutoAsmJobStatus,
  CalibrationWizardData,
  CouplingPairItem,
  SingleUnitSimData,
  SpaceMappingData,
  TapQeSweepData,
} from './emTypes'

export function buildStep1UnitChart(
  unitSim: SingleUnitSimData | null,
  centerFreqMhz: number,
): EChartsOption {
  if (!unitSim) return {}
  const zip = (y: number[]) =>
    unitSim.freq_mhz.map((f, i) => [Number(f.toFixed(2)), Number(y[i].toFixed(2))])
  return {
    animation: false,
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      backgroundColor: '#0f172a',
      borderColor: '#334155',
      textStyle: { color: '#e2e8f0', fontSize: 11, fontFamily: 'monospace' },
    },
    legend: {
      type: 'scroll',
      top: 2,
      left: 46,
      right: 8,
      textStyle: { color: '#94a3b8', fontSize: 10 },
      pageIconColor: '#94a3b8',
      pageTextStyle: { color: '#94a3b8', fontSize: 9 },
    },
    grid: { left: 46, right: 16, top: 34, bottom: 26 },
    xAxis: {
      type: 'value',
      scale: true,
      name: 'MHz',
      axisLabel: { color: '#94a3b8', fontSize: 10 },
      splitLine: { lineStyle: { color: '#1e293b' } },
    },
    yAxis: {
      type: 'value',
      name: 'dB',
      nameGap: 10,
      min: -50,
      max: 2,
      axisLabel: { color: '#94a3b8', fontSize: 10 },
      splitLine: { lineStyle: { color: '#1e293b' } },
    },
    series: [
      {
        name: 'Unit S11',
        type: 'line',
        showSymbol: false,
        data: zip(unitSim.s11_db),
        lineStyle: { color: '#22d3ee', width: 1.7 },
      },
      {
        name: 'Unit S21',
        type: 'line',
        showSymbol: false,
        data: zip(unitSim.s21_db),
        lineStyle: { color: '#fb923c', width: 2 },
        markLine: {
          silent: true,
          symbol: 'none',
          data: [
            {
              xAxis: Number(centerFreqMhz.toFixed(2)),
              lineStyle: { color: 'rgba(148,163,184,0.6)', type: 'dotted' },
              label: {
                position: 'insideStartTop',
                distance: 4,
                color: '#94a3b8',
                fontSize: 10,
                formatter: () => `目标 ${centerFreqMhz}`,
              },
            },
            {
              xAxis: Number(unitSim.f_res_mhz.toFixed(2)),
              lineStyle: { color: 'rgba(52,211,153,0.75)', type: 'dashed' },
              label: {
                position: 'insideEndTop',
                distance: 4,
                color: '#6ee7b7',
                fontSize: 10,
                formatter: () => `f_res ${unitSim.f_res_mhz.toFixed(1)}`,
              },
            },
          ],
        },
      },
    ],
  }
}

export function buildStep2QeChart(
  tapSweep: TapQeSweepData | null,
  currentX: number,
): EChartsOption {
  if (!tapSweep) return {}
  const pts = tapSweep.sweep_values.map((x, i) => [
    Number(x.toFixed(3)),
    Number(tapSweep.qe_values[i].toFixed(2)),
  ])
  return {
    animation: false,
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      backgroundColor: '#0f172a',
      borderColor: '#334155',
      textStyle: { color: '#e2e8f0', fontSize: 11, fontFamily: 'monospace' },
    },
    grid: { left: 52, right: 16, top: 30, bottom: 34 },
    xAxis: {
      type: 'value',
      scale: true,
      name: tapSweep.param_unit,
      nameLocation: 'middle',
      nameGap: 20,
      axisLabel: { color: '#94a3b8', fontSize: 10 },
      splitLine: { lineStyle: { color: '#1e293b' } },
    },
    yAxis: {
      type: 'value',
      name: 'External Qe',
      nameGap: 10,
      scale: true,
      axisLabel: { color: '#94a3b8', fontSize: 10 },
      splitLine: { lineStyle: { color: '#1e293b' } },
    },
    series: [
      {
        name: `Qe(${tapSweep.param_name})`,
        type: 'line',
        smooth: true,
        showSymbol: false,
        data: pts,
        lineStyle: { color: '#22d3ee', width: 2.2 },
        markLine: {
          silent: true,
          symbol: 'none',
          data: [
            {
              yAxis: Number(tapSweep.target_qe_in.toFixed(2)),
              lineStyle: { color: '#34d399', type: 'dashed', width: 1.4 },
              label: {
                position: 'insideEndTop',
                distance: 4,
                color: '#6ee7b7',
                fontSize: 10,
                formatter: () => `目标 Qe=${tapSweep.target_qe_in.toFixed(1)}`,
              },
            },
            {
              xAxis: Number(currentX.toFixed(3)),
              lineStyle: { color: '#fbbf24', type: 'dotted', width: 1.4 },
              label: {
                position: 'insideStartTop',
                distance: 4,
                color: '#fcd34d',
                fontSize: 10,
                formatter: () => `当前 ${currentX.toFixed(2)}`,
              },
            },
          ],
        },
      },
    ],
  }
}

export function buildStep3CouplingChart(
  calData: CalibrationWizardData | null,
  cavityWidthMm: number,
  activePair: CouplingPairItem | null,
  channelMode?: 'iris_septum' | 'open_channel',
  crossCouplingStyle?: 'capacitive_probe' | 'reversed_post' | 'interdigital_inline' | 'coupling_screw_window' | 'inductive_iris',
): EChartsOption {
  const cw = Math.max(0.8, cavityWidthMm)
  const effStyle = crossCouplingStyle ?? calData?.cross_coupling_style ?? 'inductive_iris'
  const isOpenChannel =
    effStyle === 'interdigital_inline' &&
    (channelMode === 'open_channel' || calData?.channel_mode === 'open_channel')
  const isCapProbe = effStyle === 'capacitive_probe'
  const isReversed = effStyle === 'reversed_post'
  const isScrewWin = effStyle === 'coupling_screw_window'
  const isInterdigital = effStyle === 'interdigital_inline'

  const baseCurve = calData?.coupling_k_curve
  const hasBaseCurve =
    Array.isArray(baseCurve?.dims) &&
    Array.isArray(baseCurve?.params) &&
    baseCurve.dims.length >= 2 &&
    baseCurve.dims.length === baseCurve.params.length

  const crossCurve = calData?.cross_coupling_k_curve
  const crossMatchesStyle =
    calData?.cross_coupling_style === effStyle &&
    Array.isArray(crossCurve?.dims) &&
    Array.isArray(crossCurve?.params) &&
    crossCurve.dims.length >= 2 &&
    crossCurve.dims.length === crossCurve.params.length

  const baseMatchesChannel =
    hasBaseCurve &&
    ((isOpenChannel && calData?.channel_mode === 'open_channel') ||
      (!isOpenChannel && calData?.channel_mode !== 'open_channel'))

  let curveDims: number[]
  let curveK: number[]
  let baselineIrisSeries: [number, number][] | null = null

  if (crossMatchesStyle && crossCurve) {
    curveDims = crossCurve.dims
    curveK = crossCurve.params
    if ((isReversed || isScrewWin) && baseMatchesChannel && baseCurve) {
      baselineIrisSeries = baseCurve.dims.map((x, i) => [x, baseCurve.params[i]])
    }
  } else if (isCapProbe) {
    const pHi = Math.max(1.6, Number((cw * 0.34).toFixed(2)))
    const pLo = Math.min(0.4, Number((pHi * 0.16).toFixed(2)))
    const kMax = hasBaseCurve ? Math.max(0.06, Math.max(...baseCurve.params) * 0.78) : 0.095
    curveDims = Array.from({ length: 13 }, (_, i) =>
      Number((pLo + (i / 12) * (pHi - pLo)).toFixed(2)),
    )
    curveK = curveDims.map((p) => Number((kMax * Math.pow(p / pHi, 2.15)).toFixed(5)))
  } else if (isOpenChannel) {
    if (baseMatchesChannel && baseCurve) {
      curveDims = baseCurve.dims
      curveK = baseCurve.params
    } else {
      curveDims = Array.from({ length: 13 }, (_, i) =>
        Number((cw * 0.65 + (i / 12) * (cw * 1.15)).toFixed(3)),
      )
      curveK = curveDims.map((s) => Number((0.45 * Math.exp(-1.55 * (s - cw * 0.45))).toFixed(5)))
    }
  } else {
    const rawDims =
      baseMatchesChannel && baseCurve
        ? baseCurve.dims
        : (() => {
            const wMin = cw < 5 ? Number((cw * 0.2).toFixed(3)) : Math.min(2.0, Number((cw * 0.25).toFixed(2)))
            const wMax = Number((cw * 0.82).toFixed(cw < 5 ? 3 : 2))
            return Array.from({ length: 13 }, (_, i) =>
              Number((wMin + (i / 12) * Math.max(0.1, wMax - wMin)).toFixed(cw < 5 ? 3 : 2)),
            )
          })()
    const rawK =
      baseMatchesChannel && baseCurve
        ? baseCurve.params
        : rawDims.map((w) => Number((0.14 * Math.pow(w / cw, 3)).toFixed(5)))
    const mult = isReversed || isInterdigital ? 1.28 : isScrewWin ? 1.1125 : 1.0
    curveDims = rawDims
    curveK = rawK.map((k) => Number((k * mult).toFixed(5)))
    if (mult !== 1.0) {
      baselineIrisSeries = rawDims.map((x, i) => [x, rawK[i]])
    }
  }

  const xAxisName = isCapProbe
    ? '飞杆插入深度 p_probe (mm)'
    : isOpenChannel
      ? '杆中心距 s_ij (mm)'
      : '耦合窗宽 w_iris (mm)'
  const yAxisName = isCapProbe
    ? '|k_ij| (容性负耦合)'
    : isReversed
      ? '|k_ij| (交指负耦合)'
      : '|k_ij|'
  const primaryName = isCapProbe
    ? '电容飞杆 |k_E(p_probe)|'
    : isReversed
      ? '反向起杆 |k_ij(w_iris)|'
      : isScrewWin
        ? '螺钉调谐窗 k_ij(w_iris)'
        : isOpenChannel
          ? '交指贯通槽道 k_ij(s_ij)'
          : isInterdigital
            ? '交指开窗 k_ij(w_iris)'
            : '感性开窗 k_ij(w_iris)'
  const primaryColor = isCapProbe
    ? '#e879f9'
    : isReversed
      ? '#f472b6'
      : isScrewWin
        ? '#f59e0b'
        : isInterdigital
          ? '#38bdf8'
          : '#818cf8'

  const series: NonNullable<EChartsOption['series']> = []
  if (baselineIrisSeries) {
    series.push({
      name: '感性开窗基准 k_ij',
      type: 'line',
      smooth: true,
      showSymbol: false,
      data: baselineIrisSeries,
      lineStyle: { color: '#64748b', width: 1.4, type: 'dashed' },
    })
  }
  series.push({
    name: primaryName,
    type: 'line',
    smooth: true,
    showSymbol: false,
    data: curveDims.map((x, i) => [x, curveK[i]]),
    lineStyle: { color: primaryColor, width: 2.3 },
    markLine: activePair
      ? {
          silent: true,
          symbol: 'none',
          data: [
            {
              yAxis: Number(activePair.kVal.toFixed(5)),
              lineStyle: {
                color: activePair.isNegative || isCapProbe || isReversed ? '#e879f9' : '#34d399',
                type: 'dashed',
                width: 1.4,
              },
              label: {
                position: 'insideEndTop',
                distance: 4,
                color: activePair.isNegative || isCapProbe || isReversed ? '#f5d0fe' : '#6ee7b7',
                fontSize: 10,
                formatter: () =>
                  `M[${activePair.i},${activePair.j}] k=${activePair.kVal.toFixed(4)}`,
              },
            },
          ],
        }
      : undefined,
  })

  return {
    animation: false,
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      backgroundColor: '#0f172a',
      borderColor: '#334155',
      textStyle: { color: '#e2e8f0', fontSize: 11, fontFamily: 'monospace' },
    },
    legend: {
      type: 'scroll',
      top: 2,
      left: 56,
      right: 12,
      textStyle: { color: '#94a3b8', fontSize: 10 },
      pageIconColor: '#94a3b8',
      pageTextStyle: { color: '#94a3b8', fontSize: 9 },
    },
    grid: { left: 56, right: 16, top: 32, bottom: 34 },
    xAxis: {
      type: 'value',
      scale: true,
      name: xAxisName,
      nameLocation: 'middle',
      nameGap: 20,
      axisLabel: { color: '#94a3b8', fontSize: 10 },
      splitLine: { lineStyle: { color: '#1e293b' } },
    },
    yAxis: {
      type: 'value',
      scale: true,
      name: yAxisName,
      nameGap: 10,
      axisLabel: { color: '#94a3b8', fontSize: 10 },
      splitLine: { lineStyle: { color: '#1e293b' } },
    },
    series,
  }
}

export function buildSmChartOption(smData: SpaceMappingData | null): EChartsOption {
  if (!smData || smData.history.length === 0) return {}
  const first = smData.history[0]
  const last = smData.history.reduce(
    (best, cur) =>
      cur.passband_rl_db > best.passband_rl_db + 0.15 ||
      (Math.abs(cur.passband_rl_db - best.passband_rl_db) <= 0.15 &&
        cur.parameter_error_norm < best.parameter_error_norm)
        ? cur
        : best,
    smData.history[0],
  )
  const zip = (y: number[]) => smData.freq_mhz.map((f, i) => [f, Number(y[i].toFixed(3))])
  return {
    animation: false,
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'cross' },
      backgroundColor: '#0f172a',
      borderColor: '#334155',
      textStyle: { color: '#e2e8f0', fontSize: 11, fontFamily: 'monospace' },
    },
    legend: {
      type: 'scroll',
      top: 4,
      left: 48,
      right: 16,
      textStyle: { color: '#94a3b8', fontSize: 10 },
      pageIconColor: '#94a3b8',
      pageTextStyle: { color: '#94a3b8', fontSize: 9 },
    },
    grid: { left: 48, right: 16, top: 34, bottom: 32 },
    xAxis: {
      type: 'value',
      scale: true,
      name: 'MHz',
      axisLabel: { color: '#94a3b8', fontSize: 10 },
      splitLine: { lineStyle: { color: '#1e293b' } },
    },
    yAxis: {
      type: 'value',
      name: 'dB',
      min: -60,
      max: 2,
      axisLabel: { color: '#94a3b8', fontSize: 10 },
      splitLine: { lineStyle: { color: '#1e293b' } },
    },
    series: [
      {
        name: `初值 EM S11 (${first.passband_rl_db.toFixed(1)} dB)`,
        type: 'line',
        showSymbol: false,
        data: zip(first.s11_db),
        lineStyle: { color: '#64748b', width: 1.5, type: 'dashed' },
      },
      {
        name: '初值 EM S21',
        type: 'line',
        showSymbol: false,
        data: zip(first.s21_db),
        lineStyle: { color: '#f59e0b', width: 1.3, type: 'dotted' },
      },
      {
        name: `ASM 收敛 S11 (Iter ${last.iteration}: ${last.passband_rl_db.toFixed(1)} dB)`,
        type: 'line',
        showSymbol: false,
        data: zip(last.s11_db),
        lineStyle: { color: '#22d3ee', width: 2.2 },
      },
      {
        name: 'ASM 收敛 S21',
        type: 'line',
        showSymbol: false,
        data: zip(last.s21_db),
        lineStyle: { color: '#34d399', width: 2.0 },
      },
    ],
  }
}

export function buildAutoAsmChartOption(autoAsmJob: AutoAsmJobStatus | null): EChartsOption {
  if (!autoAsmJob) return {}
  const hist = autoAsmJob.history ?? autoAsmJob.iterations ?? []
  const freqs = autoAsmJob.freq_mhz
  if (!Array.isArray(freqs) || freqs.length < 2 || hist.length === 0) return {}
  const withCurves = hist.filter(
    (h) => Array.isArray(h.s11_db) && h.s11_db.length === freqs.length,
  )
  if (withCurves.length === 0) return {}
  const first = withCurves[0]
  let best = withCurves[withCurves.length - 1]
  let bestRl = -Infinity
  for (const h of withCurves) {
    const rl = Number(h.passband_rl_db ?? h.pb_rl_db ?? h.rl_db ?? -Infinity)
    if (rl >= bestRl) {
      bestRl = rl
      best = h
    }
  }
  const zip = (y: number[]) =>
    freqs.map((f, i) => [Number(f.toFixed(2)), Number(y[i].toFixed(2))])
  const firstIt = first.iteration ?? first.iter ?? 0
  const bestIt = best.iteration ?? best.iter ?? 0
  return {
    animation: false,
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      backgroundColor: '#0f172a',
      borderColor: '#334155',
      textStyle: { color: '#e2e8f0', fontSize: 10, fontFamily: 'monospace' },
    },
    legend: {
      type: 'scroll',
      top: 0,
      left: 40,
      right: 10,
      textStyle: { color: '#94a3b8', fontSize: 9 },
      pageIconColor: '#94a3b8',
      pageTextStyle: { color: '#94a3b8', fontSize: 9 },
    },
    grid: { left: 40, right: 10, top: 24, bottom: 22 },
    xAxis: {
      type: 'value',
      scale: true,
      axisLabel: { color: '#94a3b8', fontSize: 9 },
      splitLine: { lineStyle: { color: '#1e293b' } },
    },
    yAxis: {
      type: 'value',
      min: -55,
      max: 2,
      axisLabel: { color: '#94a3b8', fontSize: 9 },
      splitLine: { lineStyle: { color: '#1e293b' } },
    },
    series: [
      {
        name: `Iter ${firstIt} S11`,
        type: 'line',
        showSymbol: false,
        data: zip(first.s11_db!),
        lineStyle: { color: '#64748b', width: 1.2, type: 'dashed' },
      },
      {
        name: `Best Iter ${bestIt} S11`,
        type: 'line',
        showSymbol: false,
        data: zip(best.s11_db!),
        lineStyle: { color: '#22d3ee', width: 2 },
      },
      ...(Array.isArray(best.s21_db) && best.s21_db.length === freqs.length
        ? [
            {
              name: 'Best S21',
              type: 'line' as const,
              showSymbol: false,
              data: zip(best.s21_db),
              lineStyle: { color: '#34d399', width: 1.8 },
            },
          ]
        : []),
    ],
  }
}

export function buildAutoAsmConvOption(
  autoAsmJob: AutoAsmJobStatus | null,
  autoAsmTargetRl: number,
  smData: SpaceMappingData | null,
  targetRl: number,
): EChartsOption {
  const hist = autoAsmJob?.history ?? autoAsmJob?.iterations ?? []
  if (hist.length > 0) {
    const labels = hist.map((h, i) => `#${h.iteration ?? h.iter ?? i}`)
    const rls = hist.map((h) => {
      const v = h.passband_rl_db ?? h.pb_rl_db ?? h.rl_db
      return typeof v === 'number' && Number.isFinite(v) ? Number(v.toFixed(2)) : null
    })
    const errs = hist.map((h) => {
      const v = h.parameter_error_norm ?? h.err_norm ?? h.residual_norm
      return typeof v === 'number' && Number.isFinite(v) ? Number(v.toFixed(4)) : null
    })
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 10, fontFamily: 'monospace' },
      },
      legend: {
        type: 'scroll',
        top: 0,
        left: 38,
        right: 42,
        textStyle: { color: '#94a3b8', fontSize: 9 },
        pageIconColor: '#94a3b8',
        pageTextStyle: { color: '#94a3b8', fontSize: 9 },
      },
      grid: { left: 38, right: 42, top: 24, bottom: 22 },
      xAxis: {
        type: 'category',
        data: labels,
        axisLabel: { color: '#94a3b8', fontSize: 9 },
      },
      yAxis: [
        {
          type: 'value',
          name: 'RL (dB)',
          nameTextStyle: { color: '#38bdf8', fontSize: 9 },
          axisLabel: { color: '#94a3b8', fontSize: 9 },
          splitLine: { lineStyle: { color: '#1e293b' } },
        },
        {
          type: 'value',
          name: '||Δx||',
          nameTextStyle: { color: '#fbbf24', fontSize: 9 },
          axisLabel: { color: '#94a3b8', fontSize: 9 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: '通带 RL (dB)',
          type: 'line',
          yAxisIndex: 0,
          data: rls,
          smooth: true,
          symbolSize: 5,
          lineStyle: { color: '#38bdf8', width: 2 },
          itemStyle: { color: '#38bdf8' },
          markLine: {
            silent: true,
            symbol: 'none',
            lineStyle: { color: '#34d399', type: 'dashed', width: 1.2 },
            label: {
              position: 'insideEndTop',
              distance: 4,
              formatter: `目标 ${autoAsmTargetRl}dB`,
              color: '#34d399',
              fontSize: 9,
            },
            data: [{ yAxis: autoAsmTargetRl }],
          },
        },
        {
          name: '参数残差 ||Δx||',
          type: 'line',
          yAxisIndex: 1,
          data: errs,
          smooth: true,
          symbolSize: 4,
          lineStyle: { color: '#fbbf24', width: 1.5, type: 'dashed' },
          itemStyle: { color: '#fbbf24' },
        },
      ],
    }
  }
  if (smData && smData.history.length > 0) {
    const labels = smData.history.map((h) => `#${h.iteration}`)
    const rls = smData.history.map((h) => Number(h.passband_rl_db.toFixed(2)))
    const errs = smData.history.map((h) => Number(h.parameter_error_norm.toFixed(4)))
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 10, fontFamily: 'monospace' },
      },
      legend: {
        type: 'scroll',
        top: 0,
        left: 38,
        right: 42,
        textStyle: { color: '#94a3b8', fontSize: 9 },
        pageIconColor: '#94a3b8',
        pageTextStyle: { color: '#94a3b8', fontSize: 9 },
      },
      grid: { left: 38, right: 42, top: 24, bottom: 22 },
      xAxis: { type: 'category', data: labels, axisLabel: { color: '#94a3b8', fontSize: 9 } },
      yAxis: [
        {
          type: 'value',
          name: 'RL (dB)',
          nameTextStyle: { color: '#38bdf8', fontSize: 9 },
          axisLabel: { color: '#94a3b8', fontSize: 9 },
          splitLine: { lineStyle: { color: '#1e293b' } },
        },
        {
          type: 'value',
          name: '||Δx||',
          nameTextStyle: { color: '#fbbf24', fontSize: 9 },
          axisLabel: { color: '#94a3b8', fontSize: 9 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: 'ASM 通带 RL (dB)',
          type: 'line',
          yAxisIndex: 0,
          data: rls,
          smooth: true,
          symbolSize: 5,
          lineStyle: { color: '#38bdf8', width: 2 },
          itemStyle: { color: '#38bdf8' },
          markLine: {
            silent: true,
            symbol: 'none',
            lineStyle: { color: '#34d399', type: 'dashed', width: 1.2 },
            label: {
              position: 'insideEndTop',
              distance: 4,
              formatter: `目标 ${targetRl}dB`,
              color: '#34d399',
              fontSize: 9,
            },
            data: [{ yAxis: targetRl }],
          },
        },
        {
          name: '参数残差 ||Δx||',
          type: 'line',
          yAxisIndex: 1,
          data: errs,
          smooth: true,
          symbolSize: 4,
          lineStyle: { color: '#fbbf24', width: 1.5, type: 'dashed' },
          itemStyle: { color: '#fbbf24' },
        },
      ],
    }
  }
  return {}
}
