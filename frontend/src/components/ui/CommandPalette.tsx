import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Box,
  Camera,
  CloudDownload,
  Columns2,
  Command,
  Download,
  FileCode2,
  Layers,
  Maximize2,
  Play,
  Redo2,
  RefreshCw,
  Save,
  Search,
  ShieldCheck,
  Sliders,
  Sparkles,
  Stethoscope,
  Sun,
  Undo2,
  X,
} from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import {
  isBoxGridCoaxialAssembly,
  isCascadedTripletCoaxialAssembly,
  isCulDeSacCoaxialAssembly,
  isFoldedCoaxialAssembly,
  isMirrorSymmetricMatrix,
} from '../../lib/cavityTelemetry'
import { useDialogFocusTrap } from '../../lib/useDialogFocusTrap'
import { useFilterStore } from '../../store/useFilterStore'

interface CmdItem {
  id: string
  group: string
  title: string
  subtitle?: string
  shortcut?: string
  keywords: string
  icon: typeof Play
  disabled?: boolean
  disabledReason?: string
  run: () => void
}

export function CommandPalette() {
  const {
    open,
    setOpen,
    symTuneLock,
    hfssHalfSymmetry,
    coTuneSplitOpen,
    zenFocusMode,
    theme,
    uiSurface,
    cavityMaterial,
    filterKind,
    specOrder,
    activeMatrix,
    refMatrix,
    setActiveStage,
    setActiveTab,
    setReliabilitySubMode,
    setEmWizardStep,
    setCoTuneSplitOpen,
    toggleZenFocusMode,
    toggleTheme,
    toggleUiSurface,
    toggleSpecCollapsed,
    setExportCenterOpen,
    setSymTuneLock,
    setHfssHalfSymmetry,
    setCavityConfig,
    synthesize,
    reconnectBackend,
    saveManagedProject,
    undo,
    redo,
    addSnapshot,
    exportTouchstone,
    exportProjectJson,
    triggerEmExport,
    notify,
  } = useFilterStore(
    useShallow((s) => ({
      open: s.commandPaletteOpen,
      setOpen: s.setCommandPaletteOpen,
      symTuneLock: s.symTuneLock,
      hfssHalfSymmetry: s.hfssHalfSymmetry,
      coTuneSplitOpen: s.coTuneSplitOpen,
      zenFocusMode: s.zenFocusMode,
      theme: s.theme,
      uiSurface: s.uiSurface,
      cavityMaterial: s.cavityConfig.material,
      filterKind: s.cavityConfig.filterKind,
      specOrder: s.spec.order,
      activeMatrix: s.activeMatrix,
      refMatrix: s.goldenResult?.matrix ?? s.activeMatrix,
      setActiveStage: s.setActiveStage,
      setActiveTab: s.setActiveTab,
      setReliabilitySubMode: s.setReliabilitySubMode,
      setEmWizardStep: s.setEmWizardStep,
      setCoTuneSplitOpen: s.setCoTuneSplitOpen,
      toggleZenFocusMode: s.toggleZenFocusMode,
      toggleTheme: s.toggleTheme,
      toggleUiSurface: s.toggleUiSurface,
      toggleSpecCollapsed: s.toggleSpecCollapsed,
      setExportCenterOpen: s.setExportCenterOpen,
      setSymTuneLock: s.setSymTuneLock,
      setHfssHalfSymmetry: s.setHfssHalfSymmetry,
      setCavityConfig: s.setCavityConfig,
      synthesize: s.synthesize,
      reconnectBackend: s.reconnectBackend,
      saveManagedProject: s.saveManagedProject,
      undo: s.undo,
      redo: s.redo,
      addSnapshot: s.addSnapshot,
      exportTouchstone: s.exportTouchstone,
      exportProjectJson: s.exportProjectJson,
      triggerEmExport: s.triggerEmExport,
      notify: s.notify,
    })),
  )

  const [query, setQuery] = useState('')
  const [activeIdx, setActiveIdx] = useState(0)
  const dialogRef = useRef<HTMLDivElement | null>(null)
  const inputRef = useRef<HTMLInputElement | null>(null)
  const itemRefs = useRef<Array<HTMLButtonElement | null>>([])
  const navSourceRef = useRef<'key' | 'mouse'>('key')

  const handleClose = useCallback(() => setOpen(false), [setOpen])
  useDialogFocusTrap(open, dialogRef, handleClose, {
    initialFocusSelector: 'input[type="text"]',
  })

  const symLockGuard = useMemo(() => {
    if (symTuneLock) {
      return { canToggle: true, reason: undefined as string | undefined }
    }
    if (!activeMatrix) {
      return {
        canToggle: false,
        reason: '尚未综合耦合矩阵，无法校验镜像对称性',
      }
    }
    if (!isMirrorSymmetricMatrix(activeMatrix)) {
      return {
        canToggle: false,
        reason: '当前耦合矩阵非镜像对称（不满足 M[i,j]=M[N+1-j,N+1-i]），无法开启左右对称联动锁',
      }
    }
    return { canToggle: true, reason: undefined as string | undefined }
  }, [symTuneLock, activeMatrix])

  const halfSymGuard = useMemo(() => {
    if (hfssHalfSymmetry) {
      return { canToggle: true, reason: undefined as string | undefined }
    }
    if (filterKind !== 'coaxial_cavity') {
      return {
        canToggle: false,
        reason: '仅同轴腔体 (coaxial_cavity) 支持半模型奇偶模加速',
      }
    }
    if (!refMatrix) {
      return {
        canToggle: false,
        reason: '尚未综合耦合矩阵，无法校验镜像对称性',
      }
    }
    const effOrder = refMatrix.length >= 3 ? refMatrix.length - 2 : specOrder
    if (
      isBoxGridCoaxialAssembly(effOrder, refMatrix) ||
      isCulDeSacCoaxialAssembly(effOrder, refMatrix) ||
      isCascadedTripletCoaxialAssembly(effOrder, refMatrix)
    ) {
      return {
        canToggle: false,
        reason: 'Box / Cul-de-Sac / 级联三元组 (CT) 拓扑不支持单面对称半模型',
      }
    }
    if (isFoldedCoaxialAssembly(effOrder, refMatrix) && effOrder % 2 === 1) {
      return {
        canToggle: false,
        reason: '奇阶 U 型折叠腔体尾腔横跨中心对称面，不支持奇偶模半模型，仅支持全模型',
      }
    }
    if (!isMirrorSymmetricMatrix(refMatrix)) {
      return {
        canToggle: false,
        reason: '当前耦合矩阵非镜像对称（不满足 M[i,j]=M[N+1-j,N+1-i]），仅支持全模型',
      }
    }
    return { canToggle: true, reason: undefined as string | undefined }
  }, [hfssHalfSymmetry, filterKind, specOrder, refMatrix])

  const commands = useMemo<CmdItem[]>(
    () => [
      {
        id: 'pull-hfss-s2p',
        group: '工作流与联调',
        title: '⚡ 一键同步当前 HFSS 仿真结果到 CME 联调分屏',
        subtitle: '通过 COM 直接拉取活动 HFSS 窗口的 S2P 曲线并执行 CME 提取诊断',
        keywords: 'hfss pull sync s2p cme 同步 拉取 结果 仿真',
        icon: Stethoscope,
        run: () => useFilterStore.getState().triggerCmePullHfss('active_com', true),
      },
      {
        id: 'cotune-toggle',
        group: '工作流与联调',
        title: coTuneSplitOpen ? '退出 EM↔CME 联调分屏' : '开启 EM↔CME 联调分屏工作台',
        subtitle: '左屏 3D 螺钉架 + 右屏 CME 诊断，悬停双向高亮零切页',
        shortcut: 'Shift+L',
        keywords: 'cotune split em cme 联调 分屏 闭环',
        icon: Columns2,
        run: () => setCoTuneSplitOpen(!coTuneSplitOpen),
      },
      {
        id: 'goto-siw-planar',
        group: '结构族快速切换',
        title: '切换至基片集成波导 (SIW) 平面工作台',
        subtitle: 'PCB 金属化通孔谐振腔 · 3D 装配 / 2D 蓝图 / Gerber 制板出图',
        keywords: 'siw planar pcb substrate integrated waveguide 基片集成波导 平面',
        icon: Sparkles,
        run: () => {
          const st = useFilterStore.getState()
          st.setCavityConfig({ filterKind: 'siw_cavity' })
          st.setActiveTab('em_3d')
          st.setActiveStage('em')
        },
      },
      {
        id: 'goto-specialty-dr-bandstop',
        group: '结构族快速切换',
        title: '打开扩展特种工艺族（TE₀₁δ 介质谐振器 / 带阻陷波）',
        subtitle: '在 ② 波导/介质/带阻 工作台自动展开并滚动定位至特种工艺族卡片',
        keywords: 'dr dielectric bandstop notch 介质谐振器 带阻 陷波 te01d',
        icon: Sparkles,
        run: () => {
          const st = useFilterStore.getState()
          st.setDimensionFormat('waveguide')
          st.setActiveTab('dimension')
          st.setActiveStage('em')
          setTimeout(() => window.dispatchEvent(new CustomEvent('rf-open-p2-families')), 60)
        },
      },
      {
        id: 'toggle-surface',
        group: '外观与显示',
        title: uiSurface === 'liquid-glass' ? '切换为经典极简风格 (Classic V7)' : '切换为液态玻璃风格 (Liquid Glass)',
        subtitle: uiSurface === 'liquid-glass' ? '当前：分层液态玻璃（浮层磨砂 + 锐利画布）' : '当前：经典 V7 扁平工程风',
        keywords: 'liquid glass surface style theme 液态 玻璃 风格 经典 极简 外观',
        icon: Sparkles,
        run: () => toggleUiSurface(),
      },
      {
        id: 'toggle-theme',
        group: '外观与显示',
        title: theme === 'dark' ? '切换为浅色主题 (Light)' : '切换为深色主题 (Dark)',
        subtitle: theme === 'dark' ? '当前：深色主题' : '当前：浅色主题',
        keywords: 'dark light theme 深色 浅色 主题 外观',
        icon: Sun,
        run: () => toggleTheme(),
      },
      {
        id: 'zen-toggle',
        group: '工作流与联调',
        title: zenFocusMode ? '退出专注全屏模式' : '进入专注全屏模式 (Zen)',
        subtitle: '隐藏侧栏与底部栏，画布占比 95%',
        shortcut: 'F',
        keywords: 'zen focus fullscreen 专注 全屏 最大化',
        icon: Maximize2,
        run: () => toggleZenFocusMode(),
      },
      {
        id: 'stage-synth',
        group: '工作流与联调',
        title: '跳转 ① 综合与拓扑 (单通道 / 双工器)',
        shortcut: 'Alt+1',
        keywords: 'stage 1 synth sparam matrix diplexer 综合 调谐 双工器',
        icon: Sliders,
        run: () => setActiveStage('synth'),
      },
      {
        id: 'stage-diplexer',
        group: '工作流与联调',
        title: '跳转 ① 三端口双工器综合 (Diplexer)',
        keywords: 'diplexer star junction 双工器 三端口',
        icon: Sliders,
        run: () => setActiveTab('diplexer'),
      },
      {
        id: 'stage-em',
        group: '工作流与联调',
        title: '跳转 ② 物理与 3D 结构 (腔体 / 微带 / LPF / 波导)',
        shortcut: 'Alt+2',
        keywords: 'stage 2 em 3d cad dimension coaxial microstrip waveguide 物理 腔体 尺寸',
        icon: Box,
        run: () => setActiveStage('em'),
      },
      {
        id: 'stage-hfss',
        group: '工作流与联调',
        title: '跳转 ③ HFSS 全波 Auto-ASM 与交付中心',
        shortcut: 'Alt+3',
        keywords: 'stage 3 hfss auto-asm bom delivery report 全波 自动优化 交付 报告',
        icon: Layers,
        run: () => setActiveStage('hfss'),
      },
      {
        id: 'stage-cme',
        group: '工作流与联调',
        title: '跳转 ④ 实测与 CAT · CME 耦合矩阵提取',
        shortcut: 'Alt+4',
        keywords: 'stage 4 cme extract s2p 调试 提取 实测',
        icon: Stethoscope,
        run: () => {
          setCoTuneSplitOpen(false)
          setActiveTab('cme')
        },
      },
      {
        id: 'stage-cat',
        group: '工作流与联调',
        title: '跳转 ④ 实测与 CAT · CAT 自动调试 (VNA)',
        keywords: 'cat vna auto tune 自动调试 矢网 螺钉 圈数',
        icon: Stethoscope,
        run: () => {
          setCoTuneSplitOpen(false)
          setActiveTab('cat')
        },
      },
      {
        id: 'stage-analysis',
        group: '工作流与联调',
        title: '跳转 ⑤ 工程可靠性 (时域 TDR / 蒙特卡洛 / 功率 / 温漂)',
        shortcut: 'Alt+5',
        keywords: 'stage 5 analysis tdr mc thermal power 可靠性 时域 蒙特卡洛 温漂 功率',
        icon: ShieldCheck,
        run: () => setActiveStage('analysis'),
      },
      ...([
        ['tdr', '⑤ 时域反射与脉冲响应 (TDR / IFFT)', 'tdr time domain impulse reflection 时域 脉冲 反射'],
        ['mc', '⑤ 蒙特卡洛公差良率 (Monte Carlo)', 'mc monte carlo yield tolerance 蒙特卡洛 良率 公差'],
        ['sensitivity', '⑤ 灵敏度分析与局部扫参 (Sensitivity)', 'sensitivity sweep gradient 灵敏度 扫参 敏感度'],
        ['spurious', '⑤ 宽带杂散与高次模排查 (Spurious)', 'spurious harmonic higher mode 杂散 谐波 高次模'],
        ['power', '⑤ 峰值功率 / 击穿 / 微放电 (Power)', 'power breakdown multipaction voltage 功率 击穿 微放电'],
        ['thermal', '⑤ 温度漂移与热膨胀 (Thermal Drift)', 'thermal cte temperature drift invar 温漂 热膨胀 因瓦'],
      ] as const).map(([mode, title, kw]) => ({
        id: `stage-analysis-${mode}`,
        group: '⑤ 工程可靠性子模块',
        title,
        keywords: `stage 5 analysis reliability ${kw}`,
        icon: ShieldCheck,
        run: () => {
          setCoTuneSplitOpen(false)
          setReliabilitySubMode(mode)
          setActiveStage('analysis')
          setActiveTab('reliability')
        },
      })),
      ...([
        [1, 'Tab 1 · 腔杆与 CNC 圆角 R (双金属 / Eigenmode)'],
        [2, 'Tab 2 · 玻珠与 Z 字抽头 (External Qe / 去嵌)'],
        [5, 'Tab 3 · 全高窗与异质螺钉矩阵 (3D 装配 / k 标定 / 活调)'],
      ] as const).map(([step, title]) => ({
        id: `em-step-${step}`,
        group: '② 同轴腔体 3D 结构',
        title,
        keywords: `em step ${step} 向导 腔体 圆角 抽头 窗口 装配 asm 异质螺钉`,
        icon: Layers,
        run: () => {
          if (useFilterStore.getState().cavityConfig.filterKind !== 'coaxial_cavity') {
            setCavityConfig({ filterKind: 'coaxial_cavity' })
          }
          setActiveTab('em_3d')
          setEmWizardStep(step)
        },
      })),
      {
        id: 'save-workspace-project',
        group: '仿真与调谐操作',
        title: '保存当前工程至托管工作区',
        subtitle: '同步写入 projects/<id>/ 下的结构、仿真缓存与调谐历史',
        shortcut: 'Ctrl+S',
        keywords: 'save workspace project 保存 工程 工作区',
        icon: Save,
        run: () => void saveManagedProject(),
      },
      {
        id: 'reconnect-backend',
        group: '仿真与调谐操作',
        title: '重连本地后端计算引擎 (HTTP / WebSocket)',
        subtitle: '后端重启或桌面 sidecar 换端口时刷新连接并恢复实时调谐',
        keywords: 'reconnect backend ws health sidecar 重连 后端 引擎',
        icon: RefreshCw,
        run: () => void reconnectBackend(),
      },
      {
        id: 'run-synth',
        group: '仿真与调谐操作',
        title: '运行耦合矩阵综合',
        shortcut: 'Ctrl+↵',
        keywords: 'synthesize run 综合 计算',
        icon: Play,
        run: () => void synthesize(),
      },
      {
        id: 'toggle-sym',
        group: '仿真与调谐操作',
        title: symTuneLock ? '关闭螺钉左右对称联动锁' : '开启螺钉左右对称联动锁',
        subtitle: symLockGuard.canToggle
          ? symTuneLock
            ? '当前：开启（对称对联动）'
            : '当前：关闭（单腔独立调谐，已通过镜像对称校验）'
          : symLockGuard.reason,
        keywords: 'sym symmetry lock 对称 联动 螺钉',
        icon: Sliders,
        disabled: !symLockGuard.canToggle,
        disabledReason: symLockGuard.reason,
        run: () => {
          if (!symLockGuard.canToggle) {
            notify('warning', '无法开启左右对称联动锁', symLockGuard.reason)
            return
          }
          setSymTuneLock(!symTuneLock)
          notify('info', !symTuneLock ? '已开启左右对称联动锁' : '已解除左右对称联动锁')
        },
      },
      {
        id: 'toggle-half-hfss',
        group: '仿真与调谐操作',
        title: hfssHalfSymmetry ? '关闭 HFSS 半模型奇偶模加速' : '开启 HFSS 半模型奇偶模加速',
        subtitle: halfSymGuard.canToggle
          ? '开启后只建一半腔体并联动对称锁（已通过镜像对称校验）'
          : halfSymGuard.reason,
        keywords: 'hfss half symmetry even odd 半模型 奇偶模 加速',
        icon: Box,
        disabled: !halfSymGuard.canToggle,
        disabledReason: halfSymGuard.reason,
        run: () => {
          if (!halfSymGuard.canToggle) {
            notify('warning', '无法开启 HFSS 半模型奇偶模加速', halfSymGuard.reason)
            return
          }
          setHfssHalfSymmetry(!hfssHalfSymmetry)
          notify('info', !hfssHalfSymmetry ? '已开启 HFSS 半模型奇偶模加速' : '已切换为完整全模型 HFSS')
        },
      },
      {
        id: 'toggle-spec',
        group: '仿真与调谐操作',
        title: '切换左侧规格面板（固定 / 摘要轨）',
        keywords: 'spec sidebar panel 规格 折叠 展开',
        icon: Sliders,
        run: () => toggleSpecCollapsed(),
      },
      {
        id: 'snapshot',
        group: '仿真与调谐操作',
        title: '冻结当前曲线快照用于对比',
        keywords: 'snapshot curve 快照 对比',
        icon: Camera,
        run: () => addSnapshot(),
      },
      {
        id: 'undo',
        group: '仿真与调谐操作',
        title: '撤销上一步矩阵修改',
        shortcut: 'Ctrl+Z',
        keywords: 'undo 撤销',
        icon: Undo2,
        run: () => undo(),
      },
      {
        id: 'redo',
        group: '仿真与调谐操作',
        title: '重做矩阵修改',
        shortcut: 'Ctrl+Y',
        keywords: 'redo 重做',
        icon: Redo2,
        run: () => redo(),
      },
      ...([
        ['silver', '镀银 (Silver · 6.1×10⁷ S/m)'],
        ['copper', '紫铜 (Copper · 5.8×10⁷ S/m)'],
        ['gold', '镀金 (Gold · 4.1×10⁷ S/m)'],
        ['aluminum', '铝合金 (Aluminum · 3.5×10⁷ S/m)'],
        ['brass', '黄铜 (Brass · 1.5×10⁷ S/m)'],
      ] as const).flatMap(([mat, label]) => [
        {
          id: `mat-housing-${mat}`,
          group: '腔体与谐振杆镀层材料',
          title: `切换腔体壳体材料：${label}${cavityMaterial === mat ? '  ✓ 当前' : ''}`,
          keywords: `material housing plating ${mat} 腔体 壳体 材料 镀层 ${label}`,
          icon: Layers,
          run: () => {
            setCavityConfig({ material: mat })
            notify('success', `腔体壳体材料已切换为 ${label}`)
          },
        },
        {
          id: `mat-post-${mat}`,
          group: '腔体与谐振杆镀层材料',
          title: `切换内部谐振杆材料：${label}`,
          keywords: `material resonator post rod ${mat} 谐振杆 谐振柱 材料 ${label}`,
          icon: Layers,
          run: () => {
            setCavityConfig({ resonatorMaterial: mat })
            notify('success', `谐振杆/柱材料已切换为 ${label}`)
          },
        },
      ]),
      {
        id: 'export-center',
        group: '工程交付与导出',
        title: '打开统一工程交付导出中心',
        subtitle: '交付前 5 项预检 + .STEP / .DXF / pyAEDT / .s2p / 加工尺寸 CSV',
        shortcut: 'Ctrl+E',
        keywords: 'export handoff center 交付 导出 预检 csv step dxf',
        icon: Download,
        run: () => setExportCenterOpen(true),
      },
      {
        id: 'export-s2p',
        group: '工程交付与导出',
        title: '导出 Touchstone (.s2p)',
        keywords: 'export touchstone s2p 导出',
        icon: Download,
        run: () => void exportTouchstone(),
      },
      {
        id: 'export-proj',
        group: '工程交付与导出',
        title: '保存工程文件 (.rfproj.json)',
        keywords: 'save project json 保存 工程',
        icon: Save,
        run: () => exportProjectJson(),
      },
      {
        id: 'export-step',
        group: '工程交付与导出',
        title: '导出 3D 加工模型 (.STEP)',
        keywords: 'export step cad 3d 导出',
        icon: FileCode2,
        run: () => triggerEmExport('step'),
      },
      {
        id: 'export-dxf',
        group: '工程交付与导出',
        title: '导出 2D 工程图纸 (.DXF)',
        keywords: 'export dxf cad 2d 导出',
        icon: FileCode2,
        run: () => triggerEmExport('dxf'),
      },
      {
        id: 'export-pyaedt',
        group: '工程交付与导出',
        title: '生成 Ansys HFSS pyAEDT 脚本',
        keywords: 'hfss pyaedt script 脚本',
        icon: FileCode2,
        run: () => triggerEmExport('pyaedt'),
      },
      {
        id: 'export-bom-md',
        group: '工程交付与导出',
        title: '导出 CNC 加工 BOM 清单 (.MD)',
        keywords: 'bom cnc markdown 攻牙 加工 清单',
        icon: FileCode2,
        run: () => triggerEmExport('bom_md'),
      },
      {
        id: 'export-bom-csv',
        group: '工程交付与导出',
        title: '导出 CNC 孔位与特征坐标表 (.CSV)',
        keywords: 'bom csv hole cam 孔位 坐标',
        icon: FileCode2,
        run: () => triggerEmExport('bom_csv'),
      },
      {
        id: 'export-asm-html',
        group: '工程交付与导出',
        title: '导出 Auto-ASM 离线验收报告 (.HTML)',
        keywords: 'report html asm 验收 报告',
        icon: FileCode2,
        run: () => triggerEmExport('asm_report_html'),
      },
      {
        id: 'app-check-update',
        group: '系统与版本',
        title: '检查软件更新 (GitHub Releases)',
        subtitle: '查询远程 GitHub 仓库最新发行版、查看更新日志并一键下载安装包',
        keywords: 'update release github version check download installer 更新 版本 检查 下载 安装包 远程',
        icon: CloudDownload,
        run: () => {
          window.dispatchEvent(new CustomEvent('rf:open-update-checker'))
        },
      },
    ],
    [
      coTuneSplitOpen,
      zenFocusMode,
      symTuneLock,
      symLockGuard,
      hfssHalfSymmetry,
      halfSymGuard,
      cavityMaterial,
      setCoTuneSplitOpen,
      toggleZenFocusMode,
      setActiveStage,
      setActiveTab,
      setReliabilitySubMode,
      setEmWizardStep,
      synthesize,
      reconnectBackend,
      saveManagedProject,
      setSymTuneLock,
      setHfssHalfSymmetry,
      toggleSpecCollapsed,
      theme,
      uiSurface,
      toggleTheme,
      toggleUiSurface,
      addSnapshot,
      undo,
      redo,
      setCavityConfig,
      setExportCenterOpen,
      exportTouchstone,
      exportProjectJson,
      triggerEmExport,
      notify,
    ],
  )

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return commands
    const tokens = q.split(/\s+/).filter(Boolean)
    return commands.filter((c) => {
      const hay = `${c.group} ${c.title} ${c.subtitle ?? ''} ${c.keywords}`.toLowerCase()
      return tokens.every((tk) => hay.includes(tk))
    })
  }, [commands, query])

  useEffect(() => {
    if (open) {
      setQuery('')
      setActiveIdx(0)
      navSourceRef.current = 'key'
      window.setTimeout(() => inputRef.current?.focus(), 10)
    }
  }, [open])

  useEffect(() => {
    setActiveIdx(0)
    navSourceRef.current = 'key'
  }, [query])

  useEffect(() => {
    if (!open || navSourceRef.current !== 'key') return
    const el = itemRefs.current[activeIdx]
    if (el && typeof el.scrollIntoView === 'function') {
      el.scrollIntoView({ block: 'nearest' })
    }
  }, [activeIdx, open, filtered])

  if (!open) return null

  const execute = (item: CmdItem) => {
    if (item.disabled) {
      notify('warning', item.title, item.disabledReason ?? '当前配置不满足执行条件')
      return
    }
    setOpen(false)
    item.run()
  }

  return (
    <div className="fixed inset-0 z-[70] flex items-start justify-center pt-[11vh] px-4">
      <div
        className="fixed inset-0 backdrop-blur-[2px]"
        style={{ background: 'var(--s-backdrop)' }}
        onClick={() => setOpen(false)}
      />
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-label="全局命令面板"
        onKeyDown={(e) => {
          if (e.key === 'Escape') {
            e.preventDefault()
            e.stopPropagation()
            setOpen(false)
          } else if (e.key === 'ArrowDown') {
            e.preventDefault()
            navSourceRef.current = 'key'
            setActiveIdx((i) => (filtered.length > 0 ? (i + 1) % filtered.length : 0))
          } else if (e.key === 'ArrowUp') {
            e.preventDefault()
            navSourceRef.current = 'key'
            setActiveIdx((i) =>
              filtered.length > 0 ? (i - 1 + filtered.length) % filtered.length : 0,
            )
          } else if (e.key === 'Enter' && document.activeElement === inputRef.current && filtered[activeIdx]) {
            e.preventDefault()
            execute(filtered[activeIdx])
          }
        }}
        className="rf-glass-pop relative z-10 w-full max-w-xl rounded-xl overflow-hidden"
        style={{
          background: 'var(--s2)',
          border: '1px solid var(--ln3)',
          boxShadow: 'var(--shadow-lg)',
        }}
      >
        <div
          className="flex items-center gap-2.5 px-3.5 py-2.5"
          style={{ background: 'var(--s3)', borderBottom: '1px solid var(--ln)' }}
        >
          <Search className="w-4 h-4 shrink-0" style={{ color: 'var(--ac)' }} />
          <input
            ref={inputRef}
            type="text"
            role="combobox"
            aria-expanded="true"
            aria-controls="rf-command-palette-listbox"
            aria-activedescendant={filtered[activeIdx] ? `rf-cmd-opt-${filtered[activeIdx].id}` : undefined}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="输入命令、阶段、材料或快捷键（如 联调 / silver / hfss / 导出）..."
            className="flex-1 bg-transparent text-xs focus:outline-none"
            style={{ color: 'var(--t0)' }}
          />
          <kbd>ESC</kbd>
          <button
            type="button"
            onClick={() => setOpen(false)}
            className="rf-btn icon sm ghost"
            aria-label="关闭命令面板"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div
          id="rf-command-palette-listbox"
          role="listbox"
          aria-label="可执行命令列表"
          className="max-h-[54vh] overflow-y-auto py-1.5"
        >
          {filtered.length === 0 ? (
            <div className="px-4 py-8 text-center text-xs" style={{ color: 'var(--t3)' }}>
              未找到匹配 “{query}” 的命令
            </div>
          ) : (
            filtered.map((item, idx) => {
              const Icon = item.icon
              const showGroup = idx === 0 || filtered[idx - 1].group !== item.group
              const isSelected = idx === activeIdx
              return (
                <div key={item.id}>
                  {showGroup && (
                    <div
                      className="px-3.5 pt-2 pb-1 text-[10px] font-semibold uppercase tracking-wider"
                      style={{ color: 'var(--t3)' }}
                    >
                      {item.group}
                    </div>
                  )}
                  <button
                    id={`rf-cmd-opt-${item.id}`}
                    ref={(el) => {
                      itemRefs.current[idx] = el
                    }}
                    type="button"
                    role="option"
                    aria-selected={isSelected}
                    aria-disabled={item.disabled || undefined}
                    onMouseEnter={() => {
                      navSourceRef.current = 'mouse'
                      setActiveIdx(idx)
                    }}
                    onClick={() => execute(item)}
                    className={`w-full px-3.5 py-2 text-left flex items-center gap-2.5 text-xs transition ${
                      item.disabled ? 'cursor-not-allowed' : 'cursor-pointer'
                    } ${isSelected ? '' : 'rf-hover-row'}`}
                    style={
                      isSelected
                        ? {
                            background: item.disabled ? 'var(--wa-s)' : 'var(--ac-s)',
                            color: item.disabled ? 'var(--wa-tx)' : 'var(--ac-tx)',
                            boxShadow: item.disabled ? 'inset 2px 0 0 var(--wa)' : 'inset 2px 0 0 var(--ac)',
                            opacity: item.disabled ? 0.78 : 1,
                          }
                        : {
                            color: item.disabled ? 'var(--t3)' : 'var(--t1)',
                            opacity: item.disabled ? 0.62 : 1,
                          }
                    }
                  >
                    <Icon
                      className="w-3.5 h-3.5 shrink-0"
                      style={{
                        color: item.disabled
                          ? 'var(--wa)'
                          : isSelected
                            ? 'var(--ac)'
                            : 'var(--t3)',
                      }}
                    />
                    <div className="flex-1 min-w-0">
                      <div className="font-medium truncate">{item.title}</div>
                      {item.subtitle && (
                        <div
                          className="text-[10px] truncate mt-0.5"
                          style={{ color: item.disabled ? 'var(--wa-tx)' : 'var(--t2)' }}
                        >
                          {item.subtitle}
                        </div>
                      )}
                    </div>
                    {item.disabled && (
                      <span
                        className="text-[9.5px] font-mono px-1.5 py-0.5 rounded shrink-0"
                        style={{
                          background: 'var(--wa-s)',
                          border: '1px solid var(--wa-l)',
                          color: 'var(--wa-tx)',
                        }}
                      >
                        不可用
                      </span>
                    )}
                    {item.shortcut && <kbd className="shrink-0">{item.shortcut}</kbd>}
                  </button>
                </div>
              )
            })
          )}
        </div>

        <div
          className="px-3.5 py-1.5 flex items-center justify-between text-[10px] font-mono"
          style={{
            background: 'var(--s3)',
            borderTop: '1px solid var(--ln)',
            color: 'var(--t3)',
          }}
        >
          <span className="inline-flex items-center gap-1">
            <Command className="w-3 h-3" /> ↑↓ 选择 · Enter 执行 · Esc 关闭
          </span>
          <span>共 {filtered.length} 条命令</span>
        </div>
      </div>
    </div>
  )
}
