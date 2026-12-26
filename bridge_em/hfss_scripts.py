"""HFSS COM variable/S2P scripts, standalone pyAEDT/openEMS/Palace script generators, and async BridgeJobManager.

Extracted from ``bridge_em.solvers`` to keep script templates decoupled from native ACIS geometry & launcher orchestration.
"""

from __future__ import annotations

import json
import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from bridge_em.hfss_symmetry import _EMBEDDED_S1P_COMBINER_CODE


def _safe_json_for_raw_triple_single_quote(payload: dict[str, Any]) -> str:
    """Serialize a dict to RFC 8259 ASCII JSON guaranteed safe inside Python r'''...'''."""
    if not isinstance(payload, dict):
        raise TypeError("HFSS script payload must be a dict")
    raw = json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False)
    # In RFC 8259 JSON, `'` only appears inside string literals and is never
    # preceded by an odd number of backslashes (`\'` is invalid JSON). Escaping
    # every `'` as `\u0027` removes all single quotes while outer `{...}` guards
    # against trailing backslashes, making r''' breakout mathematically impossible.
    return raw.replace("'", "\\u0027")


def build_hfss_update_variables_script(
    *,
    variables: dict[str, str],
    status_path: str,
    s2p_path: str,
    design_name: str | None = None,
    odd_design_name: str | None = None,
    run_simulation: bool = False,
    com_prog_id: str = "AnsoftHfss.HfssScriptInterface",
    com_lock_path: str = "",
) -> str:
    """Build a fast COM script that updates Local Design Variables in-place on an open HFSS design (or Even/Odd pair)."""
    cfg = {
        "variables": {str(k): str(v) for k, v in variables.items()},
        "status_path": status_path,
        "s2p_path": s2p_path,
        "design_name": design_name,
        "odd_design_name": odd_design_name,
        "run_simulation": bool(run_simulation),
        "com_prog_id": com_prog_id,
        "com_lock_path": com_lock_path,
    }
    cfg_json = _safe_json_for_raw_triple_single_quote(cfg)
    return (
        "# -*- coding: utf-8 -*-\n"
        "from __future__ import print_function\n"
        "import json\n"
        "import math\n"
        "import os\n"
        "import traceback\n"
        "\n"
        "CFG = json.loads(r'''" + cfg_json + "''')\n"
        "\n"
        "def write_status(stage, message, extra=None):\n"
        "    data = {'stage': stage, 'message': message}\n"
        "    if extra:\n"
        "        data.update(extra)\n"
        "    sp = CFG['status_path']\n"
        "    tmp = sp + '.tmp'\n"
        "    try:\n"
        "        with open(tmp, 'w') as fp:\n"
        "            json.dump(data, fp, indent=2)\n"
        "        if hasattr(os, 'replace'):\n"
        "            os.replace(tmp, sp)\n"
        "        else:\n"
        "            if os.path.exists(sp):\n"
        "                os.remove(sp)\n"
        "            os.rename(tmp, sp)\n"
        "    except Exception:\n"
        "        try:\n"
        "            with open(sp, 'w') as fp:\n"
        "                json.dump(data, fp, indent=2)\n"
        "        except Exception:\n"
        "            pass\n"
        "\n"
        "def acquire_com_lock(lock_path, timeout_s=600.0):\n"
        "    if not lock_path:\n"
        "        return None\n"
        "    import time as _t\n"
        "    use_msvcrt = False\n"
        "    if os.name == 'nt':\n"
        "        try:\n"
        "            import msvcrt as _msvcrt\n"
        "            use_msvcrt = hasattr(_msvcrt, 'locking') and hasattr(_msvcrt, 'LK_NBLCK')\n"
        "        except Exception:\n"
        "            use_msvcrt = False\n"
        "    if os.name == 'nt' and not use_msvcrt:\n"
        "        start = _t.time()\n"
        "        notified = False\n"
        "        try:\n"
        "            from System.IO import FileStream, FileMode, FileAccess, FileShare\n"
        "        except Exception:\n"
        "            return None\n"
        "        while True:\n"
        "            try:\n"
        "                return FileStream(lock_path, FileMode.OpenOrCreate, FileAccess.ReadWrite, getattr(FileShare, 'None'))\n"
        "            except Exception:\n"
        "                if not notified:\n"
        "                    write_status('queued', 'Waiting for active HFSS COM operation to finish...')\n"
        "                    notified = True\n"
        "                if _t.time() - start > timeout_s:\n"
        "                    raise RuntimeError('Timed out waiting for HFSS COM lock (%ds).' % int(timeout_s))\n"
        "                _t.sleep(0.25)\n"
        "    fp = open(lock_path, 'a+b')\n"
        "    fp.seek(0, 2)\n"
        "    if fp.tell() == 0:\n"
        "        fp.write(b' ')\n"
        "        fp.flush()\n"
        "    start = _t.time()\n"
        "    notified = False\n"
        "    while True:\n"
        "        try:\n"
        "            fp.seek(0)\n"
        "            if os.name == 'nt':\n"
        "                import msvcrt\n"
        "                msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)\n"
        "            else:\n"
        "                import fcntl\n"
        "                fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "            return fp\n"
        "        except (IOError, OSError):\n"
        "            if not notified:\n"
        "                write_status('queued', 'Waiting for active HFSS COM operation to finish...')\n"
        "                notified = True\n"
        "            if _t.time() - start > timeout_s:\n"
        "                fp.close()\n"
        "                raise RuntimeError('Timed out waiting for HFSS COM lock (%ds).' % int(timeout_s))\n"
        "            _t.sleep(0.25)\n"
        "\n"
        "def release_com_lock(fp):\n"
        "    if fp is None:\n"
        "        return\n"
        "    if hasattr(fp, 'Dispose'):\n"
        "        try:\n"
        "            fp.Close()\n"
        "        except Exception:\n"
        "            pass\n"
        "        try:\n"
        "            fp.Dispose()\n"
        "        except Exception:\n"
        "            pass\n"
        "        return\n"
        "    try:\n"
        "        fp.seek(0)\n"
        "        if os.name == 'nt':\n"
        "            import msvcrt\n"
        "            if hasattr(msvcrt, 'locking'):\n"
        "                msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)\n"
        "        else:\n"
        "            import fcntl\n"
        "            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)\n"
        "    except Exception:\n"
        "        pass\n"
        "    try:\n"
        "        fp.close()\n"
        "    except Exception:\n"
        "        pass\n"
        "\n"
        + _EMBEDDED_S1P_COMBINER_CODE
        + "def _export_design_touchstone(oDesign, out_path):\n"
        "    setups = []\n"
        "    try:\n"
        "        oAn = oDesign.GetModule('AnalysisSetup')\n"
        "        setups = list(oAn.GetSetups() or [])\n"
        "    except Exception:\n"
        "        setups = []\n"
        "    target_setup = 'Setup1' if 'Setup1' in setups else (setups[0] if setups else 'Setup1')\n"
        "    try:\n"
        "        rc = oDesign.Analyze(target_setup)\n"
        "    except AttributeError:\n"
        "        try:\n"
        "            rc = oDesign.AnalyzeAll()\n"
        "        except AttributeError:\n"
        "            rc = oDesign.Solve([target_setup])\n"
        "    if rc is False or (isinstance(rc, (int, float)) and not isinstance(rc, bool) and int(rc) != 0):\n"
        "        raise RuntimeError('HFSS %s Analyze returned error status: %s' % (target_setup, rc))\n"
        "    oSolutions = oDesign.GetModule('Solutions')\n"
        "    sweeps = []\n"
        "    try:\n"
        "        oAn = oDesign.GetModule('AnalysisSetup')\n"
        "        sweeps = list(oAn.GetSweeps(target_setup) or [])\n"
        "    except Exception:\n"
        "        sweeps = []\n"
        "    ordered_sweeps = (['Sweep1'] if 'Sweep1' in sweeps else []) + [sw for sw in sweeps if sw != 'Sweep1']\n"
        "    if not ordered_sweeps:\n"
        "        ordered_sweeps = ['Sweep1']\n"
        "    nom_var = ''\n"
        "    try:\n"
        "        nom_var = str(oDesign.GetNominalVariation() or '')\n"
        "    except Exception:\n"
        "        nom_var = ''\n"
        "    var_candidates = [nom_var, ''] if nom_var else ['']\n"
        "    last_err = None\n"
        "    for sweep in ordered_sweeps:\n"
        "        lbl_sp = '%s : %s' % (target_setup, sweep)\n"
        "        lbl_tight = '%s:%s' % (target_setup, sweep)\n"
        "        for var_str in var_candidates:\n"
        "            try:\n"
        "                oSolutions.ExportNetworkData(var_str, [lbl_sp], 3, out_path, ['All'], False, 50, 'S', -1, 2, 15)\n"
        "            except Exception as exc1:\n"
        "                last_err = exc1\n"
        "                try:\n"
        "                    oSolutions.ExportNetworkData(var_str, [lbl_tight], 3, out_path, ['All'], True, 50, 'S', -1, 0, 15, True, True, False)\n"
        "                except Exception as exc2:\n"
        "                    last_err = exc2\n"
        "            if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:\n"
        "                return\n"
        "    raise RuntimeError('HFSS Solve completed but failed to export Touchstone file: %s (%s)' % (out_path, last_err))\n"
        "\n"
        "def main():\n"
        "    write_status('updating', 'Attaching to open Ansys HFSS via COM...')\n"
        "    import win32com.client\n"
        "    prog_ids = ['AnsoftHfss.HfssScriptInterface']\n"
        "    if CFG.get('com_prog_id') and CFG['com_prog_id'] not in prog_ids:\n"
        "        prog_ids.append(CFG['com_prog_id'])\n"
        "    if 'Ansoft.ElectronicsDesktop' not in prog_ids:\n"
        "        prog_ids.append('Ansoft.ElectronicsDesktop')\n"
        "    oDesktop = None\n"
        "    last_err = None\n"
        "    for pid in prog_ids:\n"
        "        try:\n"
        "            oDesktop = win32com.client.Dispatch(pid).GetAppDesktop()\n"
        "            break\n"
        "        except Exception as exc:\n"
        "            last_err = exc\n"
        "    if oDesktop is None:\n"
        "        raise RuntimeError('Unable to attach to open HFSS COM interface: %s' % last_err)\n"
        "    oProject = oDesktop.GetActiveProject()\n"
        "    if oProject is None:\n"
        "        raise RuntimeError('HFSS 中暂无活动工程，请先点击一键接入创建模型。')\n"
        "    dname = CFG.get('design_name')\n"
        "    odd_dname = CFG.get('odd_design_name')\n"
        "    oDesign = oProject.SetActiveDesign(dname) if dname else oProject.GetActiveDesign()\n"
        "    if oDesign is None:\n"
        "        raise RuntimeError('HFSS 活动工程中暂无活动 Design，请先创建模型。')\n"
        "    if not odd_dname:\n"
        "        _act_name = dname or ''\n"
        "        try:\n"
        "            if not _act_name:\n"
        "                _act_name = str(oDesign.GetName() or '')\n"
        "            _all_des = [str(x) for x in (oProject.GetTopDesignList() or [])]\n"
        "        except Exception:\n"
        "            _all_des = []\n"
        "        for _ev_suf, _od_suf in (('_Even_H', '_Odd_E'), ('_Even', '_Odd')):\n"
        "            if _act_name.endswith(_ev_suf):\n"
        "                _cand = _act_name[:-len(_ev_suf)] + _od_suf\n"
        "                if _cand in _all_des:\n"
        "                    dname = _act_name\n"
        "                    odd_dname = _cand\n"
        "                    break\n"
        "            elif _act_name.endswith(_od_suf):\n"
        "                _cand_ev = _act_name[:-len(_od_suf)] + _ev_suf\n"
        "                if _cand_ev in _all_des:\n"
        "                    oEven = oProject.SetActiveDesign(_cand_ev)\n"
        "                    if oEven is not None:\n"
        "                        oDesign = oEven\n"
        "                        dname = _cand_ev\n"
        "                        odd_dname = _act_name\n"
        "                        break\n"
        "    targets = [(dname or '', oDesign)]\n"
        "    if odd_dname:\n"
        "        oOdd = oProject.SetActiveDesign(odd_dname)\n"
        "        if oOdd is None:\n"
        "            raise RuntimeError('HFSS 中未找到对应的奇模 Design: %s' % odd_dname)\n"
        "        targets.append((odd_dname, oOdd))\n"
        "    # Pre-check variable existence & snapshot prior values across all target designs before mutating\n"
        "    def _is_optional_compat_var(var_name):\n"
        "        vn = str(var_name)\n"
        "        return vn in ('bore_d', 'bore_depth', 'top_diel_od', 'top_diel_id', 'top_diel_t') or vn.startswith('cross_w_') or vn.startswith('cross_pen_')\n"
        "    vars_to_apply = dict(CFG['variables'])\n"
        "    target_var_sets = []\n"
        "    for t_name, t_des in targets:\n"
        "        existing_vars = None\n"
        "        try:\n"
        "            existing_vars = set(str(x) for x in (t_des.GetVariables() or []))\n"
        "        except Exception:\n"
        "            existing_vars = None\n"
        "        target_var_sets.append((t_name, t_des, existing_vars))\n"
        "    known_sets = [evs for _, _, evs in target_var_sets if evs is not None]\n"
        "    if known_sets and len(known_sets) == len(target_var_sets):\n"
        "        for opt_k in list(vars_to_apply.keys()):\n"
        "            if not _is_optional_compat_var(opt_k):\n"
        "                continue\n"
        "            present_flags = [str(opt_k) in evs for evs in known_sets]\n"
        "            if not any(present_flags):\n"
        "                vars_to_apply.pop(opt_k, None)\n"
        "            elif not all(present_flags):\n"
        "                raise RuntimeError('HFSS 目标设计之间变量集合不一致，已中止更新: %s' % str(opt_k))\n"
        "    prev_snapshots = []\n"
        "    for t_name, t_des, existing_vars in target_var_sets:\n"
        "        if existing_vars is not None:\n"
        "            missing = [str(k) for k in vars_to_apply if str(k) not in existing_vars]\n"
        "            if missing:\n"
        "                raise RuntimeError('HFSS 设计 %s 缺少以下变量，已中止更新: %s' % (t_name or 'Active', ', '.join(missing)))\n"
        "        snap = {}\n"
        "        for k in vars_to_apply:\n"
        "            k_str = str(k)\n"
        "            try:\n"
        "                snap[k_str] = str(t_des.GetVariableValue(k_str))\n"
        "            except Exception:\n"
        "                pass\n"
        "        prev_snapshots.append((t_des, snap))\n"
        "    applied = []\n"
        "    def _rollback_all():\n"
        "        for r_idx, rk in reversed(applied):\n"
        "            r_des, r_snap = prev_snapshots[r_idx]\n"
        "            if rk in r_snap:\n"
        "                try:\n"
        "                    r_des.SetVariableValue(rk, r_snap[rk])\n"
        "                except Exception:\n"
        "                    pass\n"
        "    for idx_t, (t_name, t_des) in enumerate(targets):\n"
        "        for k, v in vars_to_apply.items():\n"
        "            k_str, v_str = str(k), str(v)\n"
        "            try:\n"
        "                t_des.SetVariableValue(k_str, v_str)\n"
        "                applied.append((idx_t, k_str))\n"
        "            except Exception as exc:\n"
        "                _rollback_all()\n"
        "                raise RuntimeError('HFSS 变量更新失败 %s=%s: %s' % (k_str, v_str, exc))\n"
        "    updated = [str(k) for k in vars_to_apply]\n"
        "    active_name = dname or ''\n"
        "    try:\n"
        "        if not active_name:\n"
        "            active_name = str(oDesign.GetName())\n"
        "    except Exception:\n"
        "        pass\n"
        "    meta = {'updated_vars': updated, 'design_name': active_name}\n"
        "    if odd_dname:\n"
        "        meta['odd_design_name'] = odd_dname\n"
        "        meta['half_symmetry'] = True\n"
        "    if CFG['run_simulation']:\n"
        "        try:\n"
        "            if odd_dname:\n"
        "                s2p_base = CFG['s2p_path'][:-4] if CFG['s2p_path'].lower().endswith('.s2p') else CFG['s2p_path']\n"
        "                even_s1p = s2p_base + '_even.s1p'\n"
        "                odd_s1p = s2p_base + '_odd.s1p'\n"
        "                write_status('analyzing', 'Updated %d half-model variables; solving Even (Perfect H)...' % len(updated), meta)\n"
        "                _export_design_touchstone(targets[0][1], even_s1p)\n"
        "                write_status('analyzing', 'Solving Odd (Perfect E) half-model...', meta)\n"
        "                _export_design_touchstone(targets[1][1], odd_s1p)\n"
        "                combine_even_odd_s1p_to_s2p(even_s1p, odd_s1p, CFG['s2p_path'])\n"
        "                meta['s2p_path'] = CFG['s2p_path']\n"
        "                write_status('completed', 'Updated %d half-model variables and synthesized exact 2-port S2P.' % len(updated), meta)\n"
        "            else:\n"
        "                write_status('analyzing', 'Updated %d HFSS variables; solving Setup1...' % len(updated), meta)\n"
        "                _export_design_touchstone(oDesign, CFG['s2p_path'])\n"
        "                meta['s2p_path'] = CFG['s2p_path']\n"
        "                write_status('completed', 'Updated %d variables and exported S2P.' % len(updated), meta)\n"
        "        except Exception:\n"
        "            _rollback_all()\n"
        "            raise\n"
        "    else:\n"
        "        if odd_dname:\n"
        "            write_status('ready', '已在当前 HFSS 窗口同步更新奇/偶模两个半模型共 %d 个变量（未重开软件）。' % len(updated), meta)\n"
        "        else:\n"
        "            write_status('ready', '已在当前 HFSS 窗口同步更新 %d 个设计变量（未重开软件）。' % len(updated), meta)\n"
        "\n"
        "_COM_LOCK_FP = None\n"
        "try:\n"
        "    if globals().get('__WORKER_PROJECT__') is None:\n"
        "        _COM_LOCK_FP = acquire_com_lock(CFG.get('com_lock_path', ''))\n"
        "    main()\n"
        "except Exception as exc:\n"
        "    write_status('failed', str(exc), {'traceback': traceback.format_exc()})\n"
        "    raise\n"
        "finally:\n"
        "    release_com_lock(_COM_LOCK_FP)\n"
        "    if globals().get('__WORKER_PROJECT__') is None:\n"
        "        try:\n"
        "            _lp = os.path.join(os.path.dirname(CFG['status_path']), '.job_lease.json')\n"
        "            if os.path.exists(_lp):\n"
        "                os.remove(_lp)\n"
        "        except Exception:\n"
        "            pass\n"
    )


def build_hfss_pull_s2p_script(
    *,
    status_path: str,
    s2p_path: str,
    design_name: str | None = None,
    odd_design_name: str | None = None,
    com_prog_id: str = "AnsoftHfss.HfssScriptInterface",
    com_lock_path: str = "",
) -> str:
    """Build a fast COM script that exports the solved Touchstone S2P from an open HFSS window."""
    cfg = {
        "status_path": status_path,
        "s2p_path": s2p_path,
        "design_name": design_name,
        "odd_design_name": odd_design_name,
        "com_prog_id": com_prog_id,
        "com_lock_path": com_lock_path,
    }
    cfg_json = _safe_json_for_raw_triple_single_quote(cfg)
    return (
        "# -*- coding: utf-8 -*-\n"
        "from __future__ import print_function\n"
        "import json\n"
        "import math\n"
        "import os\n"
        "import traceback\n"
        "\n"
        "CFG = json.loads(r'''" + cfg_json + "''')\n"
        "\n"
        "def write_status(stage, message, extra=None):\n"
        "    data = {'stage': stage, 'message': message}\n"
        "    if extra:\n"
        "        data.update(extra)\n"
        "    sp = CFG['status_path']\n"
        "    tmp = sp + '.tmp'\n"
        "    try:\n"
        "        with open(tmp, 'w') as fp:\n"
        "            json.dump(data, fp, indent=2)\n"
        "        if hasattr(os, 'replace'):\n"
        "            os.replace(tmp, sp)\n"
        "        else:\n"
        "            if os.path.exists(sp):\n"
        "                os.remove(sp)\n"
        "            os.rename(tmp, sp)\n"
        "    except Exception:\n"
        "        try:\n"
        "            with open(sp, 'w') as fp:\n"
        "                json.dump(data, fp, indent=2)\n"
        "        except Exception:\n"
        "            pass\n"
        "\n"
        "def acquire_com_lock(lock_path, timeout_s=60.0):\n"
        "    if not lock_path:\n"
        "        return None\n"
        "    import time as _t\n"
        "    use_msvcrt = False\n"
        "    if os.name == 'nt':\n"
        "        try:\n"
        "            import msvcrt as _msvcrt\n"
        "            use_msvcrt = hasattr(_msvcrt, 'locking') and hasattr(_msvcrt, 'LK_NBLCK')\n"
        "        except Exception:\n"
        "            use_msvcrt = False\n"
        "    if os.name == 'nt' and not use_msvcrt:\n"
        "        start = _t.time()\n"
        "        try:\n"
        "            from System.IO import FileStream, FileMode, FileAccess, FileShare\n"
        "        except Exception:\n"
        "            return None\n"
        "        while True:\n"
        "            try:\n"
        "                return FileStream(lock_path, FileMode.OpenOrCreate, FileAccess.ReadWrite, getattr(FileShare, 'None'))\n"
        "            except Exception:\n"
        "                if _t.time() - start > timeout_s:\n"
        "                    raise RuntimeError('等待当前 HFSS COM 操作超时 (%ds)。' % int(timeout_s))\n"
        "                _t.sleep(0.2)\n"
        "    fp = open(lock_path, 'a+b')\n"
        "    fp.seek(0, 2)\n"
        "    if fp.tell() == 0:\n"
        "        fp.write(b' ')\n"
        "        fp.flush()\n"
        "    start = _t.time()\n"
        "    while True:\n"
        "        try:\n"
        "            fp.seek(0)\n"
        "            if os.name == 'nt':\n"
        "                import msvcrt\n"
        "                msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)\n"
        "            else:\n"
        "                import fcntl\n"
        "                fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "            return fp\n"
        "        except (IOError, OSError):\n"
        "            if _t.time() - start > timeout_s:\n"
        "                fp.close()\n"
        "                raise RuntimeError('等待当前 HFSS COM 操作超时 (%ds)。' % int(timeout_s))\n"
        "            _t.sleep(0.2)\n"
        "\n"
        "def release_com_lock(fp):\n"
        "    if fp is None:\n"
        "        return\n"
        "    if hasattr(fp, 'Dispose'):\n"
        "        try:\n"
        "            fp.Close()\n"
        "        except Exception:\n"
        "            pass\n"
        "        try:\n"
        "            fp.Dispose()\n"
        "        except Exception:\n"
        "            pass\n"
        "        return\n"
        "    try:\n"
        "        fp.seek(0)\n"
        "        if os.name == 'nt':\n"
        "            import msvcrt\n"
        "            if hasattr(msvcrt, 'locking'):\n"
        "                msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)\n"
        "        else:\n"
        "            import fcntl\n"
        "            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)\n"
        "    except Exception:\n"
        "        pass\n"
        "    try:\n"
        "        fp.close()\n"
        "    except Exception:\n"
        "        pass\n"
        "\n"
        + _EMBEDDED_S1P_COMBINER_CODE
        + "def _collect_setup_sweeps(oDesign):\n"
        "    oAn = oDesign.GetModule('AnalysisSetup')\n"
        "    setups = list(oAn.GetSetups() or [])\n"
        "    if not setups:\n"
        "        raise RuntimeError('当前 HFSS Design 中未找到 Analysis Setup，请先建模并运行仿真。')\n"
        "    # Prefer Setup1 first, then inspect all remaining setups\n"
        "    ordered_setups = (['Setup1'] if 'Setup1' in setups else []) + [s for s in setups if s != 'Setup1']\n"
        "    pairs = []\n"
        "    for setup in ordered_setups:\n"
        "        try:\n"
        "            sweeps = list(oAn.GetSweeps(setup) or [])\n"
        "        except Exception:\n"
        "            sweeps = []\n"
        "        ordered_sweeps = (['Sweep1'] if 'Sweep1' in sweeps else []) + [sw for sw in sweeps if sw != 'Sweep1']\n"
        "        for sw in ordered_sweeps:\n"
        "            pairs.append((setup, sw))\n"
        "    if not pairs:\n"
        "        raise RuntimeError('Setup %s 下未找到 Sweep 扫频，请先添加并运行扫频仿真。' % ordered_setups[0])\n"
        "    return pairs\n"
        "\n"
        "def _export_existing_touchstone(oDesign, out_path):\n"
        "    pairs = _collect_setup_sweeps(oDesign)\n"
        "    oSol = oDesign.GetModule('Solutions')\n"
        "    dname = ''\n"
        "    try:\n"
        "        dname = str(oDesign.GetName())\n"
        "    except Exception:\n"
        "        dname = 'ActiveDesign'\n"
        "    nom_var = ''\n"
        "    try:\n"
        "        nom_var = str(oDesign.GetNominalVariation() or '')\n"
        "    except Exception:\n"
        "        nom_var = ''\n"
        "    checked = []\n"
        "    last_err = None\n"
        "    for setup, sweep in pairs:\n"
        "        label_sp = '%s : %s' % (setup, sweep)\n"
        "        label_tight = '%s:%s' % (setup, sweep)\n"
        "        checked.append(label_sp)\n"
        "        # Query solved variations first so unsolved/invalidated sweeps are skipped cleanly\n"
        "        avail = None\n"
        "        for lbl in (label_sp, label_tight):\n"
        "            try:\n"
        "                res = oSol.GetAvailableVariations(lbl)\n"
        "                avail = [str(v) for v in (res or [])]\n"
        "                break\n"
        "            except Exception:\n"
        "                continue\n"
        "        if avail is not None and len(avail) == 0:\n"
        "            continue\n"
        "        var_candidates = []\n"
        "        if avail:\n"
        "            if nom_var and nom_var in avail:\n"
        "                var_candidates.append(nom_var)\n"
        "            if '' in avail and '' not in var_candidates:\n"
        "                var_candidates.append('')\n"
        "            if avail[-1] not in var_candidates:\n"
        "                var_candidates.append(avail[-1])\n"
        "            if avail[0] not in var_candidates:\n"
        "                var_candidates.append(avail[0])\n"
        "        else:\n"
        "            if nom_var:\n"
        "                var_candidates.append(nom_var)\n"
        "            var_candidates.append('')\n"
        "        for var_str in var_candidates:\n"
        "            try:\n"
        "                if os.path.isfile(out_path):\n"
        "                    os.remove(out_path)\n"
        "            except Exception:\n"
        "                pass\n"
        "            try:\n"
        "                oSol.ExportNetworkData(var_str, [label_sp], 3, out_path, ['All'], False, 50, 'S', -1, 2, 15)\n"
        "            except Exception as exc1:\n"
        "                last_err = exc1\n"
        "                try:\n"
        "                    oSol.ExportNetworkData(var_str, [label_tight], 3, out_path, ['All'], True, 50, 'S', -1, 0, 15, True, True, False)\n"
        "                except Exception as exc2:\n"
        "                    last_err = exc2\n"
        "            if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:\n"
        "                return label_sp\n"
        "    raise RuntimeError(\n"
        "        'HFSS 设计「%s」暂无可用的求解数据（已检查: %s）。可能尚未完成仿真，或在修改变量/几何后原有解已失效；请先在 HFSS 中运行 Analyze All（或点击本软件「③ 同步并求解」），完成后再拉取。'\n"
        "        % (dname, ', '.join(checked))\n"
        "    )\n"
        "\n"
        "def main():\n"
        "    import win32com.client\n"
        "    prog_ids = ['AnsoftHfss.HfssScriptInterface']\n"
        "    if CFG.get('com_prog_id') and CFG['com_prog_id'] not in prog_ids:\n"
        "        prog_ids.append(CFG['com_prog_id'])\n"
        "    if 'Ansoft.ElectronicsDesktop' not in prog_ids:\n"
        "        prog_ids.append('Ansoft.ElectronicsDesktop')\n"
        "    oDesktop = None\n"
        "    last_err = None\n"
        "    for pid in prog_ids:\n"
        "        try:\n"
        "            oDesktop = win32com.client.Dispatch(pid).GetAppDesktop()\n"
        "            break\n"
        "        except Exception as exc:\n"
        "            last_err = exc\n"
        "    if oDesktop is None:\n"
        "        raise RuntimeError('无法连接本机 HFSS COM 接口: %s' % last_err)\n"
        "    oProject = oDesktop.GetActiveProject()\n"
        "    if oProject is None:\n"
        "        raise RuntimeError('HFSS 中暂无打开的活动工程。')\n"
        "    dname = CFG.get('design_name')\n"
        "    odd_dname = CFG.get('odd_design_name')\n"
        "    oDesign = oProject.SetActiveDesign(dname) if dname else oProject.GetActiveDesign()\n"
        "    if oDesign is None:\n"
        "        raise RuntimeError('HFSS 活动工程中暂无活动 Design。')\n"
        "    active_name = ''\n"
        "    try:\n"
        "        active_name = str(oDesign.GetName())\n"
        "    except Exception:\n"
        "        active_name = dname or 'HFSSDesign'\n"
        "    # Auto-detect Even/Odd half-symmetry sibling design if not explicitly passed\n"
        "    even_design = oDesign\n"
        "    odd_design = None\n"
        "    even_name = active_name\n"
        "    if odd_dname:\n"
        "        odd_design = oProject.SetActiveDesign(odd_dname)\n"
        "    else:\n"
        "        try:\n"
        "            all_designs = [str(x) for x in (oProject.GetTopDesignList() or [])]\n"
        "        except Exception:\n"
        "            all_designs = []\n"
        "        for _ev_suf, _od_suf in (('_Even_H', '_Odd_E'), ('_Even', '_Odd')):\n"
        "            if active_name.endswith(_ev_suf):\n"
        "                _cand = active_name[:-len(_ev_suf)] + _od_suf\n"
        "                if _cand in all_designs:\n"
        "                    odd_dname = _cand\n"
        "                    odd_design = oProject.SetActiveDesign(odd_dname)\n"
        "                    break\n"
        "            elif active_name.endswith(_od_suf):\n"
        "                _cand = active_name[:-len(_od_suf)] + _ev_suf\n"
        "                if _cand in all_designs:\n"
        "                    even_name = _cand\n"
        "                    odd_dname = active_name\n"
        "                    odd_design = oDesign\n"
        "                    even_design = oProject.SetActiveDesign(even_name)\n"
        "                    break\n"
        "    out_s2p = CFG['s2p_path']\n"
        "    if odd_design is not None:\n"
        "        even_s1p = os.path.splitext(out_s2p)[0] + '_even.s1p'\n"
        "        odd_s1p = os.path.splitext(out_s2p)[0] + '_odd.s1p'\n"
        "        label = _export_existing_touchstone(even_design, even_s1p)\n"
        "        _export_existing_touchstone(odd_design, odd_s1p)\n"
        "        combine_even_odd_s1p_to_s2p(even_s1p, odd_s1p, out_s2p)\n"
        "        write_status('completed', '已从奇/偶模半模型合成并拉取 S2P。', {\n"
        "            's2p_path': out_s2p,\n"
        "            'design_name': even_name,\n"
        "            'odd_design_name': odd_dname,\n"
        "            'half_symmetry': True,\n"
        "            'symmetry_mode': 'even_odd',\n"
        "            'setup_sweep': label,\n"
        "        })\n"
        "    else:\n"
        "        label = _export_existing_touchstone(even_design, out_s2p)\n"
        "        is_long_pull = str(even_name).endswith('_Half_H')\n"
        "        write_status('completed', '已从当前 HFSS 窗口拉取 S2P 仿真结果。', {\n"
        "            's2p_path': out_s2p,\n"
        "            'design_name': even_name,\n"
        "            'odd_design_name': None,\n"
        "            'half_symmetry': is_long_pull,\n"
        "            'symmetry_mode': 'longitudinal_h' if is_long_pull else 'none',\n"
        "            'setup_sweep': label,\n"
        "        })\n"
        "\n"
        "_COM_LOCK_FP = None\n"
        "try:\n"
        "    if globals().get('__WORKER_PROJECT__') is None:\n"
        "        _COM_LOCK_FP = acquire_com_lock(CFG.get('com_lock_path', ''))\n"
        "    main()\n"
        "except Exception as exc:\n"
        "    write_status('failed', str(exc), {'traceback': traceback.format_exc()})\n"
        "    raise\n"
        "finally:\n"
        "    release_com_lock(_COM_LOCK_FP)\n"
        "    if globals().get('__WORKER_PROJECT__') is None:\n"
        "        try:\n"
        "            _lp = os.path.join(os.path.dirname(CFG['status_path']), '.job_lease.json')\n"
        "            if os.path.exists(_lp):\n"
        "                os.remove(_lp)\n"
        "        except Exception:\n"
        "            pass\n"
    )


def build_pyaedt_hfss_script(
    filter_kind: str,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    design_dict: dict[str, Any],
    study_type: str = "driven_modal",
    aedt_version: str | None = None,
) -> str:
    """Generate a ready-to-run pyAEDT 1.x (Ansys HFSS) automation script.

    Designed to be saved as a `.py` file and executed via `%run hfss_filter.py`
    in PyAEDT Console (avoiding IPython paste indentation issues).
    """
    resolved_ver = aedt_version.strip() if isinstance(aedt_version, str) and aedt_version.strip() else __import__('bridge_em.solvers', fromlist=['_detect_default_aedt_version'])._detect_default_aedt_version()
    f0_ghz = center_freq_mhz / 1000.0
    bw_ghz = bandwidth_mhz / 1000.0
    is_planar_lpf = filter_kind in ("microstrip_stepped_lpf", "microstrip_radial_stub", "microstrip_spiral_lc")
    if is_planar_lpf:
        f_start_ghz = max(0.005, min(0.05 * f0_ghz, 0.5 * f0_ghz))
        f_stop_ghz = max(f_start_ghz + 0.05, 3.0 * f0_ghz)
    else:
        f_start_ghz = max(min(0.05, 0.5 * f0_ghz), f0_ghz - 2.0 * bw_ghz)
        f_stop_ghz = max(f_start_ghz + 0.01, f0_ghz + 2.0 * bw_ghz)
    order = int(design_dict.get("order", len(design_dict.get("resonator_lengths_mm", [])) or 4))
    step_filename = f"{filter_kind}_order{order}.step"
    touchstone_ext = "s3p" if filter_kind == "diplexer_manifold" else "s2p"
    housing_mat = str(design_dict.get("housing_material", "silver")).lower()
    resonator_mat = str(design_dict.get("resonator_material") or housing_mat).lower()
    screw_mat_key = str(design_dict.get("screw_material") or "silver").lower()
    waveport_deembed = bool(design_dict.get("waveport_deembed", True))
    deembed_dist_mm = float(
        design_dict.get("port_wall_thickness_mm")
        or design_dict.get("wall_thickness_mm", 4.0)
        or 4.0
    )
    _aedt_map = {
        "silver": "silver",
        "copper": "copper",
        "aluminum": "aluminum",
        "brass": "brass",
        "gold": "gold",
    }
    _screw_pyaedt_map = {
        "silver": "silver",
        "invar_silver": "silver",
        "copper": "copper",
        "brass": "brass",
        "stainless_steel": "stainless steel",
    }
    aedt_metal = _aedt_map.get(housing_mat, "silver")
    aedt_res_metal = _aedt_map.get(resonator_mat, aedt_metal)
    aedt_screw_metal = _screw_pyaedt_map.get(screw_mat_key, "silver")
    ceramic_er = float(design_dict.get("ceramic_er") or design_dict.get("er") or 36.0)
    ceramic_tan_d = float(design_dict.get("ceramic_tan_d") or design_dict.get("tan_d") or 0.0001)
    top_diel_er = float(design_dict.get("top_diel_er") or 9.8)
    top_diel_tan_d = float(design_dict.get("top_diel_tan_d") or 0.0002)
    substrate_er = float(design_dict.get("substrate_er") or design_dict.get("er") or 3.66)
    substrate_tan_d = float(design_dict.get("substrate_tan_d") or design_dict.get("tan_d") or 0.0037)
    raw_ft_er = design_dict.get("feedthrough_er") or design_dict.get("port_dielectric_er")
    feedthrough_er = float(raw_ft_er) if raw_ft_er is not None else 2.1
    has_custom_ft_er = raw_ft_er is not None and abs(feedthrough_er - 2.1) > 0.05
    feedthrough_tan_d = float(design_dict.get("feedthrough_tan_d") or 0.0006)
    params_json_literal = repr(json.dumps(design_dict, indent=2, ensure_ascii=True))
    solution = "Eigenmode" if study_type == "eigenmode" else "DrivenModal"
    return f'''"""Auto-generated pyAEDT 1.x HFSS script ({filter_kind}, {study_type}).

Usage in PyAEDT Console (DO NOT raw-paste multi-line code into IPython):
    1. Export `{step_filename}` and save this `.py` file in the SAME folder.
    2. In PyAEDT Console, run:
           %run "C:/path/to/hfss_{filter_kind}_order{order}.py"
    3. Inspect the imported 3D geometry & assigned materials/ports in HFSS,
       then set RUN_SIMULATION = True to launch full-wave analysis.
"""
import json
from pathlib import Path
from ansys.aedt.core import Hfss

# --- User Configuration ---
AEDT_VERSION = "{resolved_ver}"          # Auto-detected local AEDT release
STEP_FILE = Path(__file__).resolve().parent / "{step_filename}"
OUTPUT_S2P = Path(__file__).resolve().parent / "{filter_kind}_order{order}_hfss.{touchstone_ext}"
METAL_MATERIAL = "{aedt_metal}"          # Cavity housing conductor material
RESONATOR_MATERIAL = "{aedt_res_metal}"  # Resonator post / rod conductor material
SCREW_MATERIAL = "{aedt_screw_metal}"    # Tuning & coupling screw conductor material
WAVEPORT_DEEMBED = {waveport_deembed}    # De-embed WavePort reference plane to cavity inner wall
DEEMBED_DIST_MM = {deembed_dist_mm:.4f}  # Port feedthrough penetration wall thickness (mm)
RUN_SIMULATION = False                   # Set True after verifying Wave Ports & air/vacuum box

DESIGN_PARAMS = json.loads({params_json_literal})
FILTER_KIND = "{filter_kind}"
DESIGN = DESIGN_PARAMS

if not STEP_FILE.exists():
    raise FileNotFoundError(
        f"STEP 文件未找到: {{STEP_FILE}}\\n"
        f"请将软件导出的 `{step_filename}` 放在本脚本同一目录下，或直接修改上方 STEP_FILE 路径。"
    )

# Attach to your already-open AEDT GUI session (new_desktop=False, non_graphical=False)
hfss = Hfss(
    project="RF_Filter_{filter_kind}_order{order}",
    design="{study_type}",
    solution_type="{solution}",
    version=AEDT_VERSION,
    new_desktop=False,
    non_graphical=False,
)
hfss.modeler.model_units = "mm"

# 1. Import full-fidelity STEP solid exported by bridge_em/geometry_3d.py
imported_ok = hfss.modeler.import_3d_cad(str(STEP_FILE))
print(f"[pyAEDT] STEP import ok={{imported_ok}}, objects={{len(hfss.modeler.object_names)}}")

# 2. Resolve screw material (with StainlessSteel_304 conductor fallback if absent in syslib)
resolved_screw_mat = SCREW_MATERIAL
if resolved_screw_mat == "stainless steel" and not hfss.materials.checkifmaterialexists("stainless steel"):
    resolved_screw_mat = "StainlessSteel_304"
    if not hfss.materials.checkifmaterialexists(resolved_screw_mat):
        m_ss = hfss.materials.add_material(resolved_screw_mat)
        m_ss.permittivity = 1.0
        m_ss.permeability = 1.0
        m_ss.conductivity = 1.1e6

# 2b. Pre-register coaxial top-load ceramic, DR ceramic puck & quartz support dielectric materials
TOP_LOAD_DIEL_ER = {top_diel_er:.4f}
TOP_LOAD_DIEL_TAND = {top_diel_tan_d:.6f}
TOP_LOAD_DIEL_MAT = f"TopLoad_Diel_er{{TOP_LOAD_DIEL_ER:.2f}}_td{{TOP_LOAD_DIEL_TAND:.6f}}".replace(".", "p")
if any(("top_load_ceramic" in o.lower() or "topload_ceramic" in o.lower() or "topload_diel" in o.lower()) for o in hfss.modeler.object_names):
    if not hfss.materials.checkifmaterialexists(TOP_LOAD_DIEL_MAT):
        m_td = hfss.materials.add_material(TOP_LOAD_DIEL_MAT)
        m_td.permittivity = TOP_LOAD_DIEL_ER
        m_td.permeability = 1.0
        m_td.dielectric_loss_tangent = TOP_LOAD_DIEL_TAND
DR_CERAMIC_ER = {ceramic_er:.4f}
DR_CERAMIC_TAND = {ceramic_tan_d:.6f}
DR_CERAMIC_MAT = f"DR_Ceramic_er{{DR_CERAMIC_ER:.2f}}_td{{DR_CERAMIC_TAND:.6f}}".replace(".", "p")
DR_SUPPORT_MAT = "DR_Quartz_Support"
if any(("dr_puck" in o.lower() or ("ceramic" in o.lower() and "top_load_ceramic" not in o.lower() and "topload_ceramic" not in o.lower())) for o in hfss.modeler.object_names):
    if not hfss.materials.checkifmaterialexists(DR_CERAMIC_MAT):
        m_dr = hfss.materials.add_material(DR_CERAMIC_MAT)
        m_dr.permittivity = DR_CERAMIC_ER
        m_dr.permeability = 1.0
        m_dr.dielectric_loss_tangent = DR_CERAMIC_TAND
if any(("dr_support" in o.lower() or "quartz" in o.lower() or "pedestal" in o.lower()) for o in hfss.modeler.object_names):
    if not hfss.materials.checkifmaterialexists(DR_SUPPORT_MAT):
        m_qz = hfss.materials.add_material(DR_SUPPORT_MAT)
        m_qz.permittivity = 3.8
        m_qz.permeability = 1.0
        m_qz.dielectric_loss_tangent = 0.0004
SUBSTRATE_ER = {substrate_er:.4f}
SUBSTRATE_TAND = {substrate_tan_d:.6f}
SUBSTRATE_MAT = f"RF_Substrate_er{{SUBSTRATE_ER:.2f}}_td{{SUBSTRATE_TAND:.6f}}".replace(".", "p")
if any("substrate" in o.lower() for o in hfss.modeler.object_names):
    if not hfss.materials.checkifmaterialexists(SUBSTRATE_MAT):
        m_sub = hfss.materials.add_material(SUBSTRATE_MAT)
        m_sub.permittivity = SUBSTRATE_ER
        m_sub.permeability = 1.0
        m_sub.dielectric_loss_tangent = SUBSTRATE_TAND
FEEDTHROUGH_ER = {feedthrough_er:.4f}
FEEDTHROUGH_TAND = {feedthrough_tan_d:.6f}
FEEDTHROUGH_CUSTOM = {has_custom_ft_er}
FEEDTHROUGH_MAT = f"Feedthrough_Diel_er{{FEEDTHROUGH_ER:.2f}}".replace(".", "p") if FEEDTHROUGH_CUSTOM else "Teflon (tm)"
if FEEDTHROUGH_CUSTOM and any(("glass" in o.lower() or "bead" in o.lower() or ("port" in o.lower() and "diel" in o.lower())) for o in hfss.modeler.object_names):
    if not hfss.materials.checkifmaterialexists(FEEDTHROUGH_MAT):
        m_ft = hfss.materials.add_material(FEEDTHROUGH_MAT)
        m_ft.permittivity = FEEDTHROUGH_ER
        m_ft.permeability = 1.0
        m_ft.dielectric_loss_tangent = FEEDTHROUGH_TAND

# 3. Assign conductor / dielectric materials by object name
housing_kw = ("wall", "floor", "lid", "cover", "iris", "housing", "loop_bracket")
air_slot_objs = []
for obj_name in list(hfss.modeler.object_names):
    low = obj_name.lower()
    if "siw_cross_slot" in low or "air_slot" in low or low == "air" or low.endswith("_air"):
        air_slot_objs.append(obj_name)
        hfss.assign_material([obj_name], "vacuum")
    elif "top_load_ceramic" in low or "topload_ceramic" in low or "topload_diel" in low:
        hfss.assign_material([obj_name], TOP_LOAD_DIEL_MAT)
    elif "dr_puck" in low or "ceramic" in low:
        hfss.assign_material([obj_name], DR_CERAMIC_MAT)
    elif "dr_support" in low or "quartz" in low or "pedestal" in low:
        hfss.assign_material([obj_name], DR_SUPPORT_MAT)
    elif "substrate" in low:
        hfss.assign_material([obj_name], SUBSTRATE_MAT)
    elif (
        ("glass" in low and "sleeve" not in low)
        or ("bead" in low and "sleeve" not in low and "pin" not in low)
        or (FEEDTHROUGH_CUSTOM and "port" in low and "diel" in low and "sleeve" not in low)
    ):
        hfss.assign_material([obj_name], FEEDTHROUGH_MAT)
    elif (
        "teflon" in low
        or "ptfe" in low
        or "insulator" in low
        or "bushing" in low
        or ("diel" in low and "sleeve" not in low)
    ):
        hfss.assign_material([obj_name], "Teflon (tm)")
    elif "screw" in low or "tuner_" in low:
        hfss.assign_material([obj_name], resolved_screw_mat)
    elif "flange" in low or "barrel" in low or "nut" in low or "sleeve" in low:
        hfss.assign_material([obj_name], "brass")
    elif "post" in low or "resonator" in low or "rod" in low or "tap_arm_root" in low:
        hfss.assign_material([obj_name], RESONATOR_MATERIAL)
    elif (not any(w in low for w in housing_kw)) and ("tap" in low or "pin" in low or "probe" in low or "loop" in low):
        hfss.assign_material([obj_name], "copper")
    else:
        hfss.assign_material([obj_name], METAL_MATERIAL)

# 4. Auto-create Wave / Lumped Ports (Coaxial, Waveguide TE10, or Planar/SIW)
created_waveports = []
ported_x_sides = set()
if "{solution}" == "DrivenModal":
    all_objs = list(hfss.modeler.object_names)
    all_bbs = [hfss.modeler[o].bounding_box for o in all_objs if o in hfss.modeler.object_names]
    if all_bbs and FILTER_KIND == "waveguide_iris":
        # Rectangular waveguide TE10 WavePorts at -X / +X flange aperture planes (excluding alignment dowels)
        wg_body_objs = [o for o in all_objs if "dowel" not in o.lower()]
        wg_bbs = [hfss.modeler[o].bounding_box for o in (wg_body_objs or all_objs)]
        wx0 = min(bb[0] for bb in wg_bbs)
        wx1 = max(bb[3] for bb in wg_bbs)
        wg_a = float(DESIGN.get("a_mm") or 22.86)
        wg_b = float(DESIGN.get("b_mm") or 10.16)
        wg_tw = max(0.8, float(DESIGN.get("wall_thickness_mm") or 1.6))
        wg_ti = max(0.2, float(DESIGN.get("iris_thickness_mm") or 2.0))
        flange_t = float(DESIGN.get("flange_thickness_mm") or max(2.0, min(4.0, 1.5 * wg_tw)))
        port_stub_wg = float(DESIGN.get("port_stub_length_mm") or 6.0)
        iris_objs_wg = [o for o in all_objs if "iris" in o.lower()]
        if iris_objs_wg:
            iris_bbs_wg = [hfss.modeler[o].bounding_box for o in iris_objs_wg]
            exact_stub_flange = min(bb[0] for bb in iris_bbs_wg) - wx0
            deemb_wg_val = exact_stub_flange if exact_stub_flange > 0.05 else (port_stub_wg + flange_t)
        else:
            deemb_wg_val = port_stub_wg + flange_t
        deemb_wg = deemb_wg_val if WAVEPORT_DEEMBED else 0.0
        is_folded_wg = (str(DESIGN.get("layout") or "") == "u_folded") or bool(DESIGN.get("cross_iris"))
        if is_folded_wg:
            cy_wg_p1 = 0.5 * (wg_a + wg_ti)
            cy_wg_p2 = -0.5 * (wg_a + wg_ti)
            wg_port_planes = ((wx0, cy_wg_p1, -1.0), (wx0, cy_wg_p2, -1.0))
        else:
            wg_port_planes = ((wx0, 0.0, -1.0), (wx1, 0.0, 1.0))
        for p_idx, (px_wg, py_wg, sgn_wg) in enumerate(wg_port_planes, start=1):
            sh_wg = f"Port{{p_idx}}_WavePort_Sheet"
            hfss.modeler.create_rectangle(
                orientation="YZ",
                origin=[px_wg, py_wg - 0.5 * wg_a, 0.0],
                sizes=[wg_a, wg_b],
                name=sh_wg,
            )
            cap_x = px_wg if sgn_wg > 0 else (px_wg - 1.5)
            hfss.modeler.create_box(
                origin=[cap_x, py_wg - 0.5 * wg_a - 2.0, -2.0],
                sizes=[1.5, wg_a + 4.0, wg_b + 4.0],
                name=f"Port{{p_idx}}_PEC_Cap",
                material="pec",
            )
            port_name = f"Port{{p_idx}}"
            wp_args = [
                "NAME:" + port_name,
                "Objects:=", [sh_wg],
                "NumModes:=", 1,
                "RenormalizeAllTerminals:=", False,
                "UseLineModeAlignment:=", False,
                "DoDeembed:=", bool(deemb_wg > 0.0),
            ]
            if deemb_wg > 0.0:
                wp_args.extend(["DeembedDist:=", f"{{deemb_wg:.4f}}mm"])
            wp_args.extend([
                [
                    "NAME:Modes",
                    [
                        "NAME:Mode1",
                        "ModeNum:=", 1,
                        "UseIntLine:=", True,
                        [
                            "NAME:IntLine",
                            "Start:=", [f"{{px_wg:.4f}}mm", f"{{py_wg:.4f}}mm", "0mm"],
                            "End:=", [f"{{px_wg:.4f}}mm", f"{{py_wg:.4f}}mm", f"{{wg_b:.4f}}mm"],
                        ],
                        "AlignmentGroup:=", 0,
                        "CharImp:=", "Zpi",
                    ],
                ],
                "ShowReporterFilter:=", False,
                "ReporterFilter:=", [True],
                "UseAnalyticAlignment:=", False,
            ])
            hfss.oboundary.AssignWavePort(wp_args)
            created_waveports.append((port_name, round(deemb_wg, 4)))
    elif all_bbs and FILTER_KIND == "waveguide_circular":
        # Circular waveguide TE111 WavePorts (single-mode or orthogonal dual-mode) at -X / +X flange planes
        # Exclude protruding alignment dowels/bolts/fasteners so WavePort sheets land flush on flange apertures
        cwg_body_objs = [
            o for o in all_objs if not any(tok in o.lower() for tok in ("dowel", "bolt", "fastener"))
        ]
        cwg_bbs = [hfss.modeler[o].bounding_box for o in (cwg_body_objs or all_objs)]
        cx0 = min(bb[0] for bb in cwg_bbs)
        cx1 = max(bb[3] for bb in cwg_bbs)
        wg_r = max(1.0, float(DESIGN.get("radius_mm") or 0.5 * float(DESIGN.get("diameter_mm") or 22.0)))
        wg_tw_c = max(0.8, float(DESIGN.get("wall_thickness_mm") or 2.0))
        flange_t_c = max(2.0, min(4.5, 1.5 * wg_tw_c))
        port_stub_c = float(DESIGN.get("port_stub_length_mm") or 7.0)
        deemb_c = (port_stub_c + flange_t_c) if WAVEPORT_DEEMBED else 0.0
        n_modes_c = 2 if bool(DESIGN.get("dual_mode", False)) else 1
        for p_idx, (px_c, sgn_c) in enumerate(((cx0, -1.0), (cx1, 1.0)), start=1):
            sh_c = f"Port{{p_idx}}_WavePort_Sheet"
            hfss.modeler.create_circle(
                orientation="X",
                origin=[px_c, 0.0, 0.0],
                radius=wg_r,
                name=sh_c,
                is_covered=True,
            )
            cap_x_c = px_c if sgn_c > 0 else (px_c - 1.5)
            hfss.modeler.create_cylinder(
                orientation="X",
                origin=[cap_x_c, 0.0, 0.0],
                radius=wg_r + wg_tw_c + 1.5,
                height=1.5,
                name=f"Port{{p_idx}}_PEC_Cap",
                material="pec",
            )
            port_name = f"Port{{p_idx}}"
            modes_list = ["NAME:Modes"]
            modes_list.append([
                "NAME:Mode1", "ModeNum:=", 1, "UseIntLine:=", True,
                ["NAME:IntLine", "Start:=", [f"{{px_c:.4f}}mm", "0mm", f"{{-wg_r:.4f}}mm"], "End:=", [f"{{px_c:.4f}}mm", "0mm", f"{{wg_r:.4f}}mm"]],
                "AlignmentGroup:=", 0, "CharImp:=", "Zpi",
            ])
            if n_modes_c >= 2:
                modes_list.append([
                    "NAME:Mode2", "ModeNum:=", 2, "UseIntLine:=", True,
                    ["NAME:IntLine", "Start:=", [f"{{px_c:.4f}}mm", f"{{-wg_r:.4f}}mm", "0mm"], "End:=", [f"{{px_c:.4f}}mm", f"{{wg_r:.4f}}mm", "0mm"]],
                    "AlignmentGroup:=", 0, "CharImp:=", "Zpi",
                ])
            wp_args_c = [
                "NAME:" + port_name, "Objects:=", [sh_c], "NumModes:=", n_modes_c,
                "RenormalizeAllTerminals:=", False, "UseLineModeAlignment:=", False,
                "DoDeembed:=", bool(deemb_c > 0.0),
            ]
            if deemb_c > 0.0:
                wp_args_c.extend(["DeembedDist:=", f"{{deemb_c:.4f}}mm"])
            wp_args_c.extend([modes_list, "ShowReporterFilter:=", False, "ReporterFilter:=", [True] * n_modes_c, "UseAnalyticAlignment:=", False])
            hfss.oboundary.AssignWavePort(wp_args_c)
            created_waveports.append((port_name, round(deemb_c, 4)))
    elif all_bbs and (
        FILTER_KIND == "siw_cavity"
        or FILTER_KIND.startswith("microstrip_")
        or (FILTER_KIND == "bandstop_notch" and (str(DESIGN.get("style") or DESIGN.get("implementation_style") or "") == "microstrip_stub" or any("bs_ms_through_line" in o.lower() for o in all_objs)))
    ):
        # Planar microstrip / SIW port excitation (bottom coax probe WavePorts OR edge LumpedPorts)
        z0_planar = float(DESIGN.get("z0_ohm") or 50.0)
        sub_objs = [o for o in all_objs if "substrate" in o.lower()]
        sub_bbs = [hfss.modeler[o].bounding_box for o in sub_objs]
        sub_h_p = (
            max(bb[5] for bb in sub_bbs) - min(bb[2] for bb in sub_bbs)
            if sub_bbs
            else float(DESIGN.get("substrate_height_mm") or 0.508)
        )
        probe_objs = [o for o in all_objs if "coax_probe" in o.lower()]
        if probe_objs:
            for p_idx, po in enumerate(sorted(probe_objs), start=1):
                pbb = hfss.modeler[po].bounding_box
                ptfe_match = [o for o in all_objs if f"port{{p_idx}}_coax_ptfe" in o.lower()]
                rbb = hfss.modeler[ptfe_match[0]].bounding_box if ptfe_match else pbb
                cx_p = 0.5 * (rbb[0] + rbb[3])
                cy_p = 0.5 * (rbb[1] + rbb[4])
                z_bot_p = rbb[2]
                r_diel_p = max(0.3, 0.25 * ((rbb[3] - rbb[0]) + (rbb[4] - rbb[1])))
                sh_p = f"Port{{p_idx}}_WavePort_Sheet"
                hfss.modeler.create_circle(orientation="Z", origin=[cx_p, cy_p, z_bot_p], radius=r_diel_p, name=sh_p, is_covered=True)
                hfss.modeler.create_cylinder(orientation="Z", origin=[cx_p, cy_p, z_bot_p - 1.0], radius=r_diel_p + 0.4, height=1.0, name=f"Port{{p_idx}}_PEC_Cap", material="pec")
                port_name = f"Port{{p_idx}}"
                if hasattr(hfss, "wave_port"):
                    hfss.wave_port(assignment=sh_p, name=port_name, deembed=0.0)
                    if abs(z0_planar - 50.0) > 1e-3:
                        try:
                            hfss.oboundary.EditWavePort(
                                port_name,
                                [
                                    "NAME:" + port_name,
                                    "RenormalizeAllTerminals:=", True,
                                    "RenormImp:=", f"{{z0_planar:g}}ohm",
                                ],
                            )
                        except Exception:
                            pass
                else:
                    wp_coax_args = [
                        "NAME:" + port_name, "Objects:=", [sh_p], "NumModes:=", 1,
                        "RenormalizeAllTerminals:=", True, "UseLineModeAlignment:=", False, "DoDeembed:=", False,
                        ["NAME:Modes", ["NAME:Mode1", "ModeNum:=", 1, "UseIntLine:=", False, "CharImp:=", "Zpi"]],
                        "ShowReporterFilter:=", False, "ReporterFilter:=", [True], "UseAnalyticAlignment:=", False,
                    ]
                    if abs(z0_planar - 50.0) > 1e-3:
                        wp_coax_args.extend(["RenormImp:=", f"{{z0_planar:g}}ohm"])
                    hfss.oboundary.AssignWavePort(wp_coax_args)
                created_waveports.append((port_name, 0.0))
        else:
            sx0 = min(bb[0] for bb in sub_bbs) if sub_bbs else min(bb[0] for bb in all_bbs)
            sx1 = max(bb[3] for bb in sub_bbs) if sub_bbs else max(bb[3] for bb in all_bbs)
            feed_candidates = [
                o for o in all_objs
                if any(k in o.lower() for k in ("port_in", "port_out", "port1_feed", "port2_feed", "port_1", "port_2"))
                and not any(ex in o.lower() for ex in ("tap_riser", "diel", "pin", "barrel", "sheet", "cap", "gcpw_gnd", "taper"))
            ]
            if not feed_candidates:
                through_objs = [o for o in all_objs if "bs_ms_through_line" in o.lower()]
                if through_objs:
                    tbb = hfss.modeler[through_objs[0]].bounding_box
                    ty_c = 0.5 * (tbb[1] + tbb[4])
                    tw_p = max(0.15, tbb[4] - tbb[1])
                    for p_idx, (fx_edge, side_s) in enumerate(((sx0, "-x"), (sx1, "+x")), start=1):
                        ported_x_sides.add(side_s)
                        sh_p = f"Port{{p_idx}}_Lumped_Sheet"
                        hfss.modeler.create_rectangle(
                            orientation="YZ",
                            origin=[fx_edge, ty_c - 0.5 * tw_p, 0.0],
                            sizes=[tw_p, sub_h_p],
                            name=sh_p,
                        )
                        port_name = f"Port{{p_idx}}"
                        if hasattr(hfss, "lumped_port"):
                            hfss.lumped_port(
                                assignment=sh_p,
                                integration_line=[[fx_edge, ty_c, 0.0], [fx_edge, ty_c, sub_h_p]],
                                impedance=z0_planar,
                                name=port_name,
                            )
                        else:
                            hfss.oboundary.AssignLumpedPort([
                                "NAME:" + port_name, "Objects:=", [sh_p], "RenormalizeAllTerminals:=", True,
                                "DoDeembed:=", False,
                                ["NAME:Modes", ["NAME:Mode1", "ModeNum:=", 1, "UseIntLine:=", True,
                                 ["NAME:IntLine", "Start:=", [f"{{fx_edge:.4f}}mm", f"{{ty_c:.4f}}mm", "0mm"], "End:=", [f"{{fx_edge:.4f}}mm", f"{{ty_c:.4f}}mm", f"{{sub_h_p:.4f}}mm"]],
                                 "AlignmentGroup:=", 0, "CharImp:=", "Zpi"]],
                                "ShowReporterFilter:=", False, "ReporterFilter:=", [True],
                                "Impedance:=", f"{{z0_planar:g}}ohm",
                            ])
                        created_waveports.append((port_name, 0.0))
            for p_idx, fo in enumerate(sorted(feed_candidates)[:2], start=1):
                fbb = hfss.modeler[fo].bounding_box
                fy_c = 0.5 * (fbb[1] + fbb[4])
                fw_p = max(0.15, fbb[4] - fbb[1])
                is_neg_x = abs(fbb[0] - sx0) <= abs(fbb[3] - sx1)
                fx_edge = sx0 if is_neg_x else sx1
                ported_x_sides.add("-x" if is_neg_x else "+x")
                sh_p = f"Port{{p_idx}}_Lumped_Sheet"
                hfss.modeler.create_rectangle(
                    orientation="YZ",
                    origin=[fx_edge, fy_c - 0.5 * fw_p, 0.0],
                    sizes=[fw_p, sub_h_p],
                    name=sh_p,
                )
                port_name = f"Port{{p_idx}}"
                if hasattr(hfss, "lumped_port"):
                    hfss.lumped_port(
                        assignment=sh_p,
                        integration_line=[[fx_edge, fy_c, 0.0], [fx_edge, fy_c, sub_h_p]],
                        impedance=z0_planar,
                        name=port_name,
                    )
                else:
                    hfss.oboundary.AssignLumpedPort([
                        "NAME:" + port_name, "Objects:=", [sh_p], "RenormalizeAllTerminals:=", True,
                        "DoDeembed:=", False,
                        [
                            "NAME:Modes",
                            [
                                "NAME:Mode1", "ModeNum:=", 1, "UseIntLine:=", True,
                                ["NAME:IntLine", "Start:=", [f"{{fx_edge:.4f}}mm", f"{{fy_c:.4f}}mm", "0mm"], "End:=", [f"{{fx_edge:.4f}}mm", f"{{fy_c:.4f}}mm", f"{{sub_h_p:.4f}}mm"]],
                                "AlignmentGroup:=", 0, "CharImp:=", "Zpi",
                            ],
                        ],
                        "ShowReporterFilter:=", False, "ReporterFilter:=", [True],
                        "Impedance:=", f"{{z0_planar:g}}ohm",
                    ])
                created_waveports.append((port_name, 0.0))
    elif all_bbs:
        gmin = [min(bb[i] for bb in all_bbs) for i in range(3)]
        gmax = [max(bb[i + 3] for bb in all_bbs) for i in range(3)]
        for p_idx in (1, 2, 3):
            prefs = (f"port{{p_idx}}", f"port_{{p_idx}}")
            diel_objs = [
                o for o in all_objs
                if any(pr in o.lower() for pr in prefs)
                and any(k in o.lower() for k in ("diel", "teflon", "ptfe", "glass", "bead", "insulator"))
                and "sleeve" not in o.lower()
                and "pin" not in o.lower()
            ]
            barrel_objs = [
                o for o in all_objs
                if any(pr in o.lower() for pr in prefs) and ("barrel" in o.lower() or "sma" in o.lower())
            ]
            ref_objs = diel_objs or barrel_objs
            outer_objs = barrel_objs or ref_objs
            if not ref_objs or not outer_objs:
                continue
            r_bbs = [hfss.modeler[o].bounding_box for o in ref_objs]
            o_bbs = [hfss.modeler[o].bounding_box for o in outer_objs]
            tmin = [min(bb[i] for bb in r_bbs) for i in range(3)]
            tmax = [max(bb[i + 3] for bb in r_bbs) for i in range(3)]
            omin = [min(bb[i] for bb in o_bbs) for i in range(3)]
            omax = [max(bb[i + 3] for bb in o_bbs) for i in range(3)]
            tcenter = [0.5 * (tmin[i] + tmax[i]) for i in range(3)]
            bspan = [omax[i] - omin[i] for i in range(3)]
            bmid = [0.5 * (omin[i] + omax[i]) for i in range(3)]
            gmid = [0.5 * (gmin[i] + gmax[i]) for i in range(3)]
            # Determine true coax cylinder axis from circular transverse spans (robust for recessed stepped diplexer ports!)
            ax_scores = []
            for a_i in (0, 1, 2):
                tr_a = [k for k in (0, 1, 2) if k != a_i]
                circ_err = abs(bspan[tr_a[0]] - bspan[tr_a[1]])
                face_dist = min(abs(omin[a_i] - gmin[a_i]), abs(omax[a_i] - gmax[a_i]))
                ax_scores.append((round(circ_err, 3), face_dist, a_i))
            _, _, ax_i = min(ax_scores)
            axis_ch = ("X", "Y", "Z")[ax_i]
            if abs(bmid[ax_i] - tcenter[ax_i]) > 0.05:
                sgn = 1.0 if bmid[ax_i] > tcenter[ax_i] else -1.0
            else:
                sgn = 1.0 if bmid[ax_i] >= gmid[ax_i] else -1.0
            outer_c = omax[ax_i] if sgn > 0 else omin[ax_i]
            diel_outer_c = tmax[ax_i] if sgn > 0 else tmin[ax_i]
            diel_inner_c = tmin[ax_i] if sgn > 0 else tmax[ax_i]
            trans = [i for i in range(3) if i != ax_i]
            diel_rad = max(0.5, 0.25 * ((tmax[trans[0]] - tmin[trans[0]]) + (tmax[trans[1]] - tmin[trans[1]])))
            barrel_rad = max(diel_rad + 0.35, 0.25 * ((omax[trans[0]] - omin[trans[0]]) + (omax[trans[1]] - omin[trans[1]])))
            ext_len = max(0.0, (outer_c - diel_outer_c) * sgn)
            deembed_mm = max(0.0, (outer_c - diel_inner_c) * sgn) if diel_objs else max(0.0, DEEMBED_DIST_MM + ext_len)
            if deembed_mm <= 1e-3:
                deembed_mm = max(0.0, DEEMBED_DIST_MM)

            pin_objs = [o for o in all_objs if any(pr in o.lower() for pr in prefs) and "pin" in o.lower()]
            sma_shell_objs = [
                o for o in all_objs
                if any(pr in o.lower() for pr in prefs) and any(k in o.lower() for k in ("barrel", "flange", "nut", "sma"))
            ]
            # Carve dielectric bore cleanly out of SMA shell (covers both full-length PTFE & glass bead)
            if diel_objs and pin_objs:
                hfss.modeler.subtract(diel_objs, pin_objs, keep_originals=True)
            if sma_shell_objs and diel_objs:
                hfss.modeler.subtract(sma_shell_objs, diel_objs, keep_originals=True)

            # Extend dielectric to outer SMA face if glass bead stops at outer housing wall
            if ext_len > 0.05:
                ext_orig = list(tcenter)
                ext_orig[ax_i] = diel_outer_c if sgn > 0 else outer_c
                ext_name = f"Port{{p_idx}}_Coax_Ext"
                hfss.modeler.create_cylinder(
                    orientation=axis_ch,
                    origin=ext_orig,
                    radius=diel_rad,
                    height=ext_len,
                    name=ext_name,
                    material="Teflon (tm)",
                )
                if pin_objs:
                    hfss.modeler.subtract(ext_name, pin_objs, keep_originals=True)
                if sma_shell_objs:
                    hfss.modeler.subtract(sma_shell_objs, [ext_name], keep_originals=True)

            # WavePort sheet spans the exact coaxial dielectric bore (r = diel_rad), meeting the carved
            # inner conductor wall of the SMA barrel cleanly on its perimeter and backed by a PEC cap.
            sheet_pos = list(tcenter)
            sheet_pos[ax_i] = outer_c
            sheet_name = f"Port{{p_idx}}_WavePort_Sheet"
            hfss.modeler.create_circle(
                orientation=axis_ch,
                origin=sheet_pos,
                radius=diel_rad,
                name=sheet_name,
                is_covered=True,
            )
            cap_orig = list(tcenter)
            cap_orig[ax_i] = outer_c if sgn > 0 else (outer_c - 1.5)
            hfss.modeler.create_cylinder(
                orientation=axis_ch,
                origin=cap_orig,
                radius=barrel_rad + 0.4,
                height=1.5,
                name=f"Port{{p_idx}}_PEC_Cap",
                material="pec",
            )
            port_name = f"Port{{p_idx}}"
            deembed_val = deembed_mm if WAVEPORT_DEEMBED else 0.0
            if hasattr(hfss, "wave_port"):
                hfss.wave_port(
                    assignment=sheet_name,
                    name=port_name,
                    deembed=deembed_val,
                )
            else:
                wp_args = [
                    "NAME:" + port_name,
                    "Objects:=", [sheet_name],
                    "NumModes:=", 1,
                    "RenormalizeAllTerminals:=", True,
                    "UseLineModeAlignment:=", False,
                    "DoDeembed:=", bool(WAVEPORT_DEEMBED and deembed_val > 0.0),
                ]
                if WAVEPORT_DEEMBED and deembed_val > 0.0:
                    wp_args.extend(["DeembedDist:=", f"{{deembed_val:.4f}}mm"])
                wp_args.extend([
                    ["NAME:Modes", ["NAME:Mode1", "ModeNum:=", 1, "UseIntLine:=", False, "CharImp:=", "Zpi"]],
                    "ShowReporterFilter:=", False,
                    "ReporterFilter:=", [True],
                    "UseAnalyticAlignment:=", False,
                ])
                hfss.oboundary.AssignWavePort(wp_args)
            created_waveports.append((port_name, round(deembed_val, 4)))

# 5. Create surrounding vacuum region & clean Boolean subtraction (zero overlap!)
is_planar_siw = (
    FILTER_KIND == "siw_cavity"
    or FILTER_KIND.startswith("microstrip_")
    or (FILTER_KIND == "bandstop_notch" and (str(DESIGN.get("style") or DESIGN.get("implementation_style") or "") == "microstrip_stub" or any("bs_ms_through_line" in o.lower() for o in hfss.modeler.object_names)))
)
if is_planar_siw:
    cur_objs = list(hfss.modeler.object_names)
    sub_objs_5 = [o for o in cur_objs if "substrate" in o.lower()]
    via_probe_objs_5 = [
        o for o in cur_objs
        if any(k in o.lower() for k in ("ground_via", "siw_via_fence", "coax_probe", "cpwg_stitch_via"))
    ]
    if sub_objs_5 and via_probe_objs_5:
        hfss.modeler.subtract(sub_objs_5, via_probe_objs_5, keep_originals=True)
    if air_slot_objs:
        live_slots = [o for o in air_slot_objs if o in hfss.modeler.object_names]
        if live_slots:
            copper_top_5 = [
                o for o in hfss.modeler.object_names
                if "siw_cavity_top" in o.lower()
            ]
            if copper_top_5:
                hfss.modeler.subtract(copper_top_5, live_slots, keep_originals=True)
            hfss.modeler.delete(live_slots)
    shield_enabled_5 = bool(DESIGN.get("shield_enabled", False)) or any(
        "shield_" in o.lower() for o in hfss.modeler.object_names
    )
    sub_bbs_5 = [hfss.modeler[o].bounding_box for o in sub_objs_5 if o in hfss.modeler.object_names]
    ref_bbs_5 = sub_bbs_5 or [hfss.modeler[o].bounding_box for o in hfss.modeler.object_names]
    if ref_bbs_5:
        sx0_5 = min(bb[0] for bb in ref_bbs_5)
        sy0_5 = min(bb[1] for bb in ref_bbs_5)
        sz0_5 = min(bb[2] for bb in ref_bbs_5)
        sx1_5 = max(bb[3] for bb in ref_bbs_5)
        sy1_5 = max(bb[4] for bb in ref_bbs_5)
        sz1_5 = max(bb[5] for bb in ref_bbs_5)
        sub_h_5 = max(0.05, sz1_5 - sz0_5) if sub_bbs_5 else float(DESIGN.get("substrate_height_mm") or 0.508)
        air_box_name = "AirRegion"
        solid_tools_5 = [
            o for o in hfss.modeler.object_names
            if not any(sk in o.lower() for sk in ("_sheet", "_pec_cap", "siw_cross_slot", "air_slot"))
        ]
        if not shield_enabled_5:
            lambda_0_5 = 299.792458 / max({f0_ghz:.4f}, 0.1)
            pad_z_5 = max(5.0 * sub_h_5, min(lambda_0_5 / 4.0, 20.0))
            pad_lat_5 = max(2.0 * sub_h_5, min(lambda_0_5 / 8.0, 15.0))
            ax0_5 = sx0_5 if ("-x" in ported_x_sides) else (sx0_5 - pad_lat_5)
            ax1_5 = sx1_5 if ("+x" in ported_x_sides) else (sx1_5 + pad_lat_5)
            ay0_5 = sy0_5 - pad_lat_5
            ay1_5 = sy1_5 + pad_lat_5
            az0_5 = 0.0
            hfss.modeler.create_box(
                origin=[ax0_5, ay0_5, az0_5],
                sizes=[ax1_5 - ax0_5, ay1_5 - ay0_5, (sub_h_5 + pad_z_5) - az0_5],
                name=air_box_name,
                material="vacuum",
            )
            if solid_tools_5:
                hfss.modeler.subtract([air_box_name], solid_tools_5, keep_originals=True)
            # Assign Radiation BC ONLY to exterior non-ground/non-port faces of AirRegion
            # (never onto internal Substrate/Copper/LumpedPort interfaces!)
            az1_5 = sub_h_5 + pad_z_5
            rad_face_ids_5 = []
            try:
                air_obj_5 = hfss.modeler[air_box_name]
                for f_obj_5 in getattr(air_obj_5, "faces", []):
                    fc_5 = getattr(f_obj_5, "center", None)
                    if not fc_5 or len(fc_5) < 3:
                        continue
                    fx_5, fy_5, fz_5 = float(fc_5[0]), float(fc_5[1]), float(fc_5[2])
                    if abs(fz_5 - az0_5) <= 1e-3:
                        continue  # Ground plane bottom
                    on_neg_x = abs(fx_5 - ax0_5) <= 1e-3
                    on_pos_x = abs(fx_5 - ax1_5) <= 1e-3
                    on_neg_y = abs(fy_5 - ay0_5) <= 1e-3
                    on_pos_y = abs(fy_5 - ay1_5) <= 1e-3
                    on_top_z = abs(fz_5 - az1_5) <= 1e-3
                    if on_neg_x and "-x" in ported_x_sides and fz_5 <= sub_h_5 + 0.05:
                        continue
                    if on_pos_x and "+x" in ported_x_sides and fz_5 <= sub_h_5 + 0.05:
                        continue
                    if on_neg_x or on_pos_x or on_neg_y or on_pos_y or on_top_z:
                        rad_face_ids_5.append(f_obj_5.id)
            except Exception:
                rad_face_ids_5 = []
            if rad_face_ids_5:
                hfss.assign_radiation_boundary_to_faces(rad_face_ids_5, boundary_name="Rad_OpenAir")
            else:
                hfss.assign_radiation_boundary_to_objects([air_box_name])
        else:
            shield_air_h_5 = max(1.0, float(DESIGN.get("shield_air_height_mm") or 6.0))
            hfss.modeler.create_box(
                origin=[sx0_5, sy0_5, sub_h_5],
                sizes=[sx1_5 - sx0_5, sy1_5 - sy0_5, shield_air_h_5],
                name=air_box_name,
                material="vacuum",
            )
            metal_tools_5 = [o for o in solid_tools_5 if o not in sub_objs_5]
            if metal_tools_5:
                hfss.modeler.subtract([air_box_name], metal_tools_5, keep_originals=True)
else:
    # Subtract any tuning screw/tuner solids from outer housing/barrel solids to prevent multi-material overlap
    tuner_objs_5 = [
        o for o in hfss.modeler.object_names
        if ("screw" in o.lower() or "tuner_" in o.lower()) and not o.lower().endswith("_seat")
    ]
    housing_barrel_5 = [
        o for o in hfss.modeler.object_names
        if o not in tuner_objs_5 and any(k in o.lower() for k in ("barrel", "wall", "lid", "housing", "floor"))
    ]
    if tuner_objs_5 and housing_barrel_5:
        try:
            hfss.modeler.subtract(housing_barrel_5, tuner_objs_5, keep_originals=True)
        except Exception:
            pass
    hfss.modeler.create_air_region(x_pos=10, y_pos=10, z_pos=10, x_neg=10, y_neg=10, z_neg=10, is_percentage=True)

# 6. Create HFSS Solution Setup & Frequency Sweep (PyAEDT 1.x API)
setup = hfss.create_setup(name="Setup1", Frequency="{f0_ghz:.4f}GHz", MaximumPasses=15, MaxDeltaS=0.02)
setup.update()

if "{solution}" == "DrivenModal":
    setup.create_linear_step_sweep(
        unit="GHz",
        start_frequency={f_start_ghz:.4f},
        stop_frequency={f_stop_ghz:.4f},
        step_size={max(0.002, bw_ghz / 40.0):.4f},
        name="Sweep1",
        sweep_type="Interpolating",
    )

print(f"[pyAEDT] 模型、材质(螺钉={{resolved_screw_mat}})、WavePort({{created_waveports}})与 Setup1 已就绪。")
if RUN_SIMULATION:
    hfss.analyze_setup("Setup1")
    if "{solution}" == "DrivenModal":
        hfss.export_touchstone("Setup1", "Sweep1", output_file=str(OUTPUT_S2P))
        print(f"[pyAEDT] S2P 已导出至: {{OUTPUT_S2P}}")
'''


def build_openems_palace_bundle(
    filter_kind: str,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    step_filename: str = "filter_model.step",
    *,
    bbox_min_mm: tuple[float, float, float] | None = None,
    bbox_max_mm: tuple[float, float, float] | None = None,
    port_specs: list[dict[str, Any]] | None = None,
    has_metal_stl: bool = True,
    has_dielectric_stl: bool = False,
    dielectric_er: float = 2.1,
    dielectric_groups: list[dict[str, Any]] | None = None,
    metal_step_filename: str | None = None,
    substrate_height_mm: float | None = None,
    copper_thickness_mm: float | None = None,
    z0_ohm: float = 50.0,
    shield_enabled: bool = False,
    shield_air_height_mm: float | None = None,
    board_x_bounds_mm: list[float] | tuple[float, float] | None = None,
    air_domain_boxes_mm: list[list[float]] | None = None,
    dual_mode: bool = False,
) -> dict[str, Any]:
    """Generate multi-domain Gmsh MSH2 mesh script, AWS Palace FEM JSON, and STL-backed openEMS FDTD driver."""
    z0_val = max(1.0, float(z0_ohm))
    safe_kind = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(filter_kind or "filter")) or "filter"
    safe_step = (
        "".join(ch if ch.isalnum() or ch in ("_", "-", ".") else "_" for ch in str(step_filename or "filter_model.step"))
        or "filter_model.step"
    )
    safe_metal_step = (
        "".join(
            ch if ch.isalnum() or ch in ("_", "-", ".") else "_"
            for ch in str(metal_step_filename or safe_step)
        )
        or safe_step
    )
    f0_ghz = center_freq_mhz / 1000.0
    bw_ghz = bandwidth_mhz / 1000.0
    is_planar_lpf = safe_kind in ("microstrip_stepped_lpf", "microstrip_radial_stub", "microstrip_spiral_lc")
    if is_planar_lpf:
        f_start_ghz = max(0.005, min(0.05 * f0_ghz, 0.5 * f0_ghz))
        f_stop_ghz = max(f_start_ghz + 0.05, 3.0 * f0_ghz)
    else:
        f_start_ghz = max(min(0.05, 0.5 * f0_ghz), f0_ghz - 2.0 * bw_ghz)
        f_stop_ghz = max(f_start_ghz + 0.01, f0_ghz + 2.0 * bw_ghz)

    bmin = tuple(float(v) for v in (bbox_min_mm or (-25.0, -15.0, 0.0)))
    bmax = tuple(float(v) for v in (bbox_max_mm or (25.0, 15.0, 30.0)))
    dx = max(2.0, bmax[0] - bmin[0])
    dy = max(2.0, bmax[1] - bmin[1])
    dz = max(2.0, bmax[2] - bmin[2])
    is_planar = (
        safe_kind == "siw_cavity"
        or safe_kind.startswith("microstrip_")
        or (
            safe_kind == "bandstop_notch"
            and bool(port_specs and str(port_specs[0].get("kind", "")).lower() == "microstrip")
        )
    )
    is_waveguide = safe_kind in ("waveguide_iris", "waveguide_circular") or bool(
        port_specs and str(port_specs[0].get("kind", "")).lower() in ("waveguide_rect", "waveguide_circ")
    )
    is_siw_coax_probe = is_planar and bool(
        port_specs
        and (
            str(port_specs[0].get("side", "")).lower() == "-z"
            or str(port_specs[0].get("kind", "")).lower() == "coax_probe"
        )
    )
    is_planar_edge = is_planar and not is_siw_coax_probe
    use_shield = bool(shield_enabled) and is_planar
    sub_h = float(substrate_height_mm) if substrate_height_mm is not None and substrate_height_mm > 0 else max(0.254, dz)

    # Normalize multi-material dielectric groups (preserving legacy has_dielectric_stl/dielectric_er callers)
    diel_list: list[dict[str, Any]] = []
    if dielectric_groups:
        for idx, dg in enumerate(dielectric_groups, start=1):
            d_key = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(dg.get("key") or f"diel_{idx}"))
            d_stl = "".join(ch if ch.isalnum() or ch in ("_", "-", ".") else "_" for ch in str(dg.get("stl_file") or f"dielectric_{d_key}.stl"))
            d_step = "".join(ch if ch.isalnum() or ch in ("_", "-", ".") else "_" for ch in str(dg.get("step_file") or f"dielectric_{d_key}.step"))
            diel_list.append(
                {
                    "key": d_key,
                    "attr_id": idx + 1,  # Attribute 1 is reserved for AirDomain
                    "stl_file": d_stl,
                    "step_file": d_step,
                    "er": max(1.0, float(dg.get("er", 2.1))),
                    "tan_d": max(0.0, float(dg.get("tan_d", 0.0))),
                    "priority": int(dg.get("priority", 50 + idx)),
                    "part_bboxes": [
                        [float(v) for v in bb]
                        for bb in (dg.get("part_bboxes") or [])
                        if isinstance(bb, (list, tuple)) and len(bb) == 6
                    ],
                }
            )
    elif has_dielectric_stl:
        diel_list.append(
            {
                "key": "dielectric",
                "attr_id": 2,
                "stl_file": "dielectric_parts.stl",
                "step_file": "dielectric_parts.step",
                "er": max(1.0, float(dielectric_er)),
                "tan_d": 0.0,
                "priority": 50,
                "part_bboxes": [[bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]]],
            }
        )

    # Air domain envelope:
    # - Planar/SIW open-air: flush with ground/probe-bottom & port X-edges; pad Y and +Z for Absorbing BC.
    # - Planar/SIW shielded: match exact shield_air_height_mm cavity ceiling & metallic PECWalls (no Absorbing BC).
    # - Coaxial/DR/Diplexer/Waveguide: tightly flush with housing/branch boxes so port planes sit strictly on exterior boundary!
    pad_y = 0.0 if (not is_planar or use_shield) else max(1.0, 0.08 * max(dx, dy))
    pad_z_top = (
        max(1.0, float(shield_air_height_mm))
        if (use_shield and shield_air_height_mm is not None and float(shield_air_height_mm) > 0.0)
        else (max(3.0, 5.0 * sub_h) if is_planar else 0.0)
    )
    air_x0 = bmin[0]
    air_y0 = bmin[1] - pad_y
    air_z0 = bmin[2] if (not is_planar or is_siw_coax_probe) else 0.0
    air_dx = dx
    air_dy = dy + 2.0 * pad_y
    air_dz = (sub_h + pad_z_top - air_z0) if is_planar else dz
    use_absorbing_bc = is_planar and (not use_shield)

    # Resolve real per-port geometry independently for every port (supporting heterogeneous multi-axis ports!)
    def_w = max(0.4, min(2.0, 0.12 * min(dy, dz)))
    resolved_ports: list[dict[str, Any]] = []
    wg_a_mm = max(2.0, dy)
    wg_b_mm = max(1.0, dz)

    if is_waveguide:
        p1_raw = port_specs[0] if (port_specs and len(port_specs) >= 2) else {}
        p2_raw = port_specs[1] if (port_specs and len(port_specs) >= 2) else {}
        wg_a_mm = max(0.5, float(p1_raw.get("width_mm", dy)))
        wg_b_mm = max(0.25, float(p1_raw.get("height_mm", dz)))
        if safe_kind == "waveguide_circular" or str(p1_raw.get("kind", "")).lower() == "waveguide_circ":
            # Exact TE11 circular waveguide cutoff: fc = 1.84118 * c / (2 * pi * R) = 1.84118 * c / (pi * D)
            fc10_ghz = (1.84118378 * 299.792458) / (math.pi * wg_a_mm)
        else:
            fc10_ghz = 299.792458 / (2.0 * wg_a_mm)
        f_start_ghz = max(f_start_ghz, round(1.03 * fc10_ghz, 4))
        f_stop_ghz = max(f_start_ghz + 0.05, f_stop_ghz)
        for p_idx, (ps, def_x, def_sgn) in enumerate(((p1_raw, bmin[0], -1.0), (p2_raw, bmax[0], 1.0)), start=1):
            c_raw = ps.get("center_mm")
            pc = (
                (float(c_raw[0]), float(c_raw[1]), float(c_raw[2]))
                if isinstance(c_raw, (list, tuple)) and len(c_raw) == 3
                else (def_x, 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2]))
            )
            ax_k = str(ps.get("axis", "x")).lower()
            sgn_k = float(ps.get("sign", def_sgn))
            e_dir_k = str(ps.get("e_dir", "z")).lower()
            resolved_ports.append(
                {
                    "index": p_idx,
                    "mode": "waveguide_rect",
                    "center": pc,
                    "axis": ax_k,
                    "sign": sgn_k,
                    "exc_dir": e_dir_k,
                    "width_mm": max(0.5, float(ps.get("width_mm", wg_a_mm))),
                    "height_mm": max(0.25, float(ps.get("height_mm", wg_b_mm))),
                }
            )
    elif is_planar_edge:
        ps_list = list(port_specs[:2]) if (port_specs and len(port_specs) >= 2) else [{}, {}]
        for p_idx, (ps, def_side, def_x) in enumerate(
            ((ps_list[0], "-x", bmin[0]), (ps_list[1], "+x", bmax[0])), start=1
        ):
            side_k = str(ps.get("side", def_side)).lower()
            px_k = float(ps["x_edge"]) if "x_edge" in ps else def_x
            py_k = float(ps["y_center"]) if "y_center" in ps else 0.5 * (bmin[1] + bmax[1])
            pw_k = max(0.15, float(ps.get("width_mm", def_w)))
            resolved_ports.append(
                {
                    "index": p_idx,
                    "mode": "planar_edge",
                    "side": side_k,
                    "center": (px_k, py_k, 0.5 * sub_h),
                    "axis": "x",
                    "sign": -1.0 if side_k == "-x" else 1.0,
                    "exc_dir": "z",
                    "width_mm": pw_k,
                }
            )
        ported_sides = {str(p["side"]).lower() for p in resolved_ports}
        neg_x_ports = [float(p["center"][0]) for p in resolved_ports if str(p["side"]).lower() == "-x"]
        pos_x_ports = [float(p["center"][0]) for p in resolved_ports if str(p["side"]).lower() == "+x"]
        if use_shield:
            bx0_lim = (
                float(board_x_bounds_mm[0])
                if (board_x_bounds_mm is not None and len(board_x_bounds_mm) == 2)
                else (min(neg_x_ports) if neg_x_ports else bmin[0])
            )
            bx1_lim = (
                float(board_x_bounds_mm[1])
                if (board_x_bounds_mm is not None and len(board_x_bounds_mm) == 2)
                else (max(pos_x_ports) if pos_x_ports else bmax[0])
            )
            air_x0 = bx0_lim if ("-x" in ported_sides) else min(bmin[0], *(p["center"][0] for p in resolved_ports))
            air_x1 = bx1_lim if ("+x" in ported_sides) else max(bmax[0], *(p["center"][0] for p in resolved_ports))
            air_dx = max(0.1, air_x1 - air_x0)
        else:
            air_x0 = min(bmin[0], *(p["center"][0] for p in resolved_ports))
            air_dx = max(bmax[0], *(p["center"][0] for p in resolved_ports)) - air_x0
    else:
        # Coaxial 3D ports (coaxial_cavity, dielectric_resonator, diplexer_manifold, or SIW coax_probe)
        raw_list = list(port_specs) if (port_specs and len(port_specs) >= 2) else [
            {"center_mm": [bmin[0], 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2])], "axis": "x", "sign": -1.0},
            {"center_mm": [bmax[0], 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2])], "axis": "x", "sign": 1.0},
        ]
        for p_idx, ps in enumerate(raw_list, start=1):
            c_raw = ps.get("center_mm")
            if isinstance(c_raw, (list, tuple)) and len(c_raw) == 3:
                pc = (float(c_raw[0]), float(c_raw[1]), float(c_raw[2]))
            else:
                def_x = bmin[0] if p_idx == 1 else bmax[0]
                pc = (def_x, 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2]))
            r_d = max(0.25, float(ps.get("diel_radius_mm", ps.get("radius_mm", max(0.4, def_w)))))
            r_p = max(0.06, min(0.75 * r_d, float(ps.get("pin_radius_mm", 0.30 * r_d))))
            ax_k = str(ps.get("axis", "z" if is_siw_coax_probe else "x")).lower()
            sgn_k = float(ps.get("sign", -1.0 if (p_idx == 1 or is_siw_coax_probe) else 1.0))
            ax_i_k = {"x": 0, "y": 1, "z": 2}.get(ax_k, 0)
            exc_i_k = 2 if ax_i_k in (0, 1) else 0
            resolved_ports.append(
                {
                    "index": p_idx,
                    "mode": "coax_probe" if is_siw_coax_probe else "coax",
                    "center": pc,
                    "axis": ax_k,
                    "sign": sgn_k,
                    "exc_dir": ("x", "y", "z")[exc_i_k],
                    "r_diel": r_d,
                    "r_pin": r_p,
                    "width_mm": r_d,
                }
            )
        if is_siw_coax_probe and resolved_ports:
            air_z0 = min(air_z0, *(p["center"][2] for p in resolved_ports))
            air_dz = (sub_h + pad_z_top) - air_z0

    num_ports = len(resolved_ports)
    pec_attr_id = num_ports + 1
    abs_attr_id = pec_attr_id + 1

    # Build multi-domain Gmsh OpenCASCADE script that preserves EVERY dielectric material volume
    # while carving ONLY conductors (metal_parts.step) out as PEC!
    planar_port_geo_lines: list[str] = []
    if is_planar_edge:
        # Explicit planar microstrip/SIW lumped port sheets embedded conformally into boundary walls
        for rp in resolved_ports:
            idx_pp = int(rp["index"])
            pc_x, pc_y, _ = rp["center"]
            pw = float(rp["width_mm"])
            ya, yb = pc_y - 0.5 * pw, pc_y + 0.5 * pw
            planar_port_geo_lines.extend(
                [
                    f"pp{idx_pp}_1 = newp; Point(pp{idx_pp}_1) = {{{pc_x:.4f}, {ya:.4f}, 0.0}};",
                    f"pp{idx_pp}_2 = newp; Point(pp{idx_pp}_2) = {{{pc_x:.4f}, {yb:.4f}, 0.0}};",
                    f"pp{idx_pp}_3 = newp; Point(pp{idx_pp}_3) = {{{pc_x:.4f}, {yb:.4f}, {sub_h:.4f}}};",
                    f"pp{idx_pp}_4 = newp; Point(pp{idx_pp}_4) = {{{pc_x:.4f}, {ya:.4f}, {sub_h:.4f}}};",
                    f"pl{idx_pp}_1 = newl; Line(pl{idx_pp}_1) = {{pp{idx_pp}_1, pp{idx_pp}_2}};",
                    f"pl{idx_pp}_2 = newl; Line(pl{idx_pp}_2) = {{pp{idx_pp}_2, pp{idx_pp}_3}};",
                    f"pl{idx_pp}_3 = newl; Line(pl{idx_pp}_3) = {{pp{idx_pp}_3, pp{idx_pp}_4}};",
                    f"pl{idx_pp}_4 = newl; Line(pl{idx_pp}_4) = {{pp{idx_pp}_4, pp{idx_pp}_1}};",
                    f"pcl{idx_pp} = newcl; Curve Loop(pcl{idx_pp}) = {{pl{idx_pp}_1, pl{idx_pp}_2, pl{idx_pp}_3, pl{idx_pp}_4}};",
                    f"p{idx_pp}_rect = news; Plane Surface(p{idx_pp}_rect) = {{pcl{idx_pp}}};",
                ]
            )

    # Support multi-box union air domain (e.g., non-convex T-junction diplexer) so every port sits on exterior boundary!
    valid_domain_boxes = [
        [float(v) for v in bb]
        for bb in (air_domain_boxes_mm or [])
        if isinstance(bb, (list, tuple)) and len(bb) == 6
    ]
    if len(valid_domain_boxes) >= 2:
        air_box_init_lines: list[str] = []
        box_vars: list[str] = []
        for b_i, bb in enumerate(valid_domain_boxes):
            bv = f"air_box_{b_i}"
            box_vars.append(bv)
            air_box_init_lines.append(f"{bv} = newv;")
            air_box_init_lines.append(
                f"Box({bv}) = {{{bb[0]:.4f}, {bb[1]:.4f}, {bb[2]:.4f}, "
                f"{max(0.1, bb[3] - bb[0]):.4f}, {max(0.1, bb[4] - bb[1]):.4f}, {max(0.1, bb[5] - bb[2]):.4f}}};"
            )
        rest_boxes = ", ".join(box_vars[1:])
        air_box_init_lines.append(
            f"air_box_vols() = BooleanUnion{{ Volume{{{box_vars[0]}}}; Delete; }}{{ Volume{{{rest_boxes}}}; Delete; }};"
        )
        air_box_geo_decl = "\n".join(air_box_init_lines)
        air_box_ref = "air_box_vols()"
    elif safe_kind == "waveguide_circular":
        # Cylindrical air domain strictly inside the circular waveguide barrel wall (never square-box corner spill!)
        air_r_cyl = max(0.5, 0.5 * min(air_dy, air_dz))
        air_cy_cyl = air_y0 + 0.5 * air_dy
        air_cz_cyl = air_z0 + 0.5 * air_dz
        air_box_geo_decl = (
            "air_box = newv;\n"
            f"Cylinder(air_box) = {{{air_x0:.4f}, {air_cy_cyl:.4f}, {air_cz_cyl:.4f}, {air_dx:.4f}, 0.0, 0.0, {air_r_cyl:.4f}}};"
        )
        air_box_ref = "air_box"
    else:
        air_box_geo_decl = (
            "air_box = newv;\n"
            f"Box(air_box) = {{{air_x0:.4f}, {air_y0:.4f}, {air_z0:.4f}, {air_dx:.4f}, {air_dy:.4f}, {air_dz:.4f}}};"
        )
        air_box_ref = "air_box"

    # Sort dielectric groups by ascending total bounding-box volume so nested inner dielectrics are claimed
    # before outer enclosing dielectrics (preventing Volume In BoundingBox from swallowing inner domains!).
    def _diel_group_vol(dg_item: dict[str, Any]) -> float:
        bbs = dg_item.get("part_bboxes") or [[bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]]]
        return sum(
            max(1e-6, (bb[3] - bb[0]) * (bb[4] - bb[1]) * (bb[5] - bb[2]))
            for bb in bbs
        )

    diel_import_lines: list[str] = []
    diel_post_frag_lines: list[str] = []
    if diel_list:
        diel_import_lines.append("all_diel_vols() = {};")
        diel_post_frag_lines.append("diel_claimed() = {};")
        for dg in diel_list:
            k = dg["key"]
            diel_import_lines.append(f'raw_diel_{k}() = ShapeFromFile("{dg["step_file"]}");')
            diel_import_lines.append(
                f"diel_{k}() = BooleanDifference{{ Volume{{raw_diel_{k}()}}; Delete; }}{{ Volume{{metal_vols()}}; }};"
            )
            diel_import_lines.append(f"all_diel_vols() += {{diel_{k}()}};")

        for dg in sorted(diel_list, key=_diel_group_vol):
            k = dg["key"]
            # Re-identify live post-BooleanFragments dielectric volumes via per-part bounding boxes
            # (never referencing deleted pre-fragment IDs!) and exclude already-claimed nested volumes.
            diel_post_frag_lines.append(f"post_diel_{k}() = {{}};")
            part_bbs = dg["part_bboxes"] or [[bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]]]
            for x0b, y0b, z0b, x1b, y1b, z1b in part_bbs:
                diel_post_frag_lines.append(
                    f"post_diel_{k}() += Volume In BoundingBox{{"
                    f"{x0b - 0.05:.4f}, {y0b - 0.05:.4f}, {z0b - 0.05:.4f}, "
                    f"{x1b + 0.05:.4f}, {y1b + 0.05:.4f}, {z1b + 0.05:.4f}}};"
                )
            diel_post_frag_lines.append(
                f"If (#diel_claimed() > 0)\n"
                f"  post_diel_{k}() -= {{diel_claimed()}};\n"
                f"EndIf\n"
                f"If (#post_diel_{k}() > 0)\n"
                f'  Physical Volume("Diel_{k}", {dg["attr_id"]}) = {{post_diel_{k}()}};\n'
                f"  diel_claimed() += {{post_diel_{k}()}};\n"
                f"  air_rem() -= {{post_diel_{k}()}};\n"
                f"EndIf"
            )

        frag_rhs = (
            "Volume{all_diel_vols()}; Surface{p1_rect, p2_rect}; Delete;"
            if is_planar_edge
            else "Volume{all_diel_vols()}; Delete;"
        )
        gmsh_domain_ops = "\n".join(
            [
                *planar_port_geo_lines,
                *diel_import_lines,
                f"air_fluid() = BooleanDifference{{ Volume{{{air_box_ref}}}; Delete; }}{{ Volume{{metal_vols()}}; Volume{{all_diel_vols()}}; }};",
                "Delete{ Volume{metal_vols()}; }",
                "// Conformal interface mesh between air, dielectric volumes, and explicit port sheets",
                f"frag_all() = BooleanFragments{{ Volume{{air_fluid()}}; Delete; }}{{ {frag_rhs} }};",
                "frag_vols() = Volume{:};",
                "air_rem() = frag_vols();",
                *diel_post_frag_lines,
                "If (#air_rem() > 0)",
                '  Physical Volume("AirDomain", 1) = {air_rem()};',
                "EndIf",
                "// Abs(CombinedBoundary) selects ONLY exterior PEC/absorbing/port walls (excluding internal air-dielectric interfaces) with unsigned tags!",
                "all_s() = Abs(CombinedBoundary{ Volume{frag_vols()}; });",
            ]
        )
    else:
        gmsh_domain_ops = "\n".join(
            [
                *planar_port_geo_lines,
                f"fluid_vols() = BooleanDifference{{ Volume{{{air_box_ref}}}; Delete; }}{{ Volume{{metal_vols()}}; Delete; }};",
                *(
                    [
                        "frag_all() = BooleanFragments{ Volume{fluid_vols()}; Delete; }{ Surface{p1_rect, p2_rect}; Delete; };",
                        "fluid_vols() = Volume{:};",
                    ]
                    if is_planar_edge
                    else []
                ),
                'Physical Volume("AirDomain", 1) = {fluid_vols()};',
                "all_s() = Abs(CombinedBoundary{ Volume{fluid_vols()}; });",
            ]
        )

    # Per-port Gmsh BoundingBox surface selectors
    port_sel_geo = ""
    port_phys_geo = ""
    port_pec_sub_geo = ""
    port_abs_sub_geo = ""
    for rp in resolved_ports:
        p_idx = int(rp["index"])
        pc = rp["center"]
        if rp["mode"] == "planar_edge":
            pw = float(rp["width_mm"])
            p_bb = (
                pc[0] - 0.10, pc[1] - 0.55 * pw, -0.05,
                pc[0] + 0.10, pc[1] + 0.55 * pw, sub_h + 0.05,
            )
        elif rp["mode"] == "waveguide_rect":
            ax_k = rp["axis"]
            w_ap = float(rp["width_mm"])
            h_ap = float(rp["height_mm"])
            if ax_k == "x":
                p_bb = (
                    pc[0] - 0.12, pc[1] - 0.5 * w_ap - 0.05, pc[2] - 0.5 * h_ap - 0.05,
                    pc[0] + 0.12, pc[1] + 0.5 * w_ap + 0.05, pc[2] + 0.5 * h_ap + 0.05,
                )
            elif ax_k == "y":
                p_bb = (
                    pc[0] - 0.5 * w_ap - 0.05, pc[1] - 0.12, pc[2] - 0.5 * h_ap - 0.05,
                    pc[0] + 0.5 * w_ap + 0.05, pc[1] + 0.12, pc[2] + 0.5 * h_ap + 0.05,
                )
            else:
                p_bb = (
                    pc[0] - 0.5 * w_ap - 0.05, pc[1] - 0.5 * h_ap - 0.05, pc[2] - 0.12,
                    pc[0] + 0.5 * w_ap + 0.05, pc[1] + 0.5 * h_ap + 0.05, pc[2] + 0.12,
                )
        else:
            ax_k = rp["axis"]
            tol_p = max(0.35, 1.15 * float(rp["r_diel"]))
            p_bb = (
                pc[0] - (0.12 if ax_k == "x" else tol_p),
                pc[1] - (0.12 if ax_k == "y" else tol_p),
                pc[2] - (0.12 if ax_k == "z" else tol_p),
                pc[0] + (0.12 if ax_k == "x" else tol_p),
                pc[1] + (0.12 if ax_k == "y" else tol_p),
                pc[2] + (0.12 if ax_k == "z" else tol_p),
            )
        port_sel_geo += (
            f"p{p_idx}_s() = Surface In BoundingBox{{\n"
            f"  {p_bb[0]:.4f}, {p_bb[1]:.4f}, {p_bb[2]:.4f},\n"
            f"  {p_bb[3]:.4f}, {p_bb[4]:.4f}, {p_bb[5]:.4f}\n"
            f"}};\n"
        )
        port_phys_geo += (
            f"If (#p{p_idx}_s() > 0)\n"
            f'  Physical Surface("Port{p_idx}", {p_idx}) = {{p{p_idx}_s()}};\n'
            f"ElseIf (#all_s() >= {p_idx})\n"
            f'  Physical Surface("Port{p_idx}", {p_idx}) = {{all_s({p_idx - 1})}};\n'
            f"EndIf\n"
        )
        port_pec_sub_geo += (
            f"If (#p{p_idx}_s() > 0)\n"
            f"  pec_s() -= {{p{p_idx}_s()}};\n"
            f"EndIf\n"
        )
        port_abs_sub_geo += (
            f"If (#p{p_idx}_s() > 0)\n"
            f"  abs_s() -= {{p{p_idx}_s()}};\n"
            f"EndIf\n"
        )

    if use_absorbing_bc:
        air_x1, air_y1, air_z1 = air_x0 + air_dx, air_y0 + air_dy, air_z0 + air_dz
        planar_absorbing_geo = f"""// Open-air outer faces (top + 4 sides, excluding ports) assigned 2nd-order Absorbing BC (Attr {abs_attr_id})
abs_s() = {{}};
abs_s() += Surface In BoundingBox{{{air_x0 - 0.05:.4f}, {air_y0 - 0.05:.4f}, {air_z1 - 0.05:.4f}, {air_x1 + 0.05:.4f}, {air_y1 + 0.05:.4f}, {air_z1 + 0.05:.4f}}};
abs_s() += Surface In BoundingBox{{{air_x0 - 0.05:.4f}, {air_y0 - 0.05:.4f}, {air_z0 - 0.05:.4f}, {air_x1 + 0.05:.4f}, {air_y0 + 0.05:.4f}, {air_z1 + 0.05:.4f}}};
abs_s() += Surface In BoundingBox{{{air_x0 - 0.05:.4f}, {air_y1 - 0.05:.4f}, {air_z0 - 0.05:.4f}, {air_x1 + 0.05:.4f}, {air_y1 + 0.05:.4f}, {air_z1 + 0.05:.4f}}};
abs_s() += Surface In BoundingBox{{{air_x0 - 0.05:.4f}, {air_y0 - 0.05:.4f}, {air_z0 - 0.05:.4f}, {air_x0 + 0.05:.4f}, {air_y1 + 0.05:.4f}, {air_z1 + 0.05:.4f}}};
abs_s() += Surface In BoundingBox{{{air_x1 - 0.05:.4f}, {air_y0 - 0.05:.4f}, {air_z0 - 0.05:.4f}, {air_x1 + 0.05:.4f}, {air_y1 + 0.05:.4f}, {air_z1 + 0.05:.4f}}};
{port_abs_sub_geo}If (#abs_s() > 0)
  Physical Surface("AbsorbingWalls", {abs_attr_id}) = {{abs_s()}};
  pec_s() -= {{abs_s()}};
EndIf
"""
    else:
        planar_absorbing_geo = ""

    gmsh_geo = f"""// Auto-generated Multi-Domain Gmsh script for {safe_kind} (MSH v2.2 for AWS Palace)
SetFactory("OpenCASCADE");
metal_vols() = ShapeFromFile("{safe_metal_step}");
{air_box_geo_decl}
// Carve ONLY metallic conductors as PEC while preserving all dielectric volumes as separate material domains!
{gmsh_domain_ops}
{port_sel_geo}{port_phys_geo}pec_s() = all_s();
{port_pec_sub_geo}{planar_absorbing_geo}If (#pec_s() > 0)
  Physical Surface("PECWalls", {pec_attr_id}) = {{pec_s()}};
EndIf
Mesh.MshFileVersion = 2.2;
Mesh.CharacteristicLengthMin = {max(0.15, min(0.5, 0.04 * min(dx, dy, dz))):.4f};
Mesh.CharacteristicLengthMax = {max(0.8, min(3.0, 0.12 * max(dx, dy, dz))):.4f};
Mesh.Algorithm3D = 1; // Delaunay
Mesh 3;
Save "filter_mesh.msh";
"""

    palace_materials: list[dict[str, Any]] = [
        {"Attributes": [1], "Permittivity": 1.0, "Permeability": 1.0}
    ]
    for dg in diel_list:
        mat_entry: dict[str, Any] = {
            "Attributes": [dg["attr_id"]],
            "Permittivity": round(float(dg["er"]), 4),
            "Permeability": 1.0,
        }
        if float(dg["tan_d"]) > 0.0:
            mat_entry["LossTan"] = round(float(dg["tan_d"]), 6)
        palace_materials.append(mat_entry)

    # AWS Palace boundaries:
    # - Waveguide: modal WavePort (Mode 1 = TE10)
    # - Planar edge microstrip/SIW: LumpedPort Direction "+Z"
    # - Coaxial (cavity/DR/diplexer/SIW coax_probe): LumpedPort Direction "+R"
    palace_boundaries: dict[str, Any] = {
        "PEC": {"Attributes": [pec_attr_id]},
    }
    if use_absorbing_bc:
        palace_boundaries["Absorbing"] = {"Attributes": [abs_attr_id], "Order": 2}
    if is_waveguide:
        if safe_kind == "waveguide_circular" and bool(dual_mode):
            # Dual-mode circular waveguide: excite both orthogonal degenerate TE11 modes (Mode 1 & Mode 2)
            wp_entries: list[dict[str, Any]] = []
            wp_idx = 1
            for p_i in range(1, num_ports + 1):
                for mode_num in (1, 2):
                    wp_entries.append(
                        {"Index": wp_idx, "Attributes": [p_i], "Mode": mode_num, "Excitation": wp_idx}
                    )
                    wp_idx += 1
            palace_boundaries["WavePort"] = wp_entries
        else:
            palace_boundaries["WavePort"] = [
                {"Index": p_i, "Attributes": [p_i], "Mode": 1, "Excitation": p_i}
                for p_i in range(1, num_ports + 1)
            ]
    else:
        palace_port_dir = "+Z" if is_planar_edge else "+R"
        palace_boundaries["LumpedPort"] = [
            {"Index": p_i, "Attributes": [p_i], "R": round(z0_val, 4), "Direction": palace_port_dir, "Excitation": p_i}
            for p_i in range(1, num_ports + 1)
        ]
    palace_cfg = json.dumps(
        {
            "Problem": {
                "Type": "Driven",
                "Verbose": 2,
                "Output": "postpro",
            },
            "Model": {
                "Mesh": "filter_mesh.msh",
                "L0": 1e-3,
            },
            "Domains": {
                "Materials": palace_materials,
            },
            "Boundaries": palace_boundaries,
            "Solver": {
                "Order": 2,
                "Driven": {
                    "MinFreq": round(f_start_ghz, 4),
                    "MaxFreq": round(f_stop_ghz, 4),
                    "FreqStep": round(max(0.0005, bw_ghz / 20.0), 5),
                    "AdaptiveTol": 1e-3,
                },
            },
        },
        indent=2,
    )

    # openEMS port geometry & critical Yee mesh snap lines (per-port independent axis & excitation direction!)
    snap_x: list[float] = [round(bmin[0], 5), round(bmax[0], 5)]
    snap_y: list[float] = [round(bmin[1], 5), round(bmax[1], 5)]
    snap_z: list[float] = [round(bmin[2], 5), round(bmax[2], 5)]
    priority_snap_x: list[float] = []
    priority_snap_y: list[float] = []
    priority_snap_z: list[float] = []
    port_priority = 90
    all_openems_ports: list[dict[str, Any]] = []

    if is_planar_edge:
        priority_snap_z.extend([0.0, round(0.5 * sub_h, 5), round(sub_h, 5)])
        snap_z.extend(priority_snap_z)
        for rp in resolved_ports:
            pc = rp["center"]
            pw = float(rp["width_mm"])
            side_k = rp["side"]
            px0 = pc[0] if side_k == "-x" else (pc[0] - max(0.2, 0.4 * pw))
            px1 = (pc[0] + max(0.2, 0.4 * pw)) if side_k == "-x" else pc[0]
            p_lo = [round(px0, 4), round(pc[1] - 0.5 * pw, 4), 0.0]
            p_hi = [round(px1, 4), round(pc[1] + 0.5 * pw, 4), round(sub_h, 4)]
            all_openems_ports.append(
                {
                    "index": int(rp["index"]),
                    "mode": "lumped",
                    "p_lo": p_lo,
                    "p_hi": p_hi,
                    "exc_dir": "z",
                    "z0_ohm": z0_val,
                }
            )
            priority_snap_x.extend([round(px0, 5), round(px1, 5)])
            priority_snap_y.extend([round(pc[1] - 0.5 * pw, 5), round(pc[1] + 0.5 * pw, 5)])
            snap_x.extend([round(px0, 5), round(px1, 5)])
            snap_y.extend([round(pc[1] - 0.5 * pw, 5), round(pc[1], 5), round(pc[1] + 0.5 * pw, 5)])
    elif is_waveguide:
        if safe_kind == "waveguide_circular":
            fc10_hz = (1.84118378 * 299_792_458.0) / (math.pi * wg_a_mm * 1e-3)
        else:
            fc10_hz = 299_792_458.0 / (2.0 * wg_a_mm * 1e-3)
        f0_hz_wg = max(float(center_freq_mhz) * 1e6, 1.05 * fc10_hz)
        z_te10 = 376.730313668 / math.sqrt(max(0.05, 1.0 - (fc10_hz / f0_hz_wg) ** 2))
        for rp in resolved_ports:
            pc = rp["center"]
            ax_k = str(rp["axis"]).lower()
            ax_i_k = {"x": 0, "y": 1, "z": 2}.get(ax_k, 0)
            sgn_k = float(rp["sign"])
            w_ap = float(rp["width_mm"])
            h_ap = float(rp["height_mm"])
            # Preserve inward propagation direction for openEMS AddRectWaveGuidePort:
            # Port 1 (sgn_k < 0 at -X): start[ax] < stop[ax] (+X inward into filter)
            # Port 2 (sgn_k > 0 at +X): start[ax] > stop[ax] (-X inward into filter — NEVER min/max sort!)
            a0 = pc[ax_i_k]
            a1 = pc[ax_i_k] - (0.25 if sgn_k > 0 else -0.25)
            p_start = [round(a0, 4), round(pc[1] - 0.5 * w_ap, 4), round(pc[2] - 0.5 * h_ap, 4)]
            p_stop = [round(a1, 4), round(pc[1] + 0.5 * w_ap, 4), round(pc[2] + 0.5 * h_ap, 4)]
            if ax_i_k != 0:
                p_start[0], p_stop[0] = round(pc[0] - 0.5 * w_ap, 4), round(pc[0] + 0.5 * w_ap, 4)
                p_start[ax_i_k], p_stop[ax_i_k] = round(a0, 4), round(a1, 4)
            p_min_bb = [min(p_start[k], p_stop[k]) for k in range(3)]
            p_max_bb = [max(p_start[k], p_stop[k]) for k in range(3)]
            all_openems_ports.append(
                {
                    "index": int(rp["index"]),
                    "mode": "waveguide_rect",
                    "p_lo": p_start,
                    "p_hi": p_stop,
                    "p_min": p_min_bb,
                    "p_max": p_max_bb,
                    "center": [round(pc[0], 4), round(pc[1], 4), round(pc[2], 4)],
                    "sign": sgn_k,
                    "prop_dir": ax_k,
                    "exc_dir": rp["exc_dir"],
                    "a_m": round(w_ap * 1e-3, 7),
                    "b_m": round(h_ap * 1e-3, 7),
                    "width_mm": round(w_ap, 4),
                    "height_mm": round(h_ap, 4),
                    "z0_ohm": round(z_te10, 4),
                }
            )
            priority_snap_x.extend([p_min_bb[0], p_max_bb[0]])
            priority_snap_y.extend([p_min_bb[1], p_max_bb[1]])
            priority_snap_z.extend([p_min_bb[2], p_max_bb[2]])
            snap_x.extend([p_min_bb[0], p_max_bb[0]])
            snap_y.extend([p_min_bb[1], p_max_bb[1]])
            snap_z.extend([p_min_bb[2], p_max_bb[2]])
    else:
        if is_siw_coax_probe:
            priority_snap_z.extend([0.0, round(0.5 * sub_h, 5), round(sub_h, 5)])
            snap_z.extend(priority_snap_z)
        for rp in resolved_ports:
            pc = rp["center"]
            ax_k = rp["axis"]
            sgn_k = float(rp["sign"])
            r_pin_k = float(rp["r_pin"])
            r_diel_k = float(rp["r_diel"])
            ax_i_k = {"x": 0, "y": 1, "z": 2}.get(ax_k, 0)
            exc_i_k = 2 if ax_i_k in (0, 1) else 0
            other_i_k = 3 - ax_i_k - exc_i_k
            exc_dir_k = ("x", "y", "z")[exc_i_k]
            lo = [0.0, 0.0, 0.0]
            hi = [0.0, 0.0, 0.0]
            a0 = pc[ax_i_k]
            a1 = pc[ax_i_k] - (0.25 if sgn_k > 0 else -0.25)
            lo[ax_i_k], hi[ax_i_k] = round(min(a0, a1), 4), round(max(a0, a1), 4)
            lo[exc_i_k], hi[exc_i_k] = round(pc[exc_i_k] + r_pin_k, 4), round(pc[exc_i_k] + r_diel_k, 4)
            lo[other_i_k], hi[other_i_k] = round(pc[other_i_k] - 0.5 * r_pin_k, 4), round(pc[other_i_k] + 0.5 * r_pin_k, 4)
            all_openems_ports.append(
                {
                    "index": int(rp["index"]),
                    "mode": "lumped",
                    "p_lo": lo,
                    "p_hi": hi,
                    "exc_dir": exc_dir_k,
                    "z0_ohm": z0_val,
                }
            )
            priority_snap_x.extend([lo[0], hi[0]])
            priority_snap_y.extend([lo[1], hi[1]])
            priority_snap_z.extend([lo[2], hi[2]])
            snap_x.extend([lo[0], hi[0]])
            snap_y.extend([lo[1], hi[1]])
            snap_z.extend([lo[2], hi[2]])

    gx0, gx1 = round(air_x0 - 2.0, 4), round(air_x0 + air_dx + 2.0, 4)
    gy0, gy1 = round(air_y0 - 2.0, 4), round(air_y0 + air_dy + 2.0, 4)
    gz0, gz1 = round(air_z0 - 1.0, 4), round(air_z0 + air_dz + 2.0, 4)
    nx_g = max(31, min(91, int(round((gx1 - gx0) / max(0.4, min(1.5, dx / 40.0)))) + 1))
    ny_g = max(21, min(71, int(round((gy1 - gy0) / max(0.4, min(1.5, dy / 30.0)))) + 1))
    nz_g = max(21, min(61, int(round((gz1 - gz0) / max(0.3, min(1.5, dz / 25.0)))) + 1))

    def _merge_grid_lines_list(
        lo_v: float,
        hi_v: float,
        n_pts: int,
        snaps: list[float],
        priority_snaps: list[float],
        min_gap_floor: float = 0.08,
        pml_cells: int = 8,
    ) -> list[float]:
        # Always preserve critical priority planes (e.g. z=0 ground, z=sub_h trace, port bounds)
        # while enforcing CFL-safe spacing on background & auxiliary lines, then explicitly append
        # `pml_cells` uniform buffer cells strictly OUTSIDE [lo_v, hi_v] so PML_8 NEVER overlaps
        # ports, ground planes, or cavity resonators!
        min_gap = max(min_gap_floor, (hi_v - lo_v) / 220.0)
        prio_sorted = sorted({round(v, 5) for v in priority_snaps})
        kept: list[float] = []
        for v in prio_sorted:
            if not kept or (v - kept[-1]) >= 0.04:
                kept.append(v)
        base = [lo_v + (hi_v - lo_v) * i / max(1, n_pts - 1) for i in range(n_pts)]
        candidates = sorted({round(v, 5) for v in (base + snaps)})
        for v in candidates:
            if all(abs(v - k) >= min_gap for k in kept):
                kept.append(v)
        kept.sort()
        if pml_cells > 0 and len(kept) >= 2:
            nom_step = max(min_gap, (hi_v - lo_v) / max(1, n_pts - 1))
            step_lo = max(min_gap, min(nom_step, kept[1] - kept[0] if (kept[1] - kept[0]) > 1e-4 else nom_step))
            step_hi = max(min_gap, min(nom_step, kept[-1] - kept[-2] if (kept[-1] - kept[-2]) > 1e-4 else nom_step))
            pad_lo = [round(kept[0] - step_lo * k, 5) for k in range(pml_cells, 0, -1)]
            pad_hi = [round(kept[-1] + step_hi * k, 5) for k in range(1, pml_cells + 1)]
            kept = pad_lo + kept + pad_hi
        return kept

    z_gap_floor = max(0.05, min(0.08, 0.35 * sub_h)) if is_planar else 0.08
    py_x_lines = _merge_grid_lines_list(gx0, gx1, nx_g, snap_x, priority_snap_x)
    py_y_lines = _merge_grid_lines_list(gy0, gy1, ny_g, snap_y, priority_snap_y)
    py_z_lines = _merge_grid_lines_list(gz0, gz1, nz_g, snap_z, priority_snap_z, min_gap_floor=z_gap_floor)
    pml_x0, pml_x1 = py_x_lines[0], py_x_lines[-1]
    pml_y0, pml_y1 = py_y_lines[0], py_y_lines[-1]
    pml_z0, pml_z1 = py_z_lines[0], py_z_lines[-1]

    # Extend rectangular waveguide outer metal sleeve walls straight into the outer PML_8 boundary
    # so TE10 ports never suffer open-air gap scattering between the flange face and PML!
    # Skip rectangular box sleeves for circular waveguide, and clamp shared-face folded waveguide
    # inner walls to the septum midplane so adjacent ports never short-circuit each other.
    wg_pml_ext_boxes: list[tuple[list[float], list[float]]] = []
    if is_waveguide and safe_kind != "waveguide_circular":
        for p_wg in all_openems_ports:
            pc_w = p_wg["center"]
            w_ap_w = float(p_wg["width_mm"])
            h_ap_w = float(p_wg["height_mm"])
            sgn_w = float(p_wg["sign"])
            wt_ext = max(1.0, min(2.5, 0.15 * min(w_ap_w, h_ap_w)))
            x_e0, x_e1 = (pml_x0, float(pc_w[0])) if sgn_w < 0 else (float(pc_w[0]), pml_x1)
            if x_e1 - x_e0 <= 1e-4:
                continue
            yi0 = round(float(pc_w[1]) - 0.5 * w_ap_w, 4)
            yi1 = round(float(pc_w[1]) + 0.5 * w_ap_w, 4)
            zi0 = round(float(pc_w[2]) - 0.5 * h_ap_w, 4)
            zi1 = round(float(pc_w[2]) + 0.5 * h_ap_w, 4)
            # Detect adjacent same-face waveguide port (e.g. u_folded) and clamp inner wall at midplane
            yo0_lim = pml_y0
            yo1_lim = pml_y1
            for other_p in all_openems_ports:
                if other_p["index"] == p_wg["index"]:
                    continue
                if float(other_p["sign"]) == sgn_w and abs(float(other_p["center"][0]) - float(pc_w[0])) < 1.0:
                    y_mid = 0.5 * (float(pc_w[1]) + float(other_p["center"][1]))
                    if float(other_p["center"][1]) < float(pc_w[1]):
                        yo0_lim = max(yo0_lim, y_mid)
                    else:
                        yo1_lim = min(yo1_lim, y_mid)
            yo0 = round(max(yo0_lim, yi0 - wt_ext), 4)
            yo1 = round(min(yo1_lim, yi1 + wt_ext), 4)
            zo0 = round(max(pml_z0, zi0 - wt_ext), 4)
            zo1 = round(min(pml_z1, zi1 + wt_ext), 4)
            wg_pml_ext_boxes.extend(
                [
                    ([round(x_e0, 4), yo0, zo0], [round(x_e1, 4), yo1, zi0]),
                    ([round(x_e0, 4), yo0, zi1], [round(x_e1, 4), yo1, zo1]),
                    ([round(x_e0, 4), yo0, zi0], [round(x_e1, 4), yi0, zi1]),
                    ([round(x_e0, 4), yi1, zi0], [round(x_e1, 4), yo1, zi1]),
                ]
            )

    diel_specs_py = json.dumps(
        [
            {
                "name": f"Diel_{dg['key']}",
                "stl_file": dg["stl_file"],
                "er": round(float(dg["er"]), 4),
                "tan_d": round(float(dg["tan_d"]), 6),
                "priority": int(dg["priority"]),
            }
            for dg in diel_list
        ],
        indent=2,
    )

    if is_waveguide:
        port_defs_py = ",\n    ".join(
            f"({p['index']}, {p['p_lo']}, {p['p_hi']}, {p['prop_dir']!r}, {p['a_m']}, {p['b_m']})"
            for p in all_openems_ports
        )
        wg_ext_py_block = ""
        if wg_pml_ext_boxes:
            ext_items = ",\n        ".join(f"({b1}, {b2})" for b1, b2 in wg_pml_ext_boxes)
            wg_ext_py_block = (
                "    # Extend waveguide metal outer walls seamlessly into PML_8 to prevent open-air gap scattering\n"
                "    wg_pml_metal = CSX.AddMetal(\"WaveguidePMLExtension\")\n"
                "    for ext_b1, ext_b2 in [\n"
                f"        {ext_items}\n"
                "    ]:\n"
                "        wg_pml_metal.AddBox(ext_b1, ext_b2, priority=100)\n\n"
            )
        wg_circ_warn_py = (
            "    print('[openEMS][WARN] Circular waveguide uses rectangular TE10 aperture approximation in Cartesian FDTD; use AWS Palace FEM (filter_mesh.msh + palace_config.json) for exact cylindrical TE11/dual-mode extraction.')\n"
            if safe_kind == "waveguide_circular"
            else ""
        )
        openems_add_ports_code = (
            wg_circ_warn_py
            + wg_ext_py_block
            + "    ports = {}\n"
            "    for p_idx, p_lo, p_hi, prop_dir, wg_a_m, wg_b_m in PORT_DEFS:\n"
            "        ports[p_idx] = FDTD.AddRectWaveGuidePort(\n"
            "            p_idx,\n"
            "            p_lo,\n"
            "            p_hi,\n"
            "            prop_dir,\n"
            "            wg_a_m,\n"
            "            wg_b_m,\n"
            "            \"TE10\",\n"
            "            excite=(1.0 if p_idx == exc_port_idx else 0.0),\n"
            f"            priority={port_priority},\n"
            "        )"
        )
    else:
        port_defs_py = ",\n    ".join(
            f"({p['index']}, {p['p_lo']}, {p['p_hi']}, {p['exc_dir']!r})"
            for p in all_openems_ports
        )
        openems_add_ports_code = (
            "    ports = {}\n"
            "    for p_idx, p_lo, p_hi, exc_dir in PORT_DEFS:\n"
            "        ports[p_idx] = FDTD.AddLumpedPort(\n"
            "            p_idx,\n"
            "            Z0_OHM,\n"
            "            p_lo,\n"
            "            p_hi,\n"
            "            exc_dir,\n"
            "            excite=(1.0 if p_idx == exc_port_idx else 0.0),\n"
            f"            priority={port_priority},\n"
            "        )"
        )

    if num_ports >= 3:
        openems_export_block = (
            "lines = [\n"
            "    \"! openEMS full multi-port 3-port FDTD output (multi-material STL geometry imported)\",\n"
            "    f\"# MHz S RI R {Z0_OHM:g}\",\n"
            "]\n"
            "for k_f, f_hz in enumerate(f_sweep):\n"
            "    s11, s12, s13 = s_mat[k_f, 0, 0], s_mat[k_f, 0, 1], s_mat[k_f, 0, 2]\n"
            "    s21, s22, s23 = s_mat[k_f, 1, 0], s_mat[k_f, 1, 1], s_mat[k_f, 1, 2]\n"
            "    s31, s32, s33 = s_mat[k_f, 2, 0], s_mat[k_f, 2, 1], s_mat[k_f, 2, 2]\n"
            "    lines.append(\n"
            "        f\"{f_hz / 1e6:.6f} {s11.real:.6e} {s11.imag:.6e} \"\n"
            "        f\"{s12.real:.6e} {s12.imag:.6e} {s13.real:.6e} {s13.imag:.6e}\"\n"
            "    )\n"
            "    lines.append(\n"
            "        f\"           {s21.real:.6e} {s21.imag:.6e} \"\n"
            "        f\"{s22.real:.6e} {s22.imag:.6e} {s23.real:.6e} {s23.imag:.6e}\"\n"
            "    )\n"
            "    lines.append(\n"
            "        f\"           {s31.real:.6e} {s31.imag:.6e} \"\n"
            "        f\"{s32.real:.6e} {s32.imag:.6e} {s33.real:.6e} {s33.imag:.6e}\"\n"
            "    )\n"
            "Path(\"result.s3p\").write_text(\"\\n\".join(lines) + \"\\n\", encoding=\"utf-8\")\n"
        )
    else:
        openems_export_block = (
            "lines = [\n"
            "    \"! openEMS full 2-port FDTD output (multi-material STL geometry imported)\",\n"
            "    f\"# MHz S RI R {Z0_OHM:g}\",\n"
            "]\n"
            "for k_f, f_hz in enumerate(f_sweep):\n"
            "    s11 = s_mat[k_f, 0, 0]\n"
            "    s21 = s_mat[k_f, 1, 0]\n"
            "    s12 = s_mat[k_f, 0, 1]\n"
            "    s22 = s_mat[k_f, 1, 1]\n"
            "    lines.append(\n"
            "        f\"{f_hz / 1e6:.6f} {s11.real:.6e} {s11.imag:.6e} {s21.real:.6e} {s21.imag:.6e} \"\n"
            "        f\"{s12.real:.6e} {s12.imag:.6e} {s22.real:.6e} {s22.imag:.6e}\"\n"
            "    )\n"
            "Path(\"result.s2p\").write_text(\"\\n\".join(lines) + \"\\n\", encoding=\"utf-8\")\n"
        )

    eff_meta_z0 = float(all_openems_ports[0]["z0_ohm"]) if all_openems_ports else z0_val
    openems_py = f'''"""Auto-generated Multi-Material STL-backed runnable openEMS FDTD driver for {safe_kind}."""
from pathlib import Path
import math
import numpy as np
import CSXCAD
from openEMS import openEMS

FILTER_KIND = {safe_kind!r}
STEP_FILE = {safe_step!r}
METAL_STL = Path("metal_parts.stl")
DIELECTRIC_SPECS = {diel_specs_py}
SIM_DIR = Path("sim_openems")
SIM_DIR.mkdir(parents=True, exist_ok=True)
Z0_OHM = {eff_meta_z0:g}
PORT_DEFS = [
    {port_defs_py}
]

f0 = {center_freq_mhz * 1e6:.3e}
fc = {max(bandwidth_mhz * 2.5e6, 50e6):.3e}
f_sweep = np.linspace({f_start_ghz * 1e9:.3e}, {f_stop_ghz * 1e9:.3e}, 201)
x_lines = np.array({py_x_lines}, dtype=np.float64)
y_lines = np.array({py_y_lines}, dtype=np.float64)
z_lines = np.array({py_z_lines}, dtype=np.float64)
EPS0 = 8.854187817e-12


def _run_port_excitation(exc_port_idx: int) -> dict[int, np.ndarray]:
    FDTD = openEMS(NrTS=250000, EndCriteria=1e-5)
    FDTD.SetGaussExcite(f0, fc)
    FDTD.SetBoundaryCond(["PML_8"] * 6)

    CSX = CSXCAD.ContinuousStructure()
    FDTD.SetCSX(CSX)

    # 1. Import conductor STL solid (metal only; dielectrics are imported separately below)
    if {bool(has_metal_stl)} and METAL_STL.is_file():
        metal_prop = CSX.AddMetal("FilterMetal")
        metal_reader = metal_prop.AddPolyhedronReader(str(METAL_STL), priority=100)
        metal_reader.ReadFile()

    # 2. Import each dielectric material domain with its true permittivity and dielectric loss kappa
    for spec in DIELECTRIC_SPECS:
        stl_p = Path(spec["stl_file"])
        if stl_p.is_file():
            er = float(spec["er"])
            tan_d = float(spec["tan_d"])
            kappa = 2.0 * math.pi * f0 * EPS0 * er * tan_d if tan_d > 0.0 else 0.0
            diel_prop = CSX.AddMaterial(spec["name"], epsilon=er, kappa=kappa)
            diel_reader = diel_prop.AddPolyhedronReader(str(stl_p), priority=int(spec["priority"]))
            diel_reader.ReadFile()

    # 3. CFL-safe adaptive Yee grid preserving exact ground, substrate & port snap planes
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(1e-3)
    mesh.AddLine("x", x_lines)
    mesh.AddLine("y", y_lines)
    mesh.AddLine("z", z_lines)

    # 4. Ports aligned per-port to real CAD feed traces / coax radial gaps / waveguide TE10 apertures
{openems_add_ports_code}

    p_dir = SIM_DIR / f"port_{{exc_port_idx}}"
    p_dir.mkdir(parents=True, exist_ok=True)
    FDTD.Run(str(p_dir), cleanup=True)
    for p_idx in ports:
        ports[p_idx].CalcPort(str(p_dir), f_sweep)
    inc = ports[exc_port_idx].uf_inc
    denom = np.where(np.abs(inc) > 1e-18, inc, 1e-18)
    return {{r_idx: ports[r_idx].uf_ref / denom for r_idx in ports}}


# 5. Excite every port sequentially to assemble the true full N x N S-parameter matrix
num_ports = len(PORT_DEFS)
s_mat = np.zeros((len(f_sweep), num_ports, num_ports), dtype=np.complex128)
for exc_port in range(1, num_ports + 1):
    col = _run_port_excitation(exc_port)
    for r_idx, s_vec in col.items():
        s_mat[:, r_idx - 1, exc_port - 1] = s_vec

{openems_export_block}'''
    # Build standalone native openEMS XML (per-port independent excitation axes & probe orientations!)
    dir_map = {"x": 0, "y": 1, "z": 2}
    f0_hz = float(center_freq_mhz) * 1e6
    fc_hz = max(float(bandwidth_mhz) * 2.5e6, 50e6)
    f_max_hz = max(f_stop_ghz * 1e9 * 1.15, f0_hz + fc_hz)
    eps0 = 8.854187817e-12

    def _port_probe_boxes(
        p_lo: list[float],
        p_hi: list[float],
        exc_ax_i: int,
    ) -> tuple[list[float], list[float], list[float], list[float]]:
        mid = [round(0.5 * (p_lo[k] + p_hi[k]), 5) for k in range(3)]
        # Voltage probe: 1D segment along this port's excitation axis through port center
        u1 = list(mid)
        u2 = list(mid)
        u1[exc_ax_i] = round(p_lo[exc_ax_i], 5)
        u2[exc_ax_i] = round(p_hi[exc_ax_i], 5)
        # Current probe: 2D rectangular surface perpendicular to this port's excitation axis
        i1 = [round(p_lo[k], 5) for k in range(3)]
        i2 = [round(p_hi[k], 5) for k in range(3)]
        i1[exc_ax_i] = mid[exc_ax_i]
        i2[exc_ax_i] = mid[exc_ax_i]
        for k in range(3):
            if k != exc_ax_i:
                span_k = abs(i2[k] - i1[k])
                pad_k = max(0.25, 0.25 * span_k)
                i1[k] = round(min(i1[k], i2[k]) - pad_k, 5)
                i2[k] = round(max(i1[k], i2[k]) + pad_k, 5)
        return u1, u2, i1, i2

    port_probe_tuples = [
        _port_probe_boxes(
            p.get("p_min", p["p_lo"]),
            p.get("p_max", p["p_hi"]),
            dir_map.get(str(p["exc_dir"]), 2),
        )
        for p in all_openems_ports
    ]
    xml_snap_x = list(snap_x)
    xml_snap_y = list(snap_y)
    xml_snap_z = list(snap_z)
    for u1, _u2, i1, i2 in port_probe_tuples:
        xml_snap_x.extend([u1[0], i1[0], i2[0]])
        xml_snap_y.extend([u1[1], i1[1], i2[1]])
        xml_snap_z.extend([u1[2], i1[2], i2[2]])

    x_lines_xml = ",".join(
        f"{v:.5g}" for v in _merge_grid_lines_list(gx0, gx1, nx_g, xml_snap_x, priority_snap_x)
    )
    y_lines_xml = ",".join(
        f"{v:.5g}" for v in _merge_grid_lines_list(gy0, gy1, ny_g, xml_snap_y, priority_snap_y)
    )
    z_lines_xml = ",".join(
        f"{v:.5g}"
        for v in _merge_grid_lines_list(gz0, gz1, nz_g, xml_snap_z, priority_snap_z, min_gap_floor=z_gap_floor)
    )

    def _box_xml(prio: int, b1: list[float], b2: list[float]) -> str:
        return (
            f'<Box Priority="{prio}">'
            f'<P1 X="{b1[0]:.5g}" Y="{b1[1]:.5g}" Z="{b1[2]:.5g}"/>'
            f'<P2 X="{b2[0]:.5g}" Y="{b2[1]:.5g}" Z="{b2[2]:.5g}"/>'
            f"</Box>"
        )

    xml_base_props: list[str] = []
    if is_waveguide:
        xml_base_props.append(
            "      <!-- WARNING: waveguide_iris TE10 modal ports require the Python CSXCAD/openEMS driver (run_openems.py). "
            "This standalone native XML uses a TE10 sin(pi*(y + a/2)/a)-weighted E-field fallback excitation. -->"
        )
    if has_metal_stl:
        xml_base_props.append(
            '      <Metal Name="FilterMetal">\n'
            '        <Primitives><PolyhedronReader Priority="100" FileName="metal_parts.stl" FileType="STL"/></Primitives>\n'
            "      </Metal>"
        )
    if wg_pml_ext_boxes:
        ext_boxes_xml = "".join(_box_xml(100, b1, b2) for b1, b2 in wg_pml_ext_boxes)
        xml_base_props.append(
            '      <Metal Name="WaveguidePMLExtension">\n'
            f"        <Primitives>{ext_boxes_xml}</Primitives>\n"
            "      </Metal>"
        )
    for dg in diel_list:
        er_v = float(dg["er"])
        td_v = float(dg["tan_d"])
        kappa_v = 2.0 * math.pi * f0_hz * eps0 * er_v * td_v if td_v > 0.0 else 0.0
        xml_base_props.append(
            f'      <Material Name="Diel_{dg["key"]}">\n'
            f'        <Property Epsilon="{er_v:.5g}" Kappa="{kappa_v:.6e}"/>\n'
            f'        <Primitives><PolyhedronReader Priority="{int(dg["priority"])}" FileName="{dg["stl_file"]}" FileType="STL"/></Primitives>\n'
            f"      </Material>"
        )

    def _build_openems_xml(exc_port_idx: int, probe_prefix: str) -> str:
        xml_props = list(xml_base_props)
        for p_spec, (u1, u2, i1, i2) in zip(all_openems_ports, port_probe_tuples, strict=True):
            p_idx = int(p_spec["index"])
            p_lo = p_spec.get("p_min", p_spec["p_lo"])
            p_hi = p_spec.get("p_max", p_spec["p_hi"])
            exc_ax_k = dir_map.get(str(p_spec["exc_dir"]), 2)
            exc_vec_k = ",".join("1" if k == exc_ax_k else "0" for k in range(3))
            r_port_k = float(p_spec["z0_ohm"])
            xml_props.append(
                f'      <LumpedElement Name="port_resist_{p_idx}" R="{r_port_k:g}" Direction="{exc_ax_k}" Caps="1">\n'
                f'        <Primitives>{_box_xml(port_priority, p_lo, p_hi)}</Primitives>\n'
                f"      </LumpedElement>"
            )
            if p_idx == exc_port_idx:
                if p_spec.get("mode") == "waveguide_rect":
                    a_mm_p = float(p_spec.get("width_mm", wg_a_mm))
                    yc_p = float((p_spec.get("center") or [0.0, 0.0, 0.0])[1])
                    y_shift = 0.5 * a_mm_p - yc_p
                    y_expr = f"y + {y_shift:.5g}" if y_shift >= 0.0 else f"y - {abs(y_shift):.5g}"
                    te10_weight = f"sin(pi*({y_expr})/{a_mm_p:.5g})"
                    w_attrs = " ".join(
                        f'{axis_u}="{te10_weight if k == exc_ax_k else "1"}"'
                        for k, axis_u in enumerate(("X", "Y", "Z"))
                    )
                    xml_props.append(
                        f'      <Excitation Name="port_excite_{p_idx}" Type="0" Excite="{exc_vec_k}">\n'
                        f"        <Weight {w_attrs}/>\n"
                        f'        <Primitives>{_box_xml(port_priority, p_lo, p_hi)}</Primitives>\n'
                        f"      </Excitation>"
                    )
                else:
                    xml_props.append(
                        f'      <Excitation Name="port_excite_{p_idx}" Type="0" Excite="{exc_vec_k}">\n'
                        f'        <Primitives>{_box_xml(port_priority, p_lo, p_hi)}</Primitives>\n'
                        f"      </Excitation>"
                    )
            xml_props.append(
                f'      <ProbeBox Name="{probe_prefix}ut{p_idx}" Type="0" Weight="-1">\n'
                f'        <Primitives>{_box_xml(0, u1, u2)}</Primitives>\n'
                f"      </ProbeBox>"
            )
            xml_props.append(
                f'      <ProbeBox Name="{probe_prefix}it{p_idx}" Type="1" Weight="1" NormalDir="{exc_ax_k}">\n'
                f'        <Primitives>{_box_xml(0, i1, i2)}</Primitives>\n'
                f"      </ProbeBox>"
            )
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>\n'
            "<openEMS>\n"
            f'  <FDTD NumberOfTimesteps="200000" OverSampling="0" endCriteria="1e-4" f_max="{f_max_hz:.6e}">\n'
            f'    <Excitation Type="0" f0="{f0_hz:.6e}" fc="{fc_hz:.6e}"/>\n'
            '    <BoundaryCond xmin="PML_8" xmax="PML_8" ymin="PML_8" ymax="PML_8" zmin="PML_8" zmax="PML_8"/>\n'
            "  </FDTD>\n"
            '  <ContinuousStructure CoordSystem="0">\n'
            "    <Properties>\n"
            + "\n".join(xml_props)
            + "\n    </Properties>\n"
            '    <RectilinearGrid DeltaUnit="0.001" CoordSystem="0">\n'
            f"      <XLines>{x_lines_xml}</XLines>\n"
            f"      <YLines>{y_lines_xml}</YLines>\n"
            f"      <ZLines>{z_lines_xml}</ZLines>\n"
            "    </RectilinearGrid>\n"
            "  </ContinuousStructure>\n"
            "</openEMS>\n"
        )

    openems_xml = _build_openems_xml(1, "port_")
    openems_xml_ports = {
        f"openems_sim_p{k}.xml": _build_openems_xml(k, f"port_p{k}_")
        for k in range(1, num_ports + 1)
    }

    return {
        "gmsh_geo": gmsh_geo,
        "palace_json": palace_cfg,
        "openems_py": openems_py,
        "openems_xml": openems_xml,
        "openems_xml_ports": openems_xml_ports,
        "openems_meta": {
            "circular_wg_caveat": (
                "Cartesian openEMS approximates circular TE11 via rectangular aperture; AWS Palace FEM is recommended for exact circular/dual-mode waveguides."
                if safe_kind == "waveguide_circular"
                else None
            ),
            "dual_mode": bool(dual_mode),
            "f_start_hz": f_start_ghz * 1e9,
            "f_stop_hz": f_stop_ghz * 1e9,
            "num_points": 201,
            "z0_ohm": round(eff_meta_z0, 4),
            "num_ports": num_ports,
        },
    }


@dataclass
class BridgeJob:
    """Async EM bridge job record."""

    job_id: str
    solver: str
    status: str  # queued | running | completed | failed
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    result: dict[str, Any] | None = None
    error: str | None = None


class BridgeJobManager:
    """Thread-safe async EM simulation job queue with bounded LRU + TTL eviction."""

    def __init__(self, *, max_terminal_jobs: int = 50, terminal_ttl_s: float = 86400.0) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, BridgeJob] = {}
        self._max_terminal_jobs = max(0, int(max_terminal_jobs))
        self._terminal_ttl_s = max(0.0, float(terminal_ttl_s))

    def _prune_terminal_locked(self, now: float | None = None) -> list[str]:
        t_now = time.time() if now is None else float(now)
        terminal: list[tuple[str, float]] = []
        for jid, j in list(self._jobs.items()):
            if j.status in ("completed", "failed"):
                ts = float(j.finished_at if j.finished_at is not None else j.created_at)
                terminal.append((jid, ts))
        to_evict: list[str] = []
        survivors: list[tuple[str, float]] = []
        for jid, ts in terminal:
            if self._terminal_ttl_s > 0.0 and (t_now - ts) > self._terminal_ttl_s:
                to_evict.append(jid)
            else:
                survivors.append((jid, ts))
        if len(survivors) > self._max_terminal_jobs:
            survivors.sort(key=lambda pair: pair[1])
            to_evict.extend(k for k, _ in survivors[: len(survivors) - self._max_terminal_jobs])
        for jid in to_evict:
            self._jobs.pop(jid, None)
        return to_evict

    def submit(self, solver: str, fn: Any) -> BridgeJob:
        job_id = f"em-{uuid.uuid4().hex[:10]}"
        job = BridgeJob(job_id=job_id, solver=solver, status="queued")
        with self._lock:
            self._jobs[job_id] = job
            self._prune_terminal_locked()

        def _worker() -> None:
            with self._lock:
                job.status = "running"
            try:
                out = fn()
                with self._lock:
                    job.result = out
                    job.status = "completed"
                    job.finished_at = time.time()
                    self._prune_terminal_locked()
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    job.error = str(exc)
                    job.status = "failed"
                    job.finished_at = time.time()
                    self._prune_terminal_locked()

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        return job

    def get(self, job_id: str) -> BridgeJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_recent(self, limit: int = 20) -> list[BridgeJob]:
        with self._lock:
            items = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return items[:limit]
