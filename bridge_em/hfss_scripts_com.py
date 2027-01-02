"""HFSS COM variable and Touchstone scripts and standalone PyAEDT script generation."""

from __future__ import annotations

import json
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
            wp_h_5 = max(5.0 * sub_h_5, min(6.0 * sub_h_5, 0.08 * lambda_0_5))
            pad_z_5 = max(wp_h_5 + 2.0 * sub_h_5, min(0.12 * lambda_0_5, max(10.5 * sub_h_5, 1.5)))
            pad_lat_5 = max(4.0 * sub_h_5, min(0.04 * lambda_0_5, 6.0 * sub_h_5))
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
                    on_bot_air = abs(fz_5 - az0_5) <= 1e-3 and (
                        fx_5 < sx0_5 - 1e-3 or fx_5 > sx1_5 + 1e-3 or fy_5 < sy0_5 - 1e-3 or fy_5 > sy1_5 + 1e-3
                    )
                    if abs(fz_5 - az0_5) <= 1e-3 and not on_bot_air:
                        continue  # Board bottom ground plane
                    on_neg_x = abs(fx_5 - ax0_5) <= 1e-3
                    on_pos_x = abs(fx_5 - ax1_5) <= 1e-3
                    on_neg_y = abs(fy_5 - ay0_5) <= 1e-3
                    on_pos_y = abs(fy_5 - ay1_5) <= 1e-3
                    on_top_z = abs(fz_5 - az1_5) <= 1e-3
                    in_board_y = (sy0_5 - 1e-3) <= fy_5 <= (sy1_5 + 1e-3)
                    if on_neg_x and "-x" in ported_x_sides and in_board_y and fz_5 <= sub_h_5 + 0.05:
                        continue
                    if on_pos_x and "+x" in ported_x_sides and in_board_y and fz_5 <= sub_h_5 + 0.05:
                        continue
                    if on_bot_air or on_neg_x or on_pos_x or on_neg_y or on_pos_y or on_top_z:
                        rad_face_ids_5.append(f_obj_5.id)
            except Exception:
                rad_face_ids_5 = []
            if rad_face_ids_5:
                hfss.assign_radiation_boundary_to_faces(rad_face_ids_5, boundary_name="Rad_OpenAir")
            else:
                hfss.assign_radiation_boundary_to_objects([air_box_name])
        else:
            lambda_0_5 = 299.792458 / max({f0_ghz:.4f}, 0.1)
            _raw_sh_5 = DESIGN.get("shield_air_height_mm")
            _def_sh_5 = max(8.0 * sub_h_5, min(9.0 * sub_h_5, 0.12 * lambda_0_5))
            shield_air_h_5 = max(
                1.0,
                float(_raw_sh_5) if (_raw_sh_5 is not None and float(_raw_sh_5) > 0.0) else _def_sh_5,
            )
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
