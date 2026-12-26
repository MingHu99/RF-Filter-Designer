//! Tauri v2 host that supervises the local Python FastAPI backend (127.0.0.1:8000),
//! resolving packaged resources via Tauri's resource_dir() with dev fallback, reusing an
//! already-healthy local backend when present, capturing rotating backend logs, reporting
//! live liveness/errors via IPC, and terminating the entire managed child process tree on exit.

use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Duration;
use tauri::Manager;

const BACKEND_HOST: &str = "127.0.0.1";
const DEFAULT_BACKEND_PORT: u16 = 8000;
const SIDECAR_PREFERRED_PORT_START: u16 = 18420;
const MAX_LOG_BYTES: u64 = 5 * 1024 * 1024;
const WORKSPACE_SETTINGS_FILE: &str = "workspace_settings.json";
const NSIS_PROJECTS_DIR_FILE: &str = "projects_dir.txt";

#[derive(Default, Serialize, Deserialize)]
struct WorkspaceSettings {
    projects_dir: Option<String>,
}

#[derive(Clone, Serialize)]
struct BackendStatus {
    running: bool,
    base_url: String,
    startup_error: Option<String>,
    external_backend: bool,
    log_path: Option<String>,
    data_dir: Option<String>,
    projects_dir: Option<String>,
    api_token: Option<String>,
}

#[cfg(target_os = "windows")]
mod win_native {
    use std::ffi::c_void;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;
    use std::process::Child;

    type Handle = *mut c_void;
    type Hwnd = *mut c_void;
    type Lparam = isize;
    type Wparam = usize;
    type Bool = i32;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    type BrowseCallbackProc =
        unsafe extern "system" fn(hwnd: Hwnd, umsg: u32, lparam: Lparam, lpdata: Lparam) -> i32;

    #[repr(C)]
    struct BrowseInfoW {
        hwnd_owner: Hwnd,
        pidl_root: *const c_void,
        psz_display_name: *mut u16,
        lpsz_title: *const u16,
        ul_flags: u32,
        lpfn: Option<BrowseCallbackProc>,
        lparam: Lparam,
        i_image: i32,
    }

    const COINIT_APARTMENTTHREADED: u32 = 0x2;
    const BIF_RETURNONLYFSDIRS: u32 = 0x0001;
    const BIF_EDITBOX: u32 = 0x0010;
    const BIF_NEWDIALOGSTYLE: u32 = 0x0040;
    const BFFM_INITIALIZED: u32 = 1;
    const BFFM_SETSELECTIONW: u32 = 0x0400 + 103; // WM_USER + 103

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *const c_void, lp_name: *const u16) -> Handle;
        fn SetInformationJobObject(
            h_job: Handle,
            job_object_info_class: u32,
            lp_job_object_info: *const c_void,
            cb_job_object_info_length: u32,
        ) -> Bool;
        fn AssignProcessToJobObject(h_job: Handle, h_process: Handle) -> Bool;
        fn CloseHandle(h_object: Handle) -> Bool;
    }

    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(pv_reserved: *mut c_void, dw_coinit: u32) -> i32;
        fn CoUninitialize();
        fn CoTaskMemFree(pv: *mut c_void);
    }

    #[link(name = "shell32")]
    extern "system" {
        fn SHBrowseForFolderW(lpbi: *mut BrowseInfoW) -> *mut c_void;
        fn SHGetPathFromIDListW(pidl: *const c_void, psz_path: *mut u16) -> Bool;
    }

    #[link(name = "user32")]
    extern "system" {
        fn SendMessageW(hwnd: Hwnd, msg: u32, wparam: Wparam, lparam: Lparam) -> isize;
    }

    /// RAII wrapper around a Win32 Job Object handle configured with KILL_ON_JOB_CLOSE.
    pub struct WinJobGuard(isize);

    impl WinJobGuard {
        pub fn attach_child(child: &Child) -> Option<Self> {
            unsafe {
                let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if job.is_null() {
                    return None;
                }
                let mut info = JobObjectExtendedLimitInformation::default();
                info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok_set = SetInformationJobObject(
                    job,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    (&info as *const JobObjectExtendedLimitInformation).cast::<c_void>(),
                    std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
                );
                if ok_set == 0 {
                    CloseHandle(job);
                    return None;
                }
                let ok_assign = AssignProcessToJobObject(job, child.as_raw_handle());
                if ok_assign == 0 {
                    CloseHandle(job);
                    return None;
                }
                Some(Self(job as isize))
            }
        }
    }

    impl Drop for WinJobGuard {
        fn drop(&mut self) {
            if self.0 != 0 {
                unsafe {
                    CloseHandle(self.0 as Handle);
                }
                self.0 = 0;
            }
        }
    }

    unsafe extern "system" fn browse_callback(
        hwnd: Hwnd,
        umsg: u32,
        _lparam: Lparam,
        lpdata: Lparam,
    ) -> i32 {
        if umsg == BFFM_INITIALIZED && lpdata != 0 {
            SendMessageW(hwnd, BFFM_SETSELECTIONW, 1, lpdata);
        }
        0
    }

    /// Modern Windows Vista/10/11 folder picker (`IFileOpenDialog` + `FOS_PICKFOLDERS`),
    /// with automatic fallback to legacy `SHBrowseForFolderW` if COM creation fails.
    fn pick_folder_dialog_modern(
        title: &str,
        initial_dir: &str,
        owner_hwnd: Hwnd,
    ) -> Result<Option<String>, String> {
        use windows::core::{PCWSTR, HSTRING};
        use windows::Win32::Foundation::{ERROR_CANCELLED, HWND};
        use windows::Win32::System::Com::{
            CoCreateInstance, CoInitializeEx, CoTaskMemFree as WinCoTaskMemFree, CoUninitialize,
            CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE,
        };
        use windows::Win32::UI::Shell::{
            FileOpenDialog, IFileOpenDialog, IShellItem, SHCreateItemFromParsingName,
            FOS_FORCEFILESYSTEM, FOS_PATHMUSTEXIST, FOS_PICKFOLDERS, SIGDN_FILESYSPATH,
        };

        unsafe {
            let hr = CoInitializeEx(None, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
            let need_uninit = hr.is_ok();
            let result = (|| -> Result<Option<String>, String> {
                let dialog: IFileOpenDialog =
                    CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)
                        .map_err(|e| e.to_string())?;
                let opts = dialog.GetOptions().map_err(|e| e.to_string())?;
                dialog
                    .SetOptions(opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST)
                    .map_err(|e| e.to_string())?;
                let title_h = HSTRING::from(title);
                let _ = dialog.SetTitle(PCWSTR(title_h.as_ptr()));

                if !initial_dir.trim().is_empty() && Path::new(initial_dir).exists() {
                    let init_h = HSTRING::from(initial_dir);
                    if let Ok(folder_item) =
                        SHCreateItemFromParsingName::<PCWSTR, _, IShellItem>(PCWSTR(init_h.as_ptr()), None)
                    {
                        let _ = dialog.SetFolder(&folder_item);
                    }
                }

                let hwnd_arg = if owner_hwnd.is_null() {
                    None
                } else {
                    Some(HWND(owner_hwnd))
                };
                match dialog.Show(hwnd_arg) {
                    Ok(()) => {
                        let item = dialog.GetResult().map_err(|e| e.to_string())?;
                        let pwstr = item
                            .GetDisplayName(SIGDN_FILESYSPATH)
                            .map_err(|e| e.to_string())?;
                        let path_res = pwstr.to_string().map_err(|e| e.to_string());
                        WinCoTaskMemFree(Some(pwstr.0 as _));
                        let path_str = path_res?;
                        let trimmed = path_str.trim().to_string();
                        if trimmed.is_empty() {
                            Ok(None)
                        } else {
                            Ok(Some(trimmed))
                        }
                    }
                    Err(e) if e.code() == ERROR_CANCELLED.to_hresult() => Ok(None),
                    Err(e) => Err(e.to_string()),
                }
            })();
            if need_uninit {
                CoUninitialize();
            }
            result
        }
    }

    /// Native Win32 folder picker (modern IFileOpenDialog with SHBrowseForFolderW fallback).
    pub fn pick_folder_dialog(
        title: &str,
        initial_dir: &str,
        owner_hwnd: Hwnd,
    ) -> Result<Option<String>, String> {
        if let Ok(res) = pick_folder_dialog_modern(title, initial_dir, owner_hwnd) {
            return Ok(res);
        }
        let title_wide: Vec<u16> = std::ffi::OsStr::new(title)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let init_valid = !initial_dir.trim().is_empty() && Path::new(initial_dir).exists();
        let init_wide: Vec<u16> = if init_valid {
            std::ffi::OsStr::new(initial_dir)
                .encode_wide()
                .chain(std::iter::once(0))
                .collect()
        } else {
            Vec::new()
        };

        let mut display_buf = vec![0u16; 260];
        let mut bi = BrowseInfoW {
            hwnd_owner: owner_hwnd,
            pidl_root: std::ptr::null(),
            psz_display_name: display_buf.as_mut_ptr(),
            lpsz_title: title_wide.as_ptr(),
            ul_flags: BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE | BIF_EDITBOX,
            lpfn: if init_valid {
                Some(browse_callback)
            } else {
                None
            },
            lparam: if init_valid {
                init_wide.as_ptr() as Lparam
            } else {
                0
            },
            i_image: 0,
        };

        unsafe {
            let hr = CoInitializeEx(std::ptr::null_mut(), COINIT_APARTMENTTHREADED);
            let need_uninit = hr >= 0; // S_OK or S_FALSE
            let pidl = SHBrowseForFolderW(&mut bi);
            let result = if pidl.is_null() {
                Ok(None)
            } else {
                let mut path_buf = vec![0u16; 32768];
                let ok = SHGetPathFromIDListW(pidl, path_buf.as_mut_ptr());
                CoTaskMemFree(pidl);
                if ok != 0 {
                    let len = path_buf
                        .iter()
                        .position(|&c| c == 0)
                        .unwrap_or(path_buf.len());
                    let os_str = std::ffi::OsString::from_wide(&path_buf[..len]);
                    let chosen = os_str.to_string_lossy().trim().to_string();
                    if chosen.is_empty() {
                        Ok(None)
                    } else {
                        Ok(Some(chosen))
                    }
                } else {
                    Err("无法解析所选文件夹路径".to_string())
                }
            };
            if need_uninit {
                CoUninitialize();
            }
            result
        }
    }
}

struct ManagedProcesses {
    backend: Mutex<Option<Child>>,
    #[cfg(target_os = "windows")]
    backend_job: Mutex<Option<win_native::WinJobGuard>>,
    port: Mutex<u16>,
    external_backend: Mutex<bool>,
    startup_error: Mutex<Option<String>>,
    log_path: Mutex<Option<String>>,
    data_dir: Mutex<Option<String>>,
    projects_dir: Mutex<Option<String>>,
    api_token: Mutex<Option<String>>,
    startup_in_progress: AtomicBool,
    shutting_down: AtomicBool,
}

fn generate_ephemeral_token() -> String {
    let mut bytes = [0u8; 32];
    if getrandom::fill(&mut bytes).is_err() {
        // Should never fail on Windows BCryptGenRandom; mix timestamp + pid if ever reached
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let pid = std::process::id() as u128;
        let mix = nanos ^ (pid << 64);
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = ((mix >> ((i % 16) * 8)) & 0xff) as u8;
        }
    }
    let mut hex = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{:02x}", b);
    }
    hex
}

fn backend_base_url(port: u16) -> String {
    format!("http://{}:{}", BACKEND_HOST, port)
}

fn backend_socket_addr(port: u16) -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], port))
}

fn is_port_available(port: u16) -> bool {
    if TcpStream::connect_timeout(&backend_socket_addr(port), Duration::from_millis(80)).is_ok() {
        return false;
    }
    let lo_ok = TcpListener::bind(backend_socket_addr(port)).is_ok();
    let any_ok = TcpListener::bind(SocketAddr::from(([0, 0, 0, 0], port))).is_ok();
    lo_ok && any_ok
}

fn pick_available_port_excluding(excluded: Option<u16>) -> u16 {
    // Prefer dedicated high port range (18420..18440) so the standalone desktop sidecar
    // never collides with local dev servers or proxy tools listening on port 8000.
    for candidate in SIDECAR_PREFERRED_PORT_START..=(SIDECAR_PREFERRED_PORT_START + 20) {
        if Some(candidate) != excluded && is_port_available(candidate) {
            return candidate;
        }
    }
    if Some(DEFAULT_BACKEND_PORT) != excluded && is_port_available(DEFAULT_BACKEND_PORT) {
        return DEFAULT_BACKEND_PORT;
    }
    if let Ok(listener) = TcpListener::bind(backend_socket_addr(0)) {
        if let Ok(addr) = listener.local_addr() {
            if Some(addr.port()) != excluded {
                return addr.port();
            }
        }
    }
    if excluded == Some(SIDECAR_PREFERRED_PORT_START) {
        SIDECAR_PREFERRED_PORT_START + 1
    } else {
        SIDECAR_PREFERRED_PORT_START
    }
}

fn pick_available_port() -> u16 {
    pick_available_port_excluding(None)
}

fn probe_local_health(port: u16) -> bool {
    let Ok(mut stream) =
        TcpStream::connect_timeout(&backend_socket_addr(port), Duration::from_millis(350))
    else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(450)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(400)));
    let req = format!(
        "GET /api/health HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\n\r\n",
        BACKEND_HOST, port
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = Vec::with_capacity(512);
    let _ = (&mut stream).take(2048).read_to_end(&mut buf);
    if buf.is_empty() {
        return false;
    }
    let resp = String::from_utf8_lossy(&buf);
    let is_http_200 = resp.starts_with("HTTP/1.1 200") || resp.starts_with("HTTP/1.0 200");
    is_http_200 && resp.contains("\"benchmarks_loaded\"")
}

fn probe_authenticated_local_backend(port: u16, token: &str) -> bool {
    let tok = token.trim();
    if tok.is_empty() {
        return false;
    }
    let Ok(mut stream) =
        TcpStream::connect_timeout(&backend_socket_addr(port), Duration::from_millis(350))
    else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(450)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(400)));
    let req = format!(
        "GET /api/v1/projects/workspace HTTP/1.1\r\nHost: {}:{}\r\nX-RF-Auth: {}\r\nConnection: close\r\n\r\n",
        BACKEND_HOST, port, tok
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = Vec::with_capacity(512);
    let _ = (&mut stream).take(2048).read_to_end(&mut buf);
    if buf.is_empty() {
        return false;
    }
    let resp = String::from_utf8_lossy(&buf);
    let is_http_200 = resp.starts_with("HTTP/1.1 200") || resp.starts_with("HTTP/1.0 200");
    is_http_200 && resp.contains("\"projects_dir\"")
}

fn probe_unauthenticated_local_backend(port: u16) -> bool {
    if !probe_local_health(port) {
        return false;
    }
    let Ok(mut stream) =
        TcpStream::connect_timeout(&backend_socket_addr(port), Duration::from_millis(350))
    else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(450)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(400)));
    let req = format!(
        "GET /api/benchmarks HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\n\r\n",
        BACKEND_HOST, port
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = Vec::with_capacity(256);
    let _ = (&mut stream).take(512).read_to_end(&mut buf);
    let resp = String::from_utf8_lossy(&buf);
    resp.starts_with("HTTP/1.1 200") || resp.starts_with("HTTP/1.0 200")
}

fn request_graceful_backend_shutdown(port: u16, token: Option<&str>) -> bool {
    let Some(tok) = token.filter(|t| !t.trim().is_empty()) else {
        return false;
    };
    let Ok(mut stream) =
        TcpStream::connect_timeout(&backend_socket_addr(port), Duration::from_millis(350))
    else {
        return false;
    };
    // Allow sufficient time for active HFSS/Planar COM worker teardown before hard termination.
    let _ = stream.set_read_timeout(Some(Duration::from_secs(12)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(400)));
    let req = format!(
        "POST /api/internal/shutdown HTTP/1.1\r\nHost: {}:{}\r\nX-RF-Auth: {}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        BACKEND_HOST, port, tok
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = Vec::with_capacity(256);
    let read_res = (&mut stream).take(512).read_to_end(&mut buf);
    if let Err(ref e) = read_res {
        if matches!(
            e.kind(),
            std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
        ) {
            return false;
        }
    }
    if buf.is_empty() {
        return true;
    }
    let resp = String::from_utf8_lossy(&buf);
    resp.starts_with("HTTP/1.1 200") || resp.starts_with("HTTP/1.0 200")
}

fn kill_child_tree(child: &mut Child, port: u16, token: Option<&str>) {
    let pid = child.id();
    // 1. Attempt authenticated graceful HTTP shutdown first so FastAPI lifespan
    //    cleanly tears down active HFSS/Planar COM sessions and flushes SQLite WAL.
    if request_graceful_backend_shutdown(port, token) {
        for _ in 0..25 {
            if matches!(child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .creation_flags(CREATE_NO_WINDOW)
            .status();
    }
    #[cfg(unix)]
    {
        // Child was spawned in its own process group (pgid == pid); send SIGTERM first and allow graceful shutdown
        let pgid = format!("-{}", pid);
        let _ = Command::new("kill").args(["-TERM", &pgid]).status();
        let mut exited = false;
        for _ in 0..15 {
            if matches!(child.try_wait(), Ok(Some(_))) {
                exited = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        if !exited {
            let _ = Command::new("kill").args(["-KILL", &pgid]).status();
        }
    }
    let _ = child.wait();
}

fn configure_process_group(cmd: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x00000200;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
    }
}

fn open_rotating_log_file(app: &tauri::AppHandle) -> Option<(PathBuf, File)> {
    let log_dir = app
        .path()
        .app_log_dir()
        .unwrap_or_else(|_| std::env::temp_dir().join("rf-filter-designer"));
    if fs::create_dir_all(&log_dir).is_err() {
        return None;
    }
    let log_path = log_dir.join("backend.log");
    if let Ok(meta) = fs::metadata(&log_path) {
        if meta.len() >= MAX_LOG_BYTES {
            let prev_path = log_dir.join("backend.prev.log");
            let _ = fs::remove_file(&prev_path);
            let _ = fs::rename(&log_path, &prev_path);
        }
    }
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .ok()?;
    Some((log_path, file))
}

fn resolve_writable_data_dir(app: &tauri::AppHandle) -> PathBuf {
    let dir = app
        .path()
        .app_local_data_dir()
        .unwrap_or_else(|_| std::env::temp_dir().join("rf-filter-designer-data"));
    let _ = fs::create_dir_all(&dir);
    dir
}

fn read_text_utf16_or_utf8(path: &Path) -> Option<String> {
    let bytes = fs::read(path).ok()?;
    if bytes.is_empty() {
        return None;
    }
    // NSIS Unicode FileWriteUTF16LE writes UTF-16LE (often with BOM FF FE or null high bytes for ASCII).
    let is_utf16le_bom = bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xFE;
    let looks_utf16le = bytes.len() >= 4 && bytes.len() % 2 == 0 && bytes[1] == 0x00 && bytes[3] == 0x00;
    let text = if is_utf16le_bom || looks_utf16le {
        let slice = if is_utf16le_bom { &bytes[2..] } else { &bytes[..] };
        let units: Vec<u16> = slice
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        String::from_utf16_lossy(&units)
    } else {
        String::from_utf8_lossy(&bytes).into_owned()
    };
    let trimmed = text.trim().trim_matches('\u{feff}').trim_matches('\0').trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn resolve_projects_dir(app: &tauri::AppHandle, data_dir: &Path) -> PathBuf {
    // 1. User-updated in-app workspace_settings.json (highest priority)
    let settings_path = data_dir.join(WORKSPACE_SETTINGS_FILE);
    if let Ok(raw) = fs::read_to_string(&settings_path) {
        if let Ok(cfg) = serde_json::from_str::<WorkspaceSettings>(&raw) {
            if let Some(p) = cfg.projects_dir.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let pb = PathBuf::from(p);
                let _ = fs::create_dir_all(&pb);
                return pb;
            }
        }
    }
    // 2. Folder chosen during Windows NSIS installation wizard
    let nsis_path = data_dir.join(NSIS_PROJECTS_DIR_FILE);
    if let Some(p) = read_text_utf16_or_utf8(&nsis_path) {
        let pb = PathBuf::from(p);
        let _ = fs::create_dir_all(&pb);
        return pb;
    }
    // 3. Visible default in user's Documents folder instead of hidden AppData
    let default_dir = app
        .path()
        .document_dir()
        .ok()
        .map(|d| d.join("RF Filter Designer"))
        .unwrap_or_else(|| data_dir.join("projects"));
    let _ = fs::create_dir_all(&default_dir);
    default_dir
}

fn persist_projects_dir(data_dir: &Path, projects_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(data_dir).map_err(|e| e.to_string())?;
    let settings_path = data_dir.join(WORKSPACE_SETTINGS_FILE);
    let mut root_obj = fs::read_to_string(&settings_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();
    root_obj.insert(
        "projects_dir".to_string(),
        serde_json::Value::String(projects_dir.to_string_lossy().into_owned()),
    );
    let payload = serde_json::to_string_pretty(&serde_json::Value::Object(root_obj))
        .map_err(|e| e.to_string())?;
    let tmp_path = data_dir.join(format!("{}.{}.tmp", WORKSPACE_SETTINGS_FILE, std::process::id()));
    fs::write(&tmp_path, payload).map_err(|e| e.to_string())?;
    if let Err(err) = fs::rename(&tmp_path, &settings_path) {
        let _ = fs::remove_file(&settings_path);
        if let Err(err2) = fs::rename(&tmp_path, &settings_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("Failed to replace {}: {} / {}", settings_path.display(), err, err2));
        }
    }
    Ok(())
}

fn resolve_standalone_sidecar(app: &tauri::AppHandle) -> Option<PathBuf> {
    let bin_name = if cfg!(windows) {
        "rf-filter-backend.exe"
    } else {
        "rf-filter-backend"
    };
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(res_dir) = app.path().resource_dir() {
        candidates.push(res_dir.join("rf-filter-backend").join(bin_name));
        candidates.push(res_dir.join("backend").join(bin_name));
    }
    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(parent) = exe_path.parent() {
            candidates.push(parent.join("rf-filter-backend").join(bin_name));
            candidates.push(parent.join("resources").join("rf-filter-backend").join(bin_name));
            candidates.push(parent.join("backend").join(bin_name));
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

fn resolve_backend_dir(app: &tauri::AppHandle) -> Option<PathBuf> {
    // 1. Packaged Tauri resource directory (installed bundle)
    if let Ok(res_dir) = app.path().resource_dir() {
        let bundled = res_dir.join("backend");
        if bundled.exists() {
            return Some(bundled);
        }
    }
    // 2. Executable sibling resource folder
    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(parent) = exe_path.parent() {
            let sibling = parent.join("backend");
            if sibling.exists() {
                return Some(sibling);
            }
        }
    }
    // 3. Development workspace fallback (frontend -> ../backend)
    if let Ok(cwd) = std::env::current_dir() {
        for candidate in [cwd.join("..").join("backend"), cwd.join("backend")] {
            if candidate.join("pyproject.toml").exists() {
                return Some(candidate);
            }
        }
    }
    None
}

fn spawn_local_backend(
    app: &tauri::AppHandle,
    port: u16,
    api_token: &str,
) -> Result<(Child, Option<String>, PathBuf, PathBuf), String> {
    let data_dir = resolve_writable_data_dir(app);
    let projects_dir = resolve_projects_dir(app, &data_dir);
    let port_str = port.to_string();

    let (mut cmd, launch_desc) = if let Some(sidecar_exe) = resolve_standalone_sidecar(app) {
        let mut c = Command::new(&sidecar_exe);
        c.args(["--host", BACKEND_HOST, "--port", &port_str, "--no-browser"]);
        if let Some(sidecar_dir) = sidecar_exe.parent() {
            c.current_dir(sidecar_dir);
        }
        (c, format!("{:?}", sidecar_exe))
    } else {
        let backend_dir = resolve_backend_dir(app).ok_or_else(|| {
            "Unable to locate bundled rf-filter-backend executable or workspace 'backend' directory.".to_string()
        })?;
        let venv_python = backend_dir.join(if cfg!(windows) {
            ".venv/Scripts/python.exe"
        } else {
            ".venv/bin/python"
        });
        let mut c = if venv_python.exists() {
            let mut p = Command::new(&venv_python);
            p.args([
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                BACKEND_HOST,
                "--port",
                &port_str,
            ]);
            p
        } else {
            let mut p = Command::new("uv");
            p.args([
                "run",
                "uvicorn",
                "app.main:app",
                "--host",
                BACKEND_HOST,
                "--port",
                &port_str,
            ]);
            p
        };
        c.current_dir(&backend_dir);
        (c, format!("{:?}", backend_dir))
    };

    let install_flavor = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("uninstall.exe").is_file()))
        .map(|is_nsis| if is_nsis { "desktop_nsis" } else { "desktop_msi" })
        .unwrap_or("desktop_nsis");

    cmd.env("PYTHONUNBUFFERED", "1");
    cmd.env("RF_OFFLINE_DESKTOP", "1");
    cmd.env("RF_APP_VERSION", env!("CARGO_PKG_VERSION"));
    cmd.env("RF_INSTALL_FLAVOR", install_flavor);
    cmd.env("RF_DATA_DIR", &data_dir);
    cmd.env("RF_PROJECTS_DIR", &projects_dir);
    cmd.env("RF_API_TOKEN", api_token);
    configure_process_group(&mut cmd);

    let log_path_str = if let Some((path, file)) = open_rotating_log_file(app) {
        if let Ok(err_file) = file.try_clone() {
            cmd.stdout(Stdio::from(file));
            cmd.stderr(Stdio::from(err_file));
        } else {
            cmd.stdout(Stdio::from(file));
            cmd.stderr(Stdio::null());
        }
        Some(path.to_string_lossy().into_owned())
    } else {
        cmd.stdout(Stdio::null());
        cmd.stderr(Stdio::null());
        None
    };

    let child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn local backend from {}: {}", launch_desc, e))?;
    Ok((child, log_path_str, data_dir, projects_dir))
}

fn shutdown_managed_backend(app: &tauri::AppHandle) {
    let state = app.state::<ManagedProcesses>();
    state.shutting_down.store(true, Ordering::SeqCst);
    state.startup_in_progress.store(false, Ordering::SeqCst);
    let port = state.port.lock().map(|g| *g).unwrap_or(DEFAULT_BACKEND_PORT);
    let token = state.api_token.lock().ok().and_then(|g| g.clone());
    if let Ok(mut guard) = state.backend.lock() {
        if let Some(mut child) = guard.take() {
            kill_child_tree(&mut child, port, token.as_deref());
        }
    };
    #[cfg(target_os = "windows")]
    if let Ok(mut job_guard) = state.backend_job.lock() {
        *job_guard = None;
    };
}

#[tauri::command]
fn open_projects_dir(
    path: Option<String>,
    app: tauri::AppHandle,
    state: tauri::State<'_, ManagedProcesses>,
) -> Result<String, String> {
    let managed_dir = state
        .projects_dir
        .lock()
        .ok()
        .and_then(|g| g.clone())
        .unwrap_or_else(|| {
            let dd = resolve_writable_data_dir(&app);
            resolve_projects_dir(&app, &dd).to_string_lossy().into_owned()
        });
    let explicit_target = path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let is_explicit = explicit_target.is_some();
    let target = explicit_target.unwrap_or_else(|| managed_dir.trim().to_string());

    // Trim first, then reject UNC network paths (\\, //, \\?\UNC\, //?/UNC/, mixed slashes)
    let norm = target.replace('/', "\\");
    let norm_upper = norm.to_ascii_uppercase();
    if norm.starts_with("\\\\") || norm_upper.starts_with("\\\\?\\UNC\\") {
        return Err("不允许打开远程 UNC 网络路径。".to_string());
    }

    let target_pb = PathBuf::from(&target);
    let managed_pb = PathBuf::from(managed_dir.trim());
    let is_managed_dir = !is_explicit || target_pb == managed_pb;
    if is_managed_dir && !target_pb.exists() {
        fs::create_dir_all(&target_pb)
            .map_err(|e| format!("无法创建工程目录 {}: {}", target, e))?;
    }
    if !target_pb.is_dir() {
        return Err(format!("目标路径不是有效目录: {}", target));
    }

    #[cfg(target_os = "windows")]
    {
        Command::new("explorer.exe")
            .arg(&target_pb)
            .spawn()
            .map_err(|e| format!("无法打开文件夹 {}: {}", target, e))?;
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(&target_pb)
            .spawn()
            .map_err(|e| format!("Unable to open folder {}: {}", target, e))?;
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        Command::new("xdg-open")
            .arg(&target_pb)
            .spawn()
            .map_err(|e| format!("Unable to open folder {}: {}", target, e))?;
    }
    Ok(target)
}

#[tauri::command]
fn pick_projects_dir(
    initial_dir: Option<String>,
    app: tauri::AppHandle,
    state: tauri::State<'_, ManagedProcesses>,
) -> Result<Option<String>, String> {
    let data_dir = resolve_writable_data_dir(&app);
    let start_dir = initial_dir
        .filter(|s| !s.trim().is_empty())
        .or_else(|| state.projects_dir.lock().ok().and_then(|g| g.clone()))
        .unwrap_or_else(|| resolve_projects_dir(&app, &data_dir).to_string_lossy().into_owned());

    #[cfg(target_os = "windows")]
    {
        let owner_hwnd = app
            .get_webview_window("main")
            .and_then(|w| w.hwnd().ok())
            .map(|h| h.0 as *mut std::ffi::c_void)
            .unwrap_or(std::ptr::null_mut());
        let chosen_opt = win_native::pick_folder_dialog(
            "请选择滤波器工程文件默认保存文件夹",
            &start_dir,
            owner_hwnd,
        )?;
        let Some(chosen) = chosen_opt else {
            return Ok(None);
        };
        let norm = chosen.trim().replace('/', "\\");
        let norm_upper = norm.to_ascii_uppercase();
        if norm.starts_with("\\\\") || norm_upper.starts_with("\\\\?\\UNC\\") {
            return Err("不允许将远程 UNC 网络路径设为工程保存目录。".to_string());
        }
        let chosen_pb = PathBuf::from(chosen.trim());
        if chosen_pb.parent().is_none() {
            return Err("不允许将磁盘根目录直接设为工程保存目录，请选择子文件夹。".to_string());
        }
        fs::create_dir_all(&chosen_pb)
            .map_err(|e| format!("无法创建所选目录 {}: {}", chosen, e))?;
        persist_projects_dir(&data_dir, &chosen_pb)?;
        let chosen_clean = chosen.trim().to_string();
        if let Ok(mut pd_guard) = state.projects_dir.lock() {
            *pd_guard = Some(chosen_clean.clone());
        }
        Ok(Some(chosen_clean))
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (start_dir, state);
        Err("Native folder picker is implemented for Windows desktop builds.".to_string())
    }
}

#[tauri::command]
async fn backend_status(state: tauri::State<'_, ManagedProcesses>) -> Result<BackendStatus, String> {
    let port = state.port.lock().map(|g| *g).unwrap_or(DEFAULT_BACKEND_PORT);
    let external_backend = state
        .external_backend
        .lock()
        .map(|g| *g)
        .unwrap_or(false);
    let log_path = state.log_path.lock().ok().and_then(|g| g.clone());
    let data_dir = state.data_dir.lock().ok().and_then(|g| g.clone());
    let projects_dir = state.projects_dir.lock().ok().and_then(|g| g.clone());
    let api_token = state.api_token.lock().ok().and_then(|g| g.clone());

    if external_backend {
        let running = tauri::async_runtime::spawn_blocking(move || probe_local_health(port))
            .await
            .unwrap_or(false);
        let startup_error = if running {
            None
        } else {
            Some(format!(
                "External backend at {} is no longer reachable.",
                backend_base_url(port)
            ))
        };
        return Ok(BackendStatus {
            running,
            base_url: backend_base_url(port),
            startup_error,
            external_backend: true,
            log_path,
            data_dir,
            projects_dir,
            api_token: None,
        });
    }

    let mut exited_msg: Option<String> = None;
    let startup_busy = state.startup_in_progress.load(Ordering::SeqCst);
    let running = if startup_busy {
        // Do not reap/clear child while the startup monitor thread supervises attempt-0 port retry
        state
            .backend
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false)
    } else if let Ok(mut guard) = state.backend.lock() {
        match guard.as_mut() {
            Some(child) => match child.try_wait() {
                Ok(None) => true,
                Ok(Some(status)) => {
                    let log_hint = log_path
                        .as_deref()
                        .map(|p| format!(" (see log: {})", p))
                        .unwrap_or_default();
                    exited_msg = Some(format!(
                        "Local backend exited unexpectedly with status {}{}",
                        status, log_hint
                    ));
                    *guard = None;
                    false
                }
                Err(e) => {
                    exited_msg = Some(format!("Failed to query backend process state: {}", e));
                    false
                }
            },
            None => false,
        }
    } else {
        false
    };

    if let Some(msg) = exited_msg {
        if let Ok(mut err_guard) = state.startup_error.lock() {
            *err_guard = Some(msg);
        }
    }

    let mut startup_error = state
        .startup_error
        .lock()
        .ok()
        .and_then(|g| g.clone());

    // Clear sticky startup_error if the managed child subsequently passes authenticated health check
    if running && startup_error.is_some() {
        if let Some(tok_probe) = api_token.clone() {
            let auth_ok = tauri::async_runtime::spawn_blocking(move || {
                probe_authenticated_local_backend(port, &tok_probe)
            })
            .await
            .unwrap_or(false);
            if auth_ok {
                if let Ok(mut err_guard) = state.startup_error.lock() {
                    *err_guard = None;
                }
                startup_error = None;
            }
        }
    }

    Ok(BackendStatus {
        running,
        base_url: backend_base_url(port),
        startup_error,
        external_backend: false,
        log_path,
        data_dir,
        projects_dir,
        api_token,
    })
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .manage(ManagedProcesses {
            backend: Mutex::new(None),
            #[cfg(target_os = "windows")]
            backend_job: Mutex::new(None),
            port: Mutex::new(DEFAULT_BACKEND_PORT),
            external_backend: Mutex::new(false),
            startup_error: Mutex::new(None),
            log_path: Mutex::new(None),
            data_dir: Mutex::new(None),
            projects_dir: Mutex::new(None),
            api_token: Mutex::new(None),
            startup_in_progress: AtomicBool::new(false),
            shutting_down: AtomicBool::new(false),
        })
        .invoke_handler(tauri::generate_handler![
            backend_status,
            open_projects_dir,
            pick_projects_dir
        ])
        .setup(|app| {
            let state = app.state::<ManagedProcesses>();
            let has_bundled_sidecar = resolve_standalone_sidecar(app.handle()).is_some();
            let allow_external_reuse = (!has_bundled_sidecar && cfg!(debug_assertions))
                || std::env::var("RF_REUSE_EXTERNAL_BACKEND").as_deref() == Ok("1");
            if allow_external_reuse && probe_unauthenticated_local_backend(DEFAULT_BACKEND_PORT) {
                // Reuse an already-healthy, unauthenticated dev backend on 127.0.0.1:8000
                if let Ok(mut port_guard) = state.port.lock() {
                    *port_guard = DEFAULT_BACKEND_PORT;
                }
                if let Ok(mut ext_guard) = state.external_backend.lock() {
                    *ext_guard = true;
                }
            } else {
                let chosen_port = pick_available_port();
                let token = generate_ephemeral_token();
                if let Ok(mut port_guard) = state.port.lock() {
                    *port_guard = chosen_port;
                }
                if let Ok(mut tok_guard) = state.api_token.lock() {
                    *tok_guard = Some(token.clone());
                }
                match spawn_local_backend(app.handle(), chosen_port, &token) {
                    Ok((child, log_path, data_dir, projects_dir)) => {
                        #[cfg(target_os = "windows")]
                        if let Some(job_guard) = win_native::WinJobGuard::attach_child(&child) {
                            if let Ok(mut jg) = state.backend_job.lock() {
                                *jg = Some(job_guard);
                            }
                        }
                        if let Ok(mut guard) = state.backend.lock() {
                            *guard = Some(child);
                        }
                        state.startup_in_progress.store(true, Ordering::SeqCst);
                        if let Ok(mut lp_guard) = state.log_path.lock() {
                            *lp_guard = log_path;
                        }
                        if let Ok(mut dd_guard) = state.data_dir.lock() {
                            *dd_guard = Some(data_dir.to_string_lossy().into_owned());
                        }
                        if let Ok(mut pd_guard) = state.projects_dir.lock() {
                            *pd_guard = Some(projects_dir.to_string_lossy().into_owned());
                        }
                        // Monitor authenticated startup health on a background thread (up to 30 s per attempt,
                        // retrying once on a fresh port if the child exits early with non-zero status).
                        let app_handle = app.handle().clone();
                        let auth_token = token.clone();
                        std::thread::spawn(move || {
                            struct StartupGuard(tauri::AppHandle);
                            impl Drop for StartupGuard {
                                fn drop(&mut self) {
                                    let st = self.0.state::<ManagedProcesses>();
                                    st.startup_in_progress.store(false, Ordering::SeqCst);
                                }
                            }
                            let _startup_guard = StartupGuard(app_handle.clone());
                            let mut active_port = chosen_port;
                            for attempt in 0..2u8 {
                                let mut retry_on_fresh_port = false;
                                for _ in 0..120 {
                                    let st = app_handle.state::<ManagedProcesses>();
                                    if st.shutting_down.load(Ordering::SeqCst) {
                                        return;
                                    }
                                    if probe_authenticated_local_backend(active_port, &auth_token) {
                                        if let Ok(mut err_guard) = st.startup_error.lock() {
                                            *err_guard = None;
                                        }
                                        return;
                                    }
                                    let mut early_exit: Option<(Option<i32>, String)> = None;
                                    let mut monitor_err: Option<String> = None;
                                    if let Ok(mut guard) = st.backend.lock() {
                                        if let Some(child_ref) = guard.as_mut() {
                                            match child_ref.try_wait() {
                                                Ok(Some(status)) => {
                                                    let exit_code = status.code();
                                                    let msg = format!(
                                                        "Local backend exited during startup with status: {}",
                                                        status
                                                    );
                                                    *guard = None;
                                                    early_exit = Some((exit_code, msg));
                                                }
                                                Ok(None) => {}
                                                Err(e) => {
                                                    monitor_err = Some(format!(
                                                        "Failed to monitor backend startup: {}",
                                                        e
                                                    ));
                                                }
                                            }
                                        } else {
                                            return;
                                        }
                                    }
                                    if let Some(msg) = monitor_err {
                                        eprintln!("[RF Filter Designer] {}", msg);
                                        if let Ok(mut err_guard) = st.startup_error.lock() {
                                            *err_guard = Some(msg);
                                        }
                                        return;
                                    }
                                    if let Some((exit_code, msg)) = early_exit {
                                        if st.shutting_down.load(Ordering::SeqCst) {
                                            return;
                                        }
                                        let non_zero = exit_code != Some(0);
                                        if non_zero && attempt == 0 {
                                            eprintln!(
                                                "[RF Filter Designer] {} on port {}; retrying once on a fresh port.",
                                                msg, active_port
                                            );
                                            #[cfg(target_os = "windows")]
                                            if let Ok(mut jg) = st.backend_job.lock() {
                                                *jg = None;
                                            }
                                            let fresh_port = pick_available_port_excluding(Some(active_port));
                                            if let Ok(mut pg) = st.port.lock() {
                                                *pg = fresh_port;
                                            }
                                            match spawn_local_backend(&app_handle, fresh_port, &auth_token) {
                                                Ok((mut new_child, new_log, new_dd, new_pd)) => {
                                                    let mut aborted_for_shutdown = false;
                                                    if let Ok(mut bg) = st.backend.lock() {
                                                        if st.shutting_down.load(Ordering::SeqCst) {
                                                            kill_child_tree(&mut new_child, fresh_port, Some(&auth_token));
                                                            aborted_for_shutdown = true;
                                                        } else {
                                                            #[cfg(target_os = "windows")]
                                                            if let Some(job_guard) = win_native::WinJobGuard::attach_child(&new_child) {
                                                                if let Ok(mut jg) = st.backend_job.lock() {
                                                                    *jg = Some(job_guard);
                                                                }
                                                            }
                                                            *bg = Some(new_child);
                                                        }
                                                    }
                                                    if aborted_for_shutdown {
                                                        return;
                                                    }
                                                    if let Ok(mut lg) = st.log_path.lock() {
                                                        *lg = new_log;
                                                    }
                                                    if let Ok(mut ddg) = st.data_dir.lock() {
                                                        *ddg = Some(new_dd.to_string_lossy().into_owned());
                                                    }
                                                    if let Ok(mut pdg) = st.projects_dir.lock() {
                                                        *pdg = Some(new_pd.to_string_lossy().into_owned());
                                                    }
                                                    active_port = fresh_port;
                                                    retry_on_fresh_port = true;
                                                    break;
                                                }
                                                Err(spawn_err) => {
                                                    eprintln!("[RF Filter Designer] Retry spawn failed: {}", spawn_err);
                                                    if let Ok(mut err_guard) = st.startup_error.lock() {
                                                        *err_guard = Some(spawn_err);
                                                    }
                                                    return;
                                                }
                                            }
                                        } else {
                                            eprintln!("[RF Filter Designer] {}", msg);
                                            if let Ok(mut err_guard) = st.startup_error.lock() {
                                                *err_guard = Some(msg);
                                            }
                                            return;
                                        }
                                    }
                                    std::thread::sleep(Duration::from_millis(250));
                                }
                                if retry_on_fresh_port {
                                    continue;
                                }
                                // Final authenticated health check before declaring startup timeout
                                if probe_authenticated_local_backend(active_port, &auth_token) {
                                    let st = app_handle.state::<ManagedProcesses>();
                                    if let Ok(mut err_guard) = st.startup_error.lock() {
                                        *err_guard = None;
                                    }
                                    return;
                                }
                                let st = app_handle.state::<ManagedProcesses>();
                                let log_hint = st
                                    .log_path
                                    .lock()
                                    .ok()
                                    .and_then(|g| g.clone())
                                    .map(|p| format!(" (see log: {})", p))
                                    .unwrap_or_default();
                                if let Ok(mut err_guard) = st.startup_error.lock() {
                                    if err_guard.is_none() {
                                        *err_guard = Some(format!(
                                            "Local backend failed to respond on port {} within 30s{}",
                                            active_port, log_hint
                                        ));
                                    }
                                }
                                // Terminate unresponsive child cleanly so running=true and startup_error never contradict
                                shutdown_managed_backend(&app_handle);
                                return;
                            }
                        });
                    }
                    Err(err) => {
                        eprintln!("[RF Filter Designer] Backend startup error: {}", err);
                        if let Ok(mut guard) = state.startup_error.lock() {
                            *guard = Some(err);
                        }
                    }
                }
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building RF Filter Designer desktop app");

    app.run(|app_handle, event| {
        match event {
            tauri::RunEvent::WindowEvent {
                label,
                event: tauri::WindowEvent::Destroyed,
                ..
            } => {
                if label == "main" || app_handle.webview_windows().is_empty() {
                    shutdown_managed_backend(app_handle);
                }
            }
            tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit => {
                shutdown_managed_backend(app_handle);
            }
            _ => {}
        }
    });
}
