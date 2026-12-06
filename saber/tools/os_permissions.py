import os
import platform
import subprocess
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any

logger = logging.getLogger("SABER_OSPermissions")


def get_protected_user_folders() -> List[str]:
    """Return standard user directories that macOS TCC / Windows Defender may protect."""
    home = Path.home()
    candidates = [
        home,
        home / "Desktop",
        home / "Documents",
        home / "Downloads",
    ]
    return [str(p) for p in candidates if p.exists()]


def probe_os_access(roots: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Check which directories the OS currently allows this process to list/read.
    Returns granted, blocked, and platform info.
    """
    targets = roots if roots else get_protected_user_folders()
    granted: List[str] = []
    blocked: List[str] = []

    for path in targets:
        if not os.path.exists(path):
            continue
        try:
            with os.scandir(path) as it:
                next(it, None)
            granted.append(path)
        except (PermissionError, OSError):
            blocked.append(path)

    return {
        "platform": platform.system(),
        "granted": granted,
        "blocked": blocked,
        "has_blocked": len(blocked) > 0,
    }


def request_native_folder_access(window: Any = None, initial_dir: Optional[str] = None) -> List[str]:
    """
    Trigger the native OS folder selection/permission dialog (macOS NSOpenPanel / Windows IFileOpenDialog)
    so the OS itself prompts the user and grants real filesystem access.
    """
    start_dir = initial_dir or str(Path.home())

    if window is not None:
        try:
            import webview
            dialog_type = getattr(getattr(webview, "FileDialog", None), "FOLDER", None)
            if dialog_type is None:
                dialog_type = webview.FOLDER_DIALOG
            result = window.create_file_dialog(
                dialog_type,
                directory=start_dir,
                allow_multiple=True,
            )
            if result:
                return [str(p) for p in result if os.path.exists(str(p))]
            return []
        except Exception as e:
            logger.warning(f"pywebview native dialog failed, trying OS fallback: {e}")

    system = platform.system()
    if system == "Darwin":
        try:
            script = (
                f'POSIX path of (choose folder with prompt "SABER requests access to scan and manage files:" '
                f'default location POSIX file "{start_dir}")'
            )
            res = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=60)
            if res.returncode == 0 and res.stdout.strip():
                chosen = res.stdout.strip().rstrip("/") or "/"
                return [chosen]
        except Exception as e:
            logger.warning(f"macOS osascript folder dialog failed: {e}")
    elif system == "Windows":
        try:
            ps_script = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                "$f = New-Object System.Windows.Forms.FolderBrowserDialog; "
                "$f.Description = 'SABER requests access to scan and manage files'; "
                f"$f.SelectedPath = '{start_dir}'; "
                "if ($f.ShowDialog() -eq 'OK') { Write-Output $f.SelectedPath }"
            )
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if res.returncode == 0 and res.stdout.strip():
                return [res.stdout.strip()]
        except Exception as e:
            logger.warning(f"Windows folder dialog failed: {e}")

    return []


def open_os_privacy_settings() -> Dict[str, Any]:
    """
    Open the OS's native privacy/filesystem permission settings pane
    on macOS (Privacy & Security -> Full Disk Access) or Windows (File System Privacy).
    """
    system = platform.system()
    try:
        if system == "Darwin":
            subprocess.Popen(["open", "x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles"])
            return {"status": "opened", "platform": "Darwin"}
        elif system == "Windows":
            subprocess.Popen(["cmd", "/c", "start", "ms-settings:privacy-broadfilesystemaccess"], shell=False)
            return {"status": "opened", "platform": "Windows"}
        return {"status": "unsupported", "platform": system}
    except Exception as e:
        logger.error(f"Failed to open OS privacy settings: {e}")
        return {"status": "error", "error": str(e), "platform": system}
