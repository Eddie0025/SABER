import os
import time
import platform
import threading
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any

logger = logging.getLogger("SABER_FSIndexer")

ACCESS_MODES = ("autonomous", "hybrid", "restricted")

SKIP_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    ".Trash",
    "$RECYCLE.BIN",
    "System Volume Information",
    "Caches",
    "Cache",
    "Logs",
    "TemporaryItems",
}


def get_default_scan_roots() -> List[str]:
    """Return cross-platform default root directories for Mac and Windows."""
    home = str(Path.home())
    system = platform.system()
    roots = [home]
    if system == "Windows":
        # Include other existing drive roots if desired, keeping home primary
        for letter in "DEFGHIJKLMNOPQRSTUVWXYZ":
            drive = f"{letter}:\\"
            if os.path.exists(drive):
                roots.append(drive)
    return roots


class SystemTreeIndexer:
    """
    Cross-platform (macOS & Windows) background file & folder tree indexer.
    Builds a tree graph of files/folders and refreshes it periodically.
    """

    def __init__(
        self,
        roots: Optional[List[str]] = None,
        refresh_interval: int = 20,
        max_depth: int = 4,
        max_entries: int = 8000,
    ):
        self.roots = roots or get_default_scan_roots()
        self.refresh_interval = max(5, int(refresh_interval))
        self.max_depth = max_depth
        self.max_entries = max_entries

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.tree: Dict[str, Any] = {"roots": [], "total_files": 0, "total_dirs": 0, "last_updated": None}
        self.is_scanning: bool = False
        self.enabled: bool = False

    def _scan_dir(self, path: str, depth: int, counter: List[int]) -> Optional[Dict[str, Any]]:
        if self._stop_event.is_set() or counter[0] >= self.max_entries:
            return None

        name = os.path.basename(path) or path
        node: Dict[str, Any] = {
            "name": name,
            "path": path,
            "type": "dir",
            "children": [],
        }
        counter[0] += 1
        counter[2] += 1  # total_dirs

        if depth >= self.max_depth:
            return node

        try:
            with os.scandir(path) as it:
                entries = sorted(it, key=lambda e: (not e.is_dir(follow_symlinks=False), e.name.lower()))
        except (PermissionError, OSError):
            return node

        for entry in entries:
            if self._stop_event.is_set() or counter[0] >= self.max_entries:
                break
            ename = entry.name
            if ename in SKIP_DIRS or ename.startswith(".Spotlight") or ename.startswith(".fseventsd"):
                continue
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:
                continue

            if is_dir:
                child = self._scan_dir(entry.path, depth + 1, counter)
                if child is not None:
                    node["children"].append(child)
            else:
                try:
                    st = entry.stat(follow_symlinks=False)
                    size = st.st_size
                    mtime = st.st_mtime
                except OSError:
                    size = 0
                    mtime = 0
                node["children"].append({
                    "name": ename,
                    "path": entry.path,
                    "type": "file",
                    "size": size,
                    "mtime": mtime,
                })
                counter[0] += 1
                counter[1] += 1  # total_files

        return node

    def scan_once(self) -> Dict[str, Any]:
        """Run a full scan across configured roots and update the cached tree."""
        self.is_scanning = True
        try:
            # counter = [total_nodes, total_files, total_dirs]
            counter = [0, 0, 0]
            root_nodes = []
            for root in self.roots:
                if os.path.exists(root):
                    node = self._scan_dir(root, 0, counter)
                    if node is not None:
                        root_nodes.append(node)

            snapshot = {
                "roots": root_nodes,
                "total_files": counter[1],
                "total_dirs": counter[2],
                "last_updated": time.time(),
                "platform": platform.system(),
            }
            with self._lock:
                self.tree = snapshot
            return snapshot
        finally:
            self.is_scanning = False

    def get_tree(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.tree, is_scanning=self.is_scanning, enabled=self.enabled)

    def set_roots(self, roots: List[str]):
        """Update scan roots (e.g., OS-authorized folders) and clear stale cache."""
        valid = [str(r) for r in roots if r and os.path.exists(str(r))]
        if valid:
            with self._lock:
                self.roots = valid

    def _run_loop(self):
        while not self._stop_event.is_set():
            if self.enabled:
                try:
                    self.scan_once()
                except Exception as e:
                    logger.error(f"System tree scan error: {e}")
            self._stop_event.wait(self.refresh_interval)

    def start(self):
        """Enable scanning and start the background refresh loop."""
        self.enabled = True
        if self._thread is None or not self._thread.is_alive():
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()
        else:
            # Trigger an immediate scan in a background thread
            threading.Thread(target=self.scan_once, daemon=True).start()

    def stop(self):
        """Disable scanning and stop the background thread."""
        self.enabled = False
        self._stop_event.set()
