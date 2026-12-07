#!/usr/bin/env python3
"""
SABER Web UI Server
Pure Python HTTP server serving the ChatGPT/Claude-style Web UI with dual mode:
- Live Mode: Connects to saber.orchestrator.Orchestrator when models are loaded.
- High-Fidelity Simulation Mode: Generates dynamic, realistic reasoning & answers for testing.
"""

import os
import sys
import site
import json
import time
import argparse
import logging
import uuid
import queue
import threading
import mimetypes
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

from saber.tools.fs_indexer import SystemTreeIndexer, ACCESS_MODES
from saber.tools.os_permissions import (
    probe_os_access,
    request_native_folder_access,
    open_os_privacy_settings,
)

# Try importing live SABER engine
LIVE_SABER_AVAILABLE = False
orchestrator_instance = None
native_window = None
model_loading = False

try:
    from saber.specialist import SpecialistEngine
    from saber.orchestrator import Orchestrator
    from saber.context import SessionContext
    
    # We will initialize lazily if requested
    LIVE_SABER_AVAILABLE = True
except Exception:
    LIVE_SABER_AVAILABLE = False

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_WEB_CANDIDATES = [
    os.path.join(_BASE_DIR, "web"),
    os.path.join(sys.prefix, "share", "saber", "web"),
    os.path.join(site.USER_BASE, "share", "saber", "web"),
]
WEB_DIR = next((p for p in _WEB_CANDIDATES if os.path.isdir(p)), _WEB_CANDIDATES[0])
SETTINGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saber", "app_settings.json")

# Global Application State
APP_SETTINGS = {
    "temperature": 0.7,
    "model_path": "mlx-community/Qwen3-8B-4bit",
    "access_mode": "hybrid",          # "autonomous" | "hybrid" | "restricted"
    "permission_prompted": False,     # Ask once on first load, modifiable in Settings
    "theme": "dark",                  # "dark" (black) | "light" (white)
    "scan_roots": [],                 # OS-authorized folders
    "custom_specialists": []
}

tree_indexer = SystemTreeIndexer(refresh_interval=20)


def load_app_settings():
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            for key in ("temperature", "model_path", "access_mode", "permission_prompted", "theme", "scan_roots"):
                if key in saved:
                    APP_SETTINGS[key] = saved[key]
            if APP_SETTINGS.get("access_mode") not in ACCESS_MODES:
                APP_SETTINGS["access_mode"] = "hybrid"
            if APP_SETTINGS.get("scan_roots"):
                tree_indexer.set_roots(APP_SETTINGS["scan_roots"])
        except Exception as e:
            print(f"Failed to load app settings: {e}")


def save_app_settings():
    try:
        os.makedirs(os.path.dirname(SETTINGS_FILE), exist_ok=True)
        payload = {
            "temperature": APP_SETTINGS["temperature"],
            "model_path": APP_SETTINGS["model_path"],
            "access_mode": APP_SETTINGS["access_mode"],
            "permission_prompted": APP_SETTINGS["permission_prompted"],
            "theme": APP_SETTINGS["theme"],
            "scan_roots": APP_SETTINGS.get("scan_roots", []),
        }
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    except Exception as e:
        print(f"Failed to save app settings: {e}")


def apply_access_mode(mode: str):
    if mode not in ACCESS_MODES:
        raise ValueError(f"Invalid access mode: {mode}")
    APP_SETTINGS["access_mode"] = mode
    if LIVE_SABER_AVAILABLE and orchestrator_instance is not None:
        orchestrator_instance.engine.set_access_mode(mode)
    if mode in ("autonomous", "hybrid") and APP_SETTINGS.get("permission_prompted"):
        tree_indexer.start()
    else:
        tree_indexer.stop()


def load_custom_specialists():
    spec_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saber", "custom_specialists.json")
    if os.path.exists(spec_file):
        try:
            with open(spec_file, "r") as f:
                APP_SETTINGS["custom_specialists"] = json.load(f)
                
            # Inject into config if available
            import saber.config as cfg
            for spec in APP_SETTINGS["custom_specialists"]:
                if spec["name"] not in cfg.SPECIALIST_DOMAINS:
                    cfg.SPECIALIST_DOMAINS.append(spec["name"])
                    cfg.ALL_DOMAINS.append(spec["name"])
                    cfg.BASE_DOMAIN_SYSTEM_PROMPTS[spec["name"]] = spec["prompt"]
                    cfg.DOMAIN_SYSTEM_PROMPTS[spec["name"]] = spec["prompt"] + cfg.TOOL_INSTRUCTIONS
        except Exception as e:
            print(f"Failed to load custom specialists: {e}")

def save_custom_specialists():
    spec_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saber", "custom_specialists.json")
    try:
        with open(spec_file, "w") as f:
            json.dump(APP_SETTINGS["custom_specialists"], f, indent=4)
    except Exception as e:
        print(f"Failed to save custom specialists: {e}")

# Call load at startup
load_app_settings()
load_custom_specialists()
if APP_SETTINGS.get("permission_prompted") and APP_SETTINGS.get("access_mode") in ("autonomous", "hybrid"):
    tree_indexer.start()

def simulate_saber_response(query: str, sentinel_mode: str = "1_sentinel"):
    """
    Generates high-fidelity simulated responses for interactive testing without GPU checkpoints.
    Modes:
    - 'bolt': No sentinel, instant response without reasoning trace.
    - '1_sentinel': Standard 1-pass verification reasoning.
    - '2_sentinel': Deep Thinking with 2-pass multi-stage reflection & verification.
    """
    q_lower = query.lower()
    
    # If bolt mode is selected, zero thinking trace is returned
    if sentinel_mode == "bolt":
        # 1. Casual Chat
        if any(w in q_lower for w in ["hello", "hi", "hey", "how are you", "who are you", "what are you", "thanks"]):
            return {
                "thinking": "",
                "response": "Hello! I am SABER, an AI assistant built for deep technical reasoning, code architecture, and multi-domain problem solving. How can I help you today?"
            }
        
        if any(w in q_lower for w in ["vulnerability", "exploit", "heap", "glibc", "aslr", "xss", "csrf", "double-free", "injection", "kernel"]):
            response = (
                "### Vulnerability Analysis: Glibc Heap Double-Free to RCE\n\n"
                "A **double-free vulnerability** occurs when `free()` is called twice on the same pointer without clearing it. Exploitation in modern `glibc` involves:\n\n"
                "1. **Tcache Poisoning:** A double-freed chunk creates a circular singly-linked list in the thread-local cache bin.\n"
                "2. **Pointer Demangling:** On `glibc >= 2.29`, heap safe linking masks pointers; leaking a heap address reveals the per-thread key.\n"
                "3. **Arbitrary Write:** Overwriting the forward pointer (`fd`) forces subsequent `malloc()` allocations to return an arbitrary target address (such as `__malloc_hook` or a GOT entry), leading to RCE via a one-gadget or ROP payload."
            )
            return {"thinking": "", "response": response}

        return {
            "thinking": "",
            "response": "Processing complete via **Bolt mode** (direct generation). Ensure all system constraints and interfaces are verified for production deployment."
        }

    # 1 Sentinel (Standard) vs 2 Sentinel (Deep Thinking)
    is_deep = (sentinel_mode == "2_sentinel")

    # 1. Casual Chat
    if any(w in q_lower for w in ["hello", "hi", "hey", "how are you", "who are you", "what are you", "thanks"]):
        return {
            "thinking": "",
            "response": "Hello! I am SABER, an AI assistant built for deep technical reasoning, code architecture, and multi-domain problem solving. How can I help you today?"
        }
    
    # 2. Cybersecurity
    if any(w in q_lower for w in ["vulnerability", "exploit", "heap", "glibc", "aslr", "xss", "csrf", "double-free", "injection", "kernel"]):
        if is_deep:
            thinking = (
                "── Pass 1: Initial Reasoning & Threat Model ──\n"
                "1. IDENTIFY: Memory corruption vector in glibc ptmalloc allocator.\n"
                "2. ANALYZE: A double-free condition in glibc >= 2.29 triggers tcache count tampering or fastbin dup.\n"
                "3. HYPOTHESIZE: Bypassing ASLR requires an initial info leak (libc base address) via unsorted bin fd/bk pointers.\n\n"
                "── Pass 2: Sentinel Adversarial Reflection & Constraint Verification ──\n"
                "4. VERIFY: Safe-linking pointer mangling (PROTECT_PTR macro) in glibc 2.32+ verified.\n"
                "5. CROSS-CHECK: Checked __malloc_hook deprecation in glibc 2.34+; fallback target requires exit_funcs or stack frame overwrite.\n"
                "6. CONCLUDE: Formulating verified end-to-end technical explanation."
            )
        else:
            thinking = (
                "1. IDENTIFY: Analyzing memory corruption vector in multi-threaded glibc allocator.\n"
                "2. ANALYZE: A double-free condition creates a circular tcache bin linked list.\n"
                "3. EVALUATE: Leaking libc pointers bypasses ASLR; tcache poisoning overwrites target address.\n"
                "4. CONCLUDE: Formulating structured mitigation and exploitation sequence."
            )
        
        response = (
            "### Vulnerability Analysis: Glibc Heap Double-Free to RCE\n\n"
            "A **double-free vulnerability** occurs when `free()` is invoked twice on the same memory allocation without clearing the dangling pointer. In modern Linux environments (`glibc`), exploitation requires systematically overcoming allocator safeguards:\n\n"
            "#### 1. Heap State Corruption (Tcache Poisoning)\n"
            "- When a chunk is freed twice, it creates a circular linked list within the **Thread Local Cache (tcache)** bin.\n"
            "- In `glibc >= 2.29`, pointer mangling (`PROTECT_PTR`) scrambles the `fd` pointer using a random per-thread key. An attacker must first leak a heap address to compute the demangled key.\n\n"
            "#### 2. ASLR & Memory Leakage\n"
            "- To achieve code execution, the attacker leaks a `libc` base pointer (e.g., by freeing a chunk exceeding the tcache size limit into the `unsorted bin`, where the `fd`/`bk` pointers point into `main_arena`).\n\n"
            "#### 3. Arbitrary Write & Execution Hijack\n"
            "- By modifying the `fd` pointer of the corrupted chunk to point to an arbitrary writable address (e.g., a function pointer or `__free_hook`), subsequent `malloc()` requests return that target address.\n"
            "- Overwriting the target with a one-gadget or ROP payload achieves arbitrary code execution upon the next allocation/free event."
        )
        return {"thinking": thinking, "response": response}
        
    # 3. Medical / Clinical
    if any(w in q_lower for w in ["syndrome", "blood", "patient", "renal", "hypertension", "medical", "disease", "receptor", "drug"]):
        if is_deep:
            thinking = (
                "── Pass 1: Clinical Reasoning & Differential Analysis ──\n"
                "1. IDENTIFY: Low-renin, low-aldosterone hypertension with hypokalemic metabolic alkalosis.\n"
                "2. ANALYZE: Primary suspects are monogenic non-aldosterone mineralocorticoid excess states.\n\n"
                "── Pass 2: Sentinel Biochemical & Pharmacologic Verification ──\n"
                "3. CONTRAST: Liddle syndrome = ENaC gain-of-function; AME = 11β-HSD2 deficiency allowing cortisol MR hyperactivation.\n"
                "4. PHARMACOTHERAPY VERIFICATION: Confirmed Amiloride/Triamterene for Liddle; Spironolactone/Dexamethasone for AME.\n"
                "5. CONCLUDE: Formulating clean clinical table and diagnostic pearls."
            )
        else:
            thinking = (
                "1. IDENTIFY: Evaluating differential diagnosis for low-renin, low-aldosterone hypertension with hypokalemic metabolic alkalosis.\n"
                "2. ANALYZE: Liddle syndrome is an autosomal dominant gain-of-function mutation in ENaC subunit genes.\n"
                "3. CONTRAST: Apparent Mineralocorticoid Excess (AME) involves 11β-HSD2 enzyme deficiency.\n"
                "4. CONCLUDE: Formulating clinical comparison and pharmacotherapeutic distinctions."
            )
        
        response = (
            "### Clinical Differential: Liddle Syndrome vs. Apparent Mineralocorticoid Excess (AME)\n\n"
            "Both conditions present with **low renin**, **low aldosterone**, refractory hypertension, hypokalemia, and metabolic alkalosis, but their molecular mechanisms differ:\n\n"
            "| Feature | Liddle Syndrome | Apparent Mineralocorticoid Excess (AME) |\n"
            "| :--- | :--- | :--- |\n"
            "| **Genetics** | Autosomal Dominant (ENaC subunit mutations) | Autosomal Recessive (11β-HSD2 enzyme mutation) |\n"
            "| **Pathophysiology** | Impaired ENaC degradation $\\rightarrow$ constitutive sodium retention | Inability to convert cortisol to cortisone in the kidney |\n"
            "| **Receptor Action** | Direct sodium hyper-reabsorption in collecting tubule | Cortisol hyper-activates mineralocorticoid receptors (MR) |\n"
            "| **Primary Therapy** | ENaC blockers (**Amiloride**, **Triamterene**) | Potassium-sparing MR antagonists (**Spironolactone**) or Dexamethasone |\n\n"
            "**Key Diagnostic Clue:** Patients with Liddle syndrome do *not* respond to spironolactone because the ENaC channel activation is independent of the mineralocorticoid receptor."
        )
        return {"thinking": thinking, "response": response}

    # 4. General fallback
    if is_deep:
        thinking = (
            "── Pass 1: Architecture & Structural Decomposition ──\n"
            "1. IDENTIFY: Analyzing core structural requirements of the query.\n"
            "2. DECOMPOSE: Breaking down requirements into component specifications and state machines.\n\n"
            "── Pass 2: Sentinel Fault Tolerance & Edge Case Verification ──\n"
            "3. VERIFY: Idempotency keys, timeout handling, and partition boundaries.\n"
            "4. SYNTHESIZE: Formulating optimal implementation strategy."
        )
    else:
        thinking = (
            "1. IDENTIFY: Analyzing core structural requirements of the query.\n"
            "2. DECOMPOSE: Breaking down requirements into component specifications and edge cases.\n"
            "3. SYNTHESIZE: Formulating optimal implementation strategy."
        )
    
    response = (
        "Here is a comprehensive breakdown for your request:\n\n"
        "```python\ndef process_distributed_request(payload: dict) -> dict:\n"
        "    \"\"\"\n    Validates input state and executes idempotent processing.\n    \"\"\"\n"
        "    if not payload.get('id'):\n"
        "        raise ValueError('Missing required identifier')\n        \n"
        "    return {\n        'status': 'SUCCESS',\n        'result': payload\n    }\n```\n\n"
        "### Key Principles:\n"
        "- **Fault Tolerance:** Ensure all state transitions are idempotent with unique request keys.\n"
        "- **Scalability:** Leverage partitioned, horizontal queues to handle high-concurrency loads.\n"
        "- **Observability:** Implement structured trace logging across all execution boundaries."
    )
    return {"thinking": thinking, "response": response}


class SaberWebHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/status":
            is_live = LIVE_SABER_AVAILABLE and orchestrator_instance is not None
            backend = getattr(orchestrator_instance.engine, "backend", None) if is_live else None
            status_data = {
                "mode": "live" if is_live else "simulation",
                "loading": model_loading,
                "live_available": LIVE_SABER_AVAILABLE,
                "model_path": APP_SETTINGS["model_path"],
                "backend": backend,
                "temperature": APP_SETTINGS["temperature"],
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps(status_data).encode("utf-8"))
        elif parsed.path == "/api/fs/tree":
            tree_data = tree_indexer.get_tree()
            tree_data["access_mode"] = APP_SETTINGS["access_mode"]
            tree_data["permission_prompted"] = APP_SETTINGS["permission_prompted"]
            tree_data["os_status"] = probe_os_access(APP_SETTINGS.get("scan_roots") or None)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps(tree_data).encode("utf-8"))
        elif parsed.path == "/api/fs/os_status":
            os_status = probe_os_access(APP_SETTINGS.get("scan_roots") or None)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps(os_status).encode("utf-8"))
        elif parsed.path == "/api/fs/read":
            qs = parse_qs(parsed.query)
            filepath = qs.get("path", [""])[0]
            if APP_SETTINGS["access_mode"] == "restricted":
                self.send_response(403)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "File access is disabled in No Access mode."}).encode("utf-8"))
                return
            from saber.tools.workspace import read_file
            content = read_file(filepath)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps({"path": filepath, "content": content[:20000]}).encode("utf-8"))
        elif parsed.path == "/api/settings":
            # Fetch active specialists from config if available
            active_specialists = []
            try:
                import saber.config as cfg
                active_specialists = cfg.SPECIALIST_DOMAINS
            except Exception:
                pass
                
            response_data = APP_SETTINGS.copy()
            response_data["active_specialists"] = active_specialists
            
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps(response_data).encode("utf-8"))
        else:
            super().do_GET()

    def do_POST(self):
        global orchestrator_instance
        parsed = urlparse(self.path)
        if parsed.path == "/api/chat":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8")
            
            try:
                data = json.loads(body)
                query = data.get("query", "")
                sentinel_mode = data.get("sentinel_mode", "1_sentinel")
                history = data.get("history", [])
                
                # Check if live orchestrator exists
                if LIVE_SABER_AVAILABLE and orchestrator_instance is not None:
                    orchestrator_instance.engine.abort_flag = False
                    # Setup SSE headers
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.close_connection = True
                    
                    q = queue.Queue()
                    
                    def stream_callback(token: str):
                        q.put(token)
                        
                    def worker():
                        context = SessionContext()
                        for msg in history:
                            role = msg.get("role")
                            content = msg.get("content", "")
                            if role in ("user", "assistant") and content:
                                context.add_message(role, content)
                        try:
                            thinking, clean_response = orchestrator_instance.process_with_thinking(
                                query, context, sentinel_mode, temperature=APP_SETTINGS["temperature"], stream_callback=stream_callback
                            )
                            q.put({
                                "__meta__": {
                                    "domain": context.get_metadata("last_domain") or "general",
                                    "thinking": thinking,
                                    "response": clean_response,
                                }
                            })
                        except Exception as e:
                            q.put({"__error__": str(e)})
                        finally:
                            q.put(None) # EOF marker
                            
                    threading.Thread(target=worker, daemon=True).start()
                    
                    while True:
                        token = q.get()
                        if token is None:
                            try:
                                self.wfile.write(b'data: {"done": true}\n\n')
                                self.wfile.flush()
                            except BrokenPipeError:
                                pass
                            break
                        try:
                            if isinstance(token, dict) and "__error__" in token:
                                msg = json.dumps({"error": token["__error__"]})
                            elif isinstance(token, dict) and "__meta__" in token:
                                msg = json.dumps({"meta": token["__meta__"]})
                            else:
                                msg = json.dumps({"token": token})
                            self.wfile.write(f"data: {msg}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except BrokenPipeError:
                            # Client disconnected, abort generation and wake up any stuck threads
                            orchestrator_instance.engine.abort_flag = True
                            orchestrator_instance.engine.tool_action_result = "deny"
                            orchestrator_instance.engine.tool_event.set()
                            break
                        
                else:
                    # Fallback to simulation mode (not streamed)
                    res_data = simulate_saber_response(query, sentinel_mode)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.wfile.write(json.dumps(res_data).encode("utf-8"))
                
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
                
        elif parsed.path == "/api/load_model":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8") if content_length > 0 else "{}"
            try:
                data = json.loads(body) if body.strip() else {}
                if not LIVE_SABER_AVAILABLE:
                    raise RuntimeError("Live SABER dependencies (PyTorch / Transformers) are not available.")

                model_path = data.get("model_path") or APP_SETTINGS["model_path"]
                if model_loading and model_path == APP_SETTINGS["model_path"]:
                    self.send_response(202)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.wfile.write(json.dumps({"status": "loading", "model_path": model_path}).encode("utf-8"))
                    return
                APP_SETTINGS["model_path"] = model_path
                import saber.config as cfg
                cfg.MLX_MODEL_ID = model_path

                if orchestrator_instance is not None:
                    orchestrator_instance.engine.shutdown()
                    orchestrator_instance.engine.load_base_model(model_id=model_path)
                else:
                    engine = SpecialistEngine()
                    engine.load_base_model(model_id=model_path)
                    orchestrator_instance = Orchestrator(engine)
                orchestrator_instance.engine.set_access_mode(APP_SETTINGS["access_mode"])

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(json.dumps({
                    "status": "success",
                    "mode": "live",
                    "model_path": model_path,
                    "backend": orchestrator_instance.engine.backend,
                }).encode("utf-8"))
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
        elif parsed.path == "/api/tool_action":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8")
            try:
                data = json.loads(body)
                action = data.get("action") # "allow" or "deny"
                
                if LIVE_SABER_AVAILABLE and orchestrator_instance is not None:
                    orchestrator_instance.engine.tool_action_result = action
                    orchestrator_instance.engine.tool_event.set()
                    
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(json.dumps({"status": "success"}).encode("utf-8"))
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
        elif parsed.path == "/api/fs/permission":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8") if content_length > 0 else "{}"
            try:
                data = json.loads(body) if body.strip() else {}
                mode = data.get("access_mode", "hybrid")
                granted_roots = []
                if data.get("request_os_dialog") and mode in ("autonomous", "hybrid"):
                    granted_roots = request_native_folder_access(native_window)
                    if granted_roots:
                        APP_SETTINGS["scan_roots"] = granted_roots
                        tree_indexer.set_roots(granted_roots)

                APP_SETTINGS["permission_prompted"] = True
                apply_access_mode(mode)
                save_app_settings()

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(json.dumps({
                    "status": "success",
                    "access_mode": APP_SETTINGS["access_mode"],
                    "permission_prompted": APP_SETTINGS["permission_prompted"],
                    "granted_roots": granted_roots,
                    "os_status": probe_os_access(APP_SETTINGS.get("scan_roots") or None),
                    "tree": tree_indexer.get_tree(),
                }).encode("utf-8"))
            except Exception as e:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
        elif parsed.path == "/api/fs/request_os_permission":
            try:
                granted_roots = request_native_folder_access(native_window)
                if granted_roots:
                    APP_SETTINGS["scan_roots"] = granted_roots
                    tree_indexer.set_roots(granted_roots)
                    if APP_SETTINGS["access_mode"] == "restricted":
                        APP_SETTINGS["access_mode"] = "hybrid"
                    APP_SETTINGS["permission_prompted"] = True
                    apply_access_mode(APP_SETTINGS["access_mode"])
                    save_app_settings()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(json.dumps({
                    "status": "success" if granted_roots else "cancelled",
                    "granted_roots": granted_roots,
                    "os_status": probe_os_access(APP_SETTINGS.get("scan_roots") or None),
                    "tree": tree_indexer.get_tree(),
                }).encode("utf-8"))
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
        elif parsed.path == "/api/fs/open_os_settings":
            res = open_os_privacy_settings()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps(res).encode("utf-8"))
        elif parsed.path == "/api/fs/refresh":
            if APP_SETTINGS["access_mode"] == "restricted":
                self.send_response(403)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "File scanning is disabled in No Access mode."}).encode("utf-8"))
                return
            snapshot = tree_indexer.scan_once()
            snapshot["is_scanning"] = False
            snapshot["enabled"] = tree_indexer.enabled
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps(snapshot).encode("utf-8"))
        elif parsed.path == "/api/settings":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8")
            try:
                data = json.loads(body)
                
                # Apply new settings
                if "temperature" in data:
                    temp_val = float(data["temperature"])
                    APP_SETTINGS["temperature"] = max(0.0, min(1.0, temp_val))

                if "access_mode" in data and data["access_mode"] in ACCESS_MODES:
                    APP_SETTINGS["permission_prompted"] = True
                    apply_access_mode(data["access_mode"])

                if "theme" in data and data["theme"] in ("dark", "light"):
                    APP_SETTINGS["theme"] = data["theme"]

                save_app_settings()
                
                if "model_path" in data and data["model_path"] != APP_SETTINGS["model_path"]:
                    APP_SETTINGS["model_path"] = data["model_path"]
                    
                    # Trigger model reload if we're in live mode
                    if LIVE_SABER_AVAILABLE and orchestrator_instance is not None:
                        import saber.config as cfg
                        cfg.MLX_MODEL_ID = APP_SETTINGS["model_path"]
                        orchestrator_instance.engine.shutdown()
                        orchestrator_instance.engine.load_base_model(model_id=APP_SETTINGS["model_path"])
                
                if "new_specialist" in data:
                    spec = data["new_specialist"]
                    if spec.get("name") and spec.get("prompt"):
                        # Only add if it doesn't already exist
                        if not any(s["name"] == spec["name"] for s in APP_SETTINGS["custom_specialists"]):
                            APP_SETTINGS["custom_specialists"].append(spec)
                            save_custom_specialists()
                            # Inject into live orchestrator config
                            if LIVE_SABER_AVAILABLE:
                                import saber.config as cfg
                                if spec["name"] not in cfg.SPECIALIST_DOMAINS:
                                    cfg.SPECIALIST_DOMAINS.append(spec["name"])
                                    cfg.ALL_DOMAINS.append(spec["name"])
                                    cfg.BASE_DOMAIN_SYSTEM_PROMPTS[spec["name"]] = spec["prompt"]
                                    cfg.DOMAIN_SYSTEM_PROMPTS[spec["name"]] = spec["prompt"] + cfg.TOOL_INSTRUCTIONS
                
                
                # Fetch active specialists for response
                active_specialists = []
                try:
                    import saber.config as cfg
                    active_specialists = cfg.SPECIALIST_DOMAINS
                except Exception:
                    pass
                
                response_data = APP_SETTINGS.copy()
                response_data["active_specialists"] = active_specialists

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(json.dumps({"status": "success", "settings": response_data}).encode("utf-8"))
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
        else:
            self.send_error(404, "Endpoint not found")

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()


def init_live_engine(model_id: str = None):
    global orchestrator_instance, model_loading
    if not LIVE_SABER_AVAILABLE:
        return False
    model_loading = True
    try:
        engine = SpecialistEngine()
        engine.load_base_model(model_id=model_id or APP_SETTINGS["model_path"])
        engine.set_access_mode(APP_SETTINGS["access_mode"])
        orchestrator_instance = Orchestrator(engine)
        return True
    except Exception as e:
        print(f"⚠️ Failed to load live models ({e}). Falling back to simulation mode.")
        return False
    finally:
        model_loading = False


def start_embedded_server(host: str = "127.0.0.1", port: int = 0, live: bool = True):
    """Load the live engine (if enabled), start the HTTP server, and return (server, port)."""
    if live:
        init_live_engine()
    server = ThreadingHTTPServer((host, port), SaberWebHandler)
    actual_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, actual_port


def shutdown_server(server):
    tree_indexer.stop()
    if orchestrator_instance is not None:
        orchestrator_instance.engine.shutdown()
    if server is not None:
        server.shutdown()
        server.server_close()


def main():
    global orchestrator_instance
    parser = argparse.ArgumentParser(description="Launch SABER Web UI")
    parser.add_argument("--port", type=int, default=7860, help="Port to bind server (default: 7860)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host address (default: 127.0.0.1)")
    parser.add_argument("--live", action="store_true", help="Load real base model & specialist prompt/adapters onto GPU")
    args = parser.parse_args()

    if args.live:
        if not LIVE_SABER_AVAILABLE:
            print("❌ Cannot start in live mode: PyTorch / PEFT / Transformers not available.")
        else:
            print("=" * 60)
            print("🧠 Initializing LIVE SABER Engine on GPU...")
            print("=" * 60)
            if init_live_engine():
                print("✅ Live SABER Orchestrator & Specialists loaded successfully!")

    server = ThreadingHTTPServer((args.host, args.port), SaberWebHandler)
    print("=" * 60)
    mode_str = "LIVE GPU MODEL" if orchestrator_instance is not None else "SIMULATION MODE"
    print(f"🚀 SABER Web UI is running ({mode_str}) at: http://{args.host}:{args.port}")
    print("=" * 60)
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        shutdown_server(server)


if __name__ == "__main__":
    main()
