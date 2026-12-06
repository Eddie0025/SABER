/**
 * SABER Web UI — Main Application Controller
 */

// Application State
const state = {
  currentSessionId: null,
  sessions: [],
  isGenerating: false,
  sentinelMode: "1_sentinel", // "bolt", "1_sentinel" (default), "2_sentinel"
  attachments: [],
  engineStatus: {
    mode: "simulation",
    model_path: "mlx-community/Qwen3-8B-4bit",
    backend: null
  },
  settings: {
    temperature: 0.7,
    model_path: "mlx-community/Qwen3-8B-4bit",
    custom_specialists: []
  }
};

// Mode display configurations
const MODE_CONFIG = {
  bolt: {
    label: "Bolt",
    iconClass: "bolt",
    svg: `<svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon></svg>`,
  },
  "1_sentinel": {
    label: "Reason",
    iconClass: "standard",
    svg: `<svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>`,
  },
  "2_sentinel": {
    label: "Deep Thinking",
    iconClass: "deep",
    svg: `<svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`,
  },
};

// DOM Elements
const elements = {
  sidebar: document.getElementById("sidebar"),
  toggleSidebarBtn: document.getElementById("toggleSidebarBtn"),
  mobileMenuBtn: document.getElementById("mobileMenuBtn"),
  newChatBtn: document.getElementById("newChatBtn"),
  historyList: document.getElementById("historyList"),
  welcomeHero: document.getElementById("welcomeHero"),
  messagesContainer: document.getElementById("messagesContainer"),
  chatStream: document.getElementById("chatStream"),
  messageInput: document.getElementById("messageInput"),
  sendBtn: document.getElementById("sendBtn"),
  modeDropdownContainer: document.getElementById("modeDropdownContainer"),
  modeTriggerBtn: document.getElementById("modeTriggerBtn"),
  modeTriggerIcon: document.getElementById("modeTriggerIcon"),
  modeTriggerLabel: document.getElementById("modeTriggerLabel"),
  modeDropdownMenu: document.getElementById("modeDropdownMenu"),
  dropdownOptions: document.querySelectorAll(".dropdown-option"),
  promptCards: document.querySelectorAll(".prompt-card"),

  // Settings Modal
  openSettingsBtn: document.getElementById("openSettingsBtn"),
  settingsModal: document.getElementById("settingsModal"),
  closeSettingsBtn: document.getElementById("closeSettingsBtn"),
  tempSlider: document.getElementById("tempSlider"),
  modelPathInput: document.getElementById("modelPathInput"),
  specNameInput: document.getElementById("specNameInput"),
  specPromptInput: document.getElementById("specPromptInput"),
  activeSpecialistsList: document.getElementById("activeSpecialistsList"),
  saveSettingsBtn: document.getElementById("saveSettingsBtn"),
  loadModelSettingsBtn: document.getElementById("loadModelSettingsBtn"),
  settingsStatus: document.getElementById("settingsStatus"),

  // Engine status & attachments
  engineStatusPill: document.getElementById("engineStatusPill"),
  statusDot: document.getElementById("statusDot"),
  statusLabel: document.getElementById("statusLabel"),
  themeToggleBtn: document.getElementById("themeToggleBtn"),
  themeToggleLabel: document.getElementById("themeToggleLabel"),
  toggleTreeBtn: document.getElementById("toggleTreeBtn"),
  treePanel: document.getElementById("treePanel"),
  treePanelMeta: document.getElementById("treePanelMeta"),
  treePanelBody: document.getElementById("treePanelBody"),
  refreshTreeBtn: document.getElementById("refreshTreeBtn"),
  closeTreeBtn: document.getElementById("closeTreeBtn"),
  permissionModal: document.getElementById("permissionModal"),
  firstRunAccessModes: document.getElementById("firstRunAccessModes"),
  confirmPermissionBtn: document.getElementById("confirmPermissionBtn"),
  settingsAccessModes: document.getElementById("settingsAccessModes"),
  osAccessStatusText: document.getElementById("osAccessStatusText"),
  grantOsFoldersBtn: document.getElementById("grantOsFoldersBtn"),
  openOsPrivacyBtn: document.getElementById("openOsPrivacyBtn"),
  inputCard: document.getElementById("inputCard"),
  attachmentsBar: document.getElementById("attachmentsBar"),
  attachFileBtn: document.getElementById("attachFileBtn"),
  fileInput: document.getElementById("fileInput"),
};

// ==========================================================================
// Initialization
// ==========================================================================

function applyTheme(theme) {
  const isLight = theme === "light";
  document.body.classList.toggle("light-theme", isLight);
  document.body.classList.toggle("dark-theme", !isLight);
  if (elements.themeToggleLabel) {
    elements.themeToggleLabel.textContent = isLight ? "White" : "Black";
  }
  localStorage.setItem("saber_theme", theme);
}

function init() {
  const savedTheme = localStorage.getItem("saber_theme") || "dark";
  applyTheme(savedTheme);
  loadSessions();
  loadSettings();
  loadEngineStatus();
  loadSystemTree();
  setInterval(loadSystemTree, 20000);
  setupEventListeners();
  autoResizeTextarea();
}

function syncAccessModeCards(container, mode) {
  if (!container) return;
  container.querySelectorAll(".access-mode-card").forEach(card => {
    card.classList.toggle("active", card.getAttribute("data-access") === mode);
  });
}

async function loadSystemTree() {
  try {
    const res = await fetch("/api/fs/tree");
    if (!res.ok) return;
    const data = await res.json();
    state.settings.access_mode = data.access_mode || state.settings.access_mode;
    syncAccessModeCards(elements.settingsAccessModes, state.settings.access_mode);

    if (!data.permission_prompted && elements.permissionModal && !elements.permissionModal.open) {
      syncAccessModeCards(elements.firstRunAccessModes, state.settings.access_mode || "hybrid");
      elements.permissionModal.showModal();
    }

    renderSystemTree(data);
  } catch (err) {
    console.error("Failed to fetch system tree:", err);
  }
}

function renderOsAccessStatus(osStatus) {
  if (!elements.osAccessStatusText || !osStatus) return;
  const granted = (osStatus.granted || []).length;
  const blocked = osStatus.blocked || [];
  if (blocked.length > 0) {
    const names = blocked.map(p => p.split(/[\\/]/).pop() || p).join(", ");
    elements.osAccessStatusText.textContent = `OS blocked: ${names}. Click "Authorize Folders via OS" or allow SABER in OS Privacy Settings.`;
  } else {
    elements.osAccessStatusText.textContent = `OS access granted (${granted} root${granted === 1 ? "" : "s"} accessible on ${osStatus.platform}).`;
  }
}

function renderSystemTree(data) {
  if (data.os_status) {
    renderOsAccessStatus(data.os_status);
  }
  if (!elements.treePanelMeta || !elements.treePanelBody) return;
  const mode = data.access_mode || state.settings.access_mode || "hybrid";
  if (mode === "restricted") {
    elements.treePanelMeta.innerHTML = `<span>Scanning disabled</span><span>${escapeHtml(mode)}</span>`;
    elements.treePanelBody.innerHTML = `<p class="setting-help" style="padding:8px;">No Access mode is active. Change this in Settings to index files.</p>`;
    return;
  }

  const files = data.total_files || 0;
  const dirs = data.total_dirs || 0;
  elements.treePanelMeta.innerHTML = `<span>${files} files · ${dirs} folders</span><span>${escapeHtml(mode)}</span>`;

  elements.treePanelBody.innerHTML = "";
  if (data.os_status && data.os_status.has_blocked) {
    const banner = document.createElement("div");
    banner.style.cssText = "padding:8px;margin-bottom:8px;border:1px solid var(--border-medium);border-radius:8px;font-size:11.5px;";
    banner.innerHTML = `<div style="margin-bottom:6px;">OS blocked some folders. Grant OS access directly:</div>`;
    const grantBtn = document.createElement("button");
    grantBtn.type = "button";
    grantBtn.className = "primary-btn";
    grantBtn.style.cssText = "padding:5px 10px;font-size:11.5px;margin-right:6px;";
    grantBtn.textContent = "Authorize via OS";
    grantBtn.addEventListener("click", requestOsFolderPermission);
    const sysBtn = document.createElement("button");
    sysBtn.type = "button";
    sysBtn.className = "secondary-btn";
    sysBtn.style.cssText = "padding:5px 10px;font-size:11.5px;";
    sysBtn.textContent = "OS Privacy";
    sysBtn.addEventListener("click", () => fetch("/api/fs/open_os_settings", { method: "POST" }));
    banner.appendChild(grantBtn);
    banner.appendChild(sysBtn);
    elements.treePanelBody.appendChild(banner);
  }

  if (!data.roots || data.roots.length === 0) {
    const empty = document.createElement("p");
    empty.className = "setting-help";
    empty.style.padding = "8px";
    empty.textContent = data.is_scanning ? "Scanning system..." : "Click refresh to scan.";
    elements.treePanelBody.appendChild(empty);
    return;
  }

  data.roots.forEach(rootNode => {
    elements.treePanelBody.appendChild(buildTreeNodeEl(rootNode, 0));
  });
}

async function requestOsFolderPermission() {
  try {
    const res = await fetch("/api/fs/request_os_permission", { method: "POST" });
    if (res.ok) {
      const data = await res.json();
      if (data.os_status) renderOsAccessStatus(data.os_status);
      loadSystemTree();
    }
  } catch (err) {
    console.error("Failed to request OS permission:", err);
  }
}

function buildTreeNodeEl(node, depth) {
  if (node.type === "dir") {
    const wrapper = document.createElement("div");
    wrapper.className = `tree-dir ${depth === 0 ? "expanded" : ""}`;

    const row = document.createElement("div");
    row.className = "tree-node-row";
    row.title = node.path;
    row.innerHTML = `<span>${depth === 0 ? "▾" : "▸"}</span><span>${escapeHtml(node.name)}</span>`;

    const childrenBox = document.createElement("div");
    childrenBox.className = "tree-children";
    (node.children || []).forEach(child => {
      childrenBox.appendChild(buildTreeNodeEl(child, depth + 1));
    });

    row.addEventListener("click", () => {
      const expanded = wrapper.classList.toggle("expanded");
      row.firstChild.textContent = expanded ? "▾" : "▸";
    });

    wrapper.appendChild(row);
    wrapper.appendChild(childrenBox);
    return wrapper;
  }

  const fileRow = document.createElement("div");
  fileRow.className = "tree-node-row";
  fileRow.title = `Click to attach ${node.path}`;
  fileRow.innerHTML = `<span>·</span><span>${escapeHtml(node.name)}</span>`;
  fileRow.addEventListener("click", async () => {
    try {
      const res = await fetch(`/api/fs/read?path=${encodeURIComponent(node.path)}`);
      if (!res.ok) return;
      const data = await res.json();
      if (data.content && !data.content.startsWith("Error:")) {
        state.attachments.push({ name: node.name, content: data.content });
        renderAttachments();
        elements.sendBtn.disabled = false;
        elements.messageInput.focus();
      }
    } catch (err) {
      console.error("Failed to attach file from tree:", err);
    }
  });
  return fileRow;
}

async function loadEngineStatus() {
  try {
    const res = await fetch("/api/status");
    if (!res.ok) return;
    const status = await res.json();
    state.engineStatus = status;
    updateEngineStatusUI(status);
  } catch (err) {
    console.error("Failed to fetch engine status:", err);
  }
}

function updateEngineStatusUI(status) {
  if (!elements.statusDot || !elements.statusLabel) return;
  const modelShort = (status.model_path || "Qwen3-8B").split("/").pop();
  if (status.mode === "live") {
    elements.statusDot.className = "status-dot live";
    const backendTag = status.backend ? ` (${status.backend.toUpperCase()})` : "";
    elements.statusLabel.textContent = `Live · ${modelShort}${backendTag}`;
    if (elements.loadLiveBtn) elements.loadLiveBtn.style.display = "none";
  } else {
    elements.statusDot.className = "status-dot";
    elements.statusLabel.textContent = `Simulation Mode`;
    if (elements.themeToggleBtn) {
      elements.themeToggleBtn.addEventListener("click", async () => {
        const nextTheme = document.body.classList.contains("light-theme") ? "dark" : "light";
        applyTheme(nextTheme);
        try {
          await fetch("/api/settings", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ theme: nextTheme })
          });
        } catch (e) { }
      });
    }

    if (elements.toggleTreeBtn && elements.treePanel) {
      elements.toggleTreeBtn.addEventListener("click", () => {
        const isOpen = elements.treePanel.classList.toggle("open");
        elements.toggleTreeBtn.classList.toggle("active", isOpen);
        if (isOpen) loadSystemTree();
      });
    }

    if (elements.closeTreeBtn && elements.treePanel) {
      elements.closeTreeBtn.addEventListener("click", () => {
        elements.treePanel.classList.remove("open");
        if (elements.toggleTreeBtn) elements.toggleTreeBtn.classList.remove("active");
      });
    }

    if (elements.refreshTreeBtn) {
      elements.refreshTreeBtn.addEventListener("click", async () => {
        try {
          const res = await fetch("/api/fs/refresh", { method: "POST" });
          if (res.ok) {
            const data = await res.json();
            data.access_mode = state.settings.access_mode;
            renderSystemTree(data);
          }
        } catch (err) {
          console.error("Failed to refresh tree:", err);
        }
      });
    }

    if (elements.settingsAccessModes) {
      elements.settingsAccessModes.querySelectorAll(".access-mode-card").forEach(card => {
        card.addEventListener("click", () => {
          const mode = card.getAttribute("data-access");
          state.settings.access_mode = mode;
          syncAccessModeCards(elements.settingsAccessModes, mode);
        });
      });
    }

    if (elements.firstRunAccessModes) {
      elements.firstRunAccessModes.querySelectorAll(".access-mode-card").forEach(card => {
        card.addEventListener("click", () => {
          const mode = card.getAttribute("data-access");
          state.settings.access_mode = mode;
          syncAccessModeCards(elements.firstRunAccessModes, mode);
        });
      });
    }

    if (elements.confirmPermissionBtn && elements.permissionModal) {
      elements.confirmPermissionBtn.addEventListener("click", async () => {
        const mode = state.settings.access_mode || "hybrid";
        elements.permissionModal.close();
        try {
          await fetch("/api/fs/permission", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              access_mode: mode,
              request_os_dialog: mode !== "restricted"
            })
          });
        } catch (err) {
          console.error("Permission save failed:", err);
        }
        loadSystemTree();
      });
    }

    if (elements.grantOsFoldersBtn) {
      elements.grantOsFoldersBtn.addEventListener("click", requestOsFolderPermission);
    }

    if (elements.openOsPrivacyBtn) {
      elements.openOsPrivacyBtn.addEventListener("click", async () => {
        try {
          await fetch("/api/fs/open_os_settings", { method: "POST" });
        } catch (err) {
          console.error("Failed to open OS privacy settings:", err);
        }
      });
    }

    if (elements.loadLiveBtn) {
      elements.loadLiveBtn.style.display = status.live_available ? "inline-flex" : "none";
    }
  }
}

async function loadLiveModel(modelPath) {
  if (elements.statusDot) elements.statusDot.className = "status-dot loading";
  if (elements.statusLabel) elements.statusLabel.textContent = "Loading LLM...";
  if (elements.loadLiveBtn) elements.loadLiveBtn.disabled = true;
  if (elements.loadModelSettingsBtn) elements.loadModelSettingsBtn.disabled = true;
  if (elements.settingsStatus) {
    elements.settingsStatus.style.color = "#a78bfa";
    elements.settingsStatus.textContent = "Loading model into GPU memory...";
  }

  try {
    const res = await fetch("/api/load_model", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_path: modelPath || state.settings.model_path })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Failed to load model");
    await loadEngineStatus();
    if (elements.settingsStatus) {
      elements.settingsStatus.style.color = "#10b981";
      elements.settingsStatus.textContent = `Model loaded (${data.backend || "live"})!`;
      setTimeout(() => { elements.settingsStatus.textContent = ""; }, 3000);
    }
  } catch (err) {
    await loadEngineStatus();
    if (elements.settingsStatus) {
      elements.settingsStatus.style.color = "#ef4444";
      elements.settingsStatus.textContent = err.message;
    } else {
      alert("Failed to load model: " + err.message);
    }
  } finally {
    if (elements.loadLiveBtn) elements.loadLiveBtn.disabled = false;
    if (elements.loadModelSettingsBtn) elements.loadModelSettingsBtn.disabled = false;
  }
}

function attachFiles(fileList) {
  Array.from(fileList).forEach(file => {
    if (file.size > 512 * 1024) {
      alert(`File "${file.name}" is larger than 512KB.`);
      return;
    }
    const reader = new FileReader();
    reader.onload = (e) => {
      state.attachments.push({ name: file.name, content: e.target.result });
      renderAttachments();
      elements.sendBtn.disabled = (!elements.messageInput.value.trim() && state.attachments.length === 0) || state.isGenerating;
    };
    reader.readAsText(file);
  });
}

function renderAttachments() {
  if (!elements.attachmentsBar) return;
  if (state.attachments.length === 0) {
    elements.attachmentsBar.style.display = "none";
    elements.attachmentsBar.innerHTML = "";
    return;
  }
  elements.attachmentsBar.style.display = "flex";
  elements.attachmentsBar.innerHTML = "";
  state.attachments.forEach((att, idx) => {
    const chip = document.createElement("div");
    chip.className = "attachment-chip";
    chip.innerHTML = `<span>${escapeHtml(att.name)}</span><button type="button" class="attachment-remove" title="Remove">×</button>`;
    chip.querySelector(".attachment-remove").addEventListener("click", () => {
      state.attachments.splice(idx, 1);
      renderAttachments();
      elements.sendBtn.disabled = (!elements.messageInput.value.trim() && state.attachments.length === 0) || state.isGenerating;
    });
    elements.attachmentsBar.appendChild(chip);
  });
}

async function loadSettings() {
  try {
    const response = await fetch("/api/settings");
    if (response.ok) {
      state.settings = await response.json();

      // Update UI
      elements.tempSlider.value = state.settings.temperature;
      elements.modelPathInput.value = state.settings.model_path || "";
      if (state.settings.theme) {
        applyTheme(state.settings.theme);
      }
      if (state.settings.access_mode) {
        syncAccessModeCards(elements.settingsAccessModes, state.settings.access_mode);
      }

      if (state.settings.active_specialists && state.settings.active_specialists.length > 0) {
        elements.activeSpecialistsList.innerHTML = state.settings.active_specialists
          .map(spec => `<span class="specialist-tag">${escapeHtml(spec)}</span>`)
          .join("");
      } else {
        elements.activeSpecialistsList.innerHTML = `<span class="setting-help">No active specialists found.</span>`;
      }
    }
  } catch (error) {
    console.error("Failed to load settings:", error);
  }
}

async function saveSettings() {
  let newTemp = parseFloat(elements.tempSlider.value);
  if (isNaN(newTemp)) newTemp = 0.7;
  newTemp = Math.max(0.0, Math.min(1.0, newTemp));

  // Visually correct the input if user typed something invalid
  elements.tempSlider.value = newTemp;

  const newModelPath = elements.modelPathInput.value.trim();
  const specName = elements.specNameInput.value.trim();
  const specPrompt = elements.specPromptInput.value.trim();

  const payload = {
    temperature: newTemp,
    access_mode: state.settings.access_mode || "hybrid",
    theme: document.body.classList.contains("light-theme") ? "light" : "dark"
  };

  if (newModelPath) {
    payload.model_path = newModelPath;
  }

  if (specName && specPrompt) {
    payload.new_specialist = {
      name: specName,
      prompt: specPrompt
    };
  }

  elements.saveSettingsBtn.disabled = true;
  elements.settingsStatus.textContent = "Saving...";
  elements.settingsStatus.style.color = "#a78bfa";

  try {
    const response = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    if (response.ok) {
      const data = await response.json();
      state.settings = data.settings;

      elements.settingsStatus.textContent = "Settings saved successfully!";
      elements.settingsStatus.style.color = "#10b981";

      // Clear specialist inputs on success
      if (specName && specPrompt) {
        elements.specNameInput.value = "";
        elements.specPromptInput.value = "";
      }

      // Update active specialists list if returned
      if (state.settings.active_specialists && state.settings.active_specialists.length > 0) {
        elements.activeSpecialistsList.innerHTML = state.settings.active_specialists
          .map(spec => `<span class="specialist-tag">${escapeHtml(spec)}</span>`)
          .join("");
      }

      setTimeout(() => {
        elements.settingsModal.close();
        elements.settingsStatus.textContent = "";
        elements.saveSettingsBtn.disabled = false;
      }, 1500);
    } else {
      throw new Error("Failed to save settings");
    }
  } catch (error) {
    console.error("Error saving settings:", error);
    elements.settingsStatus.textContent = "Error saving settings.";
    elements.settingsStatus.style.color = "#ef4444";
    elements.saveSettingsBtn.disabled = false;
  }
}

// ==========================================================================
// Session Management
// ==========================================================================

function loadSessions() {
  try {
    const saved = localStorage.getItem("saber_chat_sessions");
    if (saved) {
      state.sessions = JSON.parse(saved);
    }
  } catch (e) {
    state.sessions = [];
  }

  if (state.sessions.length > 0) {
    renderHistory();
    // Load most recent session
    loadSession(state.sessions[0].id);
  } else {
    createNewSession();
  }
}

function saveSessions() {
  try {
    localStorage.setItem("saber_chat_sessions", JSON.stringify(state.sessions));
  } catch (e) {
    console.error("Failed to save sessions to localStorage:", e);
  }
}

function createNewSession() {
  const newSession = {
    id: "session_" + Date.now(),
    title: "New chat",
    messages: [],
    createdAt: new Date().toISOString(),
  };

  state.sessions.unshift(newSession);
  state.currentSessionId = newSession.id;
  saveSessions();
  renderHistory();
  renderCurrentChat();
}

function loadSession(sessionId) {
  state.currentSessionId = sessionId;
  renderHistory();
  renderCurrentChat();
}

function getCurrentSession() {
  return state.sessions.find(s => s.id === state.currentSessionId);
}

function renderHistory() {
  elements.historyList.innerHTML = "";

  state.sessions.forEach(session => {
    const item = document.createElement("div");
    item.className = `history-item ${session.id === state.currentSessionId ? "active" : ""}`;
    item.innerHTML = `
      <div class="history-item-title">${escapeHtml(session.title || "New chat")}</div>
      <button class="history-item-delete" title="Delete chat">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <polyline points="3 6 5 6 21 6"></polyline>
          <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
        </svg>
      </button>
    `;

    // Click item to load
    item.addEventListener("click", (e) => {
      if (!e.target.closest(".history-item-delete")) {
        if (session.id !== state.currentSessionId) {
          loadSession(session.id);
        }
      }
    });

    // Delete button click
    const deleteBtn = item.querySelector(".history-item-delete");
    if (deleteBtn) {
      deleteBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        deleteSession(session.id);
      });
    }

    elements.historyList.appendChild(item);
  });
}

function deleteSession(sessionId) {
  const index = state.sessions.findIndex(s => s.id === sessionId);
  if (index === -1) return;

  state.sessions.splice(index, 1);
  saveSessions();

  if (state.sessions.length === 0) {
    createNewSession();
  } else if (state.currentSessionId === sessionId) {
    loadSession(state.sessions[0].id);
  } else {
    renderHistory();
  }
}

function renderCurrentChat() {
  const session = getCurrentSession();
  if (!session || session.messages.length === 0) {
    elements.welcomeHero.style.display = "block";
    elements.chatStream.innerHTML = "";
    return;
  }

  elements.welcomeHero.style.display = "none";
  elements.chatStream.innerHTML = "";

  session.messages.forEach(msg => {
    appendMessageToDOM(msg.role, msg.content, msg.thinking, false, msg.domain || "");
  });

  scrollToBottom();
}

// ==========================================================================
// Message Rendering
// ==========================================================================

function attachMessageActionListeners(row, contentProvider) {
  const copyBtn = row.querySelector(".copy-msg-btn");
  if (copyBtn) {
    copyBtn.addEventListener("click", () => {
      navigator.clipboard.writeText(contentProvider());
      copyBtn.style.color = "#10b981";
      setTimeout(() => { copyBtn.style.color = ""; }, 1500);
    });
  }
  const regenBtn = row.querySelector(".regen-msg-btn");
  if (regenBtn) {
    regenBtn.addEventListener("click", () => {
      if (state.isGenerating) return;
      const session = getCurrentSession();
      if (!session || session.messages.length < 2) return;
      // Pop last assistant message and re-send last user message
      while (session.messages.length && session.messages[session.messages.length - 1].role === "assistant") {
        session.messages.pop();
      }
      const lastUser = session.messages.pop();
      if (!lastUser) return;
      saveSessions();
      renderCurrentChat();
      sendMessage(lastUser.content);
    });
  }
}

function appendMessageToDOM(role, content, thinking = "", animate = true, domain = "") {
  elements.welcomeHero.style.display = "none";

  const row = document.createElement("div");
  row.className = `message-row ${role}-row`;

  if (role === "user") {
    row.innerHTML = `
      <div class="message-body">
        ${escapeHtml(content).replace(/\n/g, "<br>")}
      </div>
    `;
  } else {
    let domainHtml = "";
    if (domain && domain !== "general") {
      domainHtml = `<div class="domain-badge">⚡ ${escapeHtml(domain)}</div>`;
    }
    let thinkingHtml = "";
    if (thinking && thinking.trim()) {
      thinkingHtml = `
        <div class="thinking-block">
          <div class="thinking-header" onclick="this.parentElement.classList.toggle('expanded')">
            <svg class="thinking-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <polyline points="9 18 15 12 9 6"></polyline>
            </svg>
            <span>Thinking Process</span>
          </div>
          <div class="thinking-content">${escapeHtml(thinking)}</div>
        </div>
      `;
    }

    row.innerHTML = `
      <div class="message-avatar">S</div>
      <div class="message-body">
        ${domainHtml}
        ${thinkingHtml}
        <div class="assistant-content">${MarkdownRenderer.render(content)}</div>
        <div class="message-actions">
          <button class="action-btn copy-msg-btn" title="Copy response">
            <svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <rect x="9" y="9" width="13" height="13" rx="2" ry="2"/>
              <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>
            </svg>
          </button>
          <button class="action-btn regen-msg-btn" title="Regenerate response">
            <svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <polyline points="23 4 23 10 17 10"></polyline>
              <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"></path>
            </svg>
          </button>
        </div>
      </div>
    `;

    attachMessageActionListeners(row, () => content);
  }

  elements.chatStream.appendChild(row);
  scrollToBottom();
  return row;
}

function scrollToBottom() {
  elements.messagesContainer.scrollTop = elements.messagesContainer.scrollHeight;
}

// ==========================================================================
// Messaging & Streaming
// ==========================================================================

async function sendMessage(text) {
  let query = text || elements.messageInput.value.trim();
  if ((!query && state.attachments.length === 0) || state.isGenerating) return;

  if (!text && state.attachments.length > 0) {
    const attachmentContext = state.attachments
      .map(att => `[Attached File: ${att.name}]\n\`\`\`\n${att.content}\n\`\`\``)
      .join("\n\n");
    query = query ? `${attachmentContext}\n\n${query}` : attachmentContext;
    state.attachments = [];
    renderAttachments();
  }

  const session = getCurrentSession();
  if (!session) return;

  // Set session title from first message
  if (session.messages.length === 0) {
    session.title = query.slice(0, 30) + (query.length > 30 ? "..." : "");
    renderHistory();
  }

  // Add user message to state & DOM
  session.messages.push({ role: "user", content: query });
  appendMessageToDOM("user", query);

  // Clear input
  elements.messageInput.value = "";
  elements.messageInput.style.height = "auto";
  elements.sendBtn.disabled = true;
  state.isGenerating = true;

  // Create temporary assistant placeholder row
  const row = document.createElement("div");
  row.className = "message-row assistant-row";
  row.innerHTML = `
    <div class="message-avatar">S</div>
    <div class="message-body">
      <div class="loading-status" id="activeStatus">
        <svg class="loading-spinner icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <circle cx="12" cy="12" r="10"></circle>
          <path d="M12 2a10 10 0 0 1 10 10"></path>
        </svg>
        <span class="status-text">Analyzing query...</span>
      </div>
      <div class="assistant-content" id="activeOutput">
        <span class="typing-cursor"></span>
      </div>
      <button class="stop-generating-btn" id="stopBtn">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="icon-sm">
          <rect x="6" y="6" width="12" height="12"></rect>
        </svg>
        Stop generating
      </button>
    </div>
  `;
  elements.chatStream.appendChild(row);
  scrollToBottom();

  const statusText = row.querySelector(".status-text");
  const stopBtn = row.querySelector("#stopBtn");
  const outputContainer = row.querySelector("#activeOutput");

  // Rotating status texts
  const statuses = ["Classifying intent...", "Routing to specialist...", "Retrieving knowledge...", "Generating response..."];
  let statusIndex = 0;
  const statusInterval = setInterval(() => {
    if (statusIndex < statuses.length) {
      statusText.textContent = statuses[statusIndex++];
    }
  }, 2000);

  // Setup abort controller
  const controller = new AbortController();
  const signal = controller.signal;
  let aborted = false;

  stopBtn.addEventListener("click", () => {
    aborted = true;
    controller.abort();
    clearInterval(statusInterval);
    stopBtn.style.display = "none";
    row.querySelector(".loading-status").style.display = "none";
    outputContainer.innerHTML = `<p style="color: #ef4444;">Generation stopped by user.</p>`;
    state.isGenerating = false;
    elements.sendBtn.disabled = false;
    elements.messageInput.focus();

    // Also remove from history
    session.messages.pop(); // remove user message so they can re-try
    row.previousElementSibling?.remove(); // remove user row visually
    setTimeout(() => row.remove(), 1000);
  });

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: signal,
      body: JSON.stringify({
        query: query,
        sentinel_mode: state.sentinelMode,
        history: session.messages.slice(0, -1),
      }),
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    clearInterval(statusInterval);
    if (aborted) return;

    // Convert the assistant placeholder into a real message structure
    row.innerHTML = `
      <div class="message-avatar">S</div>
      <div class="message-body">
        <div class="domain-badge" style="display: none;"></div>
        <div class="thinking-block expanded">
          <div class="thinking-header" onclick="this.parentElement.classList.toggle('expanded')">
            <svg class="thinking-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <polyline points="9 18 15 12 9 6"></polyline>
            </svg>
            <span>Thinking Process</span>
          </div>
          <div class="thinking-content" style="display: none;"></div>
        </div>
        <div class="assistant-content"></div>
        <div class="tool-requests-container"></div>
        <div class="message-actions" style="display: none;">
          <button class="action-btn copy-msg-btn" title="Copy response">
            <svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <rect x="9" y="9" width="13" height="13" rx="2" ry="2"/>
              <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>
            </svg>
          </button>
          <button class="action-btn regen-msg-btn" title="Regenerate response">
            <svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <polyline points="23 4 23 10 17 10"></polyline>
              <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"></path>
            </svg>
          </button>
        </div>
        <button class="stop-generating-btn" id="stopBtn">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="icon-sm">
            <rect x="6" y="6" width="12" height="12"></rect>
          </svg>
          Stop generating
        </button>
      </div>
    `;

    const newStopBtn = row.querySelector("#stopBtn");
    newStopBtn.addEventListener("click", () => {
      aborted = true;
      controller.abort();
      newStopBtn.style.display = "none";
      state.isGenerating = false;
      elements.sendBtn.disabled = false;
    });

    const domainBadge = row.querySelector(".domain-badge");
    const thinkingContent = row.querySelector(".thinking-content");
    const thinkingBlock = row.querySelector(".thinking-block");
    const assistantContent = row.querySelector(".assistant-content");
    const toolRequestsContainer = row.querySelector(".tool-requests-container");
    const messageActions = row.querySelector(".message-actions");

    let rawText = "";
    let thinkingText = "";
    let finalAnswer = "";
    let routedDomain = "";

    const contentType = response.headers.get("Content-Type") || "";
    if (contentType.includes("application/json")) {
      const jsonData = await response.json();
      thinkingText = jsonData.thinking || "";
      finalAnswer = jsonData.response || "";
      if (thinkingText.trim()) {
        thinkingBlock.style.display = "block";
        thinkingBlock.classList.remove("expanded");
        thinkingContent.style.display = "";
        thinkingContent.innerHTML = escapeHtml(thinkingText);
      } else {
        thinkingBlock.style.display = "none";
      }
      assistantContent.innerHTML = MarkdownRenderer.render(finalAnswer);
      newStopBtn.style.display = "none";
      messageActions.style.display = "flex";
      attachMessageActionListeners(row, () => finalAnswer);
      scrollToBottom();
    } else {
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      const updateDOM = () => {
        if (rawText.includes("<think>")) {
          const parts = rawText.split("</think>");
          thinkingText = parts[0].replace("<think>", "");
          if (parts.length > 1) {
            finalAnswer = parts.slice(1).join("</think>");
          } else {
            finalAnswer = "";
          }
          thinkingBlock.style.display = "block";
          thinkingContent.style.display = "";
          thinkingContent.innerHTML = escapeHtml(thinkingText);
        } else {
          thinkingText = "";
          finalAnswer = rawText;
          thinkingBlock.style.display = "none";
        }

        let cleanAnswer = finalAnswer;
        cleanAnswer = cleanAnswer.replace(/<<(?:BASH|READ|WRITE|CALC|SENTINEL|END_WRITE)[\s\S]*?(?:>>|$)/g, '');
        cleanAnswer = cleanAnswer.replace(/\[(?:System|Result|Sentinel):[\s\S]*?(?:\]|$)/g, '');

        assistantContent.innerHTML = MarkdownRenderer.render(cleanAnswer + '<span class="typing-cursor"></span>');
        scrollToBottom();
      };

      let streamDone = false;
      while (!streamDone) {
        const { done, value } = await reader.read();
        if (done || aborted) break;

        buffer += decoder.decode(value, { stream: true });
        const chunks = buffer.split('\n\n');
        buffer = chunks.pop();

        for (const chunk of chunks) {
          if (chunk.startsWith('data: ')) {
            const dataStr = chunk.slice(6);
            try {
              const data = JSON.parse(dataStr);

              if (data.error) {
                throw new Error(data.error);
              }

              if (data.done) {
                streamDone = true;
                break;
              }

              if (data.meta) {
                routedDomain = data.meta.domain || "";
                if (routedDomain && routedDomain !== "general") {
                  domainBadge.textContent = `⚡ ${routedDomain}`;
                  domainBadge.style.display = "inline-flex";
                }
                if (typeof data.meta.thinking === "string" && data.meta.thinking.trim()) {
                  thinkingText = data.meta.thinking;
                  thinkingBlock.style.display = "block";
                  thinkingContent.innerHTML = escapeHtml(thinkingText);
                } else if (typeof data.meta.thinking === "string") {
                  thinkingText = "";
                  thinkingBlock.style.display = "none";
                }
                if (typeof data.meta.response === "string") {
                  finalAnswer = data.meta.response;
                }
                continue;
              }

              const token = data.token;
              if (typeof token !== "string") continue;

              if (token.startsWith('{"type": "tool_request"')) {
                const req = JSON.parse(token);
                const toolId = "tool_" + Date.now();

                const toolUI = document.createElement("div");
                toolUI.className = "tool-request-box";
                toolUI.id = toolId;
                const contentPreviewHtml = req.content
                  ? `<pre class="tool-content-preview">${escapeHtml(req.content.slice(0, 600))}${req.content.length > 600 ? "\n..." : ""}</pre>`
                  : "";
                toolUI.innerHTML = `
                            <div class="tool-header">
                              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="icon-sm">
                                <path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"></path>
                              </svg>
                              <span>Permission Requested: <strong>${escapeHtml(req.tool)}</strong></span>
                            </div>
                            <div class="tool-command">${escapeHtml(req.command)}</div>
                            ${contentPreviewHtml}
                            <div class="tool-actions">
                              <button class="btn-allow" data-action="allow">Allow</button>
                              <button class="btn-deny" data-action="deny">Deny</button>
                            </div>
                          `;
                toolRequestsContainer.appendChild(toolUI);
                scrollToBottom();

                const btns = toolUI.querySelectorAll("button");
                btns.forEach(btn => {
                  btn.addEventListener("click", async (e) => {
                    const action = e.target.getAttribute("data-action");
                    toolUI.querySelector(".tool-actions").innerHTML = `<span class="tool-status ${action}">${action.toUpperCase()}ED</span>`;
                    try {
                      await fetch("/api/tool_action", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ action: action })
                      });
                    } catch (err) {
                      console.error("Failed to send tool action", err);
                    }
                  });
                });
                continue;
              }

              rawText += token;
              updateDOM();

            } catch (e) {
              console.error("Parse error on chunk:", e, dataStr);
            }
          }
        }
      }

      if (!aborted) {
        assistantContent.innerHTML = MarkdownRenderer.render(finalAnswer);
        newStopBtn.style.display = "none";
        messageActions.style.display = "flex";
        attachMessageActionListeners(row, () => finalAnswer);
      }
    }

    // Save to session history
    session.messages.push({
      role: "assistant",
      content: finalAnswer,
      thinking: thinkingText,
      domain: routedDomain,
    });
    saveSessions();

  } catch (error) {
    clearInterval(statusInterval);
    if (error.name === 'AbortError' || aborted) {
      return; // Already handled by stopBtn listener
    }
    console.error("Chat error:", error);
    stopBtn.style.display = "none";
    row.querySelector(".loading-status").style.display = "none";
    outputContainer.innerHTML = `<p style="color: #ef4444;">Failed to generate response. Please ensure SABER server is running.</p>`;
  } finally {
    if (!aborted) {
      state.isGenerating = false;
      elements.messageInput.focus();
    }
  }
}

// ==========================================================================
// Event Listeners & UI Helpers
// ==========================================================================

function setupEventListeners() {
  // New chat button
  elements.newChatBtn.addEventListener("click", createNewSession);

  // Toggle sidebar
  elements.toggleSidebarBtn.addEventListener("click", () => {
    elements.sidebar.classList.toggle("collapsed");
  });

  elements.mobileMenuBtn.addEventListener("click", () => {
    elements.sidebar.classList.toggle("mobile-open");
  });

  // Click-to-Open Dropdown Trigger
  elements.modeTriggerBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const isOpen = elements.modeDropdownMenu.classList.toggle("show");
    elements.modeTriggerBtn.classList.toggle("open", isOpen);
  });

  // Select option from dropdown
  elements.dropdownOptions.forEach(option => {
    option.addEventListener("click", (e) => {
      e.stopPropagation();
      const mode = option.getAttribute("data-mode");
      if (!mode || !MODE_CONFIG[mode]) return;

      // Update state
      state.sentinelMode = mode;

      // Update UI active state
      elements.dropdownOptions.forEach(opt => opt.classList.remove("active"));
      option.classList.add("active");

      // Update trigger button icon & label
      const config = MODE_CONFIG[mode];
      elements.modeTriggerLabel.textContent = config.label;
      elements.modeTriggerIcon.className = `mode-trigger-icon ${config.iconClass}`;
      elements.modeTriggerIcon.innerHTML = config.svg;

      // Close dropdown
      elements.modeDropdownMenu.classList.remove("show");
      elements.modeTriggerBtn.classList.remove("open");
    });
  });

  // Close dropdown on click outside
  document.addEventListener("click", (e) => {
    if (!elements.modeDropdownContainer.contains(e.target)) {
      elements.modeDropdownMenu.classList.remove("show");
      elements.modeTriggerBtn.classList.remove("open");
    }
  });

  // Textarea input event
  elements.messageInput.addEventListener("input", () => {
    autoResizeTextarea();
    elements.sendBtn.disabled = !elements.messageInput.value.trim() || state.isGenerating;
  });

  // Keydown event (Enter to send, Shift+Enter for newline, Ctrl+K for new chat)
  elements.messageInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "k") {
      e.preventDefault();
      createNewSession();
    }
  });

  // Send button click
  elements.sendBtn.addEventListener("click", () => sendMessage());

  // Prompt Cards in hero
  elements.promptCards.forEach(card => {
    card.addEventListener("click", () => {
      const prompt = card.getAttribute("data-prompt");
      if (prompt) {
        sendMessage(prompt);
      }
    });
  });

  // Settings Modal Listeners
  if (elements.openSettingsBtn) {
    elements.openSettingsBtn.addEventListener("click", () => {
      elements.settingsModal.showModal();
    });
  }

  if (elements.closeSettingsBtn) {
    elements.closeSettingsBtn.addEventListener("click", () => {
      elements.settingsModal.close();
    });
  }

  if (elements.settingsModal) {
    elements.settingsModal.addEventListener("click", (e) => {
      if (e.target === elements.settingsModal) {
        elements.settingsModal.close();
      }
    });
  }

  if (elements.saveSettingsBtn) {
    elements.saveSettingsBtn.addEventListener("click", saveSettings);
  }

  if (elements.themeToggleBtn) {
    elements.themeToggleBtn.addEventListener("click", async () => {
      const nextTheme = document.body.classList.contains("light-theme") ? "dark" : "light";
      applyTheme(nextTheme);
      try {
        await fetch("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ theme: nextTheme })
        });
      } catch (e) { }
    });
  }

  if (elements.toggleTreeBtn && elements.treePanel) {
    elements.toggleTreeBtn.addEventListener("click", () => {
      const isOpen = elements.treePanel.classList.toggle("open");
      elements.toggleTreeBtn.classList.toggle("active", isOpen);
      if (isOpen) loadSystemTree();
    });
  }

  if (elements.closeTreeBtn && elements.treePanel) {
    elements.closeTreeBtn.addEventListener("click", () => {
      elements.treePanel.classList.remove("open");
      if (elements.toggleTreeBtn) elements.toggleTreeBtn.classList.remove("active");
    });
  }

  if (elements.refreshTreeBtn) {
    elements.refreshTreeBtn.addEventListener("click", async () => {
      try {
        const res = await fetch("/api/fs/refresh", { method: "POST" });
        if (res.ok) {
          const data = await res.json();
          data.access_mode = state.settings.access_mode;
          renderSystemTree(data);
        }
      } catch (err) {
        console.error("Failed to refresh tree:", err);
      }
    });
  }

  if (elements.settingsAccessModes) {
    elements.settingsAccessModes.querySelectorAll(".access-mode-card").forEach(card => {
      card.addEventListener("click", () => {
        const mode = card.getAttribute("data-access");
        state.settings.access_mode = mode;
        syncAccessModeCards(elements.settingsAccessModes, mode);
      });
    });
  }

  if (elements.firstRunAccessModes) {
    elements.firstRunAccessModes.querySelectorAll(".access-mode-card").forEach(card => {
      card.addEventListener("click", () => {
        const mode = card.getAttribute("data-access");
        state.settings.access_mode = mode;
        syncAccessModeCards(elements.firstRunAccessModes, mode);
      });
    });
  }

  if (elements.confirmPermissionBtn && elements.permissionModal) {
    elements.confirmPermissionBtn.addEventListener("click", async () => {
      const mode = state.settings.access_mode || "hybrid";
      elements.permissionModal.close();
      try {
        await fetch("/api/fs/permission", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            access_mode: mode,
            request_os_dialog: mode !== "restricted"
          })
        });
      } catch (err) {
        console.error("Permission save failed:", err);
      }
      loadSystemTree();
    });
  }

  if (elements.grantOsFoldersBtn) {
    elements.grantOsFoldersBtn.addEventListener("click", requestOsFolderPermission);
  }

  if (elements.openOsPrivacyBtn) {
    elements.openOsPrivacyBtn.addEventListener("click", async () => {
      try {
        await fetch("/api/fs/open_os_settings", { method: "POST" });
      } catch (err) {
        console.error("Failed to open OS privacy settings:", err);
      }
    });
  }

  if (elements.loadModelSettingsBtn) {
    elements.loadModelSettingsBtn.addEventListener("click", () => {
      const path = elements.modelPathInput ? elements.modelPathInput.value.trim() : "";
      loadLiveModel(path);
    });
  }

  if (elements.engineStatusPill && elements.settingsModal) {
    elements.engineStatusPill.addEventListener("click", () => {
      elements.settingsModal.showModal();
    });
  }

  if (elements.attachFileBtn && elements.fileInput) {
    elements.attachFileBtn.addEventListener("click", () => elements.fileInput.click());
    elements.fileInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files.length > 0) {
        attachFiles(e.target.files);
        e.target.value = "";
      }
    });
  }

  if (elements.inputCard) {
    elements.inputCard.addEventListener("dragover", (e) => {
      e.preventDefault();
      elements.inputCard.classList.add("drag-over");
    });
    elements.inputCard.addEventListener("dragleave", () => {
      elements.inputCard.classList.remove("drag-over");
    });
    elements.inputCard.addEventListener("drop", (e) => {
      e.preventDefault();
      elements.inputCard.classList.remove("drag-over");
      if (e.dataTransfer && e.dataTransfer.files.length > 0) {
        attachFiles(e.dataTransfer.files);
      }
    });
  }
}

function autoResizeTextarea() {
  const input = elements.messageInput;
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 200) + "px";
}

function escapeHtml(str) {
  if (!str) return "";
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

// Start application
document.addEventListener("DOMContentLoaded", init);
