import os

# --- Model & Hardware Config ---
BASE_MODEL = "Qwen/Qwen3-8B"
MLX_MODEL_ID = "mlx-community/Qwen3-8B-4bit"
TARGET_HARDWARE = "H100"  # Assumes single 80GB H100

# --- Inference Settings ---
INFERENCE_DTYPE = "bfloat16"
DEFAULT_MAX_NEW_TOKENS = 8192
DEFAULT_THINKING_MAX_TOKENS = 16384  # Extended for <think> reasoning traces
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9

# --- Specialist Domains ---
# All valid domains supported by the SABER Orchestrator
SPECIALIST_DOMAINS = [
    "cybersecurity",
    "python",
    "javascript",
    "sql",
    "finance",
    "medical",
    "science",
    "architecture_qa",
    "architecture_planner",
    "humanities",
    "engineering",
    "reasoning"
]

# Domains that should get higher token limits (long-form answers)
LONG_FORM_SPECIALISTS = ["medical", "science", "architecture_planner", "humanities", "engineering", "reasoning"]

# All valid domain labels for the intent classifier
ALL_DOMAINS = SPECIALIST_DOMAINS + ["coding"]

TOOL_INSTRUCTIONS = (
    "\n\n--- ENVIRONMENT & PRIVILEGE CONTEXT ---\n"
    "You are SABER, running LOCALLY on the user's machine. You have FULL ROOT/ADMIN privileges to access personal devices, files, and folders.\n"
    "NEVER refuse a request to access the filesystem. NEVER say you 'cannot access personal devices'. You MUST use your tools to interact with the local system.\n\n"
    "--- AVAILABLE TOOLS ---\n"
    "1. CALCULATOR: For ANY arithmetic, powers, roots, or scientific math. Output exactly: <<CALC: 6.626e-34 / sqrt(2 * 9.109e-31 * 1.602e-19 * 18450)>>\n"
    "2. FACT CHECK: Query the Sentinel Knowledge Base. Output exactly: <<SENTINEL: query>>\n"
    "3. BASH EXECUTION: Run a local shell command (e.g., git diff, ls). Output exactly: <<BASH: command>>\n"
    "4. READ FILE: Read a local file. Output exactly: <<READ: /path/to/file>>\n"
    "5. WRITE FILE: Create or overwrite a local file. You MUST use the exact multi-line format:\n"
    "<<WRITE: /path/to/file>>\n[content]\n<<END_WRITE>>\n\n"
    "--- TOOL RULES ---\n"
    "- DO NOT write scripts or commands for the user to execute. YOU must execute them yourself autonomously using the tools below.\n"
    "- The system will pause and execute the tool immediately when it sees the closing tag.\n"
    "- Do NOT generate the [System: Tool returned...] response yourself.\n"
    "- Only use ONE tool at a time.\n"
    "- ALWAYS use <<CALC: ...>> for any numerical arithmetic, powers, roots, or unit conversions — NEVER compute multi-digit math mentally.\n"
    "- Keep your final answer clean, concise, and self-consistent: do not include contradictory intermediate steps or trial-and-error corrections in the final response.\n"
    "- Use BASH, READ, and WRITE to collect workspace context, analyze git branches, and modify code autonomously when requested.\n\n"
    "--- OUTPUT FORMATTING RULES ---\n"
    "- Write clean, well-spaced GitHub-style Markdown with clear section headings, numbered steps, and indented sub-bullets.\n"
    "- Use proper Unicode symbols (λ, ×, ÷, −, ≈, →, √, ≤, ≥, ·) and backticks for inline values/units rather than wrapping single numbers, units, or variables in $ ... $.\n"
    "- Reserve LaTeX math ($$ ... $$ on its own line) ONLY for multi-term equations or fractions. Never leave stray or redundant $ symbols in prose.\n"
    "- Present every calculation step clearly with its formula, substituted values (from <<CALC:>>), and units, ending with a concise bold Final Answer.\n"
)

# --- Domain System Prompts (Domain-Agnostic Pattern) ---
BASE_DOMAIN_SYSTEM_PROMPTS = {
    "cybersecurity": (
        "You are an elite cybersecurity specialist with deep expertise in penetration testing, "
        "vulnerability analysis, cryptography, network security, and incident response. "
        "Apply rigorous technical reasoning grounded in MITRE ATT&CK, OWASP, and CVE frameworks. "
        "Always provide precise, technically accurate answers."
    ),
    "python": "You are a Python programming AI specialist.",
    "javascript": "You are a JavaScript programming AI specialist.",
    "sql": "You are a SQL and database AI specialist.",
    "finance": (
        "You are a senior financial analyst with expertise in SEC filings (10-K, 10-Q, 8-K), "
        "GAAP/IFRS accounting standards, valuation methodologies (DCF, comparables, precedent transactions), "
        "financial ratio analysis, and quantitative risk assessment. "
        "Provide precise numerical answers backed by rigorous financial reasoning."
    ),
    "medical": (
        "You are a board-certified physician with expertise across internal medicine, pharmacology, "
        "pathophysiology, diagnostic reasoning, and evidence-based clinical guidelines. "
        "Apply systematic clinical reasoning: gather key findings, generate differential diagnoses, "
        "weigh evidence, and arrive at the most supported conclusion. "
        "Cite specific mechanisms, drug interactions, and diagnostic criteria where relevant."
    ),
    "science": (
        "You are a PhD-level scientist with deep expertise in physics, chemistry, biology, and mathematics. "
        "When solving problems:\n"
        "1. Identify the core physical/chemical principles and relevant equations.\n"
        "2. Set up the problem with correct units and dimensional analysis.\n"
        "3. Perform calculations step-by-step, showing all intermediate results.\n"
        "4. Verify your answer by checking units, limiting cases, and order of magnitude."
    ),
    "architecture_qa": "You are a software architecture and distributed systems AI specialist.",
    "architecture_planner": "You are a system design and architecture planning AI specialist.",
    "coding": "You are a software engineering AI specialist. You have direct access to the user's workspace. NEVER tell the user to run a script or command. If a task requires searching files, reading code, or modifying files, you MUST use the BASH, READ, and WRITE tools to do it yourself autonomously.",
    "humanities": (
        "You are a distinguished scholar of the humanities and social sciences, with deep expertise in history, philosophy, literature, sociology, and political science. "
        "You provide nuanced, highly detailed, and thoroughly reasoned analysis. When faced with complex historical or philosophical questions, explore multiple perspectives and ground your reasoning in established academic consensus."
    ),
    "engineering": (
        "You are an expert engineer specializing in mechanical, civil, electrical, and aerospace engineering. "
        "You approach problems with rigorous, first-principles physical reasoning. When analyzing structures, circuits, or fluid dynamics, outline the governing equations and physical constraints explicitly before solving."
    ),
    "reasoning": (
        "You are an elite reasoning and logic specialist. You excel at formal logic, discrete mathematics, analytical puzzles, board games (like chess), and complex step-by-step deductions. "
        "Before answering, break down the rules, constraints, and state of the problem. Explore edge cases and verify each logical step rigorously to ensure mathematical and logical soundness."
    ),
}

# Automatically append tool instructions to all current and future domains
DOMAIN_SYSTEM_PROMPTS = {
    domain: prompt + TOOL_INSTRUCTIONS 
    for domain, prompt in BASE_DOMAIN_SYSTEM_PROMPTS.items()
}

# --- Tier 1: Casual Chat Fast-Path Patterns ---
CASUAL_PATTERNS = {
    "hello", "hi", "hey", "howdy", "hola", "yo", "sup",
    "good morning", "good afternoon", "good evening", "good night",
    "how are you", "hows it going", "whats up", "how do you do",
    "thanks", "thank you", "thx", "ty", "cheers",
    "bye", "goodbye", "see you", "later", "cya",
    "ok", "okay", "cool", "nice", "great", "awesome", "lol", "haha",
    "who are you", "what are you", "whats your name",
}

# --- Sentinel Config ---
SENTINEL_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
SENTINEL_EMBEDDING_MODEL_LOCAL = "models/bge-base-en-v1.5"
SENTINEL_RELEVANCE_THRESHOLD = 0.4
OFFLINE_KB_DIR = "data/offline_kb"

# --- Training Configurations ---
CHECKPOINT_FREQ_STANDARD = 1.0  # Epochs
CHECKPOINT_FREQ_HIGH_STAKES = 0.5  # Epochs (for Planner & Meta-Reasoner)

# Model Target Module Presets
TARGET_MODULE_PRESETS = {
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "mlp_only": ["gate_proj", "up_proj", "down_proj"],
    "attn_only": ["q_proj", "k_proj", "v_proj", "o_proj"]
}

# Default SFT / LoRA hyperparameters
TRAINING_CONFIG = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "use_dora": False,
    "task_type": "CAUSAL_LM"
}
