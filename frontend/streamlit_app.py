"""Streamlit frontend for DocuMind AI communicating with FastAPI over HTTP."""

import html
import json
import os
import re
import time
from typing import Any, Iterator, Optional
import requests
import streamlit as st

DEFAULT_BACKEND_URL = os.getenv("DOCUMIND_API_URL", "http://127.0.0.1:8000").rstrip("/")
HEALTH_TIMEOUT = 5
DEFAULT_TIMEOUT = 120
UPLOAD_TIMEOUT = 300

PROVIDER_UI_SPECS: dict[str, dict[str, Any]] = {
    "ollama": {
        "label": "Local Ollama (Default)",
        "base_url": "",
        "url_placeholder": "http://127.0.0.1:11434 (server default)",
        "model": "",
        "model_placeholder": "qwen2.5-coder:7b (server default)",
        "suggested": "",
        "requires_key": False,
        "show_api_key": False,
        "show_base_url": True,
        "key_placeholder": "",
    },
    "gemini": {
        "label": "Google Gemini",
        "base_url": "",
        "url_placeholder": "https://generativelanguage.googleapis.com",
        "model": "gemini-2.5-flash",
        "model_placeholder": "gemini-2.5-flash",
        "suggested": "gemini-2.5-flash, gemini-2.5-pro, gemini-2.0-flash",
        "requires_key": True,
        "show_api_key": True,
        "show_base_url": False,
        "key_placeholder": "AIza...",
    },
    "anthropic": {
        "label": "Anthropic Claude",
        "base_url": "",
        "url_placeholder": "https://api.anthropic.com",
        "model": "claude-sonnet-4-20250514",
        "model_placeholder": "claude-sonnet-4-20250514",
        "suggested": "claude-sonnet-4-20250514, claude-3-5-haiku-latest",
        "requires_key": True,
        "show_api_key": True,
        "show_base_url": False,
        "key_placeholder": "sk-ant-...",
    },
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "url_placeholder": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "model_placeholder": "gpt-4o-mini",
        "suggested": "gpt-4o-mini, gpt-4o, gpt-4.1-mini",
        "requires_key": True,
        "show_api_key": True,
        "show_base_url": True,
        "key_placeholder": "sk-...",
    },
    "groq": {
        "label": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "url_placeholder": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "model_placeholder": "llama-3.3-70b-versatile",
        "suggested": "llama-3.3-70b-versatile, llama-3.1-8b-instant",
        "requires_key": True,
        "show_api_key": True,
        "show_base_url": True,
        "key_placeholder": "gsk_...",
    },
    "openrouter": {
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "url_placeholder": "https://openrouter.ai/api/v1",
        "model": "openai/gpt-4o-mini",
        "model_placeholder": "openai/gpt-4o-mini",
        "suggested": "openai/gpt-4o-mini, anthropic/claude-sonnet-4, google/gemini-2.5-flash",
        "requires_key": True,
        "show_api_key": True,
        "show_base_url": True,
        "key_placeholder": "sk-or-...",
    },
    "deepseek": {
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "url_placeholder": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "model_placeholder": "deepseek-chat",
        "suggested": "deepseek-chat, deepseek-reasoner",
        "requires_key": True,
        "show_api_key": True,
        "show_base_url": True,
        "key_placeholder": "sk-...",
    },
    "mistral": {
        "label": "Mistral",
        "base_url": "https://api.mistral.ai/v1",
        "url_placeholder": "https://api.mistral.ai/v1",
        "model": "mistral-small-latest",
        "model_placeholder": "mistral-small-latest",
        "suggested": "mistral-small-latest, mistral-large-latest, codestral-latest",
        "requires_key": True,
        "show_api_key": True,
        "show_base_url": True,
        "key_placeholder": "...",
    },
    "openai_compatible": {
        "label": "Custom OpenAI-Compatible",
        "base_url": "http://localhost:1234/v1",
        "url_placeholder": "http://localhost:1234/v1",
        "model": "local-model",
        "model_placeholder": "local-model",
        "suggested": "LM Studio, vLLM, LocalAI, or custom /v1 server",
        "requires_key": False,
        "show_api_key": True,
        "show_base_url": True,
        "key_placeholder": "Optional for local servers",
    },
}

PROVIDER_LABELS: dict[str, str] = {
    key: spec["label"] for key, spec in PROVIDER_UI_SPECS.items()
}

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    :root {
        --bg-canvas: #F8FAFC;
        --bg-surface: #FFFFFF;
        --bg-muted: #F1F5F9;
        --text-primary: #0F172A;
        --text-secondary: #475569;
        --accent-blue: #2563EB;
        --accent-blue-hover: #1D4ED8;
        --accent-violet: #4F46E5;
        --border-subtle: #E2E8F0;
        --border-strong: #CBD5E1;
    }

    /* App canvas and top/bottom Chrome */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div {
        background-color: var(--bg-canvas) !important;
        color: var(--text-primary) !important;
    }

    [data-testid="stHeader"] {
        background-color: var(--bg-canvas) !important;
        border-bottom: 1px solid var(--border-subtle);
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: var(--bg-surface) !important;
        border-right: 1px solid var(--border-subtle);
    }

    section[data-testid="stSidebar"] * {
        color: var(--text-primary);
    }

    /* Main container spacing */
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 2rem !important;
        max-width: 960px;
    }

    /* Brand mark in sidebar */
    .dm-brand {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        padding: 0.65rem 0.8rem;
        background: var(--bg-canvas);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        margin-bottom: 1.1rem;
    }

    .dm-brand-mark {
        width: 32px;
        height: 32px;
        border-radius: 8px;
        background: var(--accent-blue);
        color: #FFFFFF !important;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.85rem;
        flex-shrink: 0;
    }

    .dm-brand-title {
        font-weight: 700;
        color: var(--text-primary) !important;
        font-size: 1rem;
        line-height: 1.2;
    }

    .dm-brand-tag {
        font-size: 0.74rem;
        color: var(--text-secondary) !important;
    }

    /* Header */
    .dm-header {
        padding-bottom: 1rem;
        border-bottom: 1px solid var(--border-subtle);
        margin-bottom: 1.25rem;
    }

    .dm-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: -0.025em;
        margin: 0;
        line-height: 1.2;
    }

    .dm-subtitle {
        font-size: 0.96rem;
        color: var(--text-secondary);
        margin: 0.3rem 0 0 0;
    }

    .dm-section-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--text-secondary) !important;
        margin-bottom: 0.45rem;
    }

    /* Cards & document items */
    .dm-card {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }

    .dm-doc-card {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        padding: 0.75rem 0.85rem;
        margin-bottom: 0.45rem;
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }

    .dm-doc-card-active {
        background: #EFF6FF;
        border: 1px solid #93C5FD;
        border-radius: 10px;
        padding: 0.75rem 0.85rem;
        margin-bottom: 0.45rem;
    }

    .dm-doc-name {
        font-size: 0.88rem;
        font-weight: 600;
        color: var(--text-primary) !important;
        word-break: break-word;
    }

    .dm-doc-meta {
        font-size: 0.78rem;
        color: var(--text-secondary) !important;
        margin-top: 0.25rem;
    }

    .dm-status-ok {
        color: #166534 !important;
        background: #DCFCE7;
        border: 1px solid #BBF7D0;
        padding: 0.1rem 0.48rem;
        border-radius: 999px;
        font-size: 0.7rem;
        font-weight: 600;
        white-space: nowrap;
    }

    /* Active document banner */
    .dm-active-bar {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-left: 3px solid var(--accent-blue);
        border-radius: 8px;
        padding: 0.7rem 1rem;
        margin: 0.5rem 0 1.15rem 0;
        font-size: 0.88rem;
        color: var(--text-secondary);
    }

    .dm-active-bar strong {
        color: var(--text-primary);
    }

    /* Citation badges */
    .dm-sources-row {
        margin-top: 0.55rem;
        padding-top: 0.45rem;
        border-top: 1px solid var(--border-subtle);
    }

    .dm-sources-label {
        font-size: 0.76rem;
        font-weight: 600;
        color: var(--text-secondary);
        margin-right: 0.4rem;
    }

    .dm-badge {
        display: inline-block;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        background: #EEF2FF;
        color: #4338CA;
        border: 1px solid #C7D2FE;
        margin-right: 0.35rem;
        margin-top: 0.2rem;
    }

    /* File uploader styling */
    [data-testid="stFileUploaderDropzone"] {
        background-color: var(--bg-canvas) !important;
        border: 1px dashed var(--border-strong) !important;
        border-radius: 10px !important;
        color: var(--text-primary) !important;
    }

    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderFileName"],
    [data-testid="stFileUploaderFileData"] {
        color: var(--text-primary) !important;
    }

    [data-testid="stFileUploaderDropzone"] button {
        background-color: var(--bg-surface) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: 8px !important;
    }

    /* Selectbox & dropdown popover styling */
    [data-baseweb="select"] > div {
        background-color: var(--bg-surface) !important;
        border-color: var(--border-strong) !important;
        color: var(--text-primary) !important;
        border-radius: 8px !important;
    }

    [data-baseweb="popover"],
    [data-baseweb="menu"] {
        background-color: var(--bg-surface) !important;
        color: var(--text-primary) !important;
    }

    /* Buttons */
    .stButton > button {
        background-color: var(--bg-surface) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
        font-size: 0.85rem !important;
        transition: all 0.15s ease;
    }

    .stButton > button:hover:not(:disabled) {
        border-color: var(--accent-blue) !important;
        color: var(--accent-blue) !important;
        background-color: #EFF6FF !important;
    }

    .stButton > button:disabled {
        opacity: 0.55 !important;
        color: var(--text-secondary) !important;
        background-color: var(--bg-muted) !important;
    }

    .stButton > button[kind="primary"] {
        background-color: var(--accent-blue) !important;
        color: #FFFFFF !important;
        border-color: var(--accent-blue) !important;
    }

    .stButton > button[kind="primary"]:hover:not(:disabled) {
        background-color: var(--accent-blue-hover) !important;
        border-color: var(--accent-blue-hover) !important;
        color: #FFFFFF !important;
    }

    .stButton > button[kind="primary"] * {
        color: #FFFFFF !important;
    }

    /* Chat messages */
    div[data-testid="stChatMessage"] {
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 10px !important;
        padding: 0.85rem 1.05rem !important;
        margin-bottom: 0.7rem !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }

    /* Chat input */
    [data-testid="stChatInput"] {
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: 12px !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }

    [data-testid="stChatInput"] textarea {
        color: var(--text-primary) !important;
    }

    /* Sidebar text inputs and expander */
    section[data-testid="stSidebar"] [data-testid="stTextInput"] input {
        background-color: var(--bg-surface) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: 8px !important;
    }

    section[data-testid="stSidebar"] [data-testid="stExpander"] {
        background-color: var(--bg-canvas) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 10px !important;
        margin-bottom: 0.75rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def get_backend_url() -> str:
    raw = str(st.session_state.get("cfg_backend_url", DEFAULT_BACKEND_URL)).strip().rstrip("/")
    return raw or DEFAULT_BACKEND_URL


def _extract_error(response: requests.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict) and payload.get("detail"):
            detail = payload["detail"]
            if isinstance(detail, list) and detail:
                first = detail[0]
                if isinstance(first, dict) and first.get("msg"):
                    return str(first["msg"])
            return str(detail)
    except ValueError:
        pass
    return f"HTTP {response.status_code}: {response.text[:200]}"


def api_health() -> tuple[bool, Optional[dict[str, Any]], Optional[str]]:
    try:
        resp = requests.get(f"{get_backend_url()}/health", timeout=HEALTH_TIMEOUT)
        if resp.ok:
            return True, resp.json(), None
        return False, None, _extract_error(resp)
    except requests.RequestException as exc:
        return False, None, str(exc)


def api_test_llm(
    llm_config: dict[str, Any],
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    try:
        resp = requests.post(
            f"{get_backend_url()}/api/llm/test",
            json={"llm_config": llm_config},
            timeout=15,
        )
        if resp.ok:
            return resp.json(), None
        return None, _extract_error(resp)
    except requests.RequestException as exc:
        return None, f"Connection test failed: {exc}"


def api_list_documents() -> tuple[list[dict[str, Any]], Optional[str]]:
    try:
        resp = requests.get(f"{get_backend_url()}/api/documents", timeout=DEFAULT_TIMEOUT)
        if resp.ok:
            return resp.json().get("documents", []), None
        return [], _extract_error(resp)
    except requests.RequestException as exc:
        return [], f"Unable to reach backend API: {exc}"


def api_upload_document(file_name: str, file_bytes: bytes) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    try:
        files = {"file": (file_name, file_bytes, "application/pdf")}
        resp = requests.post(
            f"{get_backend_url()}/api/upload",
            files=files,
            timeout=UPLOAD_TIMEOUT,
        )
        if resp.ok:
            return resp.json(), None
        return None, _extract_error(resp)
    except requests.RequestException as exc:
        return None, f"Upload request failed: {exc}"


def api_delete_document(document_id: str) -> tuple[bool, Optional[str]]:
    try:
        resp = requests.delete(
            f"{get_backend_url()}/api/documents/{document_id}",
            timeout=DEFAULT_TIMEOUT,
        )
        if resp.ok:
            return True, None
        return False, _extract_error(resp)
    except requests.RequestException as exc:
        return False, f"Delete request failed: {exc}"


def api_queue_status() -> Optional[dict[str, Any]]:
    try:
        resp = requests.get(f"{get_backend_url()}/api/chat/queue", timeout=HEALTH_TIMEOUT)
        if resp.ok:
            return resp.json()
    except requests.RequestException:
        pass
    return None


def api_chat_stream(
    document_id: str,
    question: str,
    result_meta: dict[str, Any],
    status_placeholder: Any = None,
    llm_config: Optional[dict[str, Any]] = None,
) -> Iterator[str]:
    """Stream queue updates and tokens from FastAPI /api/chat/stream."""
    request_body: dict[str, Any] = {
        "document_id": document_id,
        "question": question,
    }
    if llm_config is not None:
        request_body["llm_config"] = llm_config

    try:
        with requests.post(
            f"{get_backend_url()}/api/chat/stream",
            json=request_body,
            stream=True,
            timeout=DEFAULT_TIMEOUT,
        ) as resp:
            if not resp.ok:
                result_meta["error"] = _extract_error(resp)
                return

            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                event = json.loads(raw_line)
                event_type = event.get("type")
                if event_type == "queue":
                    if status_placeholder is not None:
                        pos = int(event.get("position", 0))
                        msg = event.get("message", "")
                        if pos > 0:
                            status_placeholder.info(msg)
                        else:
                            status_placeholder.caption(msg)
                elif event_type == "token":
                    if status_placeholder is not None:
                        status_placeholder.empty()
                        status_placeholder = None
                    chunk = event.get("content", "")
                    if len(chunk) > 24:
                        for word in re.findall(r"\S+\s*|\s+", chunk):
                            yield word
                            time.sleep(0.015)
                    elif chunk:
                        yield chunk
                elif event_type == "done":
                    if status_placeholder is not None:
                        status_placeholder.empty()
                    result_meta["status"] = event.get("status", "success")
                    result_meta["sources"] = event.get("sources", [])
                elif event_type == "error":
                    if status_placeholder is not None:
                        status_placeholder.empty()
                    result_meta["error"] = event.get(
                        "detail", "Streaming error occurred."
                    )
    except requests.RequestException as exc:
        if status_placeholder is not None:
            status_placeholder.empty()
        result_meta["error"] = f"Chat stream failed: {exc}"


def init_session_state() -> None:
    if "chat_histories" not in st.session_state:
        st.session_state.chat_histories = {}
    if "selected_doc_id" not in st.session_state:
        st.session_state.selected_doc_id = None
    if "last_upload_result" not in st.session_state:
        st.session_state.last_upload_result = None
    if "is_generating" not in st.session_state:
        st.session_state.is_generating = False
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None
    if "pending_doc_id" not in st.session_state:
        st.session_state.pending_doc_id = None
    if "cfg_provider" not in st.session_state:
        st.session_state.cfg_provider = "ollama"
    if "cfg_base_url" not in st.session_state:
        st.session_state.cfg_base_url = ""
    if "cfg_api_key" not in st.session_state:
        st.session_state.cfg_api_key = ""
    if "cfg_model" not in st.session_state:
        st.session_state.cfg_model = ""
    if "cfg_temperature" not in st.session_state:
        st.session_state.cfg_temperature = 0.2
    if "cfg_backend_url" not in st.session_state:
        st.session_state.cfg_backend_url = DEFAULT_BACKEND_URL
    if "cfg_test_result" not in st.session_state:
        st.session_state.cfg_test_result = None


def _on_provider_change() -> None:
    provider = st.session_state.cfg_provider
    spec = PROVIDER_UI_SPECS.get(provider, PROVIDER_UI_SPECS["ollama"])
    st.session_state.cfg_base_url = spec["base_url"]
    st.session_state.cfg_model = spec["model"]
    st.session_state.cfg_api_key = ""
    st.session_state.cfg_test_result = None


def _clear_test_result() -> None:
    st.session_state.cfg_test_result = None


def _reset_api_config() -> None:
    st.session_state.cfg_provider = "ollama"
    st.session_state.cfg_base_url = ""
    st.session_state.cfg_api_key = ""
    st.session_state.cfg_model = ""
    st.session_state.cfg_temperature = 0.2
    st.session_state.cfg_backend_url = DEFAULT_BACKEND_URL
    st.session_state.cfg_test_result = None


def build_ephemeral_llm_config() -> Optional[dict[str, Any]]:
    """Build transient per-request LLM config from session state (returns None for server default)."""
    provider = st.session_state.cfg_provider
    base_url = str(st.session_state.cfg_base_url).strip().rstrip("/")
    api_key = str(st.session_state.cfg_api_key).strip()
    model = str(st.session_state.cfg_model).strip()
    temperature = float(st.session_state.cfg_temperature)

    if (
        provider == "ollama"
        and not base_url
        and not model
        and abs(temperature - 0.2) < 1e-6
    ):
        return None

    cfg: dict[str, Any] = {
        "provider": provider,
        "temperature": temperature,
    }
    if base_url:
        cfg["base_url"] = base_url
    if model:
        cfg["model"] = model
    if api_key:
        cfg["api_key"] = api_key
    return cfg


def is_missing_required_api_key() -> bool:
    provider = st.session_state.cfg_provider
    api_key = str(st.session_state.cfg_api_key).strip()
    base_url = str(st.session_state.cfg_base_url).strip().lower()
    spec = PROVIDER_UI_SPECS.get(provider, {})
    if spec.get("requires_key"):
        return not api_key
    if provider == "openai_compatible" and (not base_url or "api.openai.com" in base_url):
        return not api_key
    return False


def render_sources(sources: list[dict[str, Any]]) -> None:
    """Render deduplicated page citation badges."""
    if not sources:
        return
    badges = "".join(
        f'<span class="dm-badge">Page {int(src["page_number"])}'
        + (
            f' &middot; {float(src["relevance_score"]):.2f}'
            if src.get("relevance_score") is not None
            else ""
        )
        + "</span>"
        for src in sources
    )
    st.markdown(
        f'<div class="dm-sources-row">'
        f'<span class="dm-sources-label">Sources:</span>{badges}</div>',
        unsafe_allow_html=True,
    )


init_session_state()

backend_ok, health_data, health_error = api_health()
documents, docs_error = api_list_documents() if backend_ok else ([], None)
queue_data = api_queue_status() if backend_ok else None

doc_ids = [doc["document_id"] for doc in documents]
if st.session_state.selected_doc_id not in doc_ids:
    st.session_state.selected_doc_id = doc_ids[0] if doc_ids else None

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown(
        """
        <div class="dm-brand">
            <span class="dm-brand-mark">DM</span>
            <div>
                <div class="dm-brand-title">DocuMind AI</div>
                <div class="dm-brand-tag">Document Intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ephemeral_cfg = build_ephemeral_llm_config()
    missing_api_key = is_missing_required_api_key()

    if backend_ok and health_data:
        if ephemeral_cfg is None:
            llm_name = health_data.get("llm_model", "local")
            if not health_data.get("ollama_connected"):
                st.warning(
                    "Backend is online, but local Ollama is not reachable at `127.0.0.1:11434`. "
                    "Start Ollama or configure an API below."
                )
            elif not health_data.get("model_available"):
                st.warning(
                    f"Ollama is running, but model `{llm_name}` is not pulled. "
                    f"Run `ollama pull {llm_name}` or configure another API below."
                )
            else:
                st.caption(f"Local LLM ready: `{llm_name}`")
        else:
            active_provider = PROVIDER_LABELS.get(
                ephemeral_cfg["provider"], ephemeral_cfg["provider"]
            )
            active_model = ephemeral_cfg.get("model") or "default"
            st.caption(f"Session API: `{active_provider}` · `{active_model}`")
            if missing_api_key:
                st.warning("Enter your API key in API Configuration below.")

        if queue_data is not None:
            st.caption(
                f"LLM Queue: {queue_data['active']} active · "
                f"{queue_data['pending']} waiting · "
                f"{queue_data['total_processed']} answered"
            )
    else:
        st.error(
            f"Backend offline at `{get_backend_url()}`. "
            "Run `uvicorn app.main:app --reload`."
        )

    is_busy = bool(st.session_state.is_generating)

    with st.expander(
        "API Configuration (Session Only)",
        expanded=bool(st.session_state.cfg_test_result or missing_api_key),
    ):
        st.caption(
            "Kept only in active browser session memory. Never saved to disk or backend."
        )
        st.selectbox(
            "Provider",
            options=list(PROVIDER_LABELS.keys()),
            key="cfg_provider",
            format_func=lambda key: PROVIDER_LABELS[key],
            on_change=_on_provider_change,
            disabled=is_busy,
        )

        selected_provider = st.session_state.cfg_provider
        provider_spec = PROVIDER_UI_SPECS.get(
            selected_provider, PROVIDER_UI_SPECS["ollama"]
        )

        if provider_spec["show_base_url"]:
            st.text_input(
                "Base URL",
                key="cfg_base_url",
                placeholder=provider_spec["url_placeholder"],
                on_change=_clear_test_result,
                disabled=is_busy,
            )

        if provider_spec["show_api_key"]:
            st.text_input(
                f"{provider_spec['label']} API Key",
                key="cfg_api_key",
                type="password",
                placeholder=provider_spec["key_placeholder"],
                on_change=_clear_test_result,
                disabled=is_busy,
            )

        st.text_input(
            "Model Name",
            key="cfg_model",
            placeholder=provider_spec["model_placeholder"],
            on_change=_clear_test_result,
            disabled=is_busy,
        )
        if provider_spec["suggested"]:
            st.caption(f"Presets: {provider_spec['suggested']}")

        st.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            step=0.05,
            key="cfg_temperature",
            on_change=_clear_test_result,
            disabled=is_busy,
        )
        st.text_input(
            "Backend FastAPI URL",
            key="cfg_backend_url",
            placeholder=DEFAULT_BACKEND_URL,
            on_change=_clear_test_result,
            disabled=is_busy,
        )

        col_test, col_reset = st.columns([1, 1])
        with col_test:
            if st.button(
                "Test API",
                use_container_width=True,
                disabled=is_busy or not backend_ok,
            ):
                test_payload = ephemeral_cfg or {"provider": "ollama"}
                test_res, test_err = api_test_llm(test_payload)
                if test_err:
                    st.session_state.cfg_test_result = ("error", test_err)
                elif test_res:
                    if test_res.get("connected") and test_res.get("model_available"):
                        st.session_state.cfg_test_result = ("success", test_res["message"])
                    elif test_res.get("connected"):
                        st.session_state.cfg_test_result = ("warning", test_res["message"])
                    else:
                        st.session_state.cfg_test_result = ("error", test_res["message"])
                st.rerun()
        with col_reset:
            st.button(
                "Reset",
                use_container_width=True,
                on_click=_reset_api_config,
                disabled=is_busy,
            )

        if st.session_state.cfg_test_result:
            kind, msg = st.session_state.cfg_test_result
            if kind == "success":
                st.success(msg)
            elif kind == "warning":
                st.warning(msg)
            else:
                st.error(msg)

    st.markdown('<div class="dm-section-label">Upload PDF</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"],
        accept_multiple_files=False,
        disabled=is_busy,
        label_visibility="collapsed",
        help="Upload a text-based PDF document to index into ChromaDB.",
    )

    if st.button(
        "Process Document",
        type="primary",
        use_container_width=True,
        disabled=is_busy or not (backend_ok and uploaded_file is not None),
    ):
        with st.spinner(
            f"Extracting, chunking, and embedding '{uploaded_file.name}' (large PDFs may take 1–2 min)..."
        ):
            result, err = api_upload_document(
                uploaded_file.name, uploaded_file.getvalue()
            )
        if err:
            st.error(err)
        elif result:
            st.session_state.last_upload_result = result
            st.session_state.selected_doc_id = result["document_id"]
            st.rerun()

    if st.session_state.last_upload_result:
        res = st.session_state.last_upload_result
        if res.get("duplicate"):
            st.info(
                f"**{res['filename']}** is already uploaded and indexed "
                f"({res['total_pages']} pages, {res['total_chunks']} chunks). "
                "Selected existing document."
            )
        else:
            st.success(
                f"Processed **{res['filename']}** — "
                f"{res['total_pages']} pages, {res['total_chunks']} chunks."
            )

    st.divider()
    st.markdown(
        f'<div class="dm-section-label">Indexed Documents ({len(documents)})</div>',
        unsafe_allow_html=True,
    )

    if docs_error:
        st.error(docs_error)
    elif not documents:
        st.caption("No documents uploaded yet.")
    else:
        for doc in documents:
            doc_id = doc["document_id"]
            is_active = doc_id == st.session_state.selected_doc_id
            safe_name = html.escape(doc["filename"])
            safe_status = html.escape(doc["status"])
            card_class = "dm-doc-card-active" if is_active else "dm-doc-card"

            st.markdown(
                f"""
                <div class="{card_class}">
                    <div style="display:flex; justify-content:space-between; align-items:center; gap:0.4rem;">
                        <span class="dm-doc-name">{safe_name}</span>
                        <span class="dm-status-ok">{safe_status}</span>
                    </div>
                    <div class="dm-doc-meta">
                        {doc['total_pages']} pages &middot; {doc['total_chunks']} chunks
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            col_select, col_delete = st.columns([1, 1])
            with col_select:
                if st.button(
                    "Active" if is_active else "Select",
                    key=f"select_{doc_id}",
                    use_container_width=True,
                    disabled=is_active or is_busy,
                ):
                    st.session_state.selected_doc_id = doc_id
                    st.rerun()
            with col_delete:
                if st.button(
                    "Delete",
                    key=f"delete_{doc_id}",
                    use_container_width=True,
                    disabled=is_busy,
                ):
                    deleted, del_err = api_delete_document(doc_id)
                    if del_err:
                        st.error(del_err)
                    elif deleted:
                        st.session_state.chat_histories.pop(doc_id, None)
                        if (
                            st.session_state.last_upload_result
                            and st.session_state.last_upload_result.get("document_id") == doc_id
                        ):
                            st.session_state.last_upload_result = None
                        if st.session_state.selected_doc_id == doc_id:
                            st.session_state.selected_doc_id = None
                        st.rerun()

# ---------------- MAIN SECTION ----------------
st.markdown(
    """
    <div class="dm-header">
        <h1 class="dm-title">DocuMind AI</h1>
        <p class="dm-subtitle">Your documents. Your questions. Intelligent answers.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not documents:
    st.markdown(
        """
        <div class="dm-card">
            <h3 style="margin-top:0; margin-bottom:0.4rem; color:#0F172A; font-size:1.1rem;">Welcome to DocuMind AI</h3>
            <p style="color:#475569; margin-bottom:0; font-size:0.94rem; line-height:1.55;">
                Upload a PDF document in the sidebar to extract page text, generate semantic embeddings
                with <code>BAAI/bge-small-en-v1.5</code>, store vectors in ChromaDB, and ask grounded questions
                with page-level source citations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    doc_map = {doc["document_id"]: doc for doc in documents}
    top_left, top_right = st.columns([4, 1])

    with top_left:
        selected_id = st.selectbox(
            "Active Document",
            options=doc_ids,
            index=doc_ids.index(st.session_state.selected_doc_id)
            if st.session_state.selected_doc_id in doc_ids
            else 0,
            disabled=is_busy,
            format_func=lambda did: (
                f"{doc_map[did]['filename']} "
                f"({doc_map[did]['total_pages']} pages, {doc_map[did]['total_chunks']} chunks)"
            ),
        )
        if selected_id != st.session_state.selected_doc_id:
            st.session_state.selected_doc_id = selected_id

    with top_right:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        if st.button("Clear Chat", use_container_width=True, disabled=is_busy):
            st.session_state.chat_histories[st.session_state.selected_doc_id] = []
            st.rerun()

    active_doc = doc_map[st.session_state.selected_doc_id]
    safe_active_name = html.escape(active_doc["filename"])
    st.markdown(
        f'<div class="dm-active-bar">'
        f'Querying <strong>{safe_active_name}</strong> &middot; '
        f'{active_doc["total_pages"]} pages &middot; {active_doc["total_chunks"]} indexed chunks.'
        f"</div>",
        unsafe_allow_html=True,
    )

    history = st.session_state.chat_histories.setdefault(
        active_doc["document_id"], []
    )

    chat_container = st.container()

    with chat_container:
        if not history:
            st.markdown(
                f"""
                <div class="dm-card" style="background:#FFFFFF;">
                    <div style="font-weight:600; color:#0F172A; margin-bottom:0.25rem;">Ready to answer questions</div>
                    <div style="color:#475569; font-size:0.9rem;">
                        Ask anything covered in <strong>{safe_active_name}</strong> below. Answers are grounded strictly in the document and include source page numbers.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        for entry in history:
            with st.chat_message(entry["role"]):
                st.markdown(entry["content"])
                if entry["role"] == "assistant":
                    render_sources(entry.get("sources") or [])

    # Render chat input BEFORE streaming with a fixed key & placeholder so only one input mounts
    chat_placeholder = (
        "Enter your API key in the sidebar to chat..."
        if missing_api_key
        else f"Ask a question about {active_doc['filename']}..."
    )
    prompt = st.chat_input(
        chat_placeholder,
        key="documind_chat_input",
        disabled=(not backend_ok) or is_busy or missing_api_key,
    )

    if prompt and not is_busy:
        cleaned_prompt = prompt.strip()
        if cleaned_prompt:
            history.append({"role": "user", "content": cleaned_prompt})
            st.session_state.pending_question = cleaned_prompt
            st.session_state.pending_doc_id = active_doc["document_id"]
            st.session_state.is_generating = True
            st.rerun()

    if is_busy and st.session_state.pending_question:
        target_doc_id = st.session_state.pending_doc_id or active_doc["document_id"]
        target_question = st.session_state.pending_question
        target_history = st.session_state.chat_histories.setdefault(target_doc_id, [])

        with chat_container:
            with st.chat_message("assistant"):
                status_holder = st.empty()
                status_holder.caption("Searching document and generating answer...")
                stream_meta: dict[str, Any] = {
                    "sources": [],
                    "status": "success",
                    "error": None,
                }
                try:
                    streamed_text = st.write_stream(
                        api_chat_stream(
                            document_id=target_doc_id,
                            question=target_question,
                            result_meta=stream_meta,
                            status_placeholder=status_holder,
                            llm_config=ephemeral_cfg,
                        )
                    )
                finally:
                    status_holder.empty()
                    st.session_state.is_generating = False
                    st.session_state.pending_question = None
                    st.session_state.pending_doc_id = None

                if stream_meta["error"]:
                    st.error(stream_meta["error"])
                    target_history.append(
                        {
                            "role": "assistant",
                            "content": f"Error: {stream_meta['error']}",
                            "sources": [],
                        }
                    )
                else:
                    answer_text = (
                        streamed_text
                        if isinstance(streamed_text, str)
                        else "".join(streamed_text or [])
                    )
                    sources = stream_meta["sources"]
                    render_sources(sources)
                    target_history.append(
                        {
                            "role": "assistant",
                            "content": answer_text,
                            "sources": sources,
                        }
                    )

        st.rerun()
