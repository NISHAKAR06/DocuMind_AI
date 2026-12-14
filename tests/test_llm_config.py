"""Tests for ephemeral per-request LLM API configuration (never persisted)."""

import json
import httpx
import pytest
from pydantic import ValidationError

from app.schemas.chat_schema import LLMConfig
from app.services.llm_service import LLMService
from tests.conftest import build_sample_pdf_bytes


SAMPLE_PAGES = [
    (
        "Page 1: Architecture Overview. "
        "DocuMind AI supports ephemeral per-request API configuration for Ollama, "
        "OpenAI-compatible APIs, and Google Gemini without persisting credentials."
    ),
]


_REAL_HTTPX_CLIENT = httpx.Client


def _make_mock_provider_client(
    provider: str,
    reply_text: str = "Ephemeral provider grounded answer.",
    model_name: str = "gpt-4o-mini",
    recorded_requests: list[dict] | None = None,
    auth_error: bool = False,
) -> httpx.Client:
    """Create a mocked httpx.Client simulating OpenAI-compatible or Gemini APIs."""

    def handler(request: httpx.Request) -> httpx.Response:
        if recorded_requests is not None:
            recorded_requests.append(
                {
                    "method": request.method,
                    "url": str(request.url),
                    "headers": dict(request.headers),
                    "body": request.content.decode("utf-8") if request.content else "",
                }
            )

        if auth_error:
            return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

        if provider == "openai_compatible":
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": [{"id": model_name}]})

            if request.url.path.endswith("/chat/completions"):
                body = json.loads(request.content.decode("utf-8"))
                if body.get("stream"):
                    words = reply_text.split(" ")
                    sse_lines = []
                    for idx, word in enumerate(words):
                        token = word if idx == 0 else f" {word}"
                        sse_lines.append(
                            f"data: {json.dumps({'choices': [{'delta': {'content': token}}]})}"
                        )
                    sse_lines.append("data: [DONE]")
                    return httpx.Response(
                        200,
                        content=("\n".join(sse_lines) + "\n").encode("utf-8"),
                        headers={"content-type": "text/event-stream"},
                    )
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"role": "assistant", "content": reply_text}}]},
                )

        if provider == "gemini":
            if request.url.path.endswith("/models"):
                return httpx.Response(
                    200,
                    json={"models": [{"name": f"models/{model_name}"}]},
                )

            if ":generateContent" in request.url.path:
                return httpx.Response(
                    200,
                    json={
                        "candidates": [
                            {"content": {"parts": [{"text": reply_text}], "role": "model"}}
                        ]
                    },
                )

            if ":streamGenerateContent" in request.url.path:
                words = reply_text.split(" ")
                sse_lines = []
                for idx, word in enumerate(words):
                    token = word if idx == 0 else f" {word}"
                    payload = {
                        "candidates": [
                            {"content": {"parts": [{"text": token}], "role": "model"}}
                        ]
                    }
                    sse_lines.append(f"data: {json.dumps(payload)}")
                return httpx.Response(
                    200,
                    content=("\n".join(sse_lines) + "\n").encode("utf-8"),
                    headers={"content-type": "text/event-stream"},
                )

        if provider == "anthropic":
            if request.url.path.endswith("/v1/models"):
                return httpx.Response(200, json={"data": [{"id": model_name}]})

            if request.url.path.endswith("/v1/messages"):
                body = json.loads(request.content.decode("utf-8"))
                if body.get("stream"):
                    words = reply_text.split(" ")
                    sse_lines = ["event: message_start", 'data: {"type": "message_start"}']
                    for idx, word in enumerate(words):
                        token = word if idx == 0 else f" {word}"
                        sse_lines.append("event: content_block_delta")
                        sse_lines.append(
                            "data: "
                            + json.dumps(
                                {
                                    "type": "content_block_delta",
                                    "index": 0,
                                    "delta": {"type": "text_delta", "text": token},
                                }
                            )
                        )
                    sse_lines.extend(
                        ["event: message_stop", 'data: {"type": "message_stop"}']
                    )
                    return httpx.Response(
                        200,
                        content=("\n".join(sse_lines) + "\n").encode("utf-8"),
                        headers={"content-type": "text/event-stream"},
                    )
                return httpx.Response(
                    200,
                    json={"content": [{"type": "text", "text": reply_text}]},
                )

        return httpx.Response(404, json={"error": {"message": "Not found"}})

    return _REAL_HTTPX_CLIENT(transport=httpx.MockTransport(handler))


def test_llm_config_validation_and_secret_redaction():
    with pytest.raises(ValidationError):
        LLMConfig(provider="gemini", model="gemini-2.5-flash")

    for cloud_provider in ("anthropic", "openai", "groq", "openrouter", "deepseek", "mistral"):
        with pytest.raises(ValidationError):
            LLMConfig(provider=cloud_provider)

    with pytest.raises(ValidationError):
        LLMConfig(provider="openai_compatible", model="gpt-4o-mini")

    with pytest.raises(ValidationError):
        LLMConfig(provider="ollama", base_url="ftp://invalid-scheme")

    # Local OpenAI-compatible server without API key is allowed
    local_cfg = LLMConfig(
        provider="openai_compatible",
        base_url="http://localhost:1234/v1/",
        model="local-model",
    )
    assert local_cfg.base_url == "http://localhost:1234/v1"

    # API key must never appear in repr()
    secret = "sk-super-secret-value-12345"
    secret_cfg = LLMConfig(provider="openai_compatible", api_key=secret, model="gpt-4o-mini")
    assert secret not in repr(secret_cfg)


def test_openai_compatible_test_chat_and_stream_are_ephemeral(api_client, monkeypatch):
    client, app = api_client
    pdf_bytes = build_sample_pdf_bytes(SAMPLE_PAGES)
    doc_id = client.post(
        "/api/upload",
        files={"file": ("ephemeral.pdf", pdf_bytes, "application/pdf")},
    ).json()["document_id"]

    recorded: list[dict] = []
    secret_key = "sk-test-ephemeral-key"

    def mock_client_factory(*args, **kwargs):
        return _make_mock_provider_client(
            provider="openai_compatible",
            reply_text="Ephemeral OpenAI answer.",
            model_name="gpt-4o-mini",
            recorded_requests=recorded,
        )

    monkeypatch.setattr("app.services.llm_service.httpx.Client", mock_client_factory)

    cfg_payload = {
        "provider": "openai_compatible",
        "base_url": "https://api.openai.com/v1",
        "api_key": secret_key,
        "model": "gpt-4o-mini",
        "temperature": 0.1,
    }

    test_resp = client.post("/api/llm/test", json={"llm_config": cfg_payload})
    assert test_resp.status_code == 200
    assert test_resp.json()["connected"] is True
    assert test_resp.json()["model_available"] is True
    assert secret_key not in test_resp.text

    chat_resp = client.post(
        "/api/chat",
        json={
            "document_id": doc_id,
            "question": "How does DocuMind AI handle API configuration?",
            "llm_config": cfg_payload,
        },
    )
    assert chat_resp.status_code == 200
    assert chat_resp.json()["status"] == "success"
    assert chat_resp.json()["answer"] == "Ephemeral OpenAI answer."

    with client.stream(
        "POST",
        "/api/chat/stream",
        json={
            "document_id": doc_id,
            "question": "Which APIs does DocuMind AI support?",
            "llm_config": cfg_payload,
        },
    ) as stream_resp:
        assert stream_resp.status_code == 200
        events = [json.loads(line) for line in stream_resp.iter_lines() if line]

    tokens = [e["content"] for e in events if e["type"] == "token"]
    assert "".join(tokens) == "Ephemeral OpenAI answer."
    assert any(e["type"] == "done" and e["status"] == "success" for e in events)
    assert all(req["headers"].get("authorization") == f"Bearer {secret_key}" for req in recorded)

    # Confirm server-level default LLMService was never modified or stored
    server_llm: LLMService = app.state.services.llm_service
    assert server_llm.provider == "ollama"
    assert server_llm.api_key is None
    assert server_llm.model == "qwen2.5-coder:7b"

    # Subsequent request without llm_config still uses default Ollama mock
    default_resp = client.post(
        "/api/chat",
        json={
            "document_id": doc_id,
            "question": "What does DocuMind AI support?",
        },
    )
    assert default_resp.status_code == 200
    assert "Machine learning" in default_resp.json()["answer"]


def test_gemini_test_chat_stream_and_auth_error(api_client, monkeypatch):
    client, app = api_client
    pdf_bytes = build_sample_pdf_bytes(SAMPLE_PAGES)
    doc_id = client.post(
        "/api/upload",
        files={"file": ("gemini_doc.pdf", pdf_bytes, "application/pdf")},
    ).json()["document_id"]

    recorded: list[dict] = []
    secret_key = "AIzaTestEphemeralKey123"

    monkeypatch.setattr(
        "app.services.llm_service.httpx.Client",
        lambda *args, **kwargs: _make_mock_provider_client(
            provider="gemini",
            reply_text="Ephemeral Gemini answer.",
            model_name="gemini-2.5-flash",
            recorded_requests=recorded,
        ),
    )

    cfg_payload = {
        "provider": "gemini",
        "api_key": secret_key,
        "model": "gemini-2.5-flash",
        "temperature": 0.3,
    }

    test_resp = client.post("/api/llm/test", json={"llm_config": cfg_payload})
    assert test_resp.status_code == 200
    assert test_resp.json()["connected"] is True
    assert test_resp.json()["model_available"] is True

    chat_resp = client.post(
        "/api/chat",
        json={
            "document_id": doc_id,
            "question": "Does DocuMind AI persist credentials?",
            "llm_config": cfg_payload,
        },
    )
    assert chat_resp.status_code == 200
    assert chat_resp.json()["answer"] == "Ephemeral Gemini answer."

    with client.stream(
        "POST",
        "/api/chat/stream",
        json={
            "document_id": doc_id,
            "question": "Does DocuMind AI support Gemini?",
            "llm_config": cfg_payload,
        },
    ) as stream_resp:
        assert stream_resp.status_code == 200
        events = [json.loads(line) for line in stream_resp.iter_lines() if line]

    tokens = [e["content"] for e in events if e["type"] == "token"]
    assert "".join(tokens) == "Ephemeral Gemini answer."

    # Verify key is passed via header and never in query string
    assert len(recorded) == 3
    for req in recorded:
        assert req["headers"].get("x-goog-api-key") == secret_key
        assert secret_key not in req["url"]

    # Auth failure returns clean error without leaking API key
    monkeypatch.setattr(
        "app.services.llm_service.httpx.Client",
        lambda *args, **kwargs: _make_mock_provider_client(
            provider="gemini",
            auth_error=True,
        ),
    )
    bad_test = client.post("/api/llm/test", json={"llm_config": cfg_payload})
    assert bad_test.status_code == 200
    assert bad_test.json()["connected"] is False
    assert secret_key not in bad_test.text

    bad_chat = client.post(
        "/api/chat",
        json={
            "document_id": doc_id,
            "question": "Does DocuMind AI support Gemini?",
            "llm_config": cfg_payload,
        },
    )
    assert bad_chat.status_code == 503
    assert "authentication failed" in bad_chat.json()["detail"].lower()
    assert secret_key not in bad_chat.text


def test_anthropic_and_provider_presets_ephemeral(api_client, monkeypatch):
    client, app = api_client
    pdf_bytes = build_sample_pdf_bytes(SAMPLE_PAGES)
    doc_id = client.post(
        "/api/upload",
        files={"file": ("claude_doc.pdf", pdf_bytes, "application/pdf")},
    ).json()["document_id"]

    recorded: list[dict] = []
    anthropic_key = "sk-ant-ephemeral-test"

    monkeypatch.setattr(
        "app.services.llm_service.httpx.Client",
        lambda *args, **kwargs: _make_mock_provider_client(
            provider="anthropic",
            reply_text="Ephemeral Claude answer.",
            model_name="claude-sonnet-4-20250514",
            recorded_requests=recorded,
        ),
    )

    anthropic_cfg = {
        "provider": "anthropic",
        "api_key": anthropic_key,
        "model": "claude-sonnet-4-20250514",
        "temperature": 1.5,
    }

    test_resp = client.post("/api/llm/test", json={"llm_config": anthropic_cfg})
    assert test_resp.status_code == 200
    assert test_resp.json()["connected"] is True
    assert test_resp.json()["model_available"] is True

    chat_resp = client.post(
        "/api/chat",
        json={
            "document_id": doc_id,
            "question": "What does DocuMind AI support?",
            "llm_config": anthropic_cfg,
        },
    )
    assert chat_resp.status_code == 200
    assert chat_resp.json()["answer"] == "Ephemeral Claude answer."

    with client.stream(
        "POST",
        "/api/chat/stream",
        json={
            "document_id": doc_id,
            "question": "Does DocuMind AI persist credentials?",
            "llm_config": anthropic_cfg,
        },
    ) as stream_resp:
        assert stream_resp.status_code == 200
        events = [json.loads(line) for line in stream_resp.iter_lines() if line]

    tokens = [e["content"] for e in events if e["type"] == "token"]
    assert "".join(tokens) == "Ephemeral Claude answer."

    # Verify x-api-key header, anthropic-version, and temperature clamping <= 1.0
    assert len(recorded) == 3
    for req in recorded:
        assert req["headers"].get("x-api-key") == anthropic_key
        assert req["headers"].get("anthropic-version") == "2023-06-01"
    sent_payload = json.loads(recorded[1]["body"])
    assert sent_payload["temperature"] <= 1.0

    # Verify Groq / OpenRouter / DeepSeek / Mistral presets route to expected default URLs
    preset_recorded: list[dict] = []
    monkeypatch.setattr(
        "app.services.llm_service.httpx.Client",
        lambda *args, **kwargs: _make_mock_provider_client(
            provider="openai_compatible",
            reply_text="Preset provider answer.",
            model_name="llama-3.3-70b-versatile",
            recorded_requests=preset_recorded,
        ),
    )

    for preset, expected_host in (
        ("groq", "api.groq.com/openai/v1"),
        ("openrouter", "openrouter.ai/api/v1"),
        ("deepseek", "api.deepseek.com/v1"),
        ("mistral", "api.mistral.ai/v1"),
    ):
        resp = client.post(
            "/api/chat",
            json={
                "document_id": doc_id,
                "question": "What does DocuMind AI support?",
                "llm_config": {"provider": preset, "api_key": f"key-{preset}"},
            },
        )
        assert resp.status_code == 200
        assert resp.json()["answer"] == "Preset provider answer."
        assert expected_host in preset_recorded[-1]["url"]

    assert app.state.services.llm_service.provider == "ollama"
    assert app.state.services.llm_service.api_key is None

