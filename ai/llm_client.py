import os


def _get_key() -> str:
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:
        import streamlit as st
        return st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        return ""


try:
    from groq import Groq
    _client = Groq(api_key=_get_key() or "")
    _backend = "groq"
except Exception:
    _client = None
    _backend = "none"


def ask_llm(prompt: str, max_tokens: int = 600) -> str:
    if _backend == "groq" and _client:
        try:
            resp = _client.chat.completions.create(
                model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=max(max_tokens, 1500),      # leave room for reasoning tokens
                extra_body={"reasoning_effort": "low"},  # keeps thinking short and fast
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            return f"⚠️ LLM unavailable: {e}"
    return "⚠️ No LLM backend configured. Set GROQ_API_KEY to enable AI insights."

def llm_available() -> bool:
    """True only when a Groq client exists and an API key is set."""
    return _backend == "groq" and _client is not None and bool(_get_key())