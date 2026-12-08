# src/llm_handler.py

import os

from groq import Groq


DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
_EXCLUDED_MODEL_TOKENS = (
    "whisper",
    "tts",
    "guard",
    "safeguard",
    "embed",
    "orpheus",
    "playai",
    "distil-whisper",
)
_PREFERRED_MODELS = (
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
)


def _select_fallback_model(client, failed_model):
    """Query active Groq models and return a suitable chat model fallback."""
    try:
        models_response = client.models.list()
    except Exception:
        return None

    candidates = [
        m.id
        for m in getattr(models_response, "data", [])
        if getattr(m, "id", None)
        and m.id != failed_model
        and not any(token in m.id.lower() for token in _EXCLUDED_MODEL_TOKENS)
    ]
    if not candidates:
        return None

    for preferred in _PREFERRED_MODELS:
        if preferred in candidates:
            return preferred

    return candidates[0]


def get_answer(query, relevant_chunks):
    """Send question + relevant chunks to Groq and get answer"""

    # combine all relevant chunks into one context
    context = "\n\n".join(relevant_chunks)

    # build the prompt
    prompt = f"""You are a helpful assistant that answers questions 
based on the provided document context only.

Context from document:
{context}

Question: {query}

Answer clearly and concisely based only on the context above.
If the answer is not in the context, say 'I could not find 
this information in the document.'
"""

    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL

    if not api_key:
        raise Exception(
            "❌ GROQ_API_KEY is missing.\n\n"
            "Add it to your environment (local) or Streamlit Secrets (cloud)."
        )

    print("Sending to Groq model...")

    client = None
    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return response.choices[0].message.content
    except Exception as e:
        is_model_not_found = (
            getattr(e, "status_code", None) == 404 or "model_not_found" in str(e)
        )
        if is_model_not_found and client is not None:
            fallback_model = _select_fallback_model(client, model)
            if fallback_model:
                try:
                    response = client.chat.completions.create(
                        model=fallback_model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.2,
                    )
                    return response.choices[0].message.content
                except Exception as retry_err:
                    raise Exception(
                        f"Error communicating with Groq (retry with '{fallback_model}' failed): "
                        f"{str(retry_err)}. Set GROQ_MODEL to an active model from your Groq Console."
                    ) from retry_err
            raise Exception(
                f"Error communicating with Groq: {str(e)}. "
                "Set GROQ_MODEL to an active model from your Groq Console."
            ) from e
        raise Exception(f"Error communicating with Groq: {str(e)}") from e