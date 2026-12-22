
import logging
import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from observability.tracing import trace_span

load_dotenv()

logger = logging.getLogger(__name__)


# ============================================================
# RESPONSE NORMALIZATION
# ============================================================

def extract_text(content) -> str:
    """Convert different LLM response formats into plain text."""

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []

        for block in content:
            if isinstance(block, str):
                parts.append(block)

            elif isinstance(block, dict):
                text = block.get("text")

                if isinstance(text, str):
                    parts.append(text)

            else:
                text = getattr(block, "text", None)

                if isinstance(text, str):
                    parts.append(text)

        return "\n".join(parts).strip()

    return ""


# ============================================================
# PROVIDER CONFIGURATION
# ============================================================

def get_providers():

    providers = [
        {
            "name": "groq",
            "model": os.getenv(
                "GROQ_MODEL",
                "openai/gpt-oss-120b"
            ),
            "api_key": "GROQ_API_KEY",
            "client": ChatGroq,
            "parameters": {
                "temperature": 0,
                "max_tokens": 8192,
            },
        },
        {
            "name": "gemini",
            "model": os.getenv(
                "GEMINI_MODEL",
                "gemini-3.6-flash"
            ),
            "api_key": "GEMINI_API_KEY",
            "client": ChatGoogleGenerativeAI,
            "parameters": {
                "temperature": 0,
            },
        },
        {
            "name": "openrouter",
            "model": os.getenv(
                "OPENROUTER_MODEL",
                "openrouter/free"
            ),
            "api_key": "OPENROUTER_API_KEY",
            "client": ChatOpenAI,
            "parameters": {
                "temperature": 0,
                "base_url": "https://openrouter.ai/api/v1",
                "max_tokens": 8192,
            },
        },
    ]

    if os.getenv("OPENAI_ENABLED", "false").lower() == "true":
        providers.append({
            "name": "openai",
            "model": os.getenv(
                "OPENAI_MODEL",
                "gpt-5-mini"
            ),
            "api_key": "OPENAI_API_KEY",
            "client": ChatOpenAI,
            "parameters": {
                "temperature": 0,
            },
        })

    return providers


# ============================================================
# MAIN LLM INVOCATION
# ============================================================

def invoke_llm(
    prompt: str,
    max_tokens: int | None = None
) -> AIMessage:

    errors = []

    for provider in get_providers():

        name = provider["name"]
        model_name = provider["model"]

        with trace_span(
            name=f"llm-attempt-{name}",
            input_data={"prompt": prompt},
            metadata={
                "provider": name,
                "experiment_version": os.getenv(
                    "SEVA_EXPERIMENT_VERSION",
                    "baseline"
                ),
            },
            as_type="generation",
            model=model_name,
            model_parameters={"temperature": 0},
        ) as span:

            try:

                # --------------------------------------------
                # API KEY
                # --------------------------------------------

                api_key = os.getenv(provider["api_key"])

                if not api_key:
                    raise EnvironmentError(
                        f"{provider['api_key']} is not configured."
                    )

                # --------------------------------------------
                # MODEL PARAMETERS
                # --------------------------------------------

                parameters = dict(
                    provider.get("parameters", {})
                )

                if max_tokens is not None:

                    if name == "gemini":
                        parameters["max_output_tokens"] = max_tokens

                    else:
                        parameters["max_tokens"] = max_tokens

                # --------------------------------------------
                # INITIALIZE MODEL
                # --------------------------------------------

                llm = provider["client"](
                    model=model_name,
                    api_key=api_key,
                    **parameters,
                )

                # --------------------------------------------
                # INVOKE MODEL
                # --------------------------------------------

                raw_response = llm.invoke(prompt)

                content = extract_text(raw_response.content)

                # --------------------------------------------
                # EMPTY RESPONSE VALIDATION
                # --------------------------------------------

                if not content:

                    raise ValueError(
                        f"Empty response from {name}. "
                        f"Response metadata: "
                        f"{raw_response.response_metadata}"
                    )

                # --------------------------------------------
                # NORMALIZE RESPONSE
                # --------------------------------------------

                response = AIMessage(
                    content=content,
                    usage_metadata=raw_response.usage_metadata,
                    response_metadata=raw_response.response_metadata,
                )

                # --------------------------------------------
                # TOKEN USAGE
                # --------------------------------------------

                usage = response.usage_metadata or {}

                if span:
                    span.update(
                        output={
                            "status": "success",
                            "response": content,
                        },
                        usage_details={
                            "prompt_tokens": usage.get(
                                "input_tokens", 0
                            ),
                            "completion_tokens": usage.get(
                                "output_tokens", 0
                            ),
                            "total_tokens": usage.get(
                                "total_tokens", 0
                            ),
                        },
                    )

                logger.info(
                    "LLM generation successful | "
                    "provider=%s | model=%s | usage=%s",
                    name,
                    model_name,
                    usage,
                )

                return response

            except Exception as exc:

                error = (
                    f"{name}: "
                    f"{type(exc).__name__}: {exc}"
                )

                errors.append(error)

                if span:
                    span.update(
                        output={
                            "status": "failed",
                            "error": str(exc),
                        }
                    )

                logger.warning(
                    "LLM provider failed: %s",
                    error,
                )

                # Continue to next provider
                continue

    # ========================================================
    # ALL PROVIDERS FAILED
    # ========================================================

    raise RuntimeError(
        "All configured LLM providers failed:\n"
        + "\n".join(errors)
    )
