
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


def invoke_llm(prompt: str, max_tokens: int | None = None) -> AIMessage:
    """Invoke Groq, then Gemini, then OpenAI if enabled.

    max_tokens optionally caps output for tasks with compact structured responses.
    """

    providers = [
        {
            "name": "groq",
            "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            "api_key": "GROQ_API_KEY",
            "client": ChatGroq,
            "parameters": {
                "temperature": 0,
                "max_tokens": 8192,
            },
        },
        {
            "name": "gemini",
            "model": os.getenv("GEMINI_MODEL", "gemini-3.6-flash"),
            "api_key": "GEMINI_API_KEY",
            "client": ChatGoogleGenerativeAI,
            "parameters": {
                "temperature": 0,
            },
        },
    ]

    if os.getenv("OPENAI_ENABLED", "false").lower() == "true":
        providers.append({
            "name": "openai",
            "model": os.getenv("OPENAI_MODEL", "gpt-5-mini"),
            "api_key": "OPENAI_API_KEY",
            "client": ChatOpenAI,
        })

    errors = []

    for provider in providers:
        name = provider["name"]
        model_name = provider["model"]

        with trace_span(
            name=f"llm-attempt-{name}",
            input_data={"prompt": prompt},
            metadata={
                "provider": name,
                "experiment_version": os.getenv(
                    "SEVA_EXPERIMENT_VERSION", "baseline"
                ),
            },
            as_type="generation",
            model=model_name,
            model_parameters={"temperature": 0},
        ) as span:

            try:
                api_key = os.getenv(provider["api_key"])

                if not api_key:
                    raise EnvironmentError(
                        f"{provider['api_key']} is not configured."
                    )

                parameters = dict(provider.get("parameters", {}))
                if max_tokens is not None:
                    if name == "groq":
                        parameters["max_tokens"] = max_tokens
                    elif name == "gemini":
                        parameters["max_output_tokens"] = max_tokens
                    elif name == "openai":
                        parameters["max_completion_tokens"] = max_tokens

                llm = provider["client"](
                    model=model_name,
                    **parameters
                )

                response = llm.invoke(prompt)

                if not response.content or not response.content.strip():
                    logger.warning(
                        "Empty LLM response | provider=%s | model=%s | finish_reason=%s | usage=%s",
                        name,
                        model_name,
                        response.response_metadata.get("finish_reason"),
                        response.usage_metadata,
                    )
                    raise ValueError("LLM returned empty content")

                usage = response.usage_metadata or {}

                if span:
                    span.update(
                        output={"status": "success", "response": response.content},
                        usage_details={
                            "prompt_tokens": usage.get("input_tokens", 0),
                            "completion_tokens": usage.get("output_tokens", 0),
                            "total_tokens": usage.get("total_tokens", 0),
                        },
                    )

                logger.info(
                    "LLM generation successful | provider=%s | model=%s | tokens=%s",
                    name,
                    model_name,
                    usage,
                )

                return response

            except Exception as exc:
                error = f"{name}: {type(exc).__name__}: {exc}"
                errors.append(error)

                if span:
                    span.update(
                        output={"status": "failed", "error": str(exc)}
                    )

                logger.warning("LLM provider failed: %s", error)

    raise RuntimeError(
        "All configured LLM providers failed: " + " | ".join(errors)
    )
