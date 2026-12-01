
import logging
from contextlib import contextmanager
from typing import Any, Generator

from observability.langfuse_client import get_langfuse_client

logger = logging.getLogger(__name__)


@contextmanager
def trace_span(
    name: str,
    input_data: Any = None,
    metadata: dict | None = None,
    as_type: str = "span",
    model: str | None = None,
    model_parameters: dict | None = None,
) -> Generator[Any, None, None]:
    """Create a Langfuse span or generation observation."""

    try:
        langfuse = get_langfuse_client()

        observation = langfuse.start_as_current_observation(
            name=name,
            as_type=as_type,
            input=input_data,
            metadata=metadata,
            model=model,
            model_parameters=model_parameters,
        )

    except Exception:
        logger.exception("Could not start Langfuse observation: %s", name)
        yield None
        return

    with observation as span:
        yield span
