
import asyncio
import json
import logging
import selectors
from uuid import uuid4

from src.agents.graphs.graph import run_agent
from src.database.repositories.aws.thread_preferences import (
    save_thread_preferences,
    get_thread_preferences,
)
from src.cloud.aws.postgres_ttl import (
    register_thread_ttl,
    protect_active_thread,
)
from src.security.pii.pii_anonymizer import PIIAnonymizer
from src.observability.langfuse_client import get_langfuse_client


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def display_answer(result: dict) -> None:
    data = result.get("answer_data")

    if not isinstance(data, dict):
        print(result.get("answer", "No response generated."))
        return

    if isinstance(data.get("schemes"), list):
        print(f"\n{data.get('title', 'Government Schemes')}\n")

        for scheme in data["schemes"]:
            print(f"{scheme.get('rank', '')}. {scheme.get('name', 'Unnamed scheme')}")
            print(scheme.get("description", ""))

            for heading, key in (
                ("Benefits", "benefits"),
                ("Eligibility", "eligibility"),
            ):
                items = scheme.get(key, [])
                if items:
                    print(f"{heading}:")
                    for item in items:
                        print(f"  - {item}")

            if scheme.get("application_url"):
                print(f"Apply: {scheme['application_url']}")

            print()

        print(data.get(
            "selection_instruction",
            "Reply with a scheme number to select it."
        ))
        return

    scheme = data.get("scheme", {})
    answer = data.get("answer", {})

    if isinstance(scheme, dict) and scheme.get("name"):
        print(f"\n{scheme['name']}")

    if isinstance(answer, dict):
        if answer.get("title"):
            print(f"\n{answer['title']}")

        if answer.get("summary"):
            print(answer["summary"])

        for section in answer.get("sections", []):
            print(f"\n{section.get('title', '')}")

            for item in section.get("items", []):
                if isinstance(item, dict):
                    print(f"- {item.get('label', '')}: {item.get('value', '')}")
                    if item.get("details"):
                        print(f"  {item['details']}")
                else:
                    print(f"- {item}")

            if section.get("content"):
                print(section["content"])

        return

    print(json.dumps(data, ensure_ascii=False, indent=2))


async def create_session():
    print("\n--- Create SEVA Session ---")

    state = input("State: ").strip()
    category = input("Category: ").strip()
    occupation = input("Occupation: ").strip()

    if not all([state, category, occupation]):
        raise ValueError("All profile fields are required.")

    thread_id = save_thread_preferences(
        state=state,
        category=category,
        occupation=occupation,
    )

    await register_thread_ttl(thread_id)

    print("\nSession created successfully.")
    print("Thread ID:", thread_id)

    return thread_id


async def main():
    thread_id = await create_session()
    pii_anonymizer = PIIAnonymizer()

    print("\nSEVA AI Assistant")
    print("Type '/new' for a new session or 'exit' to quit.\n")

    try:
        while True:
            query = input("You: ").strip()

            if not query:
                continue

            if query.lower() in ("exit", "quit"):
                print("SEVA: Goodbye!")
                break

            if query.lower() == "/new":
                thread_id = await create_session()
                continue

            try:
                # Retrieve the current session profile from DynamoDB.
                preferences = get_thread_preferences(thread_id)

                if preferences is None:
                    print("SEVA: Session expired. Please create a new session.")
                    thread_id = await create_session()
                    continue

                # Mask sensitive information before graph execution.
                safe_query = pii_anonymizer.anonymize(query)

                if safe_query != query:
                    print("SEVA: Sensitive information detected and masked.")

                # Protect the active PostgreSQL thread from TTL cleanup.
                async with protect_active_thread(thread_id):
                    result = await run_agent(
                        query=safe_query,
                        thread_id=thread_id,
                        user_state=preferences["state"],
                        user_category=preferences["category"],
                        user_occupation=preferences["occupation"],
                    )

                print("\nSEVA:")
                display_answer(result)
                print()

            except Exception:
                logger.exception("Failed to process user query.")
                print("\nSEVA: Something went wrong. Please try again.\n")

    except KeyboardInterrupt:
        print("\nSEVA: Goodbye!")

    finally:
        try:
            get_langfuse_client().flush()
        except Exception:
            logger.exception("Langfuse flush failed")


def selector_loop_factory():
    loop = asyncio.SelectorEventLoop(selectors.SelectSelector())
    asyncio.set_event_loop(loop)
    return loop


if __name__ == "__main__":
    asyncio.run(
        main(),
        loop_factory=selector_loop_factory,
    )
