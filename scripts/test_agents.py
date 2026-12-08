
import asyncio
import json
import logging
import uuid
from agents.graphs.graph import run_agent
import asyncio
import selectors

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)

def display_answer(result: dict) -> None:
    """Render structured agent output as readable CLI text."""

    data = result.get("answer_data")

    if not isinstance(data, dict):
        print(result.get("answer", "No response generated."))
        return

    # Scheme discovery cards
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

    # Selected scheme structured answer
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

async def main():
    thread_id = str(uuid.uuid4())

    print("\nSEVA AI Assistant")
    print("Type '/new' for a new conversation or 'exit' to quit.\n")

    try:
        while True:
            query = input("You: ").strip()

            if not query:
                continue

            if query.lower() in ["exit", "quit"]:
                print("SEVA: Goodbye!")
                break

            if query.lower() == "/new":
                thread_id = str(uuid.uuid4())
                print("\nStarted a new conversation.\n")
                continue

            try:
                result = await run_agent(
                    query=query,
                    thread_id=thread_id,
                )

                print("\nSEVA:")
                # print(result.get("answer", "No response generated."))
                display_answer(result)
                print()

            except Exception:
                logger.exception("Failed to process user query.")
                print("\nSEVA: Something went wrong. Please try again.\n")

    except KeyboardInterrupt:
        print("\nSEVA: Goodbye!")


def selector_loop_factory():
    loop = asyncio.SelectorEventLoop(
        selectors.SelectSelector()
    )
    asyncio.set_event_loop(loop)
    return loop




if __name__ == "__main__":
    asyncio.run(
        main(),
        loop_factory=selector_loop_factory,
    )
