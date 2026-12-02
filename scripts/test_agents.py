
import logging
import uuid

from agents.graphs.graph import run_agent


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def main():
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
                result = run_agent(
                    query=query,
                    thread_id=thread_id,
                )

                print("\nSEVA:")
                print(result.get("answer", "No response generated."))
                print()

            except Exception:
                logger.exception("Failed to process user query.")
                print("\nSEVA: Something went wrong. Please try again.\n")

    except KeyboardInterrupt:
        print("\nSEVA: Goodbye!")


if __name__ == "__main__":
    main()
