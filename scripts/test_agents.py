import logging
import uuid

from agents.graphs.graph import run_agent


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)

def main():
    try:
        # Same thread_id throughout this conversation
        thread_id = str(uuid.uuid4())

        print("\nSEVA AI Assistant")
        print("Type 'exit' to end the conversation.\n")

        while True:
            query = input("You: ").strip()

            if query.lower() in ["exit", "quit"]:
                print("SEVA: Goodbye!")
                break

            if not query:
                continue

            result = run_agent(
                query=query,
                thread_id=thread_id,
            )

            print("\nSEVA:")
            print(result.get("answer", "No response generated."))
            print()

    except Exception:
        logger.exception("Agent test failed.")

if __name__ == "__main__":
    main()