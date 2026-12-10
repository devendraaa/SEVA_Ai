
import logging
import requests

logger = logging.getLogger(__name__)

API_URL = "http://127.0.0.1:8000/api/v1/chat"

QUERY = "What government schemes are available for farmers in Maharashtra?"


def test_chat_api():
    try:
        response = requests.post(
            API_URL,
            json={"query": QUERY},
            timeout=180,
        )

        response.raise_for_status()
        result = response.json()

        print("\nTHREAD ID:")
        print(result["thread_id"])

        print("\nQUESTION:")
        print(result["query"])

        print("\nANSWER:")
        print(result["answer"])

        print("\nANSWER DATA:")
        print(result.get("answer_data"))

    except requests.RequestException:
        logger.exception("Chat API request failed")
        raise

    except Exception:
        logger.exception("Chat API test failed")
        raise


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_chat_api()
