from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

from src.security.pii.pii_detector import get_pii_detector


class PIIAnonymizer:
    def __init__(self) -> None:
        self.detector = get_pii_detector()
        self.anonymizer = AnonymizerEngine()

    def anonymize(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("PII anonymization input must be a string.")

        if not text.strip():
            return text

        detection = self.detector.detect(text)

        if not detection["has_pii"]:
            return text

        results = self.detector.analyzer.analyze(
            text=text,
            language="en",
        )

        operators = {
            entity_type: OperatorConfig(
                "replace",
                {"new_value": f"[{entity_type}]"},
            )
            for entity_type in {entity["entity_type"] for entity in detection["entities"]}
        }

        result = self.anonymizer.anonymize(
            text=text,
            analyzer_results=results,
            operators=operators,
        )

        return result.text