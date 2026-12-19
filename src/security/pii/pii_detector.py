
"""
PII detection for SEVA_Ai.

Detects common PII using Microsoft Presidio and adds custom
recognizers for Indian identifiers.

Important:
- Detection identifies potential PII, not verified identity.
- Do not log the original text or detected values.
- Aadhaar matches are not proof of a valid Aadhaar number.
"""

from functools import lru_cache
from typing import Any

from presidio_analyzer import (
    AnalyzerEngine,
    Pattern,
    PatternRecognizer,
)


class PIIDetector:
    """Detect common and India-specific PII in user-provided text."""

    def __init__(self) -> None:
        self.analyzer = AnalyzerEngine()
        self._register_indian_recognizers()

    def _register_indian_recognizers(self) -> None:
        """Register custom recognizers for Indian identifiers."""

        recognizers = [
            PatternRecognizer(
                supported_entity="IN_AADHAAR",
                name="Indian Aadhaar recognizer",
                patterns=[
                    Pattern(
                        name="aadhaar_candidate",
                        regex=r"(?<!\d)(?:\d[ -]?){11}\d(?!\d)",
                        score=0.65,
                    )
                ],
                context=["aadhaar", "aadhar", "uid", "uidai"],
                supported_language="en",
            ),
            PatternRecognizer(
                supported_entity="IN_PAN",
                name="Indian PAN recognizer",
                patterns=[
                    Pattern(
                        name="pan_candidate",
                        regex=r"(?<![A-Z0-9])[A-Z]{5}[0-9]{4}[A-Z](?![A-Z0-9])",
                        score=0.75,
                    )
                ],
                context=["pan", "permanent account number", "income tax"],
                supported_language="en",
            ),
            PatternRecognizer(
                supported_entity="IN_IFSC",
                name="Indian IFSC recognizer",
                patterns=[
                    Pattern(
                        name="ifsc_candidate",
                        regex=r"(?<![A-Z0-9])[A-Z]{4}0[A-Z0-9]{6}(?![A-Z0-9])",
                        score=0.75,
                    )
                ],
                context=["ifsc", "bank branch", "bank code"],
                supported_language="en",
            ),
            PatternRecognizer(
                supported_entity="IN_MOBILE",
                name="Indian mobile number recognizer",
                patterns=[
                    Pattern(
                        name="indian_mobile_candidate",
                        regex=r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)",
                        score=0.70,
                    )
                ],
                context=["mobile", "phone", "contact", "call"],
                supported_language="en",
            ),
        ]

        for recognizer in recognizers:
            self.analyzer.registry.add_recognizer(recognizer)

    def detect(self, text: str) -> dict[str, Any]:
        """
        Detect PII in text.

        Returns entity types, positions and confidence scores.
        Does not return the matched sensitive values.
        """

        if not isinstance(text, str):
            raise TypeError("PII detection input must be a string.")

        if not text.strip():
            return {
                "has_pii": False,
                "entities": [],
            }

        results = self.analyzer.analyze(
            text=text,
            language="en",
        )

        entities = [
            {
                "entity_type": result.entity_type,
                "start": result.start,
                "end": result.end,
                "score": round(float(result.score), 3),
            }
            for result in results
        ]

        entities.sort(key=lambda item: (item["start"], item["end"]))

        return {
            "has_pii": bool(entities),
            "entities": entities,
        }


@lru_cache(maxsize=1)
def get_pii_detector() -> PIIDetector:
    """Reuse one detector instance across the application."""
    return PIIDetector()
