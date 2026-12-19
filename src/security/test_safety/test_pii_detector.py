
from src.security.pii.pii_detector import PIIDetector


def test_detect_indian_identifiers():
    detector = PIIDetector()

    text = (
        "My Aadhaar number is 1234 5678 9012. "
        "My PAN is ABCDE1234F. "
        "My IFSC is SBIN0001234."
    )

    result = detector.detect(text)

    detected_types = {
        entity["entity_type"]
        for entity in result["entities"]
    }

    assert result["has_pii"] is True
    assert "IN_AADHAAR" in detected_types
    assert "IN_PAN" in detected_types
    assert "IN_IFSC" in detected_types


def test_detect_empty_text():
    detector = PIIDetector()

    result = detector.detect("")

    assert result["has_pii"] is False
    assert result["entities"] == []


def test_no_pii_values_returned():
    detector = PIIDetector()

    result = detector.detect(
        "My PAN is ABCDE1234F."
    )

    assert "ABCDE1234F" not in str(result)
