def clean_ticket(text: str) -> str:
    """Remove surrounding whitespace and reject empty tickets."""

    if not isinstance(text, str):
        raise TypeError("Ticket must be a string.")

    cleaned_text = text.strip()

    if not cleaned_text:
        raise ValueError("Ticket cannot be empty.")

    return cleaned_text

def count_words(text: str) -> int:
    """Count whitespace-separated words in a string."""

    return len(text.split())