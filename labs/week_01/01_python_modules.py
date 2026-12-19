from ticket_utils.preprocessing import clean_ticket, count_words
from ticket_utils.statistics import count_characters

def main() -> None:
    """Demonstrate ticket preprocessing."""

    tickets = [
        "   I was charged twice.   ",
        "My internet connection is very slow.",
        "     ",
        "\nI cannot access my account.\n",
        "",
        " ",
        None,
        12345
    ]

    for ticket in tickets:
        print(f"Original: {ticket!r}")

        try:
            cleaned_ticket = clean_ticket(ticket)

            # print(f"Cleaned:  {cleaned_ticket!r}")

        except (TypeError, ValueError) as error:
            print(f"Error:    {error}")
            print("-" * 50)
            continue

        word_count = count_words(cleaned_ticket)
        character_count = count_characters(cleaned_ticket)

        print(f"Cleaned:    {cleaned_ticket!r}")
        print(f"Words:      {word_count}")
        print(f"Characters: {character_count}")

        print("-" * 50)




if __name__ == "__main__":
    main()
