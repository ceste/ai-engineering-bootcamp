from ticket_utils.preprocessing import clean_ticket, count_words
from ticket_utils.statistics import count_characters


assert clean_ticket("   Hello   ") == "Hello"

assert count_words("My payment failed") == 3

assert count_characters("Hello") == 5

print("All checks passed.")