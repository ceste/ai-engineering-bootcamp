"""Offline simulation. A retry is an extra attempt after the first one."""


def simulate(statuses: list[int], max_retries: int = 2) -> None:
    """Show the retry decisions without contacting Ollama or sleeping."""
    for attempt, status in enumerate(statuses, start=1):
        print(f"Attempt {attempt}: HTTP {status}")
        if status == 200:
            print("Inspect the response body.")
            return
        if status != 503 or attempt > max_retries:
            print("Stop and report the failure.")
            return
        print(f"Wait {0.5 * 2 ** (attempt - 1)} seconds before retrying.")


if __name__ == "__main__":
    for sequence in ([503, 503, 200], [404, 200], [503, 503, 503, 200]):
        print()
        simulate(sequence)
