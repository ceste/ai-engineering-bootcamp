
from pathlib import Path
import csv

from transformers import AutoTokenizer


# SECTION 1 — Tokenizers to compare

MODELS = {
    "Qwen3-4B": "Qwen/Qwen3-4B",
    "BERT Multilingual": "google-bert/bert-base-multilingual-cased",
    "BERT English": "google-bert/bert-base-uncased",
}


# SECTION 2 — Equivalent sentences across languages

DATASET = [
    {
        "English": "What is the capital of Japan?",
        "Indonesian": "Apa ibu kota Jepang?",
        "Mandarin": "日本的首都是哪里？",
    },
    {
        "English": "Please reset my password.",
        "Indonesian": "Tolong atur ulang kata sandi saya.",
        "Mandarin": "请重置我的密码。",
    },
    {
        "English": "Your refund has been approved.",
        "Indonesian": "Pengembalian dana Anda telah disetujui.",
        "Mandarin": "您的退款已获批准。",
    },
    {
        "English": "The meeting starts at nine in the morning.",
        "Indonesian": "Rapat dimulai pukul sembilan pagi.",
        "Mandarin": "会议上午九点开始。",
    },
    {
        "English": "Artificial intelligence can help analyze data.",
        "Indonesian": "Kecerdasan buatan dapat membantu menganalisis data.",
        "Mandarin": "人工智能可以帮助分析数据。",
    },
]

LANGUAGES = ["English", "Indonesian", "Mandarin"]


# SECTION 3 — Analyze one sentence

def analyze_sentence(tokenizer, text):

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False,
    )

    tokens = tokenizer.convert_ids_to_tokens(token_ids)

    unknown_count = sum(
        token_id == tokenizer.unk_token_id
        for token_id in token_ids
    )

    return {
        "tokens": tokens,
        "token_ids": token_ids,
        "token_count": len(token_ids),
        "character_count": len(text),
        "unknown_count": unknown_count,
    }


# SECTION 4 — Evaluate one tokenizer

def evaluate_tokenizer(name, model_id):

    print(f"\n{'=' * 70}")
    print(f"Tokenizer: {name}")
    print(f"{'=' * 70}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=False,
        use_fast=True,
    )

    print("Tokenizer class:", type(tokenizer).__name__)
    print("Vocabulary size:", len(tokenizer))

    results = []

    for language in LANGUAGES:

        total_tokens = 0
        total_characters = 0
        total_unknown = 0

        print(f"\n--- {language} ---")

        for example in DATASET:

            text = example[language]

            result = analyze_sentence(tokenizer, text)

            print("\nText:", text)
            print("Tokens:", result["tokens"])
            print("Token IDs:", result["token_ids"])
            print("Number of tokens:", result["token_count"])
            print("Unknown tokens:", result["unknown_count"])

            total_tokens += result["token_count"]
            total_characters += result["character_count"]
            total_unknown += result["unknown_count"]

        results.append({
            "tokenizer": name,
            "language": language,
            "total_tokens": total_tokens,
            "total_characters": total_characters,
            "tokens_per_character": round(
                total_tokens / total_characters, 4
            ),
            "unknown_tokens": total_unknown,
        })

    # Calculate relative token count using English as baseline
    english_tokens = results[0]["total_tokens"]

    for result in results:

        result["relative_to_english"] = round(
            result["total_tokens"] / english_tokens,
            4,
        )

    return results


# SECTION 5 — Display summary

def print_summary(results):

    print(f"\n{'=' * 95}")
    print("MULTILINGUAL TOKENIZER COMPARISON")
    print(f"{'=' * 95}")

    print(
        f"{'Tokenizer':<20}"
        f"{'Language':<15}"
        f"{'Tokens':>10}"
        f"{'Chars':>10}"
        f"{'Tokens/Char':>15}"
        f"{'Relative':>12}"
        f"{'Unknown':>10}"
    )

    print("-" * 95)

    for row in results:

        print(
            f"{row['tokenizer']:<20}"
            f"{row['language']:<15}"
            f"{row['total_tokens']:>10}"
            f"{row['total_characters']:>10}"
            f"{row['tokens_per_character']:>15.4f}"
            f"{row['relative_to_english']:>11.2f}x"
            f"{row['unknown_tokens']:>10}"
        )


# SECTION 6 — Save evaluation report

def save_report(results):

    report_dir = Path(__file__).parent / "reports"
    report_dir.mkdir(exist_ok=True)

    output_file = report_dir / "tokenizer_comparison.csv"

    with output_file.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nReport saved to: {output_file}")


# SECTION 7 — Main execution

def main():

    all_results = []

    for name, model_id in MODELS.items():

        results = evaluate_tokenizer(name, model_id)

        all_results.extend(results)

    print_summary(all_results)
    save_report(all_results)


if __name__ == "__main__":
    main()
