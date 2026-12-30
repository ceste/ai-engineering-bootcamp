import hashlib
import json
import shutil

from pathlib import Path

BASE_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "document_engineering"
)

RAW_DIR = BASE_DIR / "raw"

DEMO_DIR = BASE_DIR / "incremental_demo"

BEFORE_DIR = DEMO_DIR / "before"
AFTER_DIR = DEMO_DIR / "after"


def prepare_demo():
    BEFORE_DIR.mkdir(parents=True, exist_ok=True)
    AFTER_DIR.mkdir(parents=True, exist_ok=True)

    filenames = [
        "billing_procedure_v1.pdf",
        "billing_policy_update.txt",
        "internet_faq.html",
        "mau_governance.md",
    ]

    # Previous ingestion snapshot
    for name in filenames:
        shutil.copy2(
            RAW_DIR / name,
            BEFORE_DIR / name,
        )

    # 1. Unchanged PDF
    shutil.copy2(
        RAW_DIR / "billing_procedure_v1.pdf",
        AFTER_DIR / "billing_procedure_v1.pdf",
    )

    # 2. Modified policy notice
    text = (
        RAW_DIR / "billing_policy_update.txt"
    ).read_text(encoding="utf-8")

    text += "\n\nReview cycle: Every six months.\n"

    (
        AFTER_DIR / "billing_policy_update.txt"
    ).write_text(text, encoding="utf-8")

    # 3. Renamed HTML file
    shutil.copy2(
        RAW_DIR / "internet_faq.html",
        AFTER_DIR / "home_internet_faq.html",
    )

    # 4. Deleted Markdown file
    # Intentionally not copied into AFTER_DIR.

    # 5. New document
    (
        AFTER_DIR / "refund_faq.txt"
    ).write_text(
        "Refund requests require transaction references.",
        encoding="utf-8",
    )

def calculate_hash(path):
    sha256 = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            sha256.update(block)

    return sha256.hexdigest()

SUPPORTED_FORMATS = {
    ".pdf",
    ".html",
    ".md",
    ".txt",
}


def scan_directory(directory):
    manifest = {}

    for path in sorted(directory.rglob("*")):

        if not path.is_file():
            continue

        if path.suffix.lower() not in SUPPORTED_FORMATS:
            continue

        relative_path = path.relative_to(
            directory
        ).as_posix()

        manifest[relative_path] = {
            "source_path": relative_path,
            "content_sha256": calculate_hash(path),
            "byte_size": path.stat().st_size,
        }

    return manifest

def detect_changes(previous, current):
    previous_paths = set(previous)
    current_paths = set(current)

    added = current_paths - previous_paths
    deleted = previous_paths - current_paths
    common = previous_paths & current_paths

    modified = []
    unchanged = []

    for path in sorted(common):
        old_hash = previous[path]["content_sha256"]
        new_hash = current[path]["content_sha256"]

        if old_hash == new_hash:
            unchanged.append(path)
        else:
            modified.append(path)

    return {
        "added": sorted(added),
        "deleted": sorted(deleted),
        "modified": modified,
        "unchanged": unchanged,
    }

def detect_possible_renames(
    previous,
    current,
    changes,
):
    renames = []

    for old_path in changes["deleted"]:
        old_hash = previous[old_path][
            "content_sha256"
        ]

        matches = [
            new_path
            for new_path in changes["added"]
            if current[new_path][
                "content_sha256"
            ] == old_hash
        ]

        old_matches = [
            path
            for path in changes["deleted"]
            if previous[path][
                "content_sha256"
            ] == old_hash
        ]

        if len(matches) == 1 and len(old_matches) == 1:
            renames.append({
                "old_path": old_path,
                "new_path": matches[0],
                "content_sha256": old_hash,
            })

    return renames

def main():
    prepare_demo()

    previous = scan_directory(BEFORE_DIR)
    current = scan_directory(AFTER_DIR)

    changes = detect_changes(previous, current)

    renames = detect_possible_renames(
        previous,
        current,
        changes,
    )

    changes["possible_renames"] = renames

    outputs = {
        "manifest_before.json": previous,
        "manifest_after.json": current,
        "change_plan.json": changes,
    }

    for filename, data in outputs.items():
        path = DEMO_DIR / filename

        path.write_text(
            json.dumps(data, indent=2),
            encoding="utf-8",
        )

        print("Output:", path)

    print("\n=== INGESTION SUMMARY ===")
    print("Previous documents:", len(previous))
    print("Current documents:", len(current))

    for category, items in changes.items():
        print(f"\n{category.upper()}: {len(items)}")

        for item in items:
            print(" ", item)


if __name__ == "__main__":
    main()

    