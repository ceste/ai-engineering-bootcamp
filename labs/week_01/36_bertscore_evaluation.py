"""Lab 36: Compare contextual token similarity with lexical
and sentence embedding evaluation metrics.
"""

import json
import runpy
import time

from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

from bert_score import score
from transformers import AutoModel, AutoTokenizer


# ============================================================
# 1. Configuration
# ============================================================


MODEL = "google-bert/bert-base-uncased"

LAYERS = [3, 6, 10, 12]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

TOLERANCE = 1e-5

LAB_DIRECTORY = Path(__file__).resolve().parent

OUTPUT_DIRECTORY = (
    LAB_DIRECTORY.parents[1]
    / "outputs"
    / "evaluations"
)

BASELINE_REPORT = (
    OUTPUT_DIRECTORY
    / (
        "embedding_evaluation_"
        "ad44d92c-482d-4df1-b8c5-b4f2342d4b83.json"
    )
)


# ============================================================
# 2. Reuse existing evaluation components
# ============================================================


lab_35 = runpy.run_path(
    str(LAB_DIRECTORY / "35_embedding_evaluation.py")
)

REFERENCE = lab_35["REFERENCE"]

CASES = lab_35["CASES"]

BASELINE_METRICS = list(lab_35["METRICS"])

BERT_METRICS = [
    f"bert_layer_{layer}"
    for layer in LAYERS
]

ALL_METRICS = BASELINE_METRICS + BERT_METRICS

calculate_auc = lab_35["calculate_auc"]

THRESHOLDS = sorted(
    set(
        lab_35["THRESHOLDS"]
        + [0.92, 0.94, 0.96, 0.97, 0.98, 0.99]
    )
)


# ============================================================
# 3. Load baseline evaluation
# ============================================================


def load_baseline() -> pd.DataFrame:

    if not BASELINE_REPORT.exists():

        print("Saved baseline unavailable.")
        print("Recomputing Lab 35 metrics using Ollama.")

        return lab_35["evaluate_cases"]()

    report = json.loads(
        BASELINE_REPORT.read_text(encoding="utf-8")
    )

    if report["reference"] != REFERENCE:

        raise ValueError("Reference answer mismatch.")

    dataset = pd.DataFrame(report["cases"])

    expected = [
        (
            case.case_id,
            case.response,
            case.expected_correct,
        )
        for case in CASES
    ]

    observed = list(
        dataset[
            ["id", "response", "correct"]
        ].itertuples(index=False, name=None)
    )

    if observed != expected:

        raise ValueError("Evaluation cases have changed.")

    return dataset


# ============================================================
# 4. Load BERT
# ============================================================


def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL,
        local_files_only=True,
        use_fast=False,
    )

    model = AutoModel.from_pretrained(
        MODEL,
        local_files_only=True,
    ).to(DEVICE)

    model.eval()

    return tokenizer, model


# ============================================================
# 5. Generate all contextual representations
# ============================================================


def generate_hidden_states(tokenizer, model):

    sentences = [
        REFERENCE,
        *[case.response for case in CASES],
    ]

    encoded = tokenizer(
        sentences,
        padding=True,
        return_tensors="pt",
        return_special_tokens_mask=True,
    )

    special_mask = encoded.pop(
        "special_tokens_mask"
    ).bool().to(DEVICE)

    inputs = encoded.to(DEVICE)

    with torch.inference_mode():

        outputs = model(
            **inputs,
            output_hidden_states=True,
            return_dict=True,
        )

    print("\n=== 2. CONTEXTUAL REPRESENTATIONS ===")

    print("Number of sentences:", len(sentences))

    print("Input shape:", tuple(inputs["input_ids"].shape))

    print(
        "Number of hidden states:",
        len(outputs.hidden_states),
    )

    print(
        "Final hidden state shape:",
        tuple(outputs.last_hidden_state.shape),
    )

    return (
        outputs.hidden_states,
        inputs["attention_mask"].bool(),
        special_mask,
    )


# ============================================================
# 6. Manual BERTScore calculation
# ============================================================


def manual_bertscore(
    reference_vectors,
    candidate_vectors,
    reference_special,
    candidate_special,
):

    reference_vectors = torch.nn.functional.normalize(
        reference_vectors,
        p=2,
        dim=1,
    )

    candidate_vectors = torch.nn.functional.normalize(
        candidate_vectors,
        p=2,
        dim=1,
    )

    # Keep special tokens available for matching.

    matrix = (
        reference_vectors
        @ candidate_vectors.T
    )

    # Exclude their direct contribution to the score.

    reference_weights = (~reference_special).float()

    candidate_weights = (~candidate_special).float()

    if (
        reference_weights.sum() == 0
        or candidate_weights.sum() == 0
    ):
        raise ValueError("No ordinary tokens available.")

    reference_weights /= reference_weights.sum()

    candidate_weights /= candidate_weights.sum()

    # Row maxima determine recall.

    row_max = matrix.max(dim=1).values

    recall = (
        row_max * reference_weights
    ).sum()

    # Column maxima determine precision.

    column_max = matrix.max(dim=0).values

    precision = (
        column_max * candidate_weights
    ).sum()

    denominator = precision + recall

    if denominator.item() == 0:

        raise ValueError("Undefined F1 score.")

    f1 = (
        2 * precision * recall
        / denominator
    )

    return {
        "precision": precision.item(),
        "recall": recall.item(),
        "f1": f1.item(),
    }


# ============================================================
# 7. Evaluate multiple transformer layers
# ============================================================


def evaluate_layers(
    hidden_states,
    attention_mask,
    special_mask,
):

    records = []

    for layer in LAYERS:

        hidden = hidden_states[layer]

        reference_vectors = hidden[0][
            attention_mask[0]
        ]

        reference_special = special_mask[0][
            attention_mask[0]
        ]

        for index, case in enumerate(CASES, start=1):

            candidate_vectors = hidden[index][
                attention_mask[index]
            ]

            candidate_special = special_mask[index][
                attention_mask[index]
            ]

            result = manual_bertscore(
                reference_vectors,
                candidate_vectors,
                reference_special,
                candidate_special,
            )

            records.append(
                {
                    "id": case.case_id,
                    "variation": case.variation,
                    "correct": case.expected_correct,
                    "layer": layer,
                    **result,
                }
            )

    return pd.DataFrame(records)


# ============================================================
# 8. Verify against the reference library
# ============================================================


def verify_library(manual_results):

    print("\n=== 4. REFERENCE LIBRARY VERIFICATION ===")

    candidates = [
        case.response
        for case in CASES
    ]

    references = [
        REFERENCE
        for _ in CASES
    ]

    records = []

    for layer in LAYERS:

        print(f"\nVerifying layer {layer}...")

        precision, recall, f1 = score(
            cands=candidates,
            refs=references,
            model_type=MODEL,
            num_layers=layer,
            device=str(DEVICE),
            idf=False,
            rescale_with_baseline=False,
            use_fast_tokenizer=False,
            verbose=False,
            batch_size=16,
        )

        manual = manual_results[
            manual_results["layer"] == layer
        ].set_index("id")

        for index, case in enumerate(CASES):

            library_scores = {
                "precision": precision[index].item(),
                "recall": recall[index].item(),
                "f1": f1[index].item(),
            }

            for metric, library_value in library_scores.items():

                manual_value = float(
                    manual.loc[case.case_id, metric]
                )

                difference = abs(
                    manual_value - library_value
                )

                records.append(
                    {
                        "id": case.case_id,
                        "layer": layer,
                        "metric": metric,
                        "manual": manual_value,
                        "library": library_value,
                        "difference": difference,
                        "matched": difference < TOLERANCE,
                    }
                )

    verification = pd.DataFrame(records)

    summary = verification.groupby("layer").agg(
        comparisons=("matched", "size"),
        matched=("matched", "sum"),
        maximum_difference=("difference", "max"),
    )

    print()

    print(summary.to_string())

    failures = verification[
        ~verification["matched"]
    ]

    if len(failures):

        print("\nDifferences requiring investigation:")

        print(failures.to_string(index=False))

    else:

        print("\nAll reference checks passed.")

    return verification


# ============================================================
# 9. Combine all evaluators
# ============================================================


def combine_results(baseline, bert_results):

    dataset = baseline.copy()

    for layer in LAYERS:

        scores = bert_results[
            bert_results["layer"] == layer
        ].set_index("id")["f1"]

        dataset[f"bert_layer_{layer}"] = (
            dataset["id"].map(scores)
        )

    if not np.isfinite(
        dataset[ALL_METRICS].to_numpy()
    ).all():

        raise ValueError("Invalid evaluation scores.")

    return dataset


# ============================================================
# 10. Evaluate ranking and threshold performance
# ============================================================


def evaluate_metrics(dataset):

    labels = dataset["correct"].to_numpy(
        dtype=bool
    )

    records = []

    for metric in ALL_METRICS:

        scores = dataset[metric].to_numpy(
            dtype=float
        )

        ranking = calculate_auc(
            labels,
            scores,
        )

        correct_scores = scores[labels]

        incorrect_scores = scores[~labels]

        threshold_results = []

        for threshold in THRESHOLDS:

            accepted = scores >= threshold

            false_accept = int(
                np.sum(accepted & ~labels)
            )

            false_reject = int(
                np.sum(~accepted & labels)
            )

            agreement = float(
                np.mean(accepted == labels)
            )

            threshold_results.append(
                {
                    "threshold": threshold,
                    "agreement": agreement,
                    "false_accept": false_accept,
                    "false_reject": false_reject,
                }
            )

        best = max(
            threshold_results,
            key=lambda row: (
                row["agreement"],
                -row["false_accept"],
                -row["threshold"],
            ),
        )

        records.append(
            {
                "metric": metric,
                "auc": ranking["auc"],
                "mean_gap": (
                    correct_scores.mean()
                    - incorrect_scores.mean()
                ),
                "separation": (
                    correct_scores.min()
                    - incorrect_scores.max()
                ),
                **best,
            }
        )

    return pd.DataFrame(records)


# ============================================================
# 11. Experiment tracking
# ============================================================


def save_report(report):

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        OUTPUT_DIRECTORY
        / f"bertscore_{report['experiment_id']}.json"
    )

    path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    return path


# ============================================================
# 12. Main
# ============================================================


def main():

    start = time.perf_counter()

    experiment_id = str(uuid4())

    print("=== 1. EXPERIMENT CONFIGURATION ===")

    print("Experiment ID:", experiment_id)
    print("Model:", MODEL)
    print("Device:", DEVICE)
    print("Layers:", LAYERS)
    print("Evaluation cases:", len(CASES))
    print("Evaluators:", len(ALL_METRICS))
    print("PyTorch:", torch.__version__)
    print("Transformers:", version("transformers"))
    print("BERTScore:", version("bert-score"))

    baseline = load_baseline()

    tokenizer, model = load_model()

    hidden, attention, special = generate_hidden_states(
        tokenizer,
        model,
    )

    bert_results = evaluate_layers(
        hidden,
        attention,
        special,
    )

    print("\n=== 3. BERTSCORE BY LAYER ===\n")

    layer_table = bert_results.pivot(
        index="id",
        columns="layer",
        values="f1",
    )

    print(
        layer_table.to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # Release the manual model before library verification.

    del model, hidden, attention, special

    if DEVICE.type == "cuda":

        torch.cuda.empty_cache()

    verification = verify_library(
        bert_results
    )

    dataset = combine_results(
        baseline,
        bert_results,
    )

    print("\n=== 5. COMPLETE METRIC COMPARISON ===\n")

    print(
        dataset[
            ["id", "variation", "correct", *ALL_METRICS]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    full = evaluate_metrics(dataset)

    print("\n=== 6. FULL DATASET PERFORMANCE ===\n")

    print(
        full.sort_values(
            "auc",
            ascending=False,
        ).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    difficult = dataset[
        ~dataset["id"].isin(["A", "J"])
    ]

    difficult_results = evaluate_metrics(
        difficult
    )

    print("\n=== 7. DIFFICULT CASES ===\n")

    print(
        difficult_results.sort_values(
            "auc",
            ascending=False,
        ).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n=== 8. BUSINESS-CRITICAL CASES ===\n")

    critical = dataset[
        dataset["id"].isin(
            ["C", "D", "E", "F", "G", "H", "I"]
        )
    ]

    print(
        critical[
            ["id", "variation", *BERT_METRICS]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n=== 9. SPEARMAN RANK CORRELATION ===\n")

    correlation = dataset[ALL_METRICS].corr(
        method="spearman"
    )

    print(
        correlation.to_string(
            float_format=lambda x: f"{x:.3f}"
        )
    )

    duration = time.perf_counter() - start

    report = {
        "experiment_id": experiment_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "device": str(DEVICE),
        "layers": LAYERS,
        "reference": REFERENCE,
        "thresholds": THRESHOLDS,
        "torch_version": torch.__version__,
        "transformers_version": version("transformers"),
        "bertscore_version": version("bert-score"),
        "reference_verified": bool(
            verification["matched"].all()
        ),
        "cases": dataset.to_dict(orient="records"),
        "bert_results": bert_results.to_dict(
            orient="records"
        ),
        "verification": verification.to_dict(
            orient="records"
        ),
        "full": full.to_dict(orient="records"),
        "difficult": difficult_results.to_dict(
            orient="records"
        ),
        "correlation": correlation.to_dict(),
        "duration_seconds": duration,
    }

    path = save_report(report)

    print("\n=== 10. EXPERIMENT COMPLETE ===")

    print(
        "Reference checks passed:",
        int(verification["matched"].sum()),
        "/",
        len(verification),
    )

    print(f"Duration: {duration:.3f}s")

    print("Report saved to:", path)

    if not verification["matched"].all():

        print(
            "WARNING: Investigate implementation "
            "differences before interpreting results."
        )


if __name__ == "__main__":
    main()