import json
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.linear_model import LogisticRegression


REPORTS = Path(__file__).resolve().parent / "reports"

FINAL_K = 3


def load_report(filename):

    return json.loads(
        (REPORTS / filename).read_text(
            encoding="utf-8"
        )
    )


def make_row(item, method):

    return {
        "query_id": item["query_id"],
        "qrels": item["qrels"],
        "results": item["methods"][method]["results"]
    }


def to_logit(scores):

    p = np.clip(scores, 1e-6, 1 - 1e-6)

    return np.log(p / (1 - p)).reshape(-1, 1)


def extract_pairs(rows, score_key):

    predictions = []
    labels = []

    for row in rows:

        for doc in row["results"]:

            predictions.append(doc[score_key])

            labels.append(
                int(
                    row["qrels"].get(doc["id"], 0) > 0
                )
            )

    return np.asarray(predictions), np.asarray(labels)


def calibrate_rows(rows, calibrator):

    output = []

    for row in rows:

        scores = np.asarray([
            doc["reranker_score"]
            for doc in row["results"]
        ])

        probabilities = calibrator.predict_proba(
            to_logit(scores)
        )[:, 1]

        results = [
            {
                **doc,
                "calibrated_score": float(probability)
            }
            for doc, probability in zip(
                row["results"],
                probabilities
            )
        ]

        output.append({
            **row,
            "results": results
        })

    return output


def calibration_metrics(rows, score_key):

    predictions, labels = extract_pairs(
        rows, score_key
    )

    brier = float(
        np.mean((predictions - labels) ** 2)
    )

    bin_ids = np.minimum(
        (predictions * 5).astype(int),
        4
    )

    ece = 0.0

    for bin_id in range(5):

        mask = bin_ids == bin_id

        if not mask.any():
            continue

        confidence = predictions[mask].mean()
        accuracy = labels[mask].mean()

        ece += (
            mask.mean()
            * abs(confidence - accuracy)
        )

    return {
        "brier": brier,
        "ece": float(ece)
    }


def evaluate_threshold(rows, threshold):

    total_selected = 0
    total_relevant = 0

    recalls = []

    no_answer_count = 0
    rejected_count = 0
    answerable_empty = 0

    details = []

    for row in rows:

        relevant = {
            doc_id
            for doc_id, grade in row["qrels"].items()
            if grade > 0
        }

        selected = [
            doc for doc in row["results"]
            if doc["calibrated_score"] >= threshold
        ][:FINAL_K]

        selected_ids = {
            doc["id"] for doc in selected
        }

        hits = len(selected_ids & relevant)

        total_selected += len(selected_ids)
        total_relevant += hits

        if relevant:

            recalls.append(hits / len(relevant))

            if not selected:
                answerable_empty += 1

        else:

            no_answer_count += 1

            if not selected:
                rejected_count += 1

        details.append({
            "query_id": row["query_id"],
            "answerable": bool(relevant),
            "selected_ids": [
                doc["id"] for doc in selected
            ]
        })

    return {
        "threshold": threshold,
        "precision": (
            total_relevant / total_selected
            if total_selected else 0.0
        ),
        "recall": mean(recalls),
        "no_answer_rejection": (
            rejected_count / no_answer_count
        ),
        "answerable_empty": answerable_empty,
        "avg_chunks": total_selected / len(rows),
        "details": details
    }


def main():

    lab13 = load_report(
        "lab13_multi_query_retrieval.json"
    )

    lab15a = load_report(
        "lab15a_holdout_validation.json"
    )

    # Development answerable questions.
    development = [
        make_row(item, "original_reranked")
        for item in lab13
    ]

    # Add development unanswerable questions.
    development.extend([
        make_row(item, "baseline")
        for item in lab15a
        if item["split"] == "calibration"
    ])

    holdout = [
        make_row(item, "baseline")
        for item in lab15a
        if item["split"] == "holdout"
    ]

    # Fit calibration model using development data.
    raw_scores, labels = extract_pairs(
        development,
        "reranker_score"
    )

    calibrator = LogisticRegression()

    calibrator.fit(
        to_logit(raw_scores),
        labels
    )

    print("=== CALIBRATION MODEL ===")
    print("Training pairs:", len(labels))
    print("Positive pairs:", int(labels.sum()))
    print("Slope:", calibrator.coef_[0, 0])
    print("Intercept:", calibrator.intercept_[0])

    development = calibrate_rows(
        development, calibrator
    )

    holdout = calibrate_rows(
        holdout, calibrator
    )

    # Choose threshold on development data only.
    baseline_dev = evaluate_threshold(
        development, 0.0
    )

    thresholds = sorted({
        0.0,
        1.0,
        *[
            doc["calibrated_score"]
            for row in development
            for doc in row["results"]
        ]
    })

    trials = [
        evaluate_threshold(development, threshold)
        for threshold in thresholds
    ]

    # Do not sacrifice development recall.
    feasible = [
        trial for trial in trials
        if trial["recall"] >= (
            baseline_dev["recall"] - 1e-12
        )
    ]

    best = max(
        feasible,
        key=lambda x: (
            x["no_answer_rejection"],
            x["precision"],
            -x["avg_chunks"]
        )
    )

    threshold = best["threshold"]

    print("\n=== SELECTED THRESHOLD ===")
    print(f"Threshold: {threshold:.6f}")
    print("Development recall:", best["recall"])
    print("Development precision:", best["precision"])
    print("Development rejection:", best["no_answer_rejection"])

    # Final evaluation without changing the threshold.
    print("\n=== HELD-OUT CALIBRATION ===")

    raw_metrics = calibration_metrics(
        holdout, "reranker_score"
    )

    calibrated_metrics = calibration_metrics(
        holdout, "calibrated_score"
    )

    print("Raw:", raw_metrics)
    print("Calibrated:", calibrated_metrics)

    unfiltered = evaluate_threshold(holdout, 0.0)

    filtered = evaluate_threshold(
        holdout, threshold
    )

    print("\n=== HELD-OUT SELECTION ===")

    for name, result in [
        ("UNFILTERED", unfiltered),
        ("CALIBRATED + THRESHOLD", filtered)
    ]:

        print(f"\n--- {name} ---")

        for key, value in result.items():

            if key != "details":
                print(f"{key}: {value}")

    print("\n=== PER-QUERY SELECTION ===")

    for item in filtered["details"]:
        print(item)

    output = REPORTS / "lab15b_calibration.json"

    output.write_text(
        json.dumps({
            "threshold": threshold,
            "calibration_parameters": {
                "slope": float(calibrator.coef_[0, 0]),
                "intercept": float(calibrator.intercept_[0])
            },
            "raw_metrics": raw_metrics,
            "calibrated_metrics": calibrated_metrics,
            "development_selection": best,
            "holdout_unfiltered": unfiltered,
            "holdout_filtered": filtered
        }, indent=2),
        encoding="utf-8"
    )

    print("\nReport saved:", output)


if __name__ == "__main__":
    main()