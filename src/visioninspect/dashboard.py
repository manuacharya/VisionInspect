"""The Streamlit entry point for the four-page inspection dashboard."""

import os
from datetime import date
from pathlib import Path
from uuid import uuid4

import cv2
import pandas as pd
import plotly.express as px
import streamlit as st

from visioninspect.analytics import summarize
from visioninspect.batch import MAX_BATCH_BYTES, MAX_BATCH_IMAGES, csv_export, run_batch
from visioninspect.classification import DEFAULT_MODEL, load_model
from visioninspect.database import DEFAULT_DATABASE, HistoryFilter, InspectionStore
from visioninspect.inspection import Inspection, Outcome, inspect
from visioninspect.preprocessing import InvalidImage
from visioninspect.reporting import export_pdf

SAMPLES = Path(__file__).resolve().parents[2] / "docs/samples"
FORMATS = ("png", "jpg", "jpeg", "webp")
OUTCOME_COLORS = {"PASS": "#62C9AA", "FAIL": "#F38D7E", "REVIEW_REQUIRED": "#E8AB57"}
HISTORY_COLUMNS = (
    "created_at",
    "filename",
    "batch",
    "initial_outcome",
    "final_outcome",
    "category",
    "severity",
    "duration_ms",
    "matching_images",
)


@st.cache_resource
def active_model(path: Path, modified_ns: int):
    return load_model(path)


def classifier():
    model_path = Path(os.environ.get("VISIONINSPECT_MODEL", DEFAULT_MODEL))
    try:
        return active_model(model_path, model_path.stat().st_mtime_ns)
    except (OSError, ValueError):
        st.error("Train the local classifier with python -m visioninspect.classification.")
        st.stop()


def overview(store: InspectionStore) -> None:
    st.title("Quality overview")
    rows = store.history()
    summary = summarize(rows)
    indicators = (
        ("Inspected", str(summary.total)),
        ("Pass rate", f"{summary.pass_rate:.1%}"),
        ("Failure rate", f"{summary.failure_rate:.1%}"),
        ("Review required", str(summary.final_counts["REVIEW_REQUIRED"])),
        ("Avg. inspection", f"{summary.mean_duration_ms:.1f} ms"),
    )
    for column, (label, value) in zip(st.columns(5), indicators, strict=True):
        column.metric(label, value)
    if not rows:
        st.info("Inspection metrics appear after the first image is saved.")
        return
    st.caption(f"First-pass yield {summary.first_pass_yield:.1%} · Latest review decisions shown")
    trend, distribution = st.columns([2, 1])
    with trend:
        show_trends(rows)
    with distribution:
        st.subheader("Detected defects")
        if summary.defect_frequency:
            counts = pd.DataFrame(
                summary.defect_frequency.items(), columns=["Category", "Inspections"]
            )
            chart = px.bar(counts, x="Inspections", y="Category", orientation="h")
            chart.update_traces(marker_color="#E8AB57")
            st.plotly_chart(chart)
        else:
            st.caption("No defects have been classified.")


def show_trends(rows: list[dict]) -> None:
    st.subheader("Inspection trends")
    if not rows:
        st.caption("No inspections in this period.")
        return
    frame = pd.DataFrame(rows)
    frame["Date"] = frame["created_at"].str[:10]
    counts = frame.groupby(["Date", "final_outcome"]).size().rename("Inspections").reset_index()
    chart = px.bar(
        counts,
        x="Date",
        y="Inspections",
        color="final_outcome",
        color_discrete_map=OUTCOME_COLORS,
        labels={"final_outcome": "Decision"},
    )
    st.plotly_chart(chart)


def show_inspection(result: Inspection, identifier: str) -> None:
    outcome = result.decision.outcome
    st.write(f"**{outcome.value}**")
    st.write(" · ".join(result.decision.reasons))
    prepared = result.prepared
    original, processed = st.columns(2)
    original.image(prepared.original_rgb, caption="Original image")
    processed.image(prepared.normalized, caption="Normalized grayscale")
    st.caption(
        f"Saved as {identifier[:8]} · {result.duration_ms:.1f} ms"
        f" · Severity {result.decision.severity}"
    )
    if result.localization is not None and result.prediction is not None:
        mask, annotated = st.columns(2)
        mask.image(result.localization.mask, caption="Predicted mask")
        annotated.image(result.localization.annotated_rgb, caption="Localized defects")
        st.write(
            f"Category **{result.prediction.category}** · Margin {result.prediction.margin:.3f}"
            f" · {len(result.localization.regions)} predicted regions"
            f" · {result.localization.affected_fraction:.2%} affected area"
        )
        st.caption("The classifier margin is a model decision score.")


def single_image(store: InspectionStore) -> None:
    st.title("Image inspection")
    upload = st.file_uploader("Upload an image", type=FORMATS)
    sample = st.selectbox(
        "Sample image", ("Choose a sample", "Clean plate", "Visible crack", "Underexposed plate")
    )
    sample_paths = {
        "Clean plate": "clean.png",
        "Visible crack": "crack.png",
        "Underexposed plate": "underexposed.png",
    }
    if st.button("Run inspection", type="primary"):
        if upload is None and sample not in sample_paths:
            st.warning("Upload an image or select a sample.")
        else:
            model = classifier()
            content = upload.getvalue() if upload else (SAMPLES / sample_paths[sample]).read_bytes()
            filename = upload.name if upload else sample_paths[sample]
            try:
                result = inspect(content, model)
                identifier = store.save(content, result, filename)
            except InvalidImage as error:
                st.session_state.pop("latest_inspection", None)
                st.error(str(error))
            else:
                st.session_state.latest_inspection = (result, identifier)
    if "latest_inspection" in st.session_state:
        show_inspection(*st.session_state.latest_inspection)


def batch_page(store: InspectionStore) -> None:
    st.title("Batch inspection")
    uploads = st.file_uploader("Upload product images", type=FORMATS, accept_multiple_files=True)
    batch_name = st.text_input("Batch name", max_chars=100)
    st.caption(f"Up to {MAX_BATCH_IMAGES} images and 48 MiB per batch.")
    if st.button("Inspect batch", type="primary"):
        if not 1 <= len(uploads) <= MAX_BATCH_IMAGES:
            st.warning(f"Choose between 1 and {MAX_BATCH_IMAGES} images.")
        elif sum(upload.size for upload in uploads) > MAX_BATCH_BYTES:
            st.warning("Total batch size must be at most 48 MiB.")
        else:
            model = classifier()
            progress = st.progress(0)
            label = batch_name.strip() or f"batch-{uuid4().hex[:8]}"
            results = []
            items = [(upload.name, upload.getvalue()) for upload in uploads]
            for result in run_batch(items, store, model, label):
                results.append(result)
                progress.progress(len(results) / len(uploads))
            st.session_state.batch_results = results
    if "batch_results" in st.session_state:
        rows = st.session_state.batch_results
        filter_choices = ["All", *OUTCOME_COLORS, "Rejected"]
        choice = st.radio("Show decisions", filter_choices, horizontal=True)
        selected = [
            row
            for row in rows
            if choice == "All"
            or row.get("final_outcome") == choice
            or (choice == "Rejected" and row.get("error"))
        ]
        if selected:
            st.dataframe(pd.DataFrame(selected), hide_index=True)
        else:
            st.caption("No results match this decision.")
        st.download_button(
            "Download batch CSV",
            csv_export(rows),
            "inspection-batch.csv",
            "text/csv",
            on_click="ignore",
        )


def history_page(store: InspectionStore) -> None:
    st.title("Inspection history and review")
    start, end, batch = st.columns(3)
    with start:
        start_date = st.date_input("Start date (UTC)", value=None)
    with end:
        end_date = st.date_input("End date (UTC)", value=None, max_value=date.today())
    with batch:
        name = st.text_input("Filter by batch", max_chars=100)
    try:
        rows = store.history(HistoryFilter(start_date, end_date, name))
    except ValueError as error:
        st.warning(str(error))
        return
    if not rows:
        st.info("No inspections match the current filters.")
        return
    columns = ["All inspections", "Review required"]
    review_only = st.radio("Show history", columns, horizontal=True) == columns[1]
    display = [row for row in rows if row["final_outcome"] == "REVIEW_REQUIRED" or not review_only]
    if display:
        st.dataframe(pd.DataFrame(display)[list(HISTORY_COLUMNS)], hide_index=True)
        show_review(store, display)
    else:
        st.info("There are no pending reviews in this period.")
    show_trends(rows)
    st.download_button(
        "Download history CSV",
        csv_export(rows, HISTORY_COLUMNS),
        "inspection-history.csv",
        "text/csv",
        on_click="ignore",
    )
    report_key = tuple((row["id"], row["final_outcome"]) for row in rows)
    if st.button("Prepare PDF report"):
        st.session_state.quality_report = (report_key, export_pdf(store, rows))
    report = st.session_state.get("quality_report")
    if report and report[0] == report_key:
        st.download_button(
            "Download PDF report",
            report[1],
            "visioninspect-report.pdf",
            "application/pdf",
            on_click="ignore",
        )


def show_review(store: InspectionStore, rows: list[dict]) -> None:
    indexed = {row["id"]: row for row in rows}

    def label(identifier):
        row = indexed[identifier]
        return f"{row['filename']} · {row['final_outcome']} · {identifier[:8]}"

    chosen = st.selectbox("Open an inspection", list(indexed), format_func=label)
    row = indexed[chosen]
    st.caption(row["reasons"])
    original, annotated = store.artifacts(chosen)
    first, second = st.columns(2)
    first.image(original, caption="Original")
    if annotated:
        second.image(annotated, caption="Annotated")
    if row["initial_outcome"] != "REVIEW_REQUIRED":
        return
    with st.form(f"review-{chosen}"):
        decision = st.radio("Final decision", (Outcome.PASS, Outcome.FAIL), horizontal=True)
        notes = st.text_input("Review notes", max_chars=1000)
        if st.form_submit_button("Save review", type="primary"):
            store.review(chosen, decision, notes)
            st.rerun()
    reviews = store.review_history(chosen)
    if reviews:
        st.dataframe(pd.DataFrame(reviews), hide_index=True)


def main() -> None:
    cv2.setNumThreads(1)
    st.set_page_config(page_title="VisionInspect", layout="wide")
    st.sidebar.title("VisionInspect")
    store = InspectionStore(Path(os.environ.get("VISIONINSPECT_DATABASE", DEFAULT_DATABASE)))
    page = st.navigation(
        [
            st.Page(lambda: overview(store), title="Quality overview", default=True),
            st.Page(lambda: single_image(store), title="Image inspection", url_path="inspect"),
            st.Page(lambda: batch_page(store), title="Batch inspection", url_path="batch"),
            st.Page(lambda: history_page(store), title="History and review", url_path="history"),
        ]
    )
    page.run()


if __name__ == "__main__":
    main()
