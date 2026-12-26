"""Generate a PDF quality report from persisted inspection records."""

from io import BytesIO
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    Image as PDFImage,
)
from reportlab.platypus import (
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from visioninspect.analytics import summarize
from visioninspect.database import InspectionStore
from visioninspect.inspection import Outcome

INK = colors.HexColor("#172733")
ACCENT = colors.HexColor("#B76F27")
LIGHT = colors.HexColor("#EEF2F4")


def report_table(rows, widths):
    table = Table(rows, colWidths=widths, hAlign="LEFT", repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), INK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT, colors.white]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return table


def thumbnail(content: bytes) -> PDFImage:
    buffer = BytesIO()
    with Image.open(BytesIO(content)) as image:
        image.thumbnail((420, 320))
        image.save(buffer, format="PNG")
        width, height = image.size
    buffer.seek(0)
    scale = min(200 / width, 123 / height)
    return PDFImage(buffer, width * scale, height * scale, hAlign="LEFT")


def example_rows(rows: list[dict]) -> list[dict]:
    selected = []
    for outcome in (Outcome.FAIL, Outcome.REVIEW_REQUIRED, Outcome.PASS):
        found = next((row for row in rows if row["final_outcome"] == outcome), None)
        if found is not None:
            selected.append(found)
    return selected


def export_pdf(store: InspectionStore, rows: list[dict]) -> bytes:
    summary = summarize(rows)
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            "ReportTitle",
            parent=styles["Title"],
            fontSize=26,
            leading=31,
            textColor=INK,
            alignment=TA_LEFT,
            spaceAfter=11,
        )
    )
    styles.add(
        ParagraphStyle(
            "ReportSection",
            parent=styles["Heading2"],
            textColor=INK,
            spaceBefore=13,
        )
    )
    styles.add(
        ParagraphStyle(
            "ReportLabel",
            parent=styles["Normal"],
            textColor=ACCENT,
            spaceAfter=6,
        )
    )
    dates = [row["created_at"][:10] for row in rows]
    period = f"{min(dates)} to {max(dates)} UTC" if dates else "No matching inspection dates"
    story = [
        Paragraph("VISIONINSPECT", styles["ReportLabel"]),
        Paragraph("Quality inspection report", styles["ReportTitle"]),
        Paragraph(escape(period), styles["BodyText"]),
        Spacer(1, 10),
        report_table(
            [
                ["Measure", "Result"],
                ["Inspections", str(summary.total)],
                ["Pass rate", f"{summary.pass_rate:.1%} ({summary.final_counts['PASS']})"],
                ["Failure rate", f"{summary.failure_rate:.1%} ({summary.final_counts['FAIL']})"],
                [
                    "Review required",
                    f"{summary.review_rate:.1%} ({summary.final_counts['REVIEW_REQUIRED']})",
                ],
                ["First-pass yield", f"{summary.first_pass_yield:.1%}"],
                ["Mean inspection duration", f"{summary.mean_duration_ms:.1f} ms"],
            ],
            [240, 235],
        ),
        Paragraph("Defect and severity distribution", styles["ReportSection"]),
        report_table(
            [
                ["Measure", "Classification", "Inspections"],
                *[
                    ["Detected defect", label.title(), count]
                    for label, count in sorted(summary.defect_frequency.items())
                ],
                *[
                    ["Severity", label.title(), count]
                    for label, count in sorted(summary.severity_frequency.items())
                ],
            ],
            [170, 195, 110],
        ),
        Paragraph("Quality observations", styles["ReportSection"]),
    ]
    if rows:
        story.append(
            Paragraph(
                f"{summary.initial_counts['REVIEW_REQUIRED']} of {summary.total} inspections "
                f"initially required review. {summary.final_counts['REVIEW_REQUIRED']} remain "
                "pending. Final rates and first-pass yield use the selected inspection count "
                "as their denominator.",
                styles["BodyText"],
            )
        )
        if summary.defect_frequency:
            category, count = max(summary.defect_frequency.items(), key=lambda item: item[1])
            story.append(
                Paragraph(
                    f"{escape(category.title())} was the most frequent predicted defect "
                    f"category, with {count} inspections.",
                    styles["BodyText"],
                )
            )
    else:
        story.append(
            Paragraph("The selected period has no recorded inspections.", styles["BodyText"])
        )

    examples = example_rows(rows)
    if examples:
        story.append(Paragraph("Inspection examples", styles["ReportSection"]))
    for row in examples:
        original, annotated = store.artifacts(row["id"])
        label = f"{row['final_outcome']} · Inspection {row['id'][:8]} · {row['severity']} severity"
        pictures = [
            ["Original capture", "Localized result"],
            [
                thumbnail(original),
                thumbnail(annotated)
                if annotated
                else Paragraph("No localization recorded", styles["BodyText"]),
            ],
        ]
        story.append(
            KeepTogether(
                [
                    Paragraph(escape(label), styles["BodyText"]),
                    report_table(pictures, [237, 238]),
                    Spacer(1, 9),
                ]
            )
        )

    output = BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        title="VisionInspect Quality Inspection Report",
        author="VisionInspect",
        leftMargin=59,
        rightMargin=59,
        topMargin=45,
        bottomMargin=48,
    )

    def footer(canvas, _):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(INK)
        canvas.drawString(59, 29, "VisionInspect | Simulated manufacturing inspection")
        canvas.drawRightString(A4[0] - 59, 29, str(canvas.getPageNumber()))

    document.build(story, onFirstPage=footer, onLaterPages=footer)
    return output.getvalue()
