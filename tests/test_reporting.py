from reportlab import rl_config
from test_inspection import StubModel, plate

from visioninspect.database import InspectionStore
from visioninspect.inspection import Outcome, inspect
from visioninspect.reporting import export_pdf


def test_pdf_uses_persisted_initial_and_final_decisions(tmp_path, monkeypatch):
    monkeypatch.setattr(rl_config, "pageCompression", 0)
    store = InspectionStore(tmp_path / "report.sqlite3")
    defect = plate(defect=True)
    pending = store.save(defect, inspect(defect, StubModel("crack", 0.01)), "sample.png")
    store.review(pending, Outcome.FAIL)
    clean = plate()
    store.save(clean, inspect(clean, StubModel("clean")), "clean.png")
    pdf = export_pdf(store, store.history())
    assert pdf.startswith(b"%PDF-")
    assert b"Quality inspection report" in pdf
    assert b"1 of 2 inspections initially required review." in pdf
    assert b"/Subtype /Image" in pdf
    assert pdf.rstrip().endswith(b"%%EOF")
