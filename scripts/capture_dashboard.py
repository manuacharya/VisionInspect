"""Capture and verify the four dashboard pages using local Chrome and sample images."""

import argparse
import csv
import os
import socket
import subprocess
import sys
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "docs" / "samples"


def await_server(address: str, process: subprocess.Popen) -> None:
    deadline = monotonic() + 30
    while monotonic() < deadline and process.poll() is None:
        try:
            with urlopen(f"{address}/_stcore/health", timeout=1) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError):
            sleep(0.25)
    raise RuntimeError("The local Streamlit server did not become ready.")


def capture(address: str, output: Path, executable: str) -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=executable)
        page = browser.new_page(viewport={"width": 1440, "height": 1320}, accept_downloads=True)
        page.set_default_timeout(20000)

        def ready():
            expect(page.get_by_test_id("stApp")).to_have_attribute(
                "data-test-script-state", "notRunning"
            )
            expect(page.get_by_test_id("stException")).to_have_count(0)

        def screenshot(name, height):
            ready()
            page.set_viewport_size({"width": 1440, "height": height})
            page.screenshot(path=output / f"{name}.png", animations="disabled")

        def open_page(link, heading):
            page.get_by_role("link", name=link, exact=True).click()
            expect(page.get_by_role("heading", name=heading, exact=True)).to_be_visible()
            ready()

        page.goto(address)
        expect(page.get_by_role("heading", name="Quality overview", exact=True)).to_be_visible()
        open_page("Image inspection", "Image inspection")
        page.locator("input[type=file]").set_input_files(SAMPLES / "crack.png")
        expect(page.get_by_text("crack.png", exact=True)).to_be_visible()
        page.get_by_role("button", name="Run inspection", exact=True).click()
        expect(page.get_by_text("Localized defects", exact=True)).to_be_visible()
        expect(page.get_by_text("FAIL", exact=True)).to_be_visible()
        screenshot("image-inspection", 1320)

        open_page("Batch inspection", "Batch inspection")
        page.locator("input[type=file]").set_input_files(sorted(SAMPLES.glob("*.png")))
        expect(page.get_by_text("underexposed.png", exact=True)).to_be_visible()
        batch_input = page.get_by_role("textbox", name="Batch name")
        batch_input.fill("Machined plate samples")
        batch_input.press("Enter")
        page.get_by_role("button", name="Inspect batch", exact=True).click()
        download = page.get_by_role("button", name="Download batch CSV", exact=True)
        expect(download).to_be_visible()
        screenshot("batch-inspection", 1000)
        with page.expect_download() as pending:
            download.click()
        rows = list(csv.DictReader(StringIO(pending.value.path().read_text(encoding="utf-8"))))
        if {row["initial_outcome"] for row in rows} != {"PASS", "FAIL", "REVIEW_REQUIRED"}:
            raise RuntimeError("The sample batch did not produce all three decisions.")

        open_page("Quality overview", "Quality overview")
        expect(page.get_by_test_id("stPlotlyChart")).to_have_count(2)
        screenshot("quality-overview", 880)

        open_page("History and review", "Inspection history and review")
        page.get_by_text("Review required", exact=True).click()
        expect(page.get_by_text("Underexposed image", exact=True)).to_be_visible()
        screenshot("inspection-history", 1740)
        form = page.get_by_test_id("stForm")
        form.get_by_text("FAIL", exact=True).click()
        form.get_by_role("textbox", name="Review notes").fill("Simulated operator disposition")
        form.get_by_role("button", name="Save review", exact=True).click()
        expect(page.get_by_text("There are no pending reviews in this period.")).to_be_visible()
        ready()
        with page.expect_download() as pending:
            page.get_by_role("button", name="Download history CSV", exact=True).click()
        history = list(csv.DictReader(StringIO(pending.value.path().read_text(encoding="utf-8"))))
        if not any(
            row["initial_outcome"] == "REVIEW_REQUIRED" and row["final_outcome"] == "FAIL"
            for row in history
        ):
            raise RuntimeError("The downloaded history did not include the saved review.")
        page.get_by_role("button", name="Prepare PDF report", exact=True).click()
        download_pdf = page.get_by_role("button", name="Download PDF report", exact=True)
        expect(download_pdf).to_be_visible()
        ready()
        with page.expect_download() as pending:
            download_pdf.click()
        if not pending.value.path().read_bytes().startswith(b"%PDF-"):
            raise RuntimeError("The dashboard did not return a PDF document.")
        browser.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chrome", default="/usr/bin/google-chrome")
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "screenshots")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "champion.joblib")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = args.model.resolve(strict=True)
    with TemporaryDirectory(prefix="visioninspect-screenshots-") as directory:
        temporary = Path(directory)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        log = temporary / "streamlit.log"
        with log.open("w", encoding="utf-8") as stream:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    "src/visioninspect/dashboard.py",
                    "--server.headless",
                    "true",
                    "--server.address",
                    "127.0.0.1",
                    "--server.port",
                    str(port),
                ],
                cwd=ROOT,
                env={
                    **os.environ,
                    "VISIONINSPECT_DATABASE": str(temporary / "capture.sqlite3"),
                    "VISIONINSPECT_MODEL": str(model),
                },
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            try:
                address = f"http://127.0.0.1:{port}"
                await_server(address, process)
                capture(address, args.output, args.chrome)
            except Exception:
                print(log.read_text(encoding="utf-8"), file=sys.stderr)
                raise
            finally:
                process.terminate()
                process.wait(timeout=10)
    print(f"Captured and verified dashboard pages in {args.output}")


if __name__ == "__main__":
    main()
