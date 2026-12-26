# Project status

## v0.6.0 — Quality inspection decisions

Added PASS, FAIL, and REVIEW_REQUIRED decisions with capture quality stops, classifier margins, and configurable severity limits based on affected area, region length, and region count. Measurements use processed-image pixels.

20 pytest tests passed. Validation capture checks routed all 30 intentionally poor captures to review and accepted all 150 normal captures at the quality gate.

## Next milestone

v0.7.0 adds SQLite persistence, human review, and quality analytics.

## Previous milestones

See [CHANGELOG.md](CHANGELOG.md) for milestone history.
