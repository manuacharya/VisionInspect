# VisionInspect portfolio notes

## Résumé bullets

- Built a CPU-only visual inspection pipeline and reproducible dataset of 1,200 industrial
  images, using grouped train/validation/test splits, pixel masks, and localization annotations.
- Compared three lightweight classifiers and achieved 0.962 macro F1 and 0.929 pixel IoU
  on 150 normal, held-out synthetic captures using an Intel Core i7-3537U.
- Delivered a four-page Streamlit inspection dashboard with SQLite review history and PDF/CSV
  exports, processing 10.08 images per second in a 150-image batch benchmark with persistence.

## Interview questions

1. **How did you prevent train/test leakage?** Assign the base surface to one split before
   rendering all six variants. Check that the sets of base-surface IDs are disjoint.
2. **Why use classical vision on this project?** The simulated plates have relatively consistent
   texture and inspection geometry. Residuals, chroma, and connected components give a fast,
   inspectable baseline on an older CPU.
3. **How do you separate poor capture quality from part quality?** The capture gate checks
   brightness, clipping, and sharpness before defect scoring. A poor or uninformative image goes
   to review without an automated part-quality judgment.
4. **How does the detector handle uneven illumination?** It compares a smoothed grayscale image
   with a local low-frequency baseline and also measures chroma deviation. The interface shows a
   separately normalized CLAHE view to help the operator inspect the image.
5. **How do you evaluate clean segmentation images?** Paired empty masks give per-image IoU and
   Dice of one. A prediction on a clean image introduces false positives. Pixel micro metrics
   pool counts, and clean-image false rejection is reported separately.
6. **How did you select the classifier?** Train logistic regression, random forest, and SVM on
   features from predicted masks and image pixels. Compare validation macro F1, then score the
   selected classifier on the held-out split.
7. **Why report a classifier margin?** The margin measures separation between the winning and
   runner-up model scores. It routes ambiguous cases to manual review and has no calibrated
   probability interpretation.
8. **How does severity determine FAIL?** The decision rules combine predicted region area,
   length, count, and a category-specific crack length limit. The input shape is resized, so
   the measurements use processed-image pixels.
9. **How can you reconcile human review and quality KPIs?** Store the initial automated decision
   and append review actions. Use the latest review to compute final rates and the initial
   decision to compute first-pass yield, with all selected inspections as the denominator.
10. **How would you move from synthetic results to factory validation?** Collect representative
    production images with reviewed labels, group captures by physical part and lot, evaluate
    operating conditions and drift, and calibrate limits for the actual parts and cameras.
