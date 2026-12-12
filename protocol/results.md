# Train and test acquisition

The training set and the locked test set were scanned at the same institution. The headers do not show an acquisition difference large enough to explain a change in false positives.

Headers came from the original scanner series, not the registered slices. Registered files rewrite slice thickness, so they were not used. For each exam the comparison kept the thinnest axial series whose series description reads as non-contrast, arterial, venous, or delayed. That is 728 training subjects (790 exams, 1776 series) and 75 test subjects (78 exams, 189 series). Fourteen training ids and one test id were not in the image folder.

| | Train | Test |
|---|---|---|
| Median slice thickness | 1.0 mm | 1.0 mm |
| Slices ≤ 1.25 mm | 70% | 66% |
| Slices 1.5–2.5 mm | 21% | 27% |
| Slices ≥ 5 mm | 5% | 3% |
| Arterial delay, when the bolus time is present | 31 s | 31 s |
| keV or virtual monoenergetic series | 7.2% | 7.4% |
| Sharp kernel | none | none |
| Median pixel spacing | 0.86 mm | 0.85 mm |
| Siemens / GE | 68% / 25% | 72% / 22% |
| Rescale is not −1024 | 6.4% | 5.3% |
| Feet-first | 62% | 71% |
| 120 kVp / 100 kVp | 45% / 34% | 37% / 42% |

The test set is slightly more often 100 kVp, slightly more often 1.5–2.5 mm, and slightly more often feet-first. Arterial timing matches. Venous timing cannot be compared: most series have no `ContrastBolusStartTime`, and the test venous delay is known for only 4 series. Oral contrast and bone kernels do not show up in these descriptions.

A median taken over every series, including scouts and thick reformats, is not the acquisition the model sees. Those medians were about 3 mm in training and 2.5 mm in test, and they were not used above.
