# Protocol header extract

`protocol_compare.py` reads one DICOM header per series and writes a CSV. It does not load pixels, and it does not decide whether a difference caused a false positive. That comparison is done afterward from the CSV. The training and locked-test comparison is in `results.md`.

```bash
python protocol_compare.py \
  --images Internal=/data/internal/images \
  --images External=/data/external/images \
  --subjects patient_cls/splits/train_split_gi_indication.json \
  --out headers.csv
```

`--images` is a folder of `<Subject>/<Accession>/CT/<Scan>/*.dcm`. The name before `=` is used when `InstitutionName` is missing or anonymized. `--subjects` keeps only those ids. It accepts a text file, one id per line, or a split JSON with `labeled` and `controls`. Numeric ids match with or without leading zeros. `--force-label` keeps the name from `--images` when the same archive is scanned twice, once for training and once for test.

`--calls` is an optional CSV with `Subject`, `Accession`, and `group` (`fp`, `tp`, `tn`, `fn`). The printed summary then also splits by that group. The CSV is always written, and the summary tables are always printed.

Use the original scanner DICOMs. Registered slice files have had their geometry rewritten, so slice thickness and contrast timing there are not the acquisition.

## Columns

| Column | What it is |
|---|---|
| `protocol`, `series_description`, `study_description` | Protocol and series names |
| `phase_hint` | Guess from the name: `noncon`, `arterial`, `venous`, `delayed` |
| `delay_s` | Acquisition time minus `ContrastBolusStartTime`, in seconds |
| `contrast_agent`, `contrast_volume_ml`, `contrast_flow_ml_s` | IV contrast |
| `oral_contrast`, `virtual_noncontrast`, `monoenergetic` | `yes` when the name looks like oral contrast, a virtual non-contrast, or a keV series |
| `slice_thickness_mm`, `spacing_mm` | Slice thickness and spacing |
| `pixel_spacing_mm`, `rows`, `columns`, `recon_diameter_mm` | In-plane size |
| `kernel`, `sharp_kernel`, `filter` | Reconstruction kernel. `sharp_kernel` is `yes` for bone, sharp, lung, or edge kernels |
| `kvp`, `exposure_mas`, `tube_current_ma`, `ctdi_vol` | Dose and technique |
| `orientation`, `patient_position`, `gantry_tilt_deg` | Axial versus not, head-first or feet-first, tilt |
| `rescale_slope`, `rescale_intercept` | Conversion to Hounsfield units |
| `image_type`, `body_part`, `scan_options`, `lossy_compression` | Image type, anatomy, scan options, compression |
| `manufacturer`, `model`, `software` | Scanner |

These are the acquisition differences that change the subtraction the model sees. A missing true non-contrast, oral contrast, a virtual non-contrast, or a low-keV series leaves bright bowel or iodine. A sharp kernel, low exposure, or lossy compression adds noise. A thick slice, a slice gap, a non-axial acquisition, or a very small pixel size changes how large a blush looks after the resize to 512. A rescale that is not slope 1 and intercept −1024 means the stored values are not Hounsfield units.

The printed tables group the CSV by institution, and by institution plus call when `--calls` is set. Blank delay means the bolus start time was not in the header.
