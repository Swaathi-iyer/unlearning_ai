# unlearning_ai

Delete or Suppress? A Layer-wise Audit of Site- and Patient-Level Unlearning in Medical Image Segmentation.

## Layout
configs/    one YAML per dataset and per method
data/       dataset class + split CSVs (no images in git)
requests/   forget requests per dataset
models/     shared U-Net and loss
train.py    trains originals and oracles
unlearn/    common.py (set_trainable, freeze_bn) + one file per method
audit/      probes.py, cka.py (Member A); mia.py, relearn.py (Member B)
protocol/   registered protocol, frozen at week 7 (tag protocol-v1)
notebooks/  thin Kaggle notebooks that only clone this repo and call scripts

## Datasets

### Multi-site prostate MRI (prepared by Member B)
Source: SAML / FedDG page (https://liuquande.github.io/SAML/), file Processed_data_nii.
Kaggle Dataset: prostate-6site (private). Contains prostate-6site.zip (slices), prostate_split.csv,
prostate_slice_stats.csv, prostate_volume_log.csv, prostate_meta.json, and the raw zip.

Site mapping: A = RUNMC, B = BMC (NCI-ISBI 2013), C = HCRUDB (I2CVB), D = UCL, E = BIDMC, F = HK (PROMISE12).
Raw file naming: CaseXX.nii.gz (image), CaseXX_Segmentation.nii.gz (mask).
Preprocessing: axial slices (axis 2), per-volume 1-99 percentile clip to [0,1], resized 384 -> 256
(bilinear image, nearest mask), mask = label > 0 (NCI-ISBI zones 1 and 2 merged). Prostate slices only.

| Site | Cases | Slices total | Kept | Dropped (empty) |
|------|-------|--------------|------|-----------------|
| A    | 30    | 578          | 421  | 157             |
| B    | 30    | 966          | 384  | 582             |
| C    | 19    | 1216         | 468  | 748             |
| D    | 13    | 318          | 175  | 143             |
| E    | 12    | 521          | 261  | 260             |
| F    | 12    | 288          | 158  | 130             |

Split: by patient within each site, 70/10/20, seed 0, at least 2 test patients per site
(E and F have exactly 2). Mean train foreground fraction: 0.0371.
A_Case18 (RUNMC): mask uses label 2 only; checked visually, covers the whole gland; kept.

Citation: cite FedDG (Liu et al., CVPR 2021) and acknowledge the NCI-ISBI 2013, I2CVB and PROMISE12 organisers.

### PolypGen (prepared by Member A)
(to be filled in by Member A)
