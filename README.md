# Virtual Diagnostics

Neural-network virtual diagnostics that predict electron-beam longitudinal properties (current profile and longitudinal phase space) from radiation spectra or accelerator scalars, with calibrated uncertainty. Studies at LCLS, LCLS-II and FACET-II (SLAC).

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.1038%2Fs41598--021--82473--0-blue.svg)](https://doi.org/10.1038/s41598-021-82473-0)

## Overview

A virtual diagnostic (VD) is a model trained to infer a quantity that is hard or destructive to measure, such as a transverse-deflecting-cavity (XTCAV) image of the beam, from signals that are cheap and non-invasive. Here the input is either

- **scalars**: accelerator settings and readbacks (linac phases and amplitudes, bunch-compressor peak currents), or
- **spectrum**: the beam's radiation spectrum (coherent transition/diffraction radiation, about 0-60 THz), which carries information on the longitudinal profile.

The target is the 1D current profile or the full 2D longitudinal phase space (LPS) image. On the LCLS data the spectral VD tracks the measured current profile much more closely than the scalar VD, and it generalises better to unusual shots.

Each prediction comes with an uncertainty estimate, so the VD can flag shots it should not be trusted on. Three model types are compared:

| Model | How uncertainty is obtained |
|---|---|
| Fully connected NN (Keras 200-100-50, ReLU) and scikit-learn MLP baseline (20-10, tanh) | none (point prediction) |
| Bayesian NN approximation with **Monte-Carlo dropout** | spread over repeated stochastic forward passes |
| **Deep ensemble** of independently trained NNs | spread across ensemble members, with calibration checks |

The work covers:

- **LCLS** (measured data, HXR machine development shift, May 2018): current profile and LPS from scalars versus from spectra, MC dropout, ensembles, calibration and bad-shot vetoing.
- **LCLS-II** (elegant simulations): current profile and bunching factor of beams with **microbunching instability (MBI)**, predicted from the spectrum.
- **FACET-II** (Lucretia simulations, two-bunch configuration): current profile from scalars or spectra, and a single "spectral intensity" band as a simple peak-current monitor.

<p align="center">
  <img src="Images/combined_pred_std_including_spec.png" width="85%" alt="LCLS current profiles: measured vs. scalar and spectral VD predictions with uncertainty bands"><br>
  <em>LCLS: measured current (blue) vs. scalar VD (red, with ensemble uncertainty) and spectral VD (green) for four shots, their spectra, and the test-set error across bunch lengths.</em>
</p>

<p align="center">
  <img src="Images/2DLPS_comb.png" width="60%" alt="LCLS longitudinal phase space: scalar VD, spectral VD and measured XTCAV images"><br>
  <em>LCLS longitudinal phase space predicted from scalars (left) and from the spectrum (middle), compared with the measured XTCAV image (right).</em>
</p>

## Repository layout

```
vd/                     Python package (import as `vd`)
  vd_class.py           VD class: scaling, train/test split, Keras NN / MC dropout / MLP, save & load
  spec_utils.py         plotting and analysis helpers (uncertain-shot search, LPS plots, ...)
notebooks/              analysis notebooks (table below)
power_reconstruction/   side study: X-ray FEL power/phase reconstruction (script + notebook)
Images/                 figures produced by the notebooks
tests/smoke_test.py     synthetic-data test of the VD package
```

| Notebook | What it does |
|---|---|
| [`lcls_current_scalars_vs_spectrum`](notebooks/lcls_current_scalars_vs_spectrum.ipynb) | LCLS: loads the raw `.mat` data, builds the binned spectrum, compares scalar vs. spectral input and sklearn MLP vs. Keras NN, vetoes bad shots, trains on scalars and spectrum together, and makes the paper figures. Also writes the `.npy` files the other LCLS notebooks load. |
| [`lcls_current_mc_dropout`](notebooks/lcls_current_mc_dropout.ipynb) | LCLS: deterministic NN vs. MC-dropout BNN for both inputs; most-uncertain shots; uncertainty in random regions of feature space. |
| [`lcls_current_ensemble`](notebooks/lcls_current_ensemble.ipynb) | LCLS: deep-ensemble VDs (scalars, spectrum, both), bad-shot veto, model calibration, paper figures, input-feature (frequency) importance from first-layer weights. |
| [`lcls_current_ensemble_cdr_scaled`](notebooks/lcls_current_ensemble_cdr_scaled.ipynb) | As above, with the spectrum rescaled by a simulated radiator response (CDR) to mimic a realistic spectrometer. |
| [`lcls_lps_image`](notebooks/lcls_lps_image.ipynb) | LCLS: predicts the full 100x100 LPS (XTCAV) image from scalars or spectrum; SSIM comparison; LPS paper figures. |
| [`lcls_measured_spectrometer_nn`](notebooks/lcls_measured_spectrometer_nn.ipynb) | Short Kramers-Kronig (Lorentz model) demo, then NN / MC dropout on an LCLS dataset of measured current, measured spectrometer signal and simulations. |
| [`lcls_measured_spectrometer_gp`](notebooks/lcls_measured_spectrometer_gp.ipynb) | Same dataset with a Gaussian-process regressor alongside NN / MC dropout. |
| [`lcls2_mbi`](notebooks/lcls2_mbi.ipynb) | LCLS-II MBI: turns elegant particle output into current profiles, LPS histograms and spectra; spectral VD and MC dropout; bunching-factor accuracy; paper figures. |
| [`lcls2_mbi_ensemble`](notebooks/lcls2_mbi_ensemble.ipynb) | LCLS-II MBI with a 20-member deep ensemble: calibration, uncertainty vs. error, paper figure, feature importance. |
| [`facet2_current_mc_dropout`](notebooks/facet2_current_mc_dropout.ipynb) | FACET-II two-bunch simulations: scalar vs. spectral VD, NN vs. MC dropout, most-uncertain shots. |
| [`facet2_spectral_intensity`](notebooks/facet2_spectral_intensity.ipynb) | FACET-II: correlates IP and XTCAV currents with the spectrum, scans for the best frequency band for a spectral-intensity peak-current monitor, and makes figures for the FACET-II VD paper. |
| [`power_reconstruction/power_recon`](power_reconstruction/power_recon.ipynb) | Applies the VD class to reconstructing X-ray FEL power/phase from low-resolution temporal power plus spectrum. `recon_2020.py` / `recon_utils.py` contain the original CNN reconstruction script, written by D. Ratner (SLAC). |

## Data

**The datasets are not included.** They come from LCLS machine-development shifts and from accelerator simulations. The notebooks show the analysis and its saved outputs; you need the data to re-run them.

Datasets are read from `$VD_DATA_DIR`, or from `./data` at the repository root if that variable is not set. Intermediate results and models are written relative to the notebook directory (`Results/`, `Models/`, or `$VD_RESULTS_DIR`). The layout and array shapes the notebooks expect:

| Path under the data directory | Contents (shape) |
|---|---|
| `LCLS/LCLS_HXR_05_16_2018_MD/pvdata_filtered.mat` | `data`: accelerator scalars, (4046, 28); five scanned columns are used |
| `LCLS/LCLS_HXR_05_16_2018_MD/I_profiles_filtered_ROI.mat` | `corrente_centro`: current profiles, (4046, 150) |
| `LCLS/LCLS_HXR_05_16_2018_MD/tprofile.mat` | `tprofile`: time axis [fs], 150 points |
| `LCLS/LCLS_HXR_05_16_2018_MD/tcav_img_ROI.mat` | `tcav_img_ROI`: XTCAV LPS images, (100, 100, 4046) |
| `LCLS/LCLS_HXR_05_16_2018_MD/*.npy` | derived arrays: `Iz` (4046, 150), `scandata` (4046, 5), `spectrum_60_binned` (4046, 197), `f_60_binned` (197,), `tz`, `lpsdata` |
| `LCLS/Alan_sim_scale.npy` | simulated radiator response used for rescaling, (197,) |
| `LCLS/dataAndSimForAdi.mat` | measured and simulated current/spectrometer data (measured-spectrometer notebooks) |
| `LCLS2/*.mat` | elegant particle distributions (`ps`: time, momentum), one file per simulation |
| `LCLS2/{Iz,tz,spectrum_60_binned,f_60_binned}.npy` | derived current profiles (about 3000 shots) and spectra, 100 frequency bins |
| `Facet/scandata2bunch_filtered.mat`, `Facet/currprofile_filtered_2.mat` | scalars (7776, 9) and current profiles (7776, 270) |
| `Facet/twobunch_2019_2_27_{ipcurrent,ipdz,xtcavcurrent,xtcavdz}.mat` | IP current (3125, 1600) and XTCAV current (3125, 539), with pixel sizes |
| `power_recon/{X,Y}.npy` | features (80000, 318) and targets (80000, 200) |

A public, self-contained example of the LCLS spectral VD is in the companion repository **[adkoo/SpectralVD](https://github.com/adkoo/SpectralVD)**.

## Installation

Requires Python 3.10+ and TensorFlow 2.x. Keras 2 (`tf.keras`) and Keras 3 both work.

```bash
git clone https://github.com/adkoo/Virtual-Diagnostics.git
cd Virtual-Diagnostics
python -m venv .venv && source .venv/bin/activate
pip install -e ".[notebooks]"        # or: pip install -r requirements.txt && pip install -e .
python tests/smoke_test.py           # trains each model type for 2 epochs on synthetic data
```

The code was written in 2018-2021 for TF 1.15 and standalone Keras. It has been ported to `tensorflow.keras` with the same architectures and training procedure. The ported package has been tested on synthetic data. The notebooks keep the outputs of their original runs and have not been re-run after the port, because they need the private data.

## Usage

```python
import numpy as np
from vd.vd_class import VD

X = np.random.rand(1000, 197)   # e.g. binned spectra, one row per shot
y = np.random.rand(1000, 150)   # e.g. current profiles

vd = VD(X, y)                   # min-max scales X, normalises y, 80/20 train/test split

# deterministic NN
y_pred, y_pred_train = vd.vd_trainer(batch_size=64, epochs=500)

# Bayesian approximation with MC dropout
mc_mean, mc_std, mc_samples = vd.vd_trainer(batch_size=64, epochs=500, mc=True, p=0.2)

# deep ensemble
ens = np.array([vd.vd_trainer(batch_size=64, epochs=500)[0] for _ in range(10)])
ens_mean, ens_std = ens.mean(axis=0), ens.std(axis=0)

vd.save_model("spectral_vd")    # -> Models/spectral_vd.keras
model = VD.load_model("Models/spectral_vd")
```

## Citation

If you use this code, please cite:

```bibtex
@article{Hanuka2021SpectralVD,
  title   = {Accurate and confident prediction of electron beam longitudinal properties using spectral virtual diagnostics},
  author  = {Hanuka, A. and Emma, C. and Maxwell, T. and Fisher, A. S. and Jacobson, B. and Hogan, M. J. and Huang, Z.},
  journal = {Scientific Reports},
  volume  = {11},
  number  = {1},
  pages   = {2945},
  year    = {2021},
  doi     = {10.1038/s41598-021-82473-0}
}
```

The FACET-II spectral-intensity study is related to:

```bibtex
@article{Emma2021FACETII,
  title   = {Virtual Diagnostic Suite for Electron Beam Prediction and Control at FACET-II},
  author  = {Emma, Claudio and Edelen, Auralee and Hanuka, Adi and O'Shea, Brendan and Scheinker, Alexander},
  journal = {Information},
  volume  = {12},
  number  = {2},
  pages   = {61},
  year    = {2021},
  doi     = {10.3390/info12020061}
}
```

## Acknowledgments

The X-ray power reconstruction code in `power_reconstruction/` (`recon_2020.py`, `recon_utils.py`) was originally written by D. Ratner (SLAC) and is included here with credit.

## License

[Apache License 2.0](LICENSE).
