# Hartmann

Shack-Hartmann wavefront sensor software (LOA), written in Python / PyQt6.

It was made for an Allied Vision Alvium 1800 U-2050m camera with a Thorlabs MLA300-14AR
microlens array (MLA150-7AR also supported, or any custom pitch / distance).
It also runs without a camera: images can be opened from files.

## Features

- **Camera** (`camera.py` + `visu`): acquisition, exposure, gain, trigger, with a
  saturation indicator that turns red when saturated pixels are found. The bit depth
  (8 / 10 / 12 bits) comes from the camera, from the ini file, or is guessed from the image.
- **Wavefront** (`hartmannWavefront.py`):
  - spot centroids (windows or thresholded), slopes against a reference grid
  - reconstruction: modal Zernike (mean gradient over the sub-pupils), modal Cubalchini
    (JOSA 69, 972 (1979), with noise propagation and cross coupling) or zonal (Southwell)
  - Zernike table and bar graph with ±1σ, wavefront rms / PV, Strehl (Maréchal)
  - PSF computed from the measured intensity and phase (FFT), Strehl, FWHM
  - history of rms, PV and of the chosen Zernike coefficients, shot to shot
  - pupil: automatic, or a user circle drawn on the camera image
  - units: λ, nm, µm
- **Tabs**: Alignment, Wavefront, Zernike, History, PSF, Spots.
  The calibration tabs (Grid alignment, Calibration, Focus) are shown with the
  "Calibration mode" button (password). Any tab can be opened in a separate window
  (double click on the tab, right click, or "Open in window"); closing the window puts it back.

## Installation

```
pip install -r requirements.txt
```

- Allied Vision camera: install the Vimba X SDK, then `pip install vmbpy`
  (https://github.com/alliedvision/VmbPy).
- Basler camera: `pip install pypylon`.

`confCamera.ini` is created from `confCamera-SOURCE.ini` at the first start : put the ID of your camera in `camId`.
`Hartmann.desktop.example` is a launcher template for Linux.

## Usage

```
python3 Hartmann.py
```

1. **Calibration mode** (password), Calibration tab: record the hole position, then take the
   reference with the hole removed. The reference is saved in `hartmannRef_<name>.npz`.
2. **Alignment** tab: bring the light through the hole back to the recorded position.
3. Wavefront / Zernike / PSF / History tabs: measurement.

Without a camera, use "Open image" in the wavefront window.

## Files

| file | |
|---|---|
| `Hartmann.py` | main program: camera + wavefront window |
| `hartmannWavefront.py` | Shack-Hartmann analysis and wavefront window |
| `zernike.py` | Noll normalized Zernike polynomials |
| `camera.py` | camera window (from https://github.com/julienGautier77/camera) |
| `alliedCam.py`, `baslerCam.py` | camera drivers |
| `dummyCam.py`, `dummyGaussianCam.py` | simulated cameras for tests |

## Author

Julien Gautier, Laboratoire d'Optique Appliquée. License GPL v3.
