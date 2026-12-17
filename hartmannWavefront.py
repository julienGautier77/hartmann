# -*- coding: utf-8 -*-
"""
Shack-Hartmann wavefront sensor : wavefront measured from the spot image of
a micro-lens array (MLA) placed in front of the camera.

Measurement :
1. spot detection (local maxima of the binned image), centroid of each spot
   in a window (a fraction of the window max is subtracted)
2. each spot is attached to its micro-lens (i, j) :
   - 'windows'  : window pitch x pitch centered on the reference spot
                  (the spot must stay in its sub-pupil)
   - 'tracking' : walk from the pupil center, the position of the next spot
                  predicted from the local spacing of its neighbours
                  (large aberrations, spots outside their sub-pupil)
3. slopes  sx = dW/dx = (x - xref) * pixel / distance  (distance : MLA - sensor,
   ~ focal length of the lenslets)
4. wavefront :
   - zonal  : least squares integration of the slopes on the lenslet grid (Southwell)
   - modal  : Zernike (Noll, rms normalised) fitted on the mean gradient of each
              polynomial over the square sub-pupils. Unit disk = pupil
              (from the illuminated lenslets) or a fixed radius
   - Cubalchini : modal, least squares fit of the Zernike derivatives taken at the
              lenslet centers (R. Cubalchini, JOSA 69, 972 (1979)) :
              a = (D^T D)^-1 D^T s, noise propagation cov(a) = sigma_s^2 (D^T D)^-1
              (sigma_s from the fit residual) and cross coupling of the not
              estimated modes (D^+ D_high) : keep the number of modes small

Reference : image of a reference wave taken with the same sensor (plane wave, or
spherical wave from a single mode fiber at a distance L : the known slopes
(x - xc) / L are added back). Without reference the ideal lenslet grid (nominal
pitch, offset and rotation fitted on the image) is used : the tilts are lost and
the defocus accuracy depends on the pitch / pixel size ratio.

Axes : x = axis 0, y = axis 1 of the image, as displayed by visu (after the visu
rotation). Wavefront W = optical path difference (m), Zernike coefficients in m rms.

@author: juliengautier
"""

from PyQt6 import QtCore
from PyQt6.QtWidgets import QApplication, QWidget, QFileDialog, QCheckBox
from PyQt6.QtWidgets import QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox
from PyQt6.QtWidgets import QPushButton, QDoubleSpinBox, QSpinBox, QAbstractSpinBox
from PyQt6.QtWidgets import QLabel, QComboBox, QTabWidget, QSplitter, QTableWidget, QTableWidgetItem
from PyQt6.QtWidgets import QAbstractItemView, QHeaderView, QPlainTextEdit, QListWidget, QListWidgetItem
from PyQt6.QtWidgets import QMenu, QInputDialog, QLineEdit, QMessageBox, QScrollArea, QFrame
from PyQt6.QtGui import QIcon, QFont, QColor
from collections import deque
import sys
import time
import pathlib
import os
import qdarkstyle
import numpy as np
import pyqtgraph as pg
from scipy import ndimage, sparse
from scipy.sparse.linalg import lsqr
from scipy.spatial import cKDTree
from scipy.interpolate import griddata
from zernike import zernike, zernikeName

# pitch (um), distance lenslets - sensor (mm) : focal length, to calibrate with a spherical wave
MLA_PRESETS = {'MLA300-14AR': (300., 14.6),
               'MLA150-7AR': (150., 5.2)}
GL_T, GL_W = np.polynomial.legendre.leggauss(4)  # mean of the gradient over a sub-pupil
UNITS = {'nm': 1e-9, 'µm': 1e-6, 'λ (wave)': None}
PLOT_UNITS = {'λ (wave)': None, 'nm': 1e-9}  # Zernike and rms history plots
UNIT_ALIASES = {'wave': 'λ (wave)', 'um': 'µm'}
# tabs : user tabs (in this order) and calibration tabs shown only with the password
USER_TABS = ['Alignment', 'Wavefront', 'Zernike', 'History', 'PSF', 'Spots']
EXPERT_TABS = ['Grid alignment', 'Calibration', 'Focus']
EXPERT_PASSWORD = 'LOA'
HELP_DEFAULT = 'Move the mouse over a parameter to see its description.'
HELP = {
    'Method': 'METHOD : how each spot is attached to its lenslet.\n'
              '• windows : centroid in a fixed window (pitch x pitch) centred on the reference spot. '
              'Fast and robust, but each spot must stay in its own window : displacement < pitch/2 '
              '(62 px, slope < 10 mrad with the MLA300-14AR).\n'
              '• tracking : spots detected anywhere and followed lenslet by lenslet from the pupil centre. '
              'For large aberrations, when spots leave their window.',
    'Centroid threshold': 'CENTROID THRESHOLD (0 - 0.95) : in each window the background (median) is subtracted, '
                          'then the pixels below threshold x spot peak (and below 3 x noise) are ignored before '
                          'the centre of mass.\nHigher : less influence of background and stray light, but fewer '
                          'pixels. 0.1 - 0.3 is typical ; raise it if the background is high.',
    'Detection level': 'DETECTION LEVEL (0.01 - 0.95) : used to find the spots when the reference is taken and in '
                       'tracking mode : a spot is a local maximum higher than level x brightest spot.\n'
                       'Lower it if weak spots at the edge of the beam are missed ; raise it if noise or stray '
                       'light gives false spots.',
    'Pupil level': 'PUPIL LEVEL (0 - 0.95) : lenslets used for the wavefront : spot peak above level x brightest '
                   'spot (and above 8 x noise). It defines the pupil.\nThe weak spots at the edge of the beam give '
                   'noisy slopes : raise it to shrink the pupil, lower it to use more of the beam.',
    'Pupil': 'PUPIL :\n'
             '• auto : the pupil is the set of illuminated lenslets (pupil level), Zernike centred on '
             'their mean position.\n'
             '• user circle : a circle with a cross (cyan) appears on the camera image and in the Spots tab. '
             'Move it / change its radius with the mouse : only the lenslets inside are used, and the '
             'Zernike are defined on this circle (centre and radius ; Zernike radius and pupil level '
             'ignored). Reset : circle on the current illuminated pupil.',
    'Nb of Zernike': 'NB OF ZERNIKE : Zernike modes fitted (Noll index 2 to N, piston excluded). 15 = up to the '
                     'spherical aberration and 4th order.\nToo many modes amplifies the noise ; too few '
                     'and the higher modes leak into the lower ones (see the Cubalchini cross coupling).',
    'Zernike radius': 'ZERNIKE RADIUS : radius of the unit disk of the Zernike polynomials.\n'
                      '• auto : disk with the same area as the illuminated lenslets (follows the beam).\n'
                      '• fixed value (mm) : same normalisation for all measurements, e.g. the aperture of the '
                      'tested optics. The coefficients depend on this radius (defocus ∝ R²).',
    'Average': 'AVERAGE : number of camera images averaged before each analysis (and for the reference). '
               'Reduces the noise as 1/√N.',
    'Unit': 'UNIT : unit of the wavefront map and of the information text (nm, µm or λ = wavelength). '
            'The Zernike and RMS history tabs have their own unit menu.',
    'RemTilt': 'REMOVE TILT : tilt X and Y (Z2, Z3) removed from the wavefront map and from the rms. '
               'The tilt is still measured (information text, alignment).',
    'RemDefocus': 'REMOVE DEFOCUS : defocus (Z4) removed from the map and from the rms '
                  '(e.g. when the source distance is not controlled).'}
H_POINT = 1e-5  # half side (normalised) for the point derivatives (Cubalchini)
NB_COUPLING = 10  # not estimated modes used for the cross coupling


# ---------------------------------------------------------------- spots

def binImage(img, b):
    nx, ny = img.shape[0] // b * b, img.shape[1] // b * b
    return img[:nx, :ny].reshape(nx // b, b, ny // b, b).mean((1, 3))


def pixelNoise(img):
    '''
    std of the pixel noise, from the differences of neighbour pixels : insensitive
    to the smooth background and to the spots
    '''
    rows = np.asarray(img[::max(1, img.shape[0] // 400)], dtype=np.float32)
    dif = np.diff(rows, axis=1)
    sig = 1.4826 * np.median(np.abs(dif)) / np.sqrt(2)
    if sig == 0:  # quantized dark image (8 bits)
        sig = dif.std() / np.sqrt(2)
    return float(sig)


def centroids(img, centers, hw, thr, sig=0.):
    '''
    center of mass in square windows +-hw (pixels, scalar or one per center)
    around centers (n x 2). Background = median of the window, the pixels below
    max(thr * peak, 3 sig) above the background are ignored (sig : pixel noise)
    returns positions (n x 2, nan without signal) and peak height above background
    '''
    n = len(centers)
    pos = np.full((n, 2), np.nan)
    peak = np.zeros(n)
    hws = np.maximum(np.round(np.broadcast_to(hw, (n,))).astype(int), 1)
    for k, (cx, cy) in enumerate(centers):
        if not (np.isfinite(cx) and np.isfinite(cy)):
            continue
        hw = hws[k]
        i0, j0 = max(int(round(cx)) - hw, 0), max(int(round(cy)) - hw, 0)
        i1, j1 = min(int(round(cx)) + hw + 1, img.shape[0]), min(int(round(cy)) + hw + 1, img.shape[1])
        if i1 - i0 < 2 or j1 - j0 < 2:
            continue
        win = img[i0:i1, j0:j1]
        base, mx = np.median(win), win.max()
        w = np.clip(win - base - max(thr * (mx - base), 3 * sig), 0, None)
        s = w.sum()
        if s <= 0:
            continue
        pos[k, 0] = w.sum(1) @ np.arange(i0, i1) / s
        pos[k, 1] = w.sum(0) @ np.arange(j0, j1) / s
        peak[k] = mx - base
    return pos, peak


def spotStats(img, pos, hw):
    '''
    focus indicator : for each spot (positions n x 2) in a window +-hw,
    FWHM = diameter of the disk of same area as the pixels above half maximum
    (above the window min), and peak = max pixel value (saturation)
    '''
    hw = max(int(round(hw)), 1)
    fwhm = np.full(len(pos), np.nan)
    peak = np.zeros(len(pos))
    for k, (cx, cy) in enumerate(pos):
        i0, j0 = max(int(round(cx)) - hw, 0), max(int(round(cy)) - hw, 0)
        win = img[i0:int(round(cx)) + hw + 1, j0:int(round(cy)) + hw + 1]
        if win.size < 4:
            continue
        mn, mx = win.min(), win.max()
        peak[k] = mx
        if mx > mn:
            fwhm[k] = 2 * np.sqrt(np.count_nonzero(win - mn >= 0.5 * (mx - mn)) / np.pi)
    return fwhm, peak


def detectSpots(img, pitchPx, level, thr):
    '''
    all the spots of the image : local maxima (binned smoothed image) above
    level * max, centroid refined twice at full resolution in a window of half
    the distance to the nearest spot (at most pitch / 2) : the window does not
    catch the neighbours when the spots get closer (aberrated wavefront)
    returns positions (n x 2 pixels) and peak heights
    '''
    b = max(1, int(pitchPx // 8))
    d = binImage(img, b)
    # local background (ambient light, beam profile) : smoothed minimum over ~1.5 pitch
    m = max(3, int(round(1.5 * pitchPx / b)))
    d = ndimage.gaussian_filter(d - ndimage.uniform_filter(ndimage.minimum_filter(d, size=m), m), 1.0)
    # pixel noise from the differences of neighbour pixels (insensitive to the smooth
    # background and to the spots), then noise after binning b x b and smoothing (x 0.28)
    sigPix = pixelNoise(img)
    noise = 0.28 * sigPix / b
    base = np.median(d)
    size = max(3, int(round(0.6 * pitchPx / b)))
    cut = max(base + level * (d.max() - base), base + 8 * noise)
    peaks = (d == ndimage.maximum_filter(d, size=size)) & (d > cut)
    ij = np.argwhere(peaks)
    P, I = ij * b + (b - 1) / 2, d[peaks]
    for it in range(3):
        # two maxima on the same spot : keep the brightest
        keep = np.ones(len(P), bool)
        if len(P) > 1:
            for a, c in cKDTree(P).query_pairs(0.3 * pitchPx):
                keep[c if I[a] >= I[c] else a] = False
        P, I = P[keep], I[keep]
        if it == 2 or len(P) < 2:
            break
        dnn = cKDTree(P).query(P, k=2)[0][:, 1]
        P, I = centroids(img, P, np.minimum(dnn / 2, pitchPx / 2), thr, sigPix)
        ok = np.isfinite(P[:, 0])
        P, I = P[ok], I[ok]
    return P, I


def gridAngle(P, pitchPx):
    '''rotation (rad, -45..45°) of the spot grid relative to the image axes'''
    d, i = cKDTree(P).query(P, k=min(5, len(P)))
    v = P[i[:, 1:]] - P[:, None, :]
    L = d[:, 1:]
    ok = (L > 0.7 * pitchPx) & (L < 1.3 * pitchPx)
    if not ok.any():
        return 0.
    a = np.arctan2(v[..., 1], v[..., 0])[ok]
    return float(np.angle(np.mean(np.exp(4j * a))) / 4)


def indexSpots(P, pitchPx, theta, seed, seedIndex=(0, 0), tol=0.35):
    '''
    integer index (i, j) of each spot : walk from the spot `seed`, the next spot
    in each direction is predicted with the local spacing (measured between the
    already indexed neighbours) : works with defocused or aberrated grids
    returns g (n x 2 int) and ok (bool, spot indexed)
    '''
    n = len(P)
    g = np.zeros((n, 2), int)
    ok = np.zeros(n, bool)
    tree = cKDTree(P)
    c, s = np.cos(theta), np.sin(theta)
    steps = np.zeros((n, 2, 2))  # local step vectors of index axes 0 and 1
    steps[seed] = pitchPx * np.array([[c, s], [-s, c]])
    ok[seed] = True
    g[seed] = seedIndex
    taken = {tuple(g[seed])}
    queue = deque([seed])
    while queue:
        k = queue.popleft()
        for axis in (0, 1):
            for sign in (1, -1):
                step = sign * steps[k, axis]
                d, m = tree.query(P[k] + step, distance_upper_bound=tol * np.linalg.norm(step))
                if not np.isfinite(d) or ok[m]:
                    continue
                gi = g[k].copy()
                gi[axis] += sign
                if tuple(gi) in taken:
                    continue
                ok[m] = True
                g[m] = gi
                taken.add(tuple(gi))
                steps[m] = steps[k]
                steps[m, axis] = sign * (P[m] - P[k])
                queue.append(m)
    return g, ok


def idealGrid(g, P, pitchPx):
    '''
    nominal grid P0 + pitch * R(theta) g fitted on the spots (offset and
    rotation only : the scale, i.e. the defocus, is not fitted)
    '''
    A = g - g.mean(0)
    B = P - P.mean(0)
    theta = np.arctan2(np.sum(A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]), np.sum(A * B))
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    P0 = P.mean(0) - pitchPx * R @ g.mean(0)
    return P0 + pitchPx * g @ R.T, theta


def lightCentroid(img, pitchPx, level=0.5):
    '''
    light through the hole : flux map (mean over one pitch : the spot grid
    disappears), largest region above level x max, centroid of the flux in this
    region and radius of the disk of same area (pixels). None if no light
    '''
    p = max(3, int(round(pitchPx)))
    b = max(1, int(round(pitchPx / 25)))
    M = binImage(ndimage.uniform_filter(np.asarray(img, dtype=np.float32), p), b)
    M -= np.median(M)
    mx = M.max()
    if mx <= 0:
        return None
    lab, n = ndimage.label(M > level * mx)
    if n == 0:
        return None
    sizes = ndimage.sum(np.ones_like(M), lab, range(1, n + 1))
    mask = lab == np.argmax(sizes) + 1
    cx, cy = ndimage.center_of_mass(np.where(mask, M, 0))
    s = (b - 1) / 2
    return dict(center=(float(cx * b + s), float(cy * b + s)), radius=float(np.sqrt(mask.sum() / np.pi) * b),
                shape=img.shape)


def gridFit(g, P):
    '''
    affine grid fitted on the measured spots : P = c + A (i, j)
    A[:, 0] : step between rows of index i (along x), A[:, 1] : step along y
    colTilt : tilt of the spot columns from the vertical (rad), > 0 : the top leans
              to +x (right on the display, y up)
    rowTilt : tilt of the spot rows from the horizontal (rad), > 0 : the right side is higher
    dx      : x offset of each spot from its column without tilt (pixels), to plot versus y
    '''
    G = np.c_[np.ones(len(g)), g]
    coef, *_ = np.linalg.lstsq(G, P, rcond=None)
    c, A = coef[0], coef[1:].T
    resid = P - G @ coef
    return dict(c=c, A=A, colTilt=float(np.arctan2(A[0, 1], A[1, 1])),
                rowTilt=float(np.arctan2(A[1, 0], A[0, 0])),
                pitch=(float(np.hypot(*A[:, 0])), float(np.hypot(*A[:, 1]))),
                rms=float(np.sqrt(np.mean(np.sum(resid**2, 1)))),
                y=P[:, 1], dx=P[:, 0] - c[0] - A[0, 0] * g[:, 0],
                x=P[:, 0], dy=P[:, 1] - c[1] - A[1, 1] * g[:, 1])


def makeReference(img, prm, ideal=False):
    '''
    reference lenslet grid from an image : indexed spots
    ideal = True : positions replaced by the ideal grid (no reference wave)
    '''
    pitchPx = prm['pitch'] / prm['pixel']
    P, I = detectSpots(img, pitchPx, prm['level'], prm['thr'])
    if len(P) < 4:
        raise ValueError('only %d spots detected' % len(P))
    c = (P * I[:, None]).sum(0) / I.sum()
    seed = int(np.argmin(((P - c)**2).sum(1)))
    theta = gridAngle(P, pitchPx)
    g, ok = indexSpots(P, pitchPx, theta, seed)
    g, P, I = g[ok], P[ok], I[ok]
    if ideal:
        P, theta = idealGrid(g, P, pitchPx)
    return dict(g=g, P=P, I=I, theta=theta, shape=img.shape, pitch=prm['pitch'],
                pixel=prm['pixel'], ideal=ideal, date=time.strftime('%Y-%m-%d %H:%M:%S'))


def makeRelative(img, ref, prm):
    '''
    relative reference : the absolute reference ref (calibration, untouched) plus the
    spot positions measured on img (Prel). The next measurements are then the
    wavefront difference with img (the reference sphere cancels : curvature 0)
    '''
    if ref is None:
        ref = makeReference(img, prm, ideal=True)
    ref = dict(ref)
    ref.pop('Prel', None)
    res = analyse(img, ref, dict(prm, pupil=0, userPupil=None, curvature=0))  # every lit lenslet
    index = {tuple(gi): k for k, gi in enumerate(ref['g'])}
    Prel = np.full(np.shape(ref['P']), np.nan)
    for gi, pi in zip(res['g'], res['pos']):
        Prel[index[tuple(gi)]] = pi
    ref.update(Prel=Prel, relDate=time.strftime('%Y-%m-%d %H:%M:%S'), relLenslets=len(res['g']))
    return ref


# ---------------------------------------------------------------- reconstruction

def zernikeXY(j, x, y):
    return zernike(j, np.hypot(x, y), np.arctan2(y, x))


def zernikeSlopes(js, u, v, h):
    '''
    mean gradient of each Zernike over the square sub-pupils of center (u, v)
    and half side h (normalised units) : exact average of the gradient, i.e.
    what the centroid measures
    '''
    Dx = np.zeros((len(u), len(js)))
    Dy = np.zeros((len(u), len(js)))
    for k, j in enumerate(js):
        for t, w in zip(GL_T, GL_W):
            Dx[:, k] += w / 2 * (zernikeXY(j, u + h, v + t * h) - zernikeXY(j, u - h, v + t * h))
            Dy[:, k] += w / 2 * (zernikeXY(j, u + t * h, v + h) - zernikeXY(j, u + t * h, v - h))
    return Dx / (2 * h), Dy / (2 * h)


def modalFit(D, s, js, nbZer, remove):
    '''
    least squares fit of the slopes s on the derivative matrix D (columns : Zernike js)
    a = (D^T D)^-1 D^T s. Noise propagation (Cubalchini 1979) : the slope noise
    sigma_s is estimated from the residual, cov(a) = sigma_s^2 (D^T D)^-1
    '''
    a, *_ = np.linalg.lstsq(D, s, rcond=None)
    coeffs = np.zeros(nbZer + 1)  # index = Noll j, coeffs[0] unused, piston = 0
    coeffs[js] = a
    resid = s - D @ a
    dof = max(1, len(s) - len(js))
    sigS = np.sqrt(np.sum(resid**2) / dof)
    noise = np.zeros(nbZer + 1)  # error on each coefficient for a slope noise of 1 rad
    noise[js] = np.sqrt(np.clip(np.diag(np.linalg.pinv(D.T @ D)), 0, None))
    cAb = np.array([coeffs[j] for j in js if j not in remove])
    return dict(coeffs=coeffs, residual=sigS, noise=noise, sigma=noise * sigS,
                rms=float(np.sqrt(np.sum(cAb**2))))


def zonal(g, X, sx, sy):
    '''
    least squares integration of the slopes (Southwell) : for each pair of
    neighbouring lenslets W2 - W1 = (X2 - X1) . (s1 + s2) / 2, mean W = 0
    '''
    n = len(g)
    where = {tuple(gi): k for k, gi in enumerate(g)}
    rows, cols, vals, b = [], [], [], []
    e = 0
    for k, gi in enumerate(g):
        for di, dj in ((1, 0), (0, 1)):
            m = where.get((gi[0] + di, gi[1] + dj))
            if m is None:
                continue
            rows += [e, e]
            cols += [m, k]
            vals += [1., -1.]
            b.append((X[m, 0] - X[k, 0]) * (sx[k] + sx[m]) / 2 + (X[m, 1] - X[k, 1]) * (sy[k] + sy[m]) / 2)
            e += 1
    rows += [e] * n
    cols += list(range(n))
    vals += [1.] * n
    b.append(0.)
    A = sparse.csr_matrix((vals, (rows, cols)), shape=(e + 1, n))
    scale = np.max(np.abs(b)) or 1.
    return lsqr(A, np.array(b) / scale, atol=1e-12, btol=1e-12, iter_lim=20 * n)[0] * scale


# warning in windows mode (analyse) : spots beyond WARN_SHIFT pitch from their lenslet for more than
# WARN_FRACTION of the lenslets, or slope fit residual above WARN_RESIDUAL x pitch / distance
# (20 mrad for the MLA300-14AR : 1 mrad ; 64 urad measured on a good image, 5000 urad when it fails)
WARN_SHIFT = 0.4
WARN_FRACTION = 0.05
WARN_RESIDUAL = 0.05


def analyse(img, ref, prm):
    '''
    wavefront of the image img with the reference ref (makeReference)
    prm : pitch, pixel (um), distance (mm), lam (nm), thr, level, pupil,
          method ('windows'/'tracking'), nbZer, radius (mm, 0 auto),
          curvature (mm, 0 plane reference), remove (list of Noll index)
    '''
    t0 = time.time()
    pix = prm['pixel'] * 1e-6
    pitch = prm['pitch'] * 1e-6
    dist = prm['distance'] * 1e-3
    pitchPx = prm['pitch'] / prm['pixel']
    if tuple(img.shape) != tuple(ref['shape']):
        raise ValueError('image %s and reference %s have not the same size' % (img.shape, tuple(ref['shape'])))
    Pref, gref = ref['P'], ref['g']
    # where the spots are expected : the reference spots, or in relative mode the spots
    # measured on the relative reference image (nan : lenslet without light then)
    Pc = ref.get('Prel', Pref)
    n = len(Pref)
    sig = pixelNoise(img)

    if prm['method'] == 'tracking':
        P2, I2 = detectSpots(img, pitchPx, prm['level'], prm['thr'])
        if len(P2) < 4:
            raise ValueError('only %d spots detected' % len(P2))
        c = (P2 * I2[:, None]).sum(0) / I2.sum()
        lens = int(np.nanargmin(((Pc - c)**2).sum(1)))  # lenslet at the center of the spots
        d = ((P2 - Pc[lens])**2).sum(1)
        seed = int(np.argmin(d))
        if d[seed] > (0.5 * pitchPx)**2:
            raise ValueError('tracking : no spot near the central reference spot (tilt > pitch/2 ?)')
        g2, ok2 = indexSpots(P2, pitchPx, ref['theta'], seed, gref[lens])
        where = {tuple(gi): k for k, gi in zip(np.nonzero(ok2)[0], g2[ok2])}
        pos = np.full((n, 2), np.nan)
        peak = np.zeros(n)
        for k, gi in enumerate(gref):
            m = where.get(tuple(gi))
            if m is not None:
                pos[k], peak[k] = P2[m], I2[m]
    else:
        pos, peak = centroids(img, Pc, pitchPx / 2, prm['thr'], sig)
    pos[~np.isfinite(Pc[:, 0])] = np.nan  # relative mode : only the lenslets of the relative reference

    up = prm.get('userPupil')
    if up:  # user circle (pixels) : lenslets inside, only the noise threshold
        inside = (Pref[:, 0] - up[0])**2 + (Pref[:, 1] - up[1])**2 <= up[2]**2
        valid = np.isfinite(pos[:, 0]) & inside & (peak >= 8 * sig)
    else:
        valid = np.isfinite(pos[:, 0]) & (peak >= max(prm['pupil'] * peak.max(), 8 * sig))
    if valid.sum() < 6:
        raise ValueError('only %d illuminated lenslets' % valid.sum())
    fwhm, peaks = spotStats(img, pos[valid], 0.4 * pitchPx)
    flux = spotFlux(img, pos[valid], pitchPx / 2)
    grid = gridFit(gref[valid], pos[valid])
    g = gref[valid]
    X = Pref[valid] * pix  # lenslet positions (m)
    sx = (pos[valid, 0] - Pc[valid, 0]) * pix / dist
    sy = (pos[valid, 1] - Pc[valid, 1]) * pix / dist
    Xc = np.array(up[:2]) * pix if up else X.mean(0)  # pupil center
    Rauto = pitch * np.sqrt(valid.sum() / np.pi)  # radius of the disk of same area
    if prm['curvature'] > 0:  # spherical reference wave : add its slopes back
        L = prm['curvature'] * 1e-3
        sx = sx + (X[:, 0] - Xc[0]) / L
        sy = sy + (X[:, 1] - Xc[1]) / L
    R = up[2] * pix if up else (prm['radius'] * 1e-3 if prm['radius'] > 0 else Rauto)

    # modal : Zernike j = 2 .. nbZer, least squares on the slopes
    #   'Zernike'    : mean gradient of each polynomial over the square sub-pupil
    #   'Cubalchini' : point derivatives at the lenslet centers (Cubalchini 1979)
    js = np.arange(2, prm['nbZer'] + 1)
    u, v = (X[:, 0] - Xc[0]) / R, (X[:, 1] - Xc[1]) / R
    s = np.concatenate([sx, sy])
    remove = [j for j in prm['remove'] if j <= prm['nbZer']]
    fits = {}
    for name, h in (('Zernike', pitch / 2 / R), ('Cubalchini', H_POINT)):
        Dx, Dy = zernikeSlopes(js, u, v, h)
        D = np.vstack([Dx, Dy]) / R
        fits[name] = modalFit(D, s, js, prm['nbZer'], remove)
        if name == 'Cubalchini':  # cross coupling of the next, not estimated, modes
            jh = np.arange(prm['nbZer'] + 1, prm['nbZer'] + 1 + NB_COUPLING)
            Hx, Hy = zernikeSlopes(jh, u, v, h)
            fits[name]['coupling'] = (jh, js, np.linalg.lstsq(D, np.vstack([Hx, Hy]) / R, rcond=None)[0])
    fit = fits['Cubalchini' if prm.get('recon') == 'Cubalchini' else 'Zernike']
    coeffs = fit['coeffs']

    # windows : a spot shifted by more than pitch/2 is taken in the neighbouring window,
    # the slopes saturate at +/- pitch / (2 distance) and the wavefront is wrong
    warning = ''
    if prm['method'] != 'tracking':
        shift = np.abs(pos[valid] - Pc[valid]).max(1) / pitchPx
        far = float(np.mean(shift > WARN_SHIFT))
        if far > WARN_FRACTION or fit['residual'] > WARN_RESIDUAL * pitch / dist:
            warning = ('windows : %.0f %% of the spots beyond %.1f pitch from their lenslet, slope fit residual %.3g urad'
                       ' -> wavefront probably wrong, use Method = tracking' % (100 * far, WARN_SHIFT, fit['residual'] * 1e6))

    N = 161
    t = np.linspace(-1, 1, N)
    U, V = np.meshgrid(t, t, indexing='ij')
    disk = U**2 + V**2 <= 1
    Wmodal = np.zeros((N, N))
    for j in js:
        if j not in remove:
            Wmodal += coeffs[j] * zernikeXY(j, U, V)
    Wmodal[~disk] = np.nan

    # zonal : integration, then piston and removed modes fitted and subtracted
    Wz = zonal(g, X, sx, sy)
    B = np.column_stack([np.ones(len(u))] + [zernikeXY(j, u, v) for j in remove])
    Wz = Wz - B @ np.linalg.lstsq(B, Wz, rcond=None)[0]
    gmin = g.min(0)
    Wzonal = np.full(tuple(g.max(0) - gmin + 1), np.nan)
    Wzonal[g[:, 0] - gmin[0], g[:, 1] - gmin[1]] = Wz

    rmsModal = fit['rms']
    res = dict(prm=dict(prm), g=g, X=X, Xc=Xc, R=R, Rauto=Rauto, pos=pos[valid], Pref=Pc[valid],
               sx=sx, sy=sy, coeffs=coeffs, remove=remove, Wmodal=Wmodal, Wzonal=Wzonal, Wz=Wz,
               zonalRect=((X[:, 0].min() - Xc[0] - pitch / 2), (X[:, 1].min() - Xc[1] - pitch / 2),
                          Wzonal.shape[0] * pitch, Wzonal.shape[1] * pitch),
               rmsModal=rmsModal, pvModal=np.nanmax(Wmodal) - np.nanmin(Wmodal),
               rmsZonal=np.std(Wz), pvZonal=np.ptp(Wz),
               residual=fit['residual'], sigma=fit['sigma'], noise=fit['noise'], fits=fits,
               modal='Cubalchini' if prm.get('recon') == 'Cubalchini' else 'Zernike', nbValid=int(valid.sum()), nbRef=n,
               fwhm=fwhm, peaks=peaks, grid=grid, flux=flux,
               tilt=(2 * coeffs[2] / R, 2 * coeffs[3] / R),
               meanTilt=(float(np.mean(sx)), float(np.mean(sy))),
               curvature=(R**2 / (4 * np.sqrt(3) * coeffs[4]) if prm['nbZer'] >= 4 and coeffs[4] != 0 else np.inf),
               principal=principalCurvatures(coeffs, R),
               ideal=ref['ideal'], warning=warning, time=time.time() - t0)
    try:
        res['psf'] = computePSF(res)
    except Exception as e:
        res['psf'] = None
        res['psfError'] = str(e)
    res['time'] = time.time() - t0
    return res


def principalCurvatures(coeffs, R):
    '''
    principal radii of curvature from defocus and astigmatism (Noll, rms, metres)
    over a pupil of radius R : W = r^2 / (2 Rmean) + sqrt(6) A (r/R)^2 cos 2(theta - axis)
    gives curvatures 1/Rmean +/- 2 sqrt(6) A / R^2 along axis and axis + 90 deg.
    Independent of R for a quadratic wavefront. Returns Rmin, Rmax (signed, |Rmin| <= |Rmax|,
    > 0 diverging), the axis of Rmin (deg from x, -90..90) and the distance between the
    two focal lines, or None without defocus and astigmatism
    '''
    if len(coeffs) < 7:
        return None
    Cm = 4 * np.sqrt(3) * coeffs[4] / R**2
    A = np.hypot(coeffs[5], coeffs[6])
    h = 2 * np.sqrt(6) * A / R**2
    axis = 0.5 * np.degrees(np.arctan2(coeffs[5], coeffs[6]))
    inv = lambda C: 1 / C if C != 0 else np.inf
    Ra, Rb = inv(Cm + h), inv(Cm - h)  # along axis, perpendicular
    if abs(Rb) < abs(Ra):
        Ra, Rb, axis = Rb, Ra, axis + 90
    axis = (axis + 90) % 180 - 90
    sep = abs(Rb - Ra) if np.isfinite(Ra) and np.isfinite(Rb) else np.inf
    return dict(Rmin=float(Ra), Rmax=float(Rb), axis=float(axis), sep=float(sep), cylinder=float(2 * h))


def fmtRadius(v):
    '''radius of curvature (m) : mm below 1 m, plane beyond 10 km'''
    if not np.isfinite(v) or abs(v) > 1e4:
        return 'plane'
    return '%.2f mm' % (v * 1e3) if abs(v) < 1 else '%.4g m' % v


# ---------------------------------------------------------------- PSF

def spotFlux(img, pos, hw):
    '''
    energy of each spot : sum of the window (2 hw + 1)^2 around pos minus its
    median (background). Intensity on the lenslet ~ flux / pitch^2
    '''
    h = int(hw)
    out = np.zeros(len(pos))
    for k, (x, y) in enumerate(pos):
        i, j = int(round(x)), int(round(y))
        w = img[max(i - h, 0):i + h + 1, max(j - h, 0):j + h + 1].astype(np.float64)
        if w.size:
            out[k] = max(0., w.sum() - np.median(w) * w.size)
    return out


def pupilField(res, over=4):
    '''
    pupil field on a grid of step pitch / over :
    amplitude = sqrt(intensity of the lenslets) (linear interpolation), 0 outside
    the illuminated lenslets ; phase = wavefront of the chosen reconstruction
    (removed modes not included)
    '''
    prm = res['prm']
    pitch = prm['pitch'] * 1e-6
    X, Xc, R = res['X'], res['Xc'], res['R']
    dx = pitch / over
    lo = X.min(0) - pitch / 2
    n = np.ceil((X.max(0) + pitch / 2 - lo) / dx).astype(int)
    xs = lo[0] + (np.arange(n[0]) + 0.5) * dx
    ys = lo[1] + (np.arange(n[1]) + 0.5) * dx
    XX, YY = np.meshgrid(xs, ys, indexing='ij')
    pts = np.c_[XX.ravel(), YY.ravel()]
    _, k = cKDTree(X).query(pts)
    inside = (np.abs(pts[:, 0] - X[k, 0]) <= pitch / 2) & (np.abs(pts[:, 1] - X[k, 1]) <= pitch / 2)
    amp = np.sqrt(res['flux'] / max(res['flux'].max(), 1e-30))
    A = griddata(X, amp, pts, method='linear')
    A = np.where(np.isfinite(A), A, amp[k]) * inside
    if prm.get('recon') == 'zonal':
        W = griddata(X, res['Wz'], pts, method='cubic')
        W = np.where(np.isfinite(W), W, res['Wz'][k])
    else:
        u, v = (pts[:, 0] - Xc[0]) / R, (pts[:, 1] - Xc[1]) / R
        W = np.zeros(len(pts))
        c = res['coeffs']
        for j in range(2, len(c)):
            if j not in res['remove'] and c[j] != 0:
                W += c[j] * zernikeXY(j, u, v)
    W = np.where(inside, W, 0.)
    return xs, ys, A.reshape(n), W.reshape(n)


def computePSF(res, nfft=1024):
    '''
    far field |FFT(A exp(i 2 pi W / lambda))|^2, normalised to the peak of the
    diffraction limited PSF (same amplitude, flat phase) : the peak = Strehl ratio.
    Angular step lambda / (nfft dx)
    '''
    lam = res['prm']['lam'] * 1e-9
    xs, ys, A, W = pupilField(res)
    dx = xs[1] - xs[0]
    nfft = int(max(nfft, 2 ** np.ceil(np.log2(4 * max(A.shape)))))
    E = A * np.exp(2j * np.pi * W / lam)
    P = np.abs(np.fft.fftshift(np.fft.fft2(E, s=(nfft, nfft))))**2
    P0 = np.abs(np.fft.fftshift(np.fft.fft2(A.astype(complex), s=(nfft, nfft))))**2
    m0 = P0.max()
    P, P0 = (P / m0).astype(np.float32), (P0 / m0).astype(np.float32)
    D = 2 * np.sqrt((A > 0).sum() / np.pi) * dx  # diameter of the disk of same area
    return dict(psf=P, psf0=P0, dtheta=lam / (nfft * dx), strehl=float(P.max()), D=D, lam=lam,
                pupilI=(A**2).astype(np.float32), pupilX=xs, pupilY=ys, peak=np.unravel_index(np.argmax(P), P.shape))


def fwhm1d(y, step):
    '''
    full width at half maximum of the profile y (linear interpolation)
    '''
    k = int(np.argmax(y))
    h = y[k] / 2
    i = k
    while i > 0 and y[i] > h:
        i -= 1
    j = k
    while j < len(y) - 1 and y[j] > h:
        j += 1
    left = i + (h - y[i]) / (y[i + 1] - y[i]) if y[i + 1] != y[i] else i
    right = j - 1 + (y[j - 1] - h) / (y[j - 1] - y[j]) if y[j - 1] != y[j] else j
    return (right - left) * step


# ---------------------------------------------------------------- widget

class WAVEFRONT(QWidget):
    '''
    Shack-Hartmann wavefront widget
    CAM : CAMERA widget (camera.py) : the images are received with CAM.signalData
    '''

    def __init__(self, CAM=None, parent=None, name=None):
        super(WAVEFRONT, self).__init__()
        self.isWinOpen = False
        self.parent = parent
        self.CAM = CAM
        self.setStyleSheet(qdarkstyle.load_stylesheet(qt_api='pyqt6'))
        p = pathlib.Path(__file__)
        self.setWindowIcon(QIcon(str(p.parent) + os.sep + 'icons' + os.sep + 'LOA.png'))
        # name : section of the ini file (settings, reference). Given explicitly because
        # CAMERA replaces nbcam by 'camDefault' when the camera is not connected
        self.name = name or (CAM.nbcam if CAM is not None else 'Hartmann')
        noCam = CAM is not None and not CAM.isConnected
        self.setWindowTitle('Shack-Hartmann wavefront' + ('   (no camera : open an image)' if noCam else ''))
        confDir = os.path.dirname(CAM.confpath) if CAM is not None else str(p.parent)
        self.defaultRefFile = os.path.join(confDir, 'hartmannRef_%s.npz' % self.name)
        self.ref = None  # reference grid (None : ideal grid from each image)
        self.refWanted = False  # next (averaged) image -> reference
        self.relRef = None  # relative reference (None : absolute measurement)
        self.relWanted = False  # next (averaged) image -> relative reference
        self.acc = []  # images to average
        self.lastImage = None
        self.result = None
        self.pending = None
        self.camAlign = None  # circle + cross of the Alignment tab on the camera image
        self.setup()
        self.thread = ThreadWF(self)
        self.thread.done.connect(self.jobDone)
        self.thread.error.connect(self.jobError)
        self.thread.finished.connect(self.nextJob)
        self.reTimer = QtCore.QTimer(self)  # analyse again after a parameter change
        self.reTimer.setSingleShot(True)
        self.reTimer.setInterval(300)
        self.reTimer.timeout.connect(self.reanalyse)
        self.setupPupilROI()
        self.setupCamAlign()
        self.actionButton()
        self.loadRef(str(self.confValue('RefFile', self.defaultRefFile)), quiet=True)
        self.resize(1300, 800)

    # ----- parameters saved in the camera ini file
    def confValue(self, key, default):
        try:
            v = self.CAM.conf.value(self.name + '/wf' + key)
            return default if v is None else v
        except Exception:
            return default

    def confSet(self, key, v):
        if self.CAM is not None:
            self.CAM.conf.setValue(self.name + '/wf' + key, v)

    def confSave(self):
        for key, w in self.params.items():
            if isinstance(w, QComboBox):
                v = w.currentText()
            elif isinstance(w, QCheckBox):
                v = int(w.isChecked())
            else:
                v = w.value()
            self.confSet(key, v)
        if self.CAM is not None:
            self.CAM.conf.sync()

    def spin(self, key, default, mini, maxi, decimals=0, suffix='', step=None):
        if decimals == 0:
            w = QSpinBox()
            w.setRange(int(mini), int(maxi))
            w.setValue(int(float(self.confValue(key, default))))
        else:
            w = QDoubleSpinBox()
            w.setDecimals(decimals)
            w.setRange(mini, maxi)
            w.setValue(float(self.confValue(key, default)))
        if step is not None:
            w.setSingleStep(step)
        w.setSuffix(suffix)
        self.params[key] = w
        self.noWheel(w)
        return w

    def combo(self, key, items, default):
        w = QComboBox()
        w.addItems(items)
        v = str(self.confValue(key, default))
        v = UNIT_ALIASES.get(v, v)  # old names saved in the ini file
        w.setCurrentText(v if v in items else str(default))
        self.params[key] = w
        self.noWheel(w)
        return w

    def noWheel(self, w):
        '''
        the mouse wheel changes the value only after a click in the widget :
        scrolling over the panel must not change the parameters
        '''
        w.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        w.installEventFilter(self)

    def addHelp(self, text, *widgets):
        '''
        description shown in the help box when the mouse is over the widgets (and as tooltip)
        '''
        for w in widgets:
            w.setToolTip(text)
            self.helpTexts[w] = text
            w.installEventFilter(self)

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Type.Wheel and isinstance(obj, (QAbstractSpinBox, QComboBox)) \
                and not obj.hasFocus():
            ev.ignore()
            return True
        if obj in getattr(self, 'helpTexts', {}):
            if ev.type() == QtCore.QEvent.Type.Enter:
                self.helpLabel.setText(self.helpTexts[obj])
            elif ev.type() == QtCore.QEvent.Type.Leave:
                self.helpLabel.setText(HELP_DEFAULT)
        return super().eventFilter(obj, ev)

    def check(self, key, text, default):
        w = QCheckBox(text)
        w.setChecked(bool(int(self.confValue(key, default))))
        self.params[key] = w
        return w

    def setup(self):
        self.params = {}
        hMain = QHBoxLayout(self)
        left = QWidget()
        left.setFixedWidth(310)
        vLeft = QVBoxLayout(left)
        vLeft.setContentsMargins(0, 0, 0, 0)

        # at the top : camera Run / Snap / Stop, and Open / Analyse / Save of the wavefront
        vLeft.addLayout(self.cameraButtons())
        self.liveBox = QCheckBox('analyse the camera images')
        self.liveBox.setChecked(True)
        vLeft.addWidget(self.liveBox)
        hb = QHBoxLayout()
        self.openButton = QPushButton('Open image')
        self.analyseButton = QPushButton('Analyse again')
        self.saveButton = QPushButton('Save')
        self.saveButton.setEnabled(False)
        for b in (self.openButton, self.analyseButton, self.saveButton):
            hb.addWidget(b)
        vLeft.addLayout(hb)

        group = QGroupBox('Analysis')
        g = QGridLayout(group)
        self.helpTexts = {}
        rows = [('Method', self.combo('Method', ['windows', 'tracking'], 'windows')),
                ('Centroid threshold', self.spin('Thr', 0.2, 0, 0.95, 2, '', 0.05)),
                ('Detection level', self.spin('Level', 0.15, 0.01, 0.95, 2, '', 0.05)),
                ('Pupil level', self.spin('Pupil', 0.2, 0, 0.95, 2, '', 0.05)),
                ('Pupil', self.pupilModeWidget()),
                ('Nb of Zernike', self.spin('NbZer', 15, 4, 66)),
                ('Zernike radius', self.spin('Radius', 0, 0, 100, 3, ' mm', 0.1)),
                ('Average', self.spin('NbAvg', 1, 1, 100, 0, ' image(s)')),
                ('Unit', self.combo('Unit', list(UNITS), 'nm'))]
        self.params['Radius'].setSpecialValueText('auto (pupil)')
        for k, (name, w) in enumerate(rows):
            lab = QLabel(name)
            g.addWidget(lab, k if name != 'Unit' else k + 1, 0)
            g.addWidget(w, k if name != 'Unit' else k + 1, 1)
            self.addHelp(HELP[name], lab, w)
            if name == 'Pupil':
                self.addHelp(HELP[name], self.params['PupilMode'], self.resetCircleButton)
        for k, key in enumerate(('RemTilt', 'RemDefocus')):
            c = self.check(key, ('remove tilt', 'remove defocus')[k], 1 - k)
            g.addWidget(c, len(rows) - 1, k)
            self.addHelp(HELP[key], c)
        self.helpLabel = QLabel(HELP_DEFAULT)
        self.helpLabel.setWordWrap(True)
        self.helpLabel.setMinimumHeight(150)
        self.helpLabel.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        self.helpLabel.setStyleSheet('color: #90caf9; font-size: 11px; border: 1px solid #455364; padding: 4px')
        g.addWidget(self.helpLabel, len(rows) + 1, 0, 1, 2)
        vLeft.addWidget(group)

        group = QGroupBox('Relative ref.')
        group.setToolTip('relative measurement : the wavefront is the difference with the relative reference\n'
                         '(e.g. with the optics - without), the absolute reference (calibration) is not changed')
        g = QGridLayout(group)
        self.takeRelButton = QPushButton('Take as relative reference')
        self.takeRelButton.setToolTip('the next image(s) of the camera (NbAvg averaged) become the relative reference')
        self.lastRelButton = QPushButton('Last image as rel. ref.')
        self.absButton = QPushButton('Back to absolute')
        self.absButton.setEnabled(False)
        g.addWidget(self.takeRelButton, 0, 0, 1, 2)
        g.addWidget(self.lastRelButton, 1, 0)
        g.addWidget(self.absButton, 1, 1)
        self.relLabel = QLabel('absolute measurement')
        self.relLabel.setWordWrap(True)
        g.addWidget(self.relLabel, 2, 0, 1, 2)
        vLeft.addWidget(group)

        group = QGroupBox('Sensor')
        self.sensorGroup = group
        g = QGridLayout(group)
        g.addWidget(QLabel('MLA'), 0, 0)
        self.presetBox = self.combo('Mla', list(MLA_PRESETS) + ['custom'], 'MLA300-14AR')
        g.addWidget(self.presetBox, 0, 1)
        g.addWidget(QLabel('Pitch'), 1, 0)
        g.addWidget(self.spin('Pitch', 300, 1, 5000, 2, ' um'), 1, 1)
        g.addWidget(QLabel('Distance MLA-sensor'), 2, 0)
        d = self.spin('Distance', 14.6, 0.01, 1000, 3, ' mm', 0.01)
        d.setToolTip('lever arm of the slopes (~ focal length of the lenslets)\n'
                     'to calibrate with a spherical wave of known radius (defocus)')
        g.addWidget(d, 2, 1)
        g.addWidget(QLabel('Camera pixel'), 3, 0)
        g.addWidget(self.spin('Pixel', 2.4, 0.01, 100, 3, ' um'), 3, 1)
        g.addWidget(QLabel('Wavelength'), 4, 0)
        g.addWidget(self.spin('Lambda', 800, 100, 20000, 1, ' nm'), 4, 1)
        vLeft.addWidget(group)

        group = QGroupBox('Absolute ref.')
        self.refGroup = group
        g = QGridLayout(group)
        g.addWidget(QLabel('Ref. wave radius'), 0, 0)
        c = self.spin('Curv', 0, 0, 1e6, 1, ' mm')
        c.setSpecialValueText('plane wave')
        c.setToolTip('reference wave : plane, or spherical (fiber at a distance L from the MLA) :\n'
                     'the slopes of the reference sphere are added back')
        g.addWidget(c, 0, 1)
        self.takeRefButton = QPushButton('Take reference')
        self.takeRefButton.setToolTip('the next image(s) of the camera become the reference')
        self.lastRefButton = QPushButton('Last image as ref.')
        self.loadRefButton = QPushButton('Load')
        self.saveRefButton = QPushButton('Save as')
        self.clearRefButton = QPushButton('No reference')
        self.clearRefButton.setToolTip('ideal grid (nominal pitch) : tilts lost')
        g.addWidget(self.takeRefButton, 1, 0)
        g.addWidget(self.lastRefButton, 1, 1)
        g.addWidget(self.loadRefButton, 2, 0)
        g.addWidget(self.saveRefButton, 2, 1)
        g.addWidget(self.clearRefButton, 3, 0, 1, 2)
        self.refLabel = QLabel('')
        self.refLabel.setWordWrap(True)
        g.addWidget(self.refLabel, 4, 0, 1, 2)
        vLeft.addWidget(group)

        self.infoLabel = QLabel('')
        self.infoLabel.setWordWrap(True)
        self.infoLabel.setFont(QFont('Consolas', 9))
        self.infoLabel.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        vLeft.addWidget(self.infoLabel)
        vLeft.addStretch(1)
        # scroll bar when the window is not high enough for the whole panel
        scroll = QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(left.width() + scroll.verticalScrollBar().sizeHint().width() + 4)
        hMain.addWidget(scroll)

        # ---- right : tabs
        self.tabs = QTabWidget()
        self.pages = {}
        wfTab = QWidget()
        vWf = QVBoxLayout(wfTab)
        hb = QHBoxLayout()
        hb.addWidget(QLabel('Reconstruction'))
        self.reconBox = self.combo('Recon', ['Zernike', 'Cubalchini', 'zonal'], 'Zernike')
        self.reconBox.setToolTip('Zernike : modal, mean gradient of the polynomials over each sub-pupil\n'
                                 'Cubalchini : modal, derivatives at the lenslet centers, with the\n'
                                 '    noise propagation and the cross coupling of the higher modes\n'
                                 '    (R. Cubalchini, JOSA 69, 972 (1979))\n'
                                 'zonal : least squares integration on the lenslet grid (Southwell)')
        hb.addWidget(self.reconBox)
        hb.addSpacing(20)
        # unit of the map : the same parameter as 'Unit' in the Analysis panel (both follow each other)
        hb.addWidget(QLabel('Unit'))
        self.wfUnitBox = QComboBox()
        self.wfUnitBox.addItems(list(UNITS))
        self.wfUnitBox.setCurrentText(self.params['Unit'].currentText())
        self.wfUnitBox.setToolTip('unit of the wavefront map and of the information text (also in the Analysis panel)')
        self.noWheel(self.wfUnitBox)
        self.wfUnitBox.currentTextChanged.connect(self.params['Unit'].setCurrentText)
        self.params['Unit'].currentTextChanged.connect(self.wfUnitBox.setCurrentText)
        hb.addWidget(self.wfUnitBox)
        hb.addSpacing(30)
        self.wfSummary = QLabel('rms  -     PV  -     (no measurement yet)')
        self.wfSummary.setStyleSheet('font-size: 16px; font-weight: bold; color: #ffd54f')
        hb.addWidget(self.wfSummary)
        hb.addStretch(1)
        vWf.addLayout(hb)
        self.wfWidget = pg.GraphicsLayoutWidget()
        self.wfPlot = self.wfWidget.addPlot(row=0, col=0)
        self.wfPlot.setAspectLocked(True)
        self.wfPlot.setLabel('bottom', 'x (mm)')
        self.wfPlot.setLabel('left', 'y (mm)')
        self.wfImage = pg.ImageItem()
        self.wfPlot.addItem(self.wfImage)
        self.wfBar = pg.ColorBarItem(colorMap=pg.colormap.get('CET-D1'), interactive=False, width=14)
        self.wfBar.setImageItem(self.wfImage)
        self.wfWidget.addItem(self.wfBar, row=0, col=1)
        vWf.addWidget(self.wfWidget)
        self.pages['Wavefront'] = wfTab

        zerTab = QWidget()
        vZer = QVBoxLayout(zerTab)
        hb = QHBoxLayout()
        hb.addWidget(QLabel('Unit'))
        self.zerUnitBox = self.combo('ZerUnit', list(PLOT_UNITS), 'λ (wave)')
        self.zerUnitBox.setMinimumWidth(110)
        ft = self.zerUnitBox.font()
        ft.setPointSize(11)
        self.zerUnitBox.setFont(ft)
        hb.addWidget(self.zerUnitBox)
        hb.addSpacing(30)
        self.zerSummary = QLabel('rms  -     PV  -     (no measurement yet)')
        self.zerSummary.setStyleSheet('font-size: 16px; font-weight: bold; color: #ffd54f')
        hb.addWidget(self.zerSummary)
        hb.addStretch(1)
        vZer.addLayout(hb)
        hZer = QHBoxLayout()
        vZer.addLayout(hZer, 1)
        self.zerPlot = pg.PlotWidget()
        self.zerPlot.setLabel('bottom', 'Zernike (Noll)')
        self.zerPlot.showGrid(y=True)
        self.zerPlot.getAxis('left').enableAutoSIPrefix(False)
        split = QSplitter(QtCore.Qt.Orientation.Horizontal)
        split.addWidget(self.zerPlot)
        right = QSplitter(QtCore.Qt.Orientation.Vertical)
        self.zerTable = QTableWidget(0, 5)
        self.zerTable.verticalHeader().setVisible(False)
        self.zerTable.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.zerTable.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.zerTable.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.zerTable.horizontalHeader().setStretchLastSection(True)
        self.zerTable.setMinimumWidth(200)
        self.zerTable.verticalHeader().setDefaultSectionSize(20)
        right.addWidget(self.zerTable)
        self.zerLabel = QPlainTextEdit()  # rms, PV, Strehl, cross coupling (text, copyable)
        self.zerLabel.setReadOnly(True)
        self.zerLabel.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.zerLabel.setFont(QFont('Monospace', 9))
        right.addWidget(self.zerLabel)
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 1)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([600, 440])
        split.setChildrenCollapsible(False)
        hZer.addWidget(split)
        self.pages['Zernike'] = zerTab

        histTab = QWidget()
        vH = QVBoxLayout(histTab)
        self.histLabel = QLabel('')
        self.histLabel.setFont(QFont('Monospace', 11))
        self.histLabel.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        vH.addWidget(self.histLabel)
        hb = QHBoxLayout()
        hb.addWidget(QLabel('Unit'))
        self.histUnitBox = self.combo('HistUnit', list(PLOT_UNITS), 'λ (wave)')
        self.histUnitBox.setMinimumWidth(110)
        ft = self.histUnitBox.font()
        ft.setPointSize(11)
        self.histUnitBox.setFont(ft)
        hb.addWidget(self.histUnitBox)
        self.clearHistButton = QPushButton('Clear history')
        hb.addWidget(self.clearHistButton)
        hb.addStretch(1)
        vH.addLayout(hb)
        hSplit = QSplitter(QtCore.Qt.Orientation.Vertical)
        # rms and PV
        top = pg.GraphicsLayoutWidget()
        self.histPlot = top.addPlot(row=0, col=0, title='RMS')
        self.pvPlot = top.addPlot(row=0, col=1, title='PV')
        for pl in (self.histPlot, self.pvPlot):
            pl.setLabel('bottom', 'shot')
            pl.showGrid(x=True, y=True)
            pl.getAxis('left').enableAutoSIPrefix(False)
            pl.addLegend(offset=(-10, 10))
        self.pvPlot.setXLink(self.histPlot)
        self.histModal = self.histPlot.plot(pen=pg.mkPen('#29b6f6', width=2), symbol='o', symbolSize=5,
                                            symbolBrush='#29b6f6', name='Zernike')
        self.histZonal = self.histPlot.plot(pen=pg.mkPen('#ffa726', width=1), symbol='t', symbolSize=5,
                                            symbolBrush='#ffa726', name='zonal')
        self.pvModal = self.pvPlot.plot(pen=pg.mkPen('#29b6f6', width=2), symbol='o', symbolSize=5,
                                        symbolBrush='#29b6f6', name='Zernike')
        self.pvZonal = self.pvPlot.plot(pen=pg.mkPen('#ffa726', width=1), symbol='t', symbolSize=5,
                                        symbolBrush='#ffa726', name='zonal')
        hSplit.addWidget(top)
        # Zernike : coefficients versus shot (chosen modes) and shot to shot std of each mode
        bottom = QWidget()
        hZ = QHBoxLayout(bottom)
        hZ.setContentsMargins(0, 0, 0, 0)
        vL = QVBoxLayout()
        vL.addWidget(QLabel('Zernike to plot'))
        self.zerList = QListWidget()
        self.zerList.setMaximumWidth(190)
        self.zerList.setToolTip('check the Zernike polynomials to follow shot to shot')
        vL.addWidget(self.zerList)
        hZ.addLayout(vL)
        zw = pg.GraphicsLayoutWidget()
        self.zerHistPlot = zw.addPlot(row=0, col=0, title='Zernike coefficients versus shot')
        self.zerHistPlot.setLabel('bottom', 'shot')
        self.zerHistPlot.showGrid(x=True, y=True)
        self.zerHistPlot.getAxis('left').enableAutoSIPrefix(False)
        self.zerHistPlot.addLegend(offset=(-10, 10))
        self.zerHistPlot.setXLink(self.histPlot)
        self.zerStdPlot = zw.addPlot(row=0, col=1, title='Shot to shot std of each Zernike')
        self.zerStdPlot.setLabel('bottom', 'Zernike (Noll)')
        self.zerStdPlot.showGrid(y=True)
        self.zerStdPlot.getAxis('left').enableAutoSIPrefix(False)
        zw.ci.layout.setColumnStretchFactor(0, 3)
        zw.ci.layout.setColumnStretchFactor(1, 2)
        hZ.addWidget(zw, 1)
        hSplit.addWidget(bottom)
        vH.addWidget(hSplit, 1)
        self.pages['History'] = histTab
        self.history = deque(maxlen=5000)  # dict per shot : rms, PV (m), Zernike coefficients (m)
        self.shot = 0
        sel = str(self.confValue('HistZer', '4;5;6;7;8;11'))
        self.zerChecked = {int(v) for v in sel.split(';') if v.strip().isdigit()}

        psfTab = QWidget()
        vP = QVBoxLayout(psfTab)
        hb = QHBoxLayout()
        hb.addWidget(QLabel('Focal length'))
        fl = self.spin('PsfFocal', 0, 0, 1e5, 1, ' mm', 10)
        fl.setSpecialValueText('angle (urad)')
        fl.setMinimumWidth(120)
        self.addHelp('FOCAL LENGTH : focal length of the lens that focuses the measured beam. '
                     'The PSF is shown in its focal plane (um). 0 : far field in angle (urad).', fl)
        hb.addWidget(fl)
        hb.addWidget(QLabel('Field'))
        z = self.spin('PsfZoom', 8, 1, 200, 0, ' λ/D')
        self.addHelp('FIELD : half width of the PSF image in units of lambda / D (D : pupil diameter).', z)
        hb.addWidget(z)
        lg = self.check('PsfLog', 'log scale', 0)
        hb.addWidget(lg)
        hb.addSpacing(30)
        self.psfSummary = QLabel('Strehl  -     FWHM  -     (no measurement yet)')
        self.psfSummary.setStyleSheet('font-size: 16px; font-weight: bold; color: #ffd54f')
        hb.addWidget(self.psfSummary)
        hb.addStretch(1)
        vP.addLayout(hb)
        self.psfInfo = QLabel('')
        self.psfInfo.setFont(QFont('Monospace', 9))
        self.psfInfo.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        vP.addWidget(self.psfInfo)
        self.psfWidget = pg.GraphicsLayoutWidget()
        self.pupPlot = self.psfWidget.addPlot(row=0, col=0, title='Pupil intensity (from the spots)')
        self.pupPlot.setAspectLocked(True)
        self.pupPlot.setLabel('bottom', 'x (mm)')
        self.pupPlot.setLabel('left', 'y (mm)')
        self.pupImage = pg.ImageItem()
        self.pupPlot.addItem(self.pupImage)
        self.pupImage.setColorMap(pg.colormap.get('inferno'))
        self.psfPlot = self.psfWidget.addPlot(row=0, col=1, title='PSF')
        self.psfPlot.setAspectLocked(True)
        self.psfImage = pg.ImageItem()
        self.psfPlot.addItem(self.psfImage)
        self.psfBar = pg.ColorBarItem(colorMap=pg.colormap.get('inferno'), interactive=False, width=12)
        self.psfBar.setImageItem(self.psfImage)
        self.psfWidget.addItem(self.psfBar, row=0, col=2)
        self.cutPlot = self.psfWidget.addPlot(row=1, col=0, colspan=3, title='Cuts through the peak (1 = peak of the diffraction limited PSF)')
        self.cutPlot.showGrid(x=True, y=True)
        self.cutPlot.addLegend(offset=(-10, 10))
        self.cutX = self.cutPlot.plot(pen=pg.mkPen('#29b6f6', width=2), name='measured x')
        self.cutY = self.cutPlot.plot(pen=pg.mkPen('#66bb6a', width=2), name='measured y')
        self.cut0 = self.cutPlot.plot(pen=pg.mkPen('w', width=1, style=QtCore.Qt.PenStyle.DashLine),
                                      name='diffraction limited')
        self.psfWidget.ci.layout.setRowStretchFactor(0, 3)
        self.psfWidget.ci.layout.setRowStretchFactor(1, 2)
        vP.addWidget(self.psfWidget, 1)
        self.pages['PSF'] = psfTab

        spotTab = QWidget()
        vSpot = QVBoxLayout(spotTab)
        hb = QHBoxLayout()
        hb.addWidget(QLabel('Displacement x'))
        self.gainBox = self.spin('Gain', 10, 1, 1000)
        self.gainBox.setToolTip('magnification of the spot displacements (red lines)')
        hb.addWidget(self.gainBox)
        hb.addStretch(1)
        vSpot.addLayout(hb)
        self.spotPlot = pg.PlotWidget()
        self.spotPlot.setAspectLocked(True)
        self.spotPlot.setLabel('bottom', 'x (pixel)')
        self.spotPlot.setLabel('left', 'y (pixel)')
        self.spotImage = pg.ImageItem()
        self.spotPlot.addItem(self.spotImage)
        self.refScatter = pg.ScatterPlotItem(size=4, pen=None, brush=pg.mkBrush(0, 220, 0, 200))
        self.spotPlot.addItem(self.refScatter)
        self.vectors = pg.PlotDataItem(pen=pg.mkPen('r', width=1.5), connect='pairs')
        self.spotPlot.addItem(self.vectors)
        self.holeCurve = pg.PlotDataItem(pen=pg.mkPen('m', width=2))
        self.spotPlot.addItem(self.holeCurve)
        self.pupilCurve = pg.PlotDataItem(pen=pg.mkPen('c', width=1, style=QtCore.Qt.PenStyle.DashLine))
        self.spotPlot.addItem(self.pupilCurve)
        vSpot.addWidget(self.spotPlot)
        self.pages['Spots'] = spotTab

        focusTab = QWidget()
        vF = QVBoxLayout(focusTab)
        self.focusLabel = QLabel('')
        self.focusLabel.setFont(QFont('Consolas', 15))
        self.focusLabel.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        vF.addWidget(self.focusLabel)
        hb = QHBoxLayout()
        self.clearFocusButton = QPushButton('Clear history')
        hb.addWidget(self.clearFocusButton)
        hb.addStretch(1)
        vF.addLayout(hb)
        self.focusPlot = pg.PlotWidget()
        self.focusPlot.setLabel('bottom', 'measurement')
        self.focusPlot.setLabel('left', 'median spot FWHM (pixel)')
        self.focusPlot.showGrid(x=True, y=True)
        self.fwhmCurve = self.focusPlot.plot(pen=pg.mkPen('y', width=2), symbol='o', symbolSize=5, symbolBrush='y')
        self.diffLine = pg.InfiniteLine(angle=0, pen=pg.mkPen('c', width=1, style=QtCore.Qt.PenStyle.DashLine),
                                        label='diffraction', labelOpts={'position': 0.05, 'color': 'c'})
        self.focusPlot.addItem(self.diffLine)
        vF.addWidget(self.focusPlot)
        self.pages['Focus'] = focusTab
        self.fwhmHistory = deque(maxlen=500)
        self.satLevel = None

        alignTab = QWidget()
        vA = QVBoxLayout(alignTab)
        self.alignLabel = QLabel('')
        self.alignLabel.setFont(QFont('Consolas', 15))
        self.alignLabel.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        vA.addWidget(self.alignLabel)
        hb = QHBoxLayout()
        self.clearAlignButton = QPushButton('Clear history')
        hb.addWidget(self.clearAlignButton)
        hb.addStretch(1)
        vA.addLayout(hb)
        hPlots = QHBoxLayout()
        self.colPlot = pg.PlotWidget(title='Columns : x offset of each spot versus y (vertical = flat line)')
        self.colPlot.setLabel('bottom', 'y (pixel)')
        self.colPlot.setLabel('left', 'x offset (pixel)')
        self.colPlot.showGrid(x=True, y=True)
        self.colScatter = pg.ScatterPlotItem(size=4, pen=None, brush=pg.mkBrush(41, 182, 246, 180))
        self.colPlot.addItem(self.colScatter)
        self.colLine = self.colPlot.plot(pen=pg.mkPen('r', width=2))
        hPlots.addWidget(self.colPlot)
        self.anglePlot = pg.PlotWidget(title='Column tilt history')
        self.anglePlot.setLabel('bottom', 'measurement')
        self.anglePlot.setLabel('left', 'column tilt (deg)')
        self.anglePlot.showGrid(x=True, y=True)
        self.anglePlot.addItem(pg.InfiniteLine(angle=0, pos=0, pen=pg.mkPen('c', style=QtCore.Qt.PenStyle.DashLine)))
        self.angleCurve = self.anglePlot.plot(pen=pg.mkPen('y', width=2), symbol='o', symbolSize=5, symbolBrush='y')
        hPlots.addWidget(self.anglePlot)
        vA.addLayout(hPlots)
        for p in (self.colPlot, self.anglePlot):
            p.getAxis('left').enableAutoSIPrefix(False)
        self.pages['Grid alignment'] = alignTab
        self.angleHistory = deque(maxlen=500)

        # ---- calibration : 1. hole in place -> its position, 2. hole removed -> reference
        calTab = QWidget()
        vC = QVBoxLayout(calTab)
        big = QFont()
        big.setPointSize(12)
        group = QGroupBox('1. Hole in place')
        v = QVBoxLayout(group)
        lab = QLabel('The centroid and the size of the light through the hole are recorded.\n'
                     'It is the position to come back to (Alignment tab).')
        lab.setFont(big)
        v.addWidget(lab)
        self.recordHoleButton = QPushButton('Record hole position')
        self.recordHoleButton.setMinimumHeight(40)
        v.addWidget(self.recordHoleButton)
        self.calHoleLabel = QLabel('')
        self.calHoleLabel.setFont(big)
        v.addWidget(self.calHoleLabel)
        vC.addWidget(group)
        group = QGroupBox('2. Hole removed')
        v = QVBoxLayout(group)
        lab = QLabel('The wavefront measured on the full pupil becomes the reference.')
        lab.setFont(big)
        v.addWidget(lab)
        self.calRefButton = QPushButton('Take reference')
        self.calRefButton.setMinimumHeight(40)
        v.addWidget(self.calRefButton)
        self.calRefLabel = QLabel('')
        self.calRefLabel.setFont(big)
        v.addWidget(self.calRefLabel)
        vC.addWidget(group)
        group = QGroupBox('3. Distance MLA - sensor (point source at several distances)')
        v = QVBoxLayout(group)
        lab = QLabel('Fiber at several distances (rail reading, any origin). For each one : '
                     'enter the reading, wait for a new image, Add point.\n'
                     '1/(spacing/pitch - 1) = (reading + offset) / d  : linear fit -> d and offset. '
                     'Shorter distances (40 - 120 cm) give more precision.')
        lab.setWordWrap(True)
        lab.setFont(big)
        v.addWidget(lab)
        hb = QHBoxLayout()
        hb.addWidget(QLabel('source reading'))
        self.calDistSpin = QDoubleSpinBox()
        self.calDistSpin.setRange(-1e5, 1e5)
        self.calDistSpin.setDecimals(1)
        self.calDistSpin.setSuffix(' mm')
        self.calDistSpin.setValue(1024.)
        self.noWheel(self.calDistSpin)
        hb.addWidget(self.calDistSpin)
        self.calDistAdd = QPushButton('Add point')
        self.calDistDel = QPushButton('Remove last')
        self.calDistClear = QPushButton('Clear')
        self.calDistApply = QPushButton('Use d for the slopes')
        self.calDistApply.setEnabled(False)
        for b in (self.calDistAdd, self.calDistDel, self.calDistClear, self.calDistApply):
            hb.addWidget(b)
        hb.addStretch(1)
        v.addLayout(hb)
        hb = QHBoxLayout()
        self.calDistLabel = QLabel('')
        self.calDistLabel.setFont(QFont('Consolas', 11))
        self.calDistLabel.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        hb.addWidget(self.calDistLabel, 1)
        self.calDistPlot = pg.PlotWidget()
        self.calDistPlot.setLabel('bottom', 'source reading (mm)')
        self.calDistPlot.setLabel('left', '1 / (spacing/pitch - 1)')
        self.calDistPlot.showGrid(x=True, y=True)
        self.calDistPlot.setMinimumHeight(200)
        self.calDistScatter = pg.ScatterPlotItem(size=8, pen=None, brush=pg.mkBrush(41, 182, 246, 220))
        self.calDistPlot.addItem(self.calDistScatter)
        self.calDistLine = self.calDistPlot.plot(pen=pg.mkPen('r', width=2))
        hb.addWidget(self.calDistPlot, 1)
        v.addLayout(hb)
        vC.addWidget(group)
        self.calDistPoints = []  # (reading mm, spacing px, nominal px)
        self.calDistFit = None
        vC.addStretch(1)
        self.pages['Calibration'] = calTab

        # ---- alignment : light through the hole compared with the calibration
        holeTab = QWidget()
        vH = QVBoxLayout(holeTab)
        self.alignHoleLabel = QLabel('')
        self.alignHoleLabel.setFont(QFont('Consolas', 15))
        self.alignHoleLabel.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        vH.addWidget(self.alignHoleLabel)
        self.holePlot = pg.PlotWidget()
        self.holePlot.setAspectLocked(True)
        self.holePlot.setLabel('bottom', 'x (pixel)')
        self.holePlot.setLabel('left', 'y (pixel)')
        self.holeImage = pg.ImageItem()
        self.holePlot.addItem(self.holeImage)
        self.calCircle = pg.PlotDataItem(pen=pg.mkPen('#ff5252', width=3))
        self.holePlot.addItem(self.calCircle)
        self.crossItem = pg.ScatterPlotItem(symbol='+', size=40, pen=None, brush=pg.mkBrush('#ff5252'))
        self.holePlot.addItem(self.crossItem)
        self.centerLines = self.centerCross(self.holePlot)
        vH.addWidget(self.holePlot)
        self.pages['Alignment'] = holeTab
        self.lastLight = None
        self.lastTilt = None
        self.holeWanted = False
        self.calHole = self.loadCalHole()
        self.setupPages()
        hMain.addWidget(self.tabs, 1)
        self.presetChanged(init=True)
        self.lockCalibration()

    # ----- tabs : order, expert (calibration) tabs behind a password, detachable windows
    def setupPages(self):
        self.expert = False
        self.detached = {}  # title -> PageWindow
        for title in USER_TABS:
            self.tabs.addTab(self.pages[title], title)
        bar = self.tabs.tabBar()
        bar.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        bar.customContextMenuRequested.connect(self.tabMenu)
        bar.tabBarDoubleClicked.connect(lambda i: i >= 0 and self.detachPage(self.tabs.tabText(i)))
        corner = QWidget()
        h = QHBoxLayout(corner)
        h.setContentsMargins(0, 0, 4, 0)
        self.detachButton = QPushButton('Open in window')
        self.detachButton.setToolTip('Open the current tab in a separate window\n'
                                     '(also : double click on the tab, or right click).\n'
                                     'Close the window to put the tab back.')
        self.detachButton.clicked.connect(lambda: self.tabs.count() and
                                          self.detachPage(self.tabs.tabText(self.tabs.currentIndex())))
        h.addWidget(self.detachButton)
        self.expertButton = QPushButton('Calibration mode')
        self.expertButton.setToolTip('Shows the calibration tabs : ' + ', '.join(EXPERT_TABS) + ' (password)')
        self.expertButton.clicked.connect(self.toggleExpert)
        h.addWidget(self.expertButton)
        self.tabs.setCornerWidget(corner, QtCore.Qt.Corner.TopRightCorner)
        self.tabs.setCurrentIndex(0)

    def shownPages(self):
        return USER_TABS + (EXPERT_TABS if self.expert else [])

    def tabIndex(self, title):
        for i in range(self.tabs.count()):
            if self.tabs.tabText(i) == title:
                return i
        return -1

    def tabMenu(self, point):
        i = self.tabs.tabBar().tabAt(point)
        if i < 0:
            return
        menu = QMenu(self)
        act = menu.addAction('Open "%s" in a separate window' % self.tabs.tabText(i))
        if menu.exec(self.tabs.tabBar().mapToGlobal(point)) == act:
            self.detachPage(self.tabs.tabText(i))

    def detachPage(self, title):
        i = self.tabIndex(title)
        if i < 0 or title in self.detached:
            return
        page = self.pages[title]
        self.tabs.removeTab(i)
        win = PageWindow(page, '%s - %s' % (self.name, title), lambda t=title: self.attachPage(t))
        geom = self.confValue('Win' + title.replace(' ', ''), '')
        try:
            x, y, w, hh = [int(v) for v in str(geom).split(';')]
            win.setGeometry(x, y, w, hh)
        except ValueError:
            win.resize(max(600, self.tabs.width()), max(450, self.tabs.height()))
        self.detached[title] = win
        win.show()
        page.show()
        QtCore.QTimer.singleShot(0, self.showCamAlign)

    def attachPage(self, title):
        """called when a detached window is closed : the page goes back in the tabs"""
        win = self.detached.pop(title, None)
        if win is None:
            return
        g = win.geometry()
        self.confSet('Win' + title.replace(' ', ''), '%d;%d;%d;%d' % (g.x(), g.y(), g.width(), g.height()))
        page = self.pages[title]
        win.takePage()
        if title not in self.shownPages():
            page.setParent(None)
            return
        order = self.shownPages()
        pos = sum(1 for t in order[:order.index(title)] if self.tabIndex(t) >= 0)
        self.tabs.insertTab(pos, page, title)
        self.tabs.setCurrentIndex(pos)
        QtCore.QTimer.singleShot(0, self.showCamAlign)

    def toggleExpert(self):
        if not self.expert:
            pwd, ok = QInputDialog.getText(self, 'Calibration mode', 'Password :', QLineEdit.EchoMode.Password)
            if not ok:
                return
            if pwd != EXPERT_PASSWORD:
                QMessageBox.warning(self, 'Calibration mode', 'Wrong password')
                return
            self.expert = True
            for title in EXPERT_TABS:
                if title not in self.detached and self.tabIndex(title) < 0:
                    self.tabs.addTab(self.pages[title], title)
            self.tabs.setCurrentIndex(self.tabIndex(EXPERT_TABS[0]))
            self.expertButton.setText('Exit calibration')
            self.lockCalibration()
        else:
            self.expert = False
            for title in EXPERT_TABS:
                if title in self.detached:
                    self.detached[title].close()
                i = self.tabIndex(title)
                if i >= 0:
                    self.tabs.removeTab(i)
            self.expertButton.setText('Calibration mode')
            self.lockCalibration()

    def actionButton(self):
        self.presetBox.currentTextChanged.connect(lambda t: self.presetChanged())
        self.takeRefButton.clicked.connect(self.takeRef)
        self.lastRefButton.clicked.connect(self.lastImageRef)
        self.loadRefButton.clicked.connect(lambda: self.loadRef())
        self.saveRefButton.clicked.connect(self.saveRefAs)
        self.clearRefButton.clicked.connect(self.clearRef)
        self.takeRelButton.clicked.connect(self.takeRelRef)
        self.lastRelButton.clicked.connect(self.lastImageRelRef)
        self.absButton.clicked.connect(lambda: self.setRelRef(None))
        self.openButton.clicked.connect(self.openImage)
        self.analyseButton.clicked.connect(self.reanalyse)
        self.saveButton.clicked.connect(self.save)
        self.clearFocusButton.clicked.connect(self.clearFocus)
        self.clearAlignButton.clicked.connect(self.clearAlign)
        self.recordHoleButton.clicked.connect(self.recordHole)
        self.calRefButton.clicked.connect(self.takeRef)
        self.calDistAdd.clicked.connect(self.calDistAddPoint)
        self.calDistDel.clicked.connect(lambda: (self.calDistPoints.pop() if self.calDistPoints else None,
                                                 self.calDistUpdate()))
        self.calDistClear.clicked.connect(lambda: (self.calDistPoints.clear(), self.calDistUpdate()))
        self.calDistApply.clicked.connect(self.calDistUse)
        self.clearHistButton.clicked.connect(self.clearHistory)
        self.zerUnitBox.currentTextChanged.connect(lambda t: self.result is not None and self.showZernike(self.result))
        self.histUnitBox.currentTextChanged.connect(lambda t: self.plotHistory())
        self.zerList.itemChanged.connect(self.zerListChanged)
        self.params['PupilMode'].currentTextChanged.connect(lambda t: self.showPupilROI())
        self.resetCircleButton.clicked.connect(self.resetPupilCircle)
        self.params['PsfFocal'].valueChanged.connect(lambda v: self.showPSF(self.result))
        self.params['PsfZoom'].valueChanged.connect(lambda v: self.showPSF(self.result))
        self.params['PsfLog'].toggled.connect(lambda v: self.showPSF(self.result))
        for key, w in self.params.items():
            if key in ('Mla', 'NbAvg', 'ZerUnit', 'HistUnit', 'PsfFocal', 'PsfZoom', 'PsfLog'):
                continue
            if isinstance(w, QComboBox):
                w.currentTextChanged.connect(lambda t: self.reTimer.start())
            elif isinstance(w, QCheckBox):
                w.toggled.connect(lambda t: self.reTimer.start())
            else:
                w.valueChanged.connect(lambda v: self.reTimer.start())
        if self.CAM is not None:
            self.CAM.signalData.connect(self.imageReceived)

    def presetChanged(self, init=False):
        preset = self.presetBox.currentText()
        custom = preset not in MLA_PRESETS
        for key in ('Pitch', 'Distance'):
            self.params[key].setEnabled(custom)
        if not custom and not init:
            pitch, dist = MLA_PRESETS[preset]
            self.params['Pitch'].setValue(pitch)
            self.params['Distance'].setValue(dist)
        if not custom:
            self.params['Distance'].setEnabled(True)  # distance : calibrated value kept editable
        if not getattr(self, 'expert', False):  # sensor locked outside the calibration mode
            for key in ('Pitch', 'Distance'):
                self.params[key].setEnabled(False)

    def lockCalibration(self):
        '''
        the calibration (sensor : MLA, pitch, distance, pixel ; reference : take, last image,
        load, none, radius of the reference wave) can be changed only in the calibration mode
        (password) ; the wavelength and 'Save as' stay free
        '''
        on = self.expert
        locked = [self.presetBox, self.params['Pixel'], self.params['Curv'],
                  self.takeRefButton, self.lastRefButton, self.loadRefButton, self.clearRefButton]
        for w in locked:
            w.setEnabled(on)
        self.presetChanged(init=True)  # pitch and distance : by the preset in calibration mode, locked otherwise
        tip = '' if on else 'locked : click "Calibration mode" (password) to change the calibration'
        for g in (self.sensorGroup, self.refGroup):
            g.setToolTip(tip)
            g.setTitle(g.title().split(' (')[0] + ('' if on else ' (locked)'))

    def prm(self, relative=True):
        '''analysis parameters ; relative mode : no reference sphere (it cancels), relative = date'''
        P = self.params
        remove = ([2, 3] if P['RemTilt'].isChecked() else []) + ([4] if P['RemDefocus'].isChecked() else [])
        prm = dict(pitch=P['Pitch'].value(), pixel=P['Pixel'].value(), distance=P['Distance'].value(),
                    lam=P['Lambda'].value(), thr=P['Thr'].value(), level=P['Level'].value(),
                    pupil=P['Pupil'].value(), method=P['Method'].currentText(), nbZer=P['NbZer'].value(),
                    radius=P['Radius'].value(), curvature=P['Curv'].value(), remove=remove,
                    recon=P['Recon'].currentText(),
                    userPupil=self.userPupil if P['PupilMode'].currentText() == 'user circle' else None)
        if relative and self.relRef is not None:
            prm.update(curvature=0, relative=self.relRef['relDate'])
        return prm

    # ----- user pupil (circle + cross on the camera image and in the Spots tab)
    def pupilModeWidget(self):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.combo('PupilMode', ['auto', 'user circle'], 'auto'), 1)
        self.resetCircleButton = QPushButton('Reset')
        self.resetCircleButton.setMaximumWidth(50)
        h.addWidget(self.resetCircleButton)
        return w

    def setupPupilROI(self):
        v = str(self.confValue('UserPupil', ''))
        try:
            cx, cy, r = (float(t) for t in v.split(';')[:3])
            self.userPupil = (cx, cy, r)
        except Exception:
            self.userPupil = None
        plots = [self.spotPlot]
        try:
            plots.append(self.CAM.visualisation.p1)
        except Exception:
            pass
        self.pupilROIs = []
        self.camPupilROIs = []  # those on the camera image : shown only with this window open
        pen = pg.mkPen('#00e5ff', width=2)
        for plot in plots:
            roi = pg.CircleROI([0, 0], [100, 100], pen=pen, hoverPen=pg.mkPen('y', width=2))
            roi.setZValue(30)
            cross = pg.ScatterPlotItem(symbol='+', size=40, pen=pen, brush=None)
            cross.setZValue(30)
            plot.addItem(roi)
            plot.addItem(cross)
            roi.sigRegionChanged.connect(self.pupilROIMoved)
            roi.sigRegionChangeFinished.connect(self.pupilROIFinished)
            self.pupilROIs.append((roi, cross))
            if plot is not self.spotPlot:
                self.camPupilROIs.append(roi)
        self.placePupilROI()
        self.showPupilROI()

    def setupCamAlign(self):
        '''
        circle of the hole (calibration) and cross on the light, as in the Alignment
        tab, also drawn on the camera image
        '''
        self.camAlign = None
        try:
            p1 = self.CAM.visualisation.p1
        except Exception:
            return
        circle = pg.PlotDataItem(pen=pg.mkPen('#ff5252', width=3))
        cross = pg.ScatterPlotItem(symbol='+', size=60, pen=None, brush=pg.mkBrush('#ff5252'))
        for it in (circle, cross):
            it.setZValue(31)
            it.setVisible(False)
            p1.addItem(it)
        self.camAlign = (circle, cross) + self.centerCross(p1)
        self.tabs.currentChanged.connect(lambda i: QtCore.QTimer.singleShot(0, self.showCamAlign))

    @staticmethod
    def centerCross(plot):
        '''dashed lines through the centre of the camera chip (placed by showLight)'''
        lines = (pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen('#ffd54f', width=2, style=QtCore.Qt.PenStyle.DashLine)),
                 pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen('#ffd54f', width=2, style=QtCore.Qt.PenStyle.DashLine)))
        for ln in lines:
            ln.setZValue(30)
            ln.setVisible(False)
            plot.addItem(ln, ignoreBounds=True)
        return lines

    def placeCenter(self, img):
        '''centre of the chip on the camera image and in the Alignment tab ; hidden without image'''
        lines = list(self.centerLines) + (list(self.camAlign[2:]) if self.camAlign is not None else [])
        for k, ln in enumerate(lines):
            if img is not None:
                ln.setPos((img.shape[0] - 1) / 2 if k % 2 == 0 else (img.shape[1] - 1) / 2)
            if ln in self.centerLines:
                ln.setVisible(img is not None)
        return None if img is None else ((img.shape[0] - 1) / 2, (img.shape[1] - 1) / 2)

    def showCamAlign(self):
        '''on the camera image only while the Alignment page is shown (tab or separate window)'''
        if self.camAlign is None:
            return
        on = self.isWinOpen and self.pages['Alignment'].isVisible()
        for it in self.camAlign:
            it.setVisible(on)

    def placePupilROI(self, source=None):
        '''
        all the circles (and crosses) on self.userPupil, except the one moved (source)
        '''
        if self.userPupil is None:
            return
        cx, cy, r = self.userPupil
        for roi, cross in self.pupilROIs:
            if roi is not source:
                roi.blockSignals(True)
                roi.setPos([cx - r, cy - r], update=False)
                roi.setSize([2 * r, 2 * r])
                roi.blockSignals(False)
            cross.setData([cx], [cy])

    def showPupilROI(self):
        on = self.params['PupilMode'].currentText() == 'user circle'
        if on and self.userPupil is None:
            self.resetPupilCircle()
        for roi, cross in self.pupilROIs:
            vis = on and (self.isWinOpen or roi not in self.camPupilROIs)
            roi.setVisible(vis)
            cross.setVisible(vis)

    def resetPupilCircle(self):
        '''
        circle on the current pupil (illuminated lenslets), or in the middle of the image
        '''
        res = self.result
        if res is not None:
            pix = res['prm']['pixel'] * 1e-6
            self.userPupil = (res['Xc'][0] / pix, res['Xc'][1] / pix, res['Rauto'] / pix)
        elif self.lastImage is not None:
            sh = self.lastImage.shape
            self.userPupil = (sh[0] / 2, sh[1] / 2, min(sh) / 4)
        else:
            self.userPupil = (2748, 1836, 1500)  # Alvium 1800 U-2050m full frame
        self.placePupilROI()
        self.savePupil()

    def pupilROIMoved(self, roi):
        pos, size = roi.pos(), roi.size()
        r = size[0] / 2
        self.userPupil = (pos[0] + r, pos[1] + r, r)
        self.placePupilROI(source=roi)

    def pupilROIFinished(self, roi):
        self.savePupil()

    def savePupil(self):
        if self.userPupil is not None:
            self.confSet('UserPupil', '%.2f;%.2f;%.2f' % self.userPupil)
        if self.params['PupilMode'].currentText() == 'user circle':
            self.reTimer.start()

    # ----- camera : Run / Snap / Stop from this window
    def cameraButtons(self):
        '''
        Run, Snap and Stop of the camera window, also here : each one clicks the camera's own
        button, so both windows stay in the same state ; enabled as the camera's ones
        (refreshed every 300 ms while this window is shown)
        '''
        hb = QHBoxLayout()
        self.camButtons = {}
        for key, text, icon, tip in (
                ('run', 'Run', 'iconPlay', 'continuous acquisition of the camera'),
                ('snap', 'Snap', 'iconSnap', 'one acquisition of the camera (nb of shots set in the camera window)'),
                ('stop', 'Stop', 'iconStop', 'stop the acquisition of the camera')):
            b = QPushButton(text)
            path = getattr(self.CAM, icon, None)
            if path:
                b.setIcon(QIcon(str(path)))
            b.setToolTip(tip)
            b.setMinimumHeight(32)
            b.clicked.connect(lambda checked=False, k=key: self.cameraClick(k))
            hb.addWidget(b)
            self.camButtons[key] = b
        self.camTimer = QtCore.QTimer(self)
        self.camTimer.timeout.connect(self.updateCameraButtons)
        self.camTimer.start(300)
        self.updateCameraButtons()
        return hb

    def cameraButton(self, key):
        '''the camera window's own button (None without camera)'''
        if not getattr(self.CAM, 'isConnected', False):
            return None
        return getattr(self.CAM, key + 'Button', None)

    def cameraClick(self, key):
        b = self.cameraButton(key)
        if b is not None and b.isEnabled():
            b.click()
        self.updateCameraButtons()

    def updateCameraButtons(self):
        for key, b in self.camButtons.items():
            cb = self.cameraButton(key)
            b.setEnabled(cb is not None and cb.isEnabled())

    def showEvent(self, event):
        self.isWinOpen = True
        self.showPupilROI()
        QtCore.QTimer.singleShot(0, self.showCamAlign)
        super().showEvent(event)

    # ----- images
    def winPref(self):
        try:
            return self.CAM.visualisation.winPref
        except Exception:
            return None

    def imageReceived(self, data):
        if not (self.isWinOpen and (self.liveBox.isChecked() or self.refWanted or self.relWanted or self.holeWanted)):
            return
        try:  # saturation level : bit depth of the camera pixel format
            self.satLevel = 2**int(self.CAM.CAM.camParameter['bitDepth']) - 1
        except Exception:
            self.satLevel = 255 if np.asarray(data).dtype == np.uint8 else None
        # same rotation as the visu display : x and y as displayed
        pref = self.winPref()
        rot = pref.rotateValue if pref is not None else 0
        self.acc.append(np.rot90(np.asarray(data, dtype=np.float32), rot))
        nb = self.params['NbAvg'].value()
        if len(self.acc) < nb:
            self.infoLabel.setText('image %d / %d' % (len(self.acc), nb))
            return
        img = self.acc[0] if nb == 1 else np.mean(self.acc, axis=0, dtype=np.float32)
        self.acc = []
        self.newImage(img)

    def newImage(self, img):
        self.lastImage = img
        if self.holeWanted:
            self.holeWanted = False
            self.recordHoleButton.setText('Record hole position')
            self.setCalHole(img)
        if self.refWanted:
            self.refWanted = False
            self.setRefButtons('Take reference')
            self.submit('ref', img)
        elif self.relWanted:
            self.relWanted = False
            self.takeRelButton.setText('Take as relative reference')
            self.submit('rel', img)
        else:
            self.submit('analyse', img)

    def openImage(self):
        try:
            path = str(self.CAM.conf.value(self.name + '/path'))
        except Exception:
            path = ''
        fname, _ = QFileDialog.getOpenFileName(self, 'Open Shack-Hartmann image', path,
                                               'Images (*.TIFF *.tif *.tiff *.png *.npy)')
        if not fname:
            return
        if fname.endswith('.npy'):
            raw = np.load(fname)
        else:
            from PIL import Image
            raw = np.rot90(np.array(Image.open(fname)), 3)  # as visu opens a TIFF
            if raw.ndim == 3:
                raw = raw.mean(2)
        self.satLevel = 255 if raw.dtype == np.uint8 else None
        img = raw.astype(np.float32)
        self.infoLabel.setText('image : ' + os.path.basename(fname))
        self.newImage(img)

    # ----- computation thread : one job at a time, the last request is kept
    def submit(self, kind, img):
        self.confSave()
        ref = self.relRef if (kind == 'analyse' and self.relRef is not None) else self.ref
        job = (kind, img, ref, self.prm(relative=(kind == 'analyse')))
        if self.thread.isRunning():
            if self.pending is None or self.pending[0] not in ('ref', 'rel'):  # do not drop a reference request
                self.pending = job
            return
        self.thread.job = job
        self.thread.start()

    def nextJob(self):
        if self.pending is not None:
            kind, img, _, _ = self.pending
            self.pending = None
            self.submit(kind, img)  # with the reference and parameters of now

    def reanalyse(self):
        if self.lastImage is not None:
            self.submit('analyse', self.lastImage)

    def jobError(self, txt):
        '''the image is displayed anyway (Spots tab) to see why the analysis failed'''
        hint = ''
        if 'spots detected' in txt or 'illuminated lenslets' in txt:
            hint = ('\nno spot grid in the image : diffuse light (each lenslet images the whole\n'
                    'room), beam off the sensor, or exposure too low / saturated')
        self.infoLabel.setText('error : ' + txt + hint)
        self.focusLabel.setText('no spots')
        self.focusLabel.setStyleSheet('color: orange')
        self.wfPlot.setTitle('no measurement : ' + txt)
        self.refScatter.setData([], [])
        self.vectors.setData([], [])
        self.pupilCurve.setData([], [])
        self.showImage()
        self.showLight()  # the light through the hole is measured even without spots

    def showImage(self):
        '''camera image (block maximum : the spots stay visible) in the Spots tab'''
        img = self.lastImage
        if img is None:
            return
        b = max(1, int(np.ceil(max(img.shape) / 1200)))
        nx, ny = img.shape[0] // b * b, img.shape[1] // b * b
        self.spotImage.setImage(img[:nx, :ny].reshape(nx // b, b, ny // b, b).max((1, 3)), autoLevels=True)
        self.spotImage.setRect(QtCore.QRectF(0, 0, nx, ny))

    def jobDone(self, out):
        kind, res = out
        if kind == 'light':
            self.lastLight = res
            self.lastTilt = None  # updated by the analysis of the same image
            self.showLight()
            return
        if kind == 'ref':
            self.setRef(res)
            # empty RefFile ('No reference' clicked before) : default file
            self.saveRef(str(self.confValue('RefFile', '') or self.defaultRefFile))
            self.submit('analyse', self.lastImage)
            return
        if kind == 'rel':
            self.setRelRef(res)
            return
        self.result = res
        self.saveButton.setEnabled(True)
        self.showResult(res)
        self.addHistory(res)
        self.showPSF(res)
        self.showFocus(res)
        self.showAlign(res)
        self.lastTilt = None if res['ideal'] else res['meanTilt']
        self.showLight()

    # ----- reference
    def takeRef(self):
        if self.refWanted:  # cancel
            self.refWanted = False
            self.setRefButtons('Take reference')
            return
        self.refWanted = True
        self.acc = []
        self.setRefButtons('Waiting image ... (cancel)')

    def setRefButtons(self, text):
        for b in (self.takeRefButton, self.calRefButton):
            b.setText(text)

    def lastImageRef(self):
        if self.lastImage is not None:
            self.submit('ref', self.lastImage)

    def setRef(self, ref):
        self.ref = ref
        if getattr(self, 'relRef', None) is not None:  # measured with the former absolute reference
            self.setRelRef(None, reanalyse=False)
        if ref is None:
            self.refLabel.setText('no reference : ideal grid (nominal pitch), tilts lost')
            self.refLabel.setStyleSheet('color: orange')
            self.updateCalLabels()
            return
        txt = '%d lenslets, %s\npitch %.1f um, pixel %.2f um, rotation %.2f°' % (
            len(ref['g']), ref['date'], ref['pitch'], ref['pixel'], np.degrees(ref['theta']))
        prm = self.prm()
        if abs(ref['pitch'] - prm['pitch']) > 1e-6 or abs(ref['pixel'] - prm['pixel']) > 1e-6:
            txt += '\nWARNING : taken with another pitch / pixel'
            self.refLabel.setStyleSheet('color: orange')
        else:
            self.refLabel.setStyleSheet('')
        self.refLabel.setText(txt)
        self.updateCalLabels()

    # ----- relative reference
    def takeRelRef(self):
        if self.relWanted:  # cancel
            self.relWanted = False
            self.takeRelButton.setText('Take as relative reference')
            return
        self.relWanted = True
        self.acc = []
        self.takeRelButton.setText('Waiting image ... (cancel)')

    def lastImageRelRef(self):
        if self.lastImage is not None:
            self.submit('rel', self.lastImage)

    def setRelRef(self, rel, reanalyse=True):
        '''rel : from makeRelative, None : back to absolute measurements'''
        self.relRef = rel
        self.absButton.setEnabled(rel is not None)
        if rel is None:
            self.relLabel.setText('absolute measurement')
            self.relLabel.setStyleSheet('')
        else:
            self.relLabel.setText('RELATIVE to the image of %s (%d lenslets)\nwavefront = image - rel. ref.'
                                  % (rel['relDate'][11:], rel['relLenslets']))
            self.relLabel.setStyleSheet('color: #4fc3f7')
        if reanalyse:
            self.reanalyse()

    def saveRef(self, fname):
        if self.ref is None or not fname:
            return
        r = self.ref
        np.savez(fname, g=r['g'], P=r['P'], I=r['I'], theta=r['theta'], shape=r['shape'],
                 pitch=r['pitch'], pixel=r['pixel'], date=r['date'])
        self.confSet('RefFile', fname)
        self.refLabel.setText(self.refLabel.text() + '\nsaved : ' + os.path.basename(fname))
        self.refLabel.setToolTip(fname)

    def saveRefAs(self):
        if self.ref is None:
            return
        fname, _ = QFileDialog.getSaveFileName(self, 'Save the reference', self.defaultRefFile, 'numpy (*.npz)')
        if fname:
            self.saveRef(fname if fname.endswith('.npz') else fname + '.npz')

    def loadRef(self, fname=None, quiet=False):
        if fname is None:
            fname, _ = QFileDialog.getOpenFileName(self, 'Load a reference', os.path.dirname(self.defaultRefFile),
                                                   'numpy (*.npz)')
            if not fname:
                return
        try:
            f = np.load(fname)
            ref = dict(g=f['g'], P=f['P'], I=f['I'], theta=float(f['theta']), shape=tuple(f['shape']),
                       pitch=float(f['pitch']), pixel=float(f['pixel']), date=str(f['date']), ideal=False)
        except Exception as e:
            if not quiet:
                self.infoLabel.setText('error reference : %s' % e)
            self.setRef(None)
            return
        self.confSet('RefFile', fname)
        self.setRef(ref)
        self.refLabel.setText(self.refLabel.text() + '\nfile : ' + os.path.basename(fname))
        self.refLabel.setToolTip(fname)
        self.reanalyse()

    def clearRef(self):
        self.setRef(None)
        self.confSet('RefFile', '')
        self.reanalyse()

    # ----- display
    def unit(self, prm):
        name = self.params['Unit'].currentText()
        f = UNITS[name]
        if f is None:
            return prm['lam'] * 1e-9, 'λ'
        return f, name

    def plotUnit(self, box, lam_nm):
        f = PLOT_UNITS[box.currentText()]
        return (lam_nm * 1e-9, 'λ') if f is None else (f, box.currentText())

    def showResult(self, res):
        prm = res['prm']
        f, uname = self.unit(prm)
        lam = prm['lam'] * 1e-9
        c = res['coeffs']
        rem = ', '.join(zernikeName(j) for j in res['remove'])

        # wavefront map
        if self.reconBox.currentText() == 'zonal':
            W, rect = res['Wzonal'], res['zonalRect']
            rms, pv = res['rmsZonal'], res['pvZonal']
        else:
            W = res['Wmodal']
            R = res['R']
            rect = (-R, -R, 2 * R, 2 * R)
            rms, pv = res['rmsModal'], res['pvModal']
        Wd = W / f
        self.wfImage.setImage(Wd, autoLevels=False)
        self.wfImage.setRect(QtCore.QRectF(*[r * 1e3 for r in rect]))
        m = np.nanmax(np.abs(Wd)) if np.isfinite(Wd).any() else 1
        self.wfBar.setLevels((-m, m) if m > 0 else (-1, 1))
        self.wfPlot.setTitle('%s  rms %.3g %s  PV %.3g %s%s' % (
            self.reconBox.currentText(), rms / f, uname, pv / f, uname, ('   (removed : %s)' % rem) if rem else ''))
        rel = prm.get('relative')
        self.wfSummary.setText('%srms %.4g %s     PV %.4g %s' % ('RELATIVE   ' if rel else '', rms / f, uname, pv / f, uname))
        self.wfSummary.setToolTip('wavefront %s%s' % (self.reconBox.currentText(), (', without ' + rem) if rem else ''))

        self.showZernike(res)

        # info
        Rc = res['curvature']
        txt = ('RELATIVE   to the image of %s (difference)\n' % rel) if rel else ''
        txt += 'lenslets   %d / %d (ref.)\n' % (res['nbValid'], res['nbRef'])
        txt += 'pupil      center %.3f , %.3f mm\n' % (res['Xc'][0] * 1e3, res['Xc'][1] * 1e3)
        txt += '           diameter %.2f mm (same area)\n' % (2e3 * res['Rauto'])
        if prm.get('userPupil'):
            txt += '           user circle, diameter %.2f mm\n' % (2e3 * res['R'])
        if res['ideal']:
            txt += 'tilt       lost (no reference)\n'
        else:
            txt += 'tilt       x %.1f , y %.1f urad\n' % (res['tilt'][0] * 1e6, res['tilt'][1] * 1e6)
        txt += 'curvature  %s (mean)\n' % fmtRadius(Rc)
        pc = res.get('principal')
        if pc is not None:
            txt += '           Rmin %s (axis %+.1f° from x), Rmax %s\n' % (fmtRadius(pc['Rmin']), pc['axis'], fmtRadius(pc['Rmax']))
            txt += '           focal lines %s apart, cylinder %.4g m-1\n' % (fmtRadius(pc['sep']), pc['cylinder'])
        txt += 'rms        %.3g %s Zernike, %.3g %s zonal\n' % (res['rmsModal'] / f, uname, res['rmsZonal'] / f, uname)
        txt += '           %.4f wave (Zernike)\n' % (res['rmsModal'] / lam)
        txt += 'slope fit  residual %.3g urad\n' % (res['residual'] * 1e6)
        txt += 'time       %.0f ms' % (res['time'] * 1e3)
        warning = res.get('warning', '')
        if warning:
            txt = 'WARNING    ' + warning.replace(' -> ', '\n           -> ') + '\n\n' + txt
        self.infoLabel.setText(txt)
        self.infoLabel.setStyleSheet('color: #ff5252' if warning else '')
        if warning:
            self.wfSummary.setText(self.wfSummary.text() + '     WRONG ? use Method = tracking')
        self.wfSummary.setStyleSheet('font-size: 16px; font-weight: bold; color: %s' % ('#ff5252' if warning else '#ffd54f'))
        self.wfSummary.setToolTip(warning or self.wfSummary.toolTip())

        # spots
        self.showImage()
        Pref, pos = res['Pref'], res['pos']
        self.refScatter.setData(Pref[:, 0], Pref[:, 1])
        end = Pref + self.gainBox.value() * (pos - Pref)
        xy = np.empty((2 * len(Pref), 2))
        xy[0::2], xy[1::2] = Pref, end
        self.vectors.setData(xy[:, 0], xy[:, 1])
        pix = prm['pixel'] * 1e-6
        t = np.linspace(0, 2 * np.pi, 200)
        self.pupilCurve.setData((res['Xc'][0] + res['R'] * np.cos(t)) / pix, (res['Xc'][1] + res['R'] * np.sin(t)) / pix)

    def showZernike(self, res):
        prm = res['prm']
        f, uname = self.plotUnit(self.zerUnitBox, prm['lam'])
        lam = prm['lam'] * 1e-9
        c = res['coeffs']
        js = np.arange(2, len(c))
        sg = res['sigma']
        self.zerPlot.clear()
        brushes = ['#757575' if j in res['remove'] else '#29b6f6' for j in js]
        self.zerPlot.addItem(pg.BarGraphItem(x=js, height=c[js] / f, width=0.7, brushes=brushes))
        self.zerPlot.addItem(pg.ErrorBarItem(x=js.astype(float), y=c[js] / f, height=2 * sg[js] / f,
                                             beam=0.3, pen=pg.mkPen('w', width=1)))
        self.zerPlot.getAxis('bottom').setTicks([[(int(j), str(j)) for j in js]])
        # value of each coefficient written on its bar
        # (only the significant ones : > 2 % of the largest, the table gives all of them)
        fs = 9 if len(js) <= 20 else 7
        vmax = np.max(np.abs(c[js] / f)) or 1.
        dec = int(max(0, 2 - np.floor(np.log10(vmax))))
        for j in js:
            v = c[j] / f
            if abs(v) < 0.02 * vmax:
                continue
            t = pg.TextItem('%.*f' % (dec, v), color='#757575' if j in res['remove'] else '#e0e0e0',
                            anchor=(0.5, 1.1) if v >= 0 else (0.5, -0.1), angle=0 if len(js) <= 20 else 90)
            ft = t.textItem.font()
            ft.setPointSize(fs)
            t.setFont(ft)
            t.setPos(float(j), v)
            self.zerPlot.addItem(t)
        ymin, ymax = min(0, np.min(c[js] / f)), max(0, np.max(c[js] / f))
        pad = 0.12 * (ymax - ymin or 1)
        self.zerPlot.setYRange(ymin - (pad if ymin < 0 else 0), ymax + pad)
        self.zerPlot.setLabel('left', 'rms (%s)' % uname)
        rem = ', '.join(zernikeName(j) for j in res['remove'])
        self.zerSummary.setText('wavefront  rms %.4g %s     PV %.4g %s     Strehl %.3f' % (
            res['rmsModal'] / f, uname, res['pvModal'] / f, uname, np.exp(-(2 * np.pi * res['rmsModal'] / lam)**2)))
        self.zerSummary.setToolTip('sum of the fitted Zernike%s' % ((', without ' + rem) if rem else ''))
        txt = '%s fit (%s)\n' % (res['modal'], 'mean gradient over the sub-pupils' if res['modal'] == 'Zernike'
                                  else 'derivatives at the lenslet centers')
        f2, u2 = (1e-9, 'nm') if uname == 'λ' else (lam, 'λ')  # second column : the other unit
        txt += ' j  %-16s %10s %9s %9s\n' % ('', 'rms ' + uname, u2, '+/- ' + uname)
        for j in js:
            txt += '%2d  %-16s %10.4g %9.4g %9.2g%s\n' % (j, zernikeName(j), c[j] / f, c[j] / f2, sg[j] / f,
                                                         '  removed' if j in res['remove'] else '')
        T = self.zerTable
        T.setRowCount(len(js))
        T.setHorizontalHeaderLabels(['j', 'Zernike', uname, u2, '± ' + uname])
        right_ = QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        for r, j in enumerate(js):
            removed = j in res['remove']
            cells = [str(j), zernikeName(j) + (' (removed)' if removed else ''),
                     '%.4g' % (c[j] / f), '%.4g' % (c[j] / f2), '%.2g' % (sg[j] / f)]
            for k, t in enumerate(cells):
                it = QTableWidgetItem(t)
                if k != 1:
                    it.setTextAlignment(right_)
                if removed:
                    it.setForeground(QColor('#757575'))
                T.setItem(r, k, it)
        tableTxt = txt
        txt = txt.split('\n')[0] + '\n'  # name of the fit
        txt += 'rms (without removed)  %10.4g %s\n' % (res['rmsModal'] / f, uname)
        txt += 'PV  (without removed)  %10.4g %s\n' % (res['pvModal'] / f, uname)
        txt += 'Strehl (Marechal)      %10.3f\n' % np.exp(-(2 * np.pi * res['rmsModal'] / lam)**2)
        txt += 'Zernike radius         %10.3f mm (%s)\n' % (res['R'] * 1e3, 'manual' if prm['radius'] > 0 else 'auto')
        txt += '+/- : 1 sigma, slope noise %.3g urad (fit residual)\n' % (res['residual'] * 1e6)
        if res['modal'] == 'Cubalchini':
            jh, jf, C = res['fits']['Cubalchini']['coupling']
            txt += '\ncross coupling : 1 of a not estimated mode\n'
            txt += 'is seen as (largest estimated mode)\n'
            for k, j in enumerate(jh):
                i = int(np.argmax(np.abs(C[:, k])))
                txt += '  Z%-3d -> %+6.3f Z%-3d %s\n' % (j, C[i, k], jf[i], zernikeName(int(jf[i])))
            other = res['fits']['Zernike']['coeffs']
            txt += '\ndifference with the sub-pupil fit %.3g %s rms\n' % (
                np.sqrt(np.sum((c[js] - other[js])**2)) / f, uname)
        self.zerLabel.setPlainText(txt)
        self.zerText = tableTxt + '\n' + txt  # for the saved file

    def showPSF(self, res):
        '''
        pupil intensity (from the spot energies) and PSF = |FFT(pupil field)|^2
        '''
        if res is None:
            return
        P = res.get('psf')
        if P is None:
            self.psfSummary.setText('PSF : %s' % res.get('psfError', 'not computed'))
            return
        lam, D = P['lam'], P['D']
        F = self.params['PsfFocal'].value() * 1e-3
        scale, u = (F * 1e6, 'um') if F > 0 else (1e6, 'urad')  # angle (rad) -> display unit
        # pupil intensity
        xs, ys = P['pupilX'], P['pupilY']
        dx = xs[1] - xs[0]
        self.pupImage.setImage(P['pupilI'], levels=(0, 1))
        self.pupImage.setRect(QtCore.QRectF((xs[0] - dx / 2) * 1e3, (ys[0] - dx / 2) * 1e3,
                                            len(xs) * dx * 1e3, len(ys) * dx * 1e3))
        # PSF around its peak
        psf, psf0 = P['psf'], P['psf0']
        N = psf.shape[0]
        c0 = N // 2  # optical axis (zero frequency)
        dth = P['dtheta']
        h = int(min(N // 2 - 1, max(4, self.params['PsfZoom'].value() * lam / D / dth)))
        pk = [int(np.clip(v, h, N - h - 1)) for v in P['peak']]
        crop = psf[pk[0] - h:pk[0] + h + 1, pk[1] - h:pk[1] + h + 1]
        if self.params['PsfLog'].isChecked():
            img, lev = np.log10(np.maximum(crop, 1e-6)), (-5, 0)
            self.psfBar.setLevels(lev)
        else:
            img, lev = crop, (0, max(float(crop.max()), 1e-6))
            self.psfBar.setLevels(lev)
        self.psfImage.setImage(img, levels=lev)
        x0 = (pk[0] - h - c0 - 0.5) * dth * scale
        y0 = (pk[1] - h - c0 - 0.5) * dth * scale
        self.psfImage.setRect(QtCore.QRectF(x0, y0, (2 * h + 1) * dth * scale, (2 * h + 1) * dth * scale))
        self.psfPlot.setLabel('bottom', 'x (%s)' % u)
        self.psfPlot.setLabel('left', 'y (%s)' % u)
        self.psfPlot.setTitle('PSF' + (' (log10)' if self.params['PsfLog'].isChecked() else ''))
        # cuts (relative to the peak)
        t = (np.arange(-h, h + 1)) * dth * scale
        cx = psf[pk[0] - h:pk[0] + h + 1, pk[1]]
        cy = psf[pk[0], pk[1] - h:pk[1] + h + 1]
        c00 = psf0[c0 - h:c0 + h + 1, c0]
        self.cutX.setData(t, cx)
        self.cutY.setData(t, cy)
        self.cut0.setData(t, c00)
        self.cutPlot.setLabel('bottom', 'position relative to the peak (%s)' % u)
        self.cutPlot.setLogMode(y=self.params['PsfLog'].isChecked())
        # numbers
        fx = fwhm1d(psf[:, pk[1]], dth) * scale
        fy = fwhm1d(psf[pk[0], :], dth) * scale
        f0 = fwhm1d(psf0[:, c0], dth) * scale
        strehlM = np.exp(-(2 * np.pi * res['rmsModal'] / lam)**2)
        self.psfSummary.setText('Strehl %.3f     FWHM %.3g x %.3g %s   (diffraction %.3g %s)' % (
            P['strehl'], fx, fy, u, f0, u))
        rem = ', '.join(zernikeName(j) for j in res['remove'])
        txt = 'wavefront : %s%s      pupil diameter D %.2f mm (same area)      lambda/D %.3g %s\n' % (
            res['prm'].get('recon', 'Zernike'), (', without ' + rem) if rem else '', D * 1e3, lam / D * scale, u)
        txt += 'Strehl : peak of the PSF / peak of the diffraction limited PSF (same pupil intensity) = %.3f' \
               '   (Marechal exp(-(2 pi rms/lambda)^2) = %.3f)\n' % (P['strehl'], strehlM)
        txt += 'peak position x %.3g , y %.3g %s from the axis' % ((P['peak'][0] - c0) * dth * scale,
                                                                (P['peak'][1] - c0) * dth * scale, u)
        self.psfInfo.setText(txt)

    def addHistory(self, res):
        self.shot += 1
        self.history.append(dict(shot=self.shot, rmsM=res['rmsModal'], rmsZ=res['rmsZonal'],
                                 pvM=res['pvModal'], pvZ=res['pvZonal'], c=np.array(res['coeffs'])))
        self.updateZerList(len(res['coeffs']) - 1)
        self.plotHistory()

    def updateZerList(self, nbZer):
        '''
        list of the Zernike (checkable) : rebuilt when the number of Zernike changes
        '''
        if self.zerList.count() == nbZer - 1:
            return
        self.zerList.blockSignals(True)
        self.zerList.clear()
        for j in range(2, nbZer + 1):
            it = QListWidgetItem('%2d  %s' % (j, zernikeName(j)))
            it.setFlags(it.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.CheckState.Checked if j in self.zerChecked else QtCore.Qt.CheckState.Unchecked)
            it.setData(QtCore.Qt.ItemDataRole.UserRole, j)
            self.zerList.addItem(it)
        self.zerList.blockSignals(False)

    def zerListChanged(self, item):
        j = item.data(QtCore.Qt.ItemDataRole.UserRole)
        if item.checkState() == QtCore.Qt.CheckState.Checked:
            self.zerChecked.add(j)
        else:
            self.zerChecked.discard(j)
        self.confSet('HistZer', ';'.join(str(v) for v in sorted(self.zerChecked)))
        self.plotHistory()

    def plotHistory(self):
        self.zerHistPlot.clear()
        self.zerStdPlot.clear()
        if not self.history:
            for c in (self.histModal, self.histZonal, self.pvModal, self.pvZonal):
                c.setData([], [])
            self.histLabel.setText('no measurement')
            return
        lam = self.params['Lambda'].value() if self.result is None else self.result['prm']['lam']
        f, uname = self.plotUnit(self.histUnitBox, lam)
        H = list(self.history)
        x = np.array([h['shot'] for h in H])
        col = {k: np.array([h[k] for h in H]) / f for k in ('rmsM', 'rmsZ', 'pvM', 'pvZ')}
        self.histModal.setData(x, col['rmsM'])
        self.histZonal.setData(x, col['rmsZ'])
        self.pvModal.setData(x, col['pvM'])
        self.pvZonal.setData(x, col['pvZ'])
        for pl, name in ((self.histPlot, 'rms'), (self.pvPlot, 'PV')):
            pl.setLabel('left', '%s (%s)' % (name, uname))
        # Zernike : matrix shots x modes (modes absent of a shot : nan)
        nz = max(len(h['c']) for h in H)
        C = np.full((len(H), nz), np.nan)
        for k, h in enumerate(H):
            C[k, :len(h['c'])] = h['c']
        C /= f
        js = np.arange(2, nz)
        for k, j in enumerate(sorted(v for v in self.zerChecked if v < nz)):
            color = pg.intColor(k, hues=9, values=1, maxValue=255, minValue=150)
            self.zerHistPlot.plot(x, C[:, j], pen=pg.mkPen(color, width=2), symbol='o', symbolSize=4,
                                  symbolBrush=color, name='Z%d %s' % (j, zernikeName(j)), connect='finite')
        self.zerHistPlot.setLabel('left', 'coefficient (%s rms)' % uname)
        removed = self.result['remove'] if self.result is not None else []
        if len(H) > 1:
            sd = np.nanstd(C[:, js], axis=0)
            brushes = ['#757575' if j in removed else ('#ffd54f' if j in self.zerChecked else '#29b6f6') for j in js]
            self.zerStdPlot.addItem(pg.BarGraphItem(x=js, height=np.nan_to_num(sd), width=0.7, brushes=brushes))
            self.zerStdPlot.getAxis('bottom').setTicks([[(int(j), str(j)) for j in js]])
        self.zerStdPlot.setLabel('left', 'std (%s rms)' % uname)
        # statistics
        def st(v):
            return '%9.4g %9.4g %9.3g' % (v[-1], v.mean(), v.std())
        txt = '%d shots    %-16s %9s %9s %9s\n' % (len(H), '(%s)' % uname, 'last', 'mean', 'std')
        txt += '           rms Zernike      %s\n' % st(col['rmsM'])
        txt += '           rms zonal        %s\n' % st(col['rmsZ'])
        txt += '           PV  Zernike      %s\n' % st(col['pvM'])
        txt += '           PV  zonal        %s' % st(col['pvZ'])
        if removed:
            txt += '\n(removed : %s)' % ', '.join(zernikeName(j) for j in removed)
        self.histLabel.setText(txt)

    def clearHistory(self):
        self.history.clear()
        self.shot = 0
        self.plotHistory()

    def spacingText(self, res):
        '''
        spacing of the spots (affine grid fitted on the spots of the image) and its
        ratio to the lenslet pitch. With a point source at a distance L from the MLA
        (curvature L in mm) : spacing = pitch (1 + d / L), d = MLA - sensor distance
        -> d = L (ratio - 1), to compare with the distance used for the slopes
        '''
        prm = res['prm']
        grid = res.get('grid')
        if not grid:
            return ''
        sx, sy = grid['pitch']
        nominal = prm['pitch'] / prm['pixel']
        mean = (sx + sy) / 2
        ratio = mean / nominal
        txt = 'spacing     %.3f x %.3f px  (mean %.3f px = %.2f um)\n' % (sx, sy, mean, mean * prm['pixel'])
        txt += 'pitch       %.3f px   ratio %.5f\n' % (nominal, ratio)
        L = prm['curvature']
        if L > 0:
            txt += 'distance    %.2f mm from spacing (L = %.0f mm)   used : %.2f mm\n' % (
                L * (ratio - 1), L, prm['distance'])
            txt += 'expected    %.3f px for d = %.2f mm\n' % (nominal * (1 + prm['distance'] / L), prm['distance'])
        else:
            txt += 'distance    set the curvature (point source distance) to get d\n'
        return txt

    # ----- calibration of the distance MLA - sensor with a point source at several distances
    def calDistAddPoint(self):
        res = getattr(self, 'result', None)
        if not res or not res.get('grid'):
            QMessageBox.warning(self, 'Distance calibration', 'no analysed image')
            return
        sx, sy = res['grid']['pitch']
        nominal = res['prm']['pitch'] / res['prm']['pixel']
        self.calDistPoints.append((self.calDistSpin.value(), (sx + sy) / 2, nominal))
        self.calDistUpdate()

    @staticmethod
    def calDistCompute(points):
        '''
        points : (reading mm, spacing px, nominal px). spacing / nominal = 1 + d / (reading + offset)
        y = 1 / (ratio - 1) = reading / d + offset / d : linear fit
        1 point : offset = 0 (reading = distance source - MLA)
        returns d (mm), offset (mm), residuals of y, rms of d/L residual
        '''
        Lr = np.array([p[0] for p in points], float)
        ratio = np.array([p[1] / p[2] for p in points], float)
        y = 1 / (ratio - 1)
        if len(points) == 1:
            return dict(d=Lr[0] / y[0], offset=0., y=y, Lr=Lr, a=1 / (Lr[0] / y[0]), b=0., resid=np.zeros(1), sd=np.nan)
        A = np.c_[Lr, np.ones(len(Lr))]
        (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ (a, b)
        sd = np.nan
        if len(points) > 2:
            s2 = np.sum(resid**2) / (len(points) - 2)
            cov = s2 * np.linalg.inv(A.T @ A)
            sd = np.sqrt(cov[0, 0]) / a**2  # error on d = 1/a
        return dict(d=1 / a, offset=b / a, y=y, Lr=Lr, a=a, b=b, resid=resid, sd=sd)

    def calDistUpdate(self):
        pts = self.calDistPoints
        if not pts:
            self.calDistLabel.setText('')
            self.calDistScatter.setData([], [])
            self.calDistLine.setData([], [])
            self.calDistApply.setEnabled(False)
            self.calDistFit = None
            return
        fit = self.calDistCompute(pts)
        self.calDistFit = fit
        txt = ' reading(mm)  spacing(px)  ratio-1   resid\n'
        for (L, s, n), r in zip(pts, fit['resid']):
            txt += ' %10.1f  %10.3f   %.5f  %+.2f\n' % (L, s, s / n - 1, r)
        txt += '\nd = %.3f mm%s' % (fit['d'], ('  +- %.3f' % fit['sd']) if np.isfinite(fit['sd']) else '')
        if len(pts) == 1:
            txt += '\n(1 point : reading = distance source - MLA)'
        else:
            txt += '\noffset = %.1f mm (distance source - MLA = reading + offset)' % fit['offset']
        txt += '\nused for the slopes : %.3f mm' % self.params['Distance'].value()
        self.calDistLabel.setText(txt)
        self.calDistScatter.setData(fit['Lr'], fit['y'])
        x = np.array([fit['Lr'].min(), fit['Lr'].max()])
        self.calDistLine.setData(x, fit['a'] * x + fit['b'])
        self.calDistApply.setEnabled(bool(np.isfinite(fit['d']) and fit['d'] > 0))

    def calDistUse(self):
        if self.calDistFit is None:
            return
        self.params['Distance'].setValue(round(float(self.calDistFit['d']), 3))
        self.confSave()
        self.calDistUpdate()

    def showFocus(self, res):
        '''
        focus indicator : median FWHM of the spots (history), peak and saturation
        diffraction FWHM : 0.886 lambda f / a for a square lens of side a (~0.98 pitch),
        1.03 lambda f / D for a round lens (MLA150 : D ~ 0.97 pitch)
        '''
        prm = res['prm']
        f = res['fwhm'][np.isfinite(res['fwhm'])]
        if len(f) == 0:
            return
        med = np.median(f)
        k = 1.06 if self.presetBox.currentText().startswith('MLA150') else 0.90
        diff = k * prm['lam'] * 1e-9 * prm['distance'] * 1e-3 / (prm['pitch'] * 1e-6) / (prm['pixel'] * 1e-6)
        self.fwhmHistory.append(med)
        self.fwhmCurve.setData(np.arange(len(self.fwhmHistory)), np.array(self.fwhmHistory))
        self.diffLine.setValue(diff)
        peaks = res['peaks']
        sat = self.satLevel
        nSat = int(np.sum(peaks >= 0.99 * sat)) if sat else 0
        txt = 'spot FWHM   %.1f px  (%.0f um)\n' % (med, med * prm['pixel'])
        txt += 'diffraction %.1f px   spread 10-90%% : %.1f px\n' % (diff, np.percentile(f, 90) - np.percentile(f, 10))
        txt += 'peak        median %.0f   max %.0f%s\n' % (np.median(peaks), peaks.max(), (' / %d' % sat) if sat else '')
        txt += self.spacingText(res)
        wide = med > 0.4 * prm['pitch'] / prm['pixel']
        if nSat:
            txt += 'SATURATION : %d / %d spots' % (nSat, len(peaks))
            self.focusLabel.setStyleSheet('color: #ff5252')
        elif wide:
            txt += 'spots very wide : diffuse light or far from focus\nwavefront not reliable'
            self.focusLabel.setStyleSheet('color: orange')
            self.infoLabel.setText(self.infoLabel.text() + '\nWARNING : spots very wide (diffuse light ?)')
        else:
            if sat and peaks.max() < 0.25 * sat:
                txt += 'signal low : increase exposure or gain'
                self.focusLabel.setStyleSheet('color: orange')
            else:
                txt += 'no saturation'
                self.focusLabel.setStyleSheet('')
        self.focusLabel.setText(txt)
        self.infoLabel.setText(self.infoLabel.text() + '\nspot FWHM  %.1f px%s' % (med, ', SATURATED' if nSat else ''))

    def showAlign(self, res):
        '''
        rotation of the spot grid relative to the pixels : tilt of the columns
        (from the vertical) and of the rows (from the horizontal), measured pitch
        '''
        gr = res['grid']
        prm = res['prm']
        col, row = np.degrees(gr['colTilt']), np.degrees(gr['rowTilt'])
        nominal = prm['pitch'] / prm['pixel']
        # offset accumulated over the height of the spot field
        height = np.ptp(gr['y'])
        shift = height * np.tan(gr['colTilt'])
        txt = 'column tilt  %+.3f deg   (%s)\n' % (col, 'top leans right' if col > 0 else 'top leans left')
        txt += 'row tilt     %+.3f deg   (%s)\n' % (row, 'right side higher' if row > 0 else 'right side lower')
        txt += 'x shift over the %.0f px of the field : %+.1f px\n' % (height, shift)
        txt += 'pitch x %.2f  y %.2f px   (nominal %.2f)   fit rms %.2f px' % (
            gr['pitch'][0], gr['pitch'][1], nominal, gr['rms'])
        ok = abs(shift) < 1
        self.alignLabel.setStyleSheet('color: #66bb6a' if ok else '')
        self.alignLabel.setText(txt + ('\nALIGNED (< 1 px over the field)' if ok else ''))
        self.colScatter.setData(gr['y'], gr['dx'])
        ys = np.array([gr['y'].min(), gr['y'].max()])
        b = np.polyfit(gr['y'], gr['dx'], 1)
        self.colLine.setData(ys, np.polyval(b, ys))
        self.angleHistory.append(col)
        self.angleCurve.setData(np.arange(len(self.angleHistory)), np.array(self.angleHistory))

    # ----- calibration hole and alignment
    def holeMm(self, center, radius, shape):
        '''center (mm, from the sensor center) and diameter (mm)'''
        pix = self.params['Pixel'].value() * 1e-3
        return ((center[0] - (shape[0] - 1) / 2) * pix, (center[1] - (shape[1] - 1) / 2) * pix, 2 * radius * pix)

    def loadCalHole(self):
        '''calibration hole : cx;cy;r (pixels) ;sx;sy (image shape) ; date'''
        try:
            v = str(self.confValue('CalHole', '')).split(';')
            C = dict(center=(float(v[0]), float(v[1])), radius=float(v[2]), shape=(int(v[3]), int(v[4])), date=v[5])
        except Exception:
            C = None
        return C

    def recordHole(self):
        '''the next (averaged) image : light through the hole -> calibration position'''
        if self.holeWanted:  # cancel
            self.holeWanted = False
            self.recordHoleButton.setText('Record hole position')
            return
        self.holeWanted = True
        self.acc = []
        self.recordHoleButton.setText('Waiting image ... (cancel)')

    def setCalHole(self, img):
        L = lightCentroid(img, self.params['Pitch'].value() / self.params['Pixel'].value())
        if L is None:
            self.calHoleLabel.setText('no light found : not recorded')
            self.calHoleLabel.setStyleSheet('color: orange')
            return
        self.calHole = dict(center=L['center'], radius=L['radius'], shape=tuple(L['shape']),
                            date=time.strftime('%Y-%m-%d %H:%M'))
        C = self.calHole
        self.confSet('CalHole', '%.2f;%.2f;%.2f;%d;%d;%s' % (C['center'][0], C['center'][1], C['radius'],
                                                           C['shape'][0], C['shape'][1], C['date']))
        self.updateCalLabels()
        self.showLight()

    def updateCalLabels(self):
        C = self.calHole
        if C is None:
            self.calHoleLabel.setText('not recorded')
            self.calHoleLabel.setStyleSheet('color: orange')
        else:
            x, y, d = self.holeMm(C['center'], C['radius'], C['shape'])
            self.calHoleLabel.setText('recorded %s : center x %+.3f  y %+.3f mm, diameter %.2f mm' % (C['date'], x, y, d))
            self.calHoleLabel.setStyleSheet('color: #66bb6a')
        if hasattr(self, 'calRefLabel'):
            self.calRefLabel.setText(self.refLabel.text())
            self.calRefLabel.setStyleSheet('color: orange' if self.ref is None else 'color: #66bb6a')

    def showLight(self):
        '''Alignment tab : circle = hole at the calibration, cross = centroid of the light now'''
        L, C, img = self.lastLight, self.calHole, self.lastImage
        pix = self.params['Pixel'].value()
        t = np.linspace(0, 2 * np.pi, 200)
        if C is not None and img is not None and tuple(C['shape']) != tuple(img.shape):
            self.alignHoleLabel.setText('calibration recorded with another image size : record the hole again')
            self.alignHoleLabel.setStyleSheet('color: orange')
            if self.camAlign is not None:
                for it in self.camAlign[:2]:
                    it.setData([], [])
            return
        # image around the hole
        ref = C if C is not None else L
        if img is not None and ref is not None:
            half = max(3 * ref['radius'], 2 * self.params['Pitch'].value() / pix)
            i0, i1 = int(max(ref['center'][0] - half, 0)), int(min(ref['center'][0] + half, img.shape[0]))
            j0, j1 = int(max(ref['center'][1] - half, 0)), int(min(ref['center'][1] + half, img.shape[1]))
            crop = img[i0:i1, j0:j1]
            b = max(1, int(np.ceil(max(crop.shape) / 500)))
            nx, ny = crop.shape[0] // b * b, crop.shape[1] // b * b
            if nx > 0 and ny > 0:
                self.holeImage.setImage(crop[:nx, :ny].reshape(nx // b, b, ny // b, b).max((1, 3)), autoLevels=True)
                self.holeImage.setRect(QtCore.QRectF(i0, j0, nx, ny))
        camCircle, camCross = self.camAlign[:2] if self.camAlign is not None else (None, None)
        O = self.placeCenter(img)
        for circle in (self.calCircle, self.holeCurve, camCircle):
            if circle is None:
                continue
            if C is None:
                circle.setData([], [])
            else:
                cx, cy, r = C['center'][0], C['center'][1], C['radius']
                circle.setData(cx + r * np.cos(t), cy + r * np.sin(t))
        for cross in (self.crossItem, camCross):
            if cross is None:
                continue
            if L is None:
                cross.setData([], [])
            else:
                cross.setData([L['center'][0]], [L['center'][1]])
        tiltTxt = '' if self.lastTilt is None else '\ntilt  x %+.1f  y %+.1f urad (relative to the reference)' % (
            self.lastTilt[0] * 1e6, self.lastTilt[1] * 1e6)
        centerTxt = ''
        if L is not None and O is not None:
            centerTxt = '\ncentroid - camera centre (yellow)   dx %+.0f  dy %+.0f um' % (
                (L['center'][0] - O[0]) * pix, (L['center'][1] - O[1]) * pix)
        if C is None:
            self.alignHoleLabel.setText('no calibration of the hole : Calibration tab, step 1 (hole in place)'
                                        + centerTxt + tiltTxt)
            self.alignHoleLabel.setStyleSheet('color: orange')
            return
        if L is None:
            self.alignHoleLabel.setText('no light through the hole' + tiltTxt)
            self.alignHoleLabel.setStyleSheet('color: orange')
            return
        dx, dy = L['center'][0] - C['center'][0], L['center'][1] - C['center'][1]
        inside = np.hypot(dx, dy) <= C['radius']
        color = '#66bb6a' if inside else '#ff5252'
        self.calCircle.setPen(pg.mkPen(color, width=3))
        self.crossItem.setBrush(pg.mkBrush(color))
        if camCircle is not None:
            camCircle.setPen(pg.mkPen(color, width=3))
            camCross.setBrush(pg.mkBrush(color))
        txt = ('ALIGNED' if inside else 'NOT ALIGNED') + '\n'
        txt += 'centroid - calibration   dx %+.0f  dy %+.0f um   (%.0f %% of the hole radius)' % (
            dx * pix, dy * pix, 100 * np.hypot(dx, dy) / C['radius'])
        self.alignHoleLabel.setText(txt + centerTxt + tiltTxt)
        self.alignHoleLabel.setStyleSheet('color: %s' % color)

    def clearAlign(self):
        self.angleHistory.clear()
        self.angleCurve.setData([], [])

    def clearFocus(self):
        self.fwhmHistory.clear()
        self.fwhmCurve.setData([], [])

    def save(self):
        res = self.result
        if res is None:
            return
        try:
            path = str(self.CAM.conf.value(self.name + '/path'))
        except Exception:
            path = ''
        fname, _ = QFileDialog.getSaveFileName(self, 'Save the wavefront',
                                               path + '/wavefront_' + time.strftime('%Y%m%d_%H%M%S'), 'numpy (*.npz)')
        if not fname:
            return
        fname = os.path.splitext(fname)[0]
        np.savez_compressed(fname + '.npz', zernike_m=res['coeffs'], zernikeSigma_m=res['sigma'],
                            modalFit=res['modal'], removed=res['remove'],
                            zernikeRadius_m=res['R'], pupilCenter_m=res['Xc'],
                            Wmodal_m=res['Wmodal'], Wzonal_m=res['Wzonal'], zonalRect_m=res['zonalRect'],
                            lenslet_ij=res['g'], lenslet_xy_m=res['X'], slopes_rad=np.c_[res['sx'], res['sy']],
                            Wzonal_lenslet_m=res['Wz'], wavelength_nm=res['prm']['lam'],
                            image=self.lastImage, params=str(res['prm']),
                            principal_Rmin_Rmax_m=np.array([res['principal']['Rmin'], res['principal']['Rmax']])
                            if res.get('principal') else np.array([np.inf, np.inf]),
                            principal_axisRmin_deg=res['principal']['axis'] if res.get('principal') else np.nan)
        with open(fname + '_zernike.txt', 'w', encoding='utf-8') as fi:
            fi.write(str(res['prm']) + '\n\n' + self.infoLabel.text() + '\n\n' + getattr(self, 'zerText', ''))
        self.infoLabel.setText(self.infoLabel.text() + '\nsaved : ' + fname + '.npz')

    def closeEvent(self, event):
        for win in list(self.detached.values()):
            win.close()
        self.confSave()
        self.refWanted = False
        self.relWanted = False
        self.pending = None
        self.thread.wait(5000)
        self.isWinOpen = False
        self.showPupilROI()
        self.showCamAlign()
        event.accept()


class PageWindow(QWidget):
    """separate window holding one tab of WAVEFRONT ; closing it puts the tab back"""

    def __init__(self, page, title, onClose):
        super().__init__()
        self.setWindowTitle(title)
        self.setStyleSheet(qdarkstyle.load_stylesheet(qt_api='pyqt6'))
        p = pathlib.Path(__file__).parent / 'icons' / 'LOA.png'
        if p.exists():
            self.setWindowIcon(QIcon(str(p)))
        self.page = page
        self.onClose = onClose
        v = QVBoxLayout(self)
        v.setContentsMargins(2, 2, 2, 2)
        v.addWidget(page)

    def takePage(self):
        self.layout().removeWidget(self.page)
        self.page.setParent(None)

    def closeEvent(self, event):
        cb, self.onClose = self.onClose, None
        if cb:
            cb()
        event.accept()


class ThreadWF(QtCore.QThread):
    '''
    computation of one job : ('ref', img, ref, prm), ('rel', img, ref, prm) or ('analyse', img, ref, prm)
    '''
    done = QtCore.pyqtSignal(object)
    error = QtCore.pyqtSignal(str)

    def __init__(self, parent=None):
        super(ThreadWF, self).__init__(parent)
        self.job = None

    def run(self):
        kind, img, ref, prm = self.job
        try:  # light through the hole : independent of the spot analysis (done even if it fails)
            light = lightCentroid(img, prm['pitch'] / prm['pixel'])
        except Exception:
            light = None
        self.done.emit(('light', light))
        try:
            if kind == 'ref':
                self.done.emit(('ref', makeReference(img, prm)))
            elif kind == 'rel':
                self.done.emit(('rel', makeRelative(img, ref, prm)))
            else:
                if ref is None:
                    ref = makeReference(img, prm, ideal=True)
                self.done.emit(('analyse', analyse(img, ref, prm)))
        except Exception as e:
            self.error.emit('%s : %s' % (type(e).__name__, e))


if __name__ == "__main__":
    appli = QApplication(sys.argv)
    appli.setStyleSheet(qdarkstyle.load_stylesheet(qt_api='pyqt6'))
    e = WAVEFRONT()
    e.show()
    appli.exec()
