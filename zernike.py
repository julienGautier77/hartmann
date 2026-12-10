# -*- coding: utf-8 -*-
"""
Noll normalized Zernike polynomials (rms = 1 on the unit disk)
used by hartmannWavefront.py (same functions as in phaseRetrieval.py)

@author: juliengautier
"""
from math import factorial
import numpy as np

ZERNIKE_NAMES = {1: 'Piston', 2: 'Tilt X', 3: 'Tilt Y', 4: 'Defocus',
                 5: 'Astig 45°', 6: 'Astig 0°', 7: 'Coma Y', 8: 'Coma X',
                 9: 'Trefoil Y', 10: 'Trefoil X', 11: 'Spherical',
                 12: '2nd Astig 0°', 13: '2nd Astig 45°',
                 14: 'Quadrafoil 0°', 15: 'Quadrafoil 45°'}


def nollToNM(j):
    '''
    Noll index j (1..) -> radial order n, azimuthal m (m < 0 : sin term)
    '''
    n = 0
    while j > (n + 1) * (n + 2) // 2:
        n += 1
    k = j - n * (n + 1) // 2 - 1
    m = n % 2 + 2 * ((k + (n + 1) % 2) // 2)
    if m != 0 and j % 2 == 1:
        m = -m
    return n, m


def zernike(j, rho, theta):
    '''
    Noll normalized Zernike polynomial (rms = 1 on the unit disk)
    '''
    n, m = nollToNM(j)
    ma = abs(m)
    R = np.zeros_like(rho)
    for s in range((n - ma) // 2 + 1):
        c = (-1)**s * factorial(n - s) / (factorial(s) * factorial((n + ma) // 2 - s) * factorial((n - ma) // 2 - s))
        R += c * rho**(n - 2 * s)
    if m == 0:
        return np.sqrt(n + 1) * R
    if m > 0:
        return np.sqrt(2 * (n + 1)) * R * np.cos(ma * theta)
    return np.sqrt(2 * (n + 1)) * R * np.sin(ma * theta)


def zernikeName(j):
    return ZERNIKE_NAMES.get(j, 'Z%d (n=%d m=%d)' % ((j,) + nollToNM(j)))
