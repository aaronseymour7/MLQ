"""Independent check of the pyqsp phases with PennyLane at low degree (monomial input is ill-conditioned above ~24).

For the same DLT filter polynomial F: pyqsp's sym_qsp phases (Wx convention, Im <0|U|0> = F) and PennyLane's
qml.poly_to_angles(..., "QSVT") fed to qml.qsvt (Re of the top-left block = F) must both reproduce F; both use d + 1
angles.
"""
import contextlib
import io
import os
import sys
import warnings

import numpy as np
import pennylane as qml
from numpy.polynomial import chebyshev as C

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
from filter_design import minmax, F, sigmas  # noqa: E402
from qsp_step import phases, response  # noqa: E402

x = np.linspace(0, 1, 41)
for gap, d in ((0.2, 8), (0.2, 16), (0.1, 24)):
    coef, _ = minmax(d, *sigmas(gap))
    phis, prot, _ = phases(coef, d)
    a = response(prot, x)
    full = np.zeros(d + 1); full[::2] = coef
    mono = C.cheb2poly(full)
    ang = qml.poly_to_angles(mono, "QSVT")
    b = np.array([qml.matrix(qml.qsvt, wire_order=[0])(np.array([[xi]]), mono, encoding_wires=[0],
                                                       block_encoding="embedding")[0, 0] for xi in x])
    print(f"Δ/W = {gap}, d = {d}: angles pyqsp {len(phis)}, PennyLane {len(ang)}; "
          f"max|pyqsp − F| = {np.max(abs(a - F(coef, x))):.1e}, max|PennyLane − F| = {np.max(abs(b.real - F(coef, x))):.1e}")
