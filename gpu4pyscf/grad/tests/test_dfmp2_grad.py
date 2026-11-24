# Copyright 2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest
import numpy as np
import cupy as cp
import pyscf
from pyscf.mp import dfmp2_native
from gpu4pyscf import scf
from gpu4pyscf.mp import dfmp2

atom = '''
O    0.000   0.000   0.117
H    0.000   0.757  -0.469
H    0.000  -0.757  -0.469
'''

def setUpModule():
    global mol
    mol = pyscf.M(atom=atom, basis='def2-svp', output='/dev/null', verbose=0)

def tearDownModule():
    global mol
    mol.stdout.close()
    del mol

def _make_mp(mol, frozen, c_os, c_ss, density_fit=False):
    mf = scf.RHF(mol)
    if density_fit:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    mf.conv_tol = 1e-12
    mf.kernel()
    mp = dfmp2.DFMP2(mf, frozen=frozen, auxbasis='def2-svp-ri')
    mp.c_os, mp.c_ss = c_os, c_ss
    return mp

# The molecule lies in the yz plane and H2 mirrors H1
FD_COORDS = [(0, 1), (0, 2), (1, 1), (1, 2)]

def _fd_error(de, mol, frozen, c_os, c_ss, density_fit=False, disp=5e-4):
    '''Largest deviation of de from central finite differences of e_tot'''
    coords = mol.atom_coords()
    err = 0
    for i, x in FD_COORDS:
        e = []
        for s in (disp, -disp):
            c1 = coords.copy()
            c1[i,x] += s
            mol1 = mol.set_geom_(c1, unit='Bohr', inplace=False)
            mp = _make_mp(mol1, frozen, c_os, c_ss, density_fit)
            mp.kernel()
            e.append(mp.e_tot)
        err = max(err, abs((e[0] - e[1]) / (2*disp) - de[i,x]))
    return err

class KnownValues(unittest.TestCase):
    def test_rdm1_relaxed(self):
        for frozen in (None, 1):
            mp = _make_mp(mol, frozen, 1.2, 1/3)
            ref = dfmp2_native.DFRMP2(mp._scf.to_cpu(), frozen=frozen, auxbasis='def2-svp-ri')
            ref.ps, ref.pt = 1.2, 1/3
            # bounded by the CPHF convergence of pyscf.mp.dfmp2_native
            assert abs(mp.make_rdm1(relaxed=True).get() - ref.make_rdm1(relaxed=True)).max() < 3e-7

    def test_grad_mp2(self):
        mp = _make_mp(mol, None, 1., 1.)
        g = mp.Gradients()
        g.cphf_conv_tol = 1e-10
        de = g.kernel()
        assert abs(de.sum(axis=0)).max() < 1e-10
        assert _fd_error(de, mol, None, 1., 1.) < 2e-7

    def test_grad_scs_frozen(self):
        for cart in (False, True):
            mol1 = mol.copy(deep=False)
            mol1.cart = cart
            mol1.build()
            mp = _make_mp(mol1, 1, 1.2, 1/3)
            g = mp.Gradients()
            g.cphf_conv_tol = 1e-10
            de = g.kernel()
            assert abs(de.sum(axis=0)).max() < 1e-10
            assert _fd_error(de, mol1, 1, 1.2, 1/3) < 2e-7

    def test_grad_df_reference(self):
        mp = _make_mp(mol, 1, 1., 1., density_fit=True)
        g = mp.Gradients()
        g.cphf_conv_tol = 1e-10
        de = g.kernel()
        assert abs(de.sum(axis=0)).max() < 1e-10
        assert _fd_error(de, mol, 1, 1., 1., density_fit=True) < 2e-7

if __name__ == "__main__":
    print("Tests for DF-MP2 gradients")
    unittest.main()
