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
from pyscf import lib
from pyscf.mp import dfmp2_native
from gpu4pyscf import scf, dft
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

def _make_mp(mol, frozen, c_os, c_ss, density_fit=False, xc=None):
    if xc is None:
        mf = scf.RHF(mol)
    else:
        mf = dft.RKS(mol, xc=xc)
        mf.grids.level = 3
    if density_fit:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    mf.conv_tol = 1e-12
    mf.kernel()
    if xc is None:
        mp = dfmp2.DFMP2(mf, frozen=frozen, auxbasis='def2-svp-ri')
        mp.c_os, mp.c_ss = c_os, c_ss
    else:
        mp = dfmp2.DoubleHybrid(mf, c_os, c_ss, frozen=frozen, auxbasis='def2-svp-ri')
    return mp

# The molecule lies in the yz plane and H2 mirrors H1
FD_COORDS = [(0, 1), (0, 2), (1, 1), (1, 2)]

def _fd_error(de, mol, frozen, c_os, c_ss, density_fit=False, xc=None, disp=5e-4,
              fd_coords=FD_COORDS):
    '''Largest deviation of de from central finite differences of e_tot'''
    coords = mol.atom_coords()
    err = 0
    for i, x in fd_coords:
        e = []
        for s in (disp, -disp):
            c1 = coords.copy()
            c1[i,x] += s
            mol1 = mol.set_geom_(c1, unit='Bohr', inplace=False)
            mp = _make_mp(mol1, frozen, c_os, c_ss, density_fit, xc)
            mp.kernel()
            e.append(mp.e_tot)
        err = np.maximum(err, abs((e[0] - e[1]) / (2*disp) - de[i,x]))
    return err

def _check_double_hybrid(xc, c_os, c_ss, frozen, fd_coords=FD_COORDS):
    mp = _make_mp(mol, frozen, c_os, c_ss, xc=xc)
    g = mp.Gradients()
    g.grid_response = True
    g.cphf_conv_tol = 1e-10
    de = g.kernel()
    assert abs(de.sum(axis=0)).max() < 1e-7
    assert _fd_error(de, mol, frozen, c_os, c_ss, xc=xc, fd_coords=fd_coords) < 2e-7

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
        mp = _make_mp(mol, 1, 1.2, 1/3)
        g = mp.Gradients()
        g.cphf_conv_tol = 1e-10
        de = g.kernel()
        assert abs(de.sum(axis=0)).max() < 1e-10
        assert _fd_error(de, mol, 1, 1.2, 1/3) < 2e-7

    def test_grad_scs_frozen_cart_high_cost(self):
        mol1 = mol.copy(deep=False)
        mol1.cart = True
        mol1.build()
        mp = _make_mp(mol1, 1, 1.2, 1/3)
        g = mp.Gradients()
        g.cphf_conv_tol = 1e-10
        de = g.kernel()
        assert abs(de.sum(axis=0)).max() < 1e-10
        assert _fd_error(de, mol1, 1, 1.2, 1/3) < 2e-7

    def test_df_jk_pair(self):
        # Tr(P G^A[D0]) of a density-fitted reference: the exchange-aware
        # routine against the density-pair contractions of the TDDFT gradients
        from gpu4pyscf.lib.cupy_helper import tag_array
        from gpu4pyscf.gto.mole import SortedMole
        from gpu4pyscf.df.int3c2e_bdiv import Int3c2eOpt
        from gpu4pyscf.df.grad import tdrhf as df_tdrhf_grad
        from gpu4pyscf.grad import dfmp2 as dfmp2_grad
        for cart in (False, True):
            mol1 = mol.copy(deep=False)
            mol1.cart = cart
            mol1.build()
            mf = scf.RHF(mol1).density_fit(auxbasis='def2-universal-jkfit').run()
            np.random.seed(3)
            nmo = mf.mo_coeff.shape[1]
            p = np.random.rand(nmo, nmo) - .5
            p_ao = mf.mo_coeff.dot(cp.asarray(p + p.T)).dot(mf.mo_coeff.T)
            dm0 = tag_array(mf.make_rdm1(), mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ)
            opt = Int3c2eOpt(SortedMole.from_mol(mol1, decontract=True), mf.with_df.auxmol).build()
            for j_factor, k_factor in [(1., 1.), (0., .5)]:
                ref = 2 * np.asarray(df_tdrhf_grad._jk_energies_per_atom(
                    opt, [[p_ao, dm0]], [j_factor], [k_factor], sum_results=True))
                de = dfmp2_grad._df_jk_pair_per_atom(mf, p_ao, j_factor, k_factor)
                assert abs(de - ref).max() < 1e-10
                # little GPU memory: blocks of occupied orbitals, one auxiliary
                # function per batch
                naux, nao = mf.with_df.auxmol.nao, mol1.nao
                with lib.temporary_env(dfmp2_grad, get_avail_mem=lambda: 8 * naux * (naux + 2 * nao)):
                    de = dfmp2_grad._df_jk_pair_per_atom(mf, p_ao, j_factor, k_factor)
                assert abs(de - ref).max() < 1e-10

    def test_grad_df_reference(self):
        mp = _make_mp(mol, 1, 1., 1., density_fit=True)
        g = mp.Gradients()
        g.cphf_conv_tol = 1e-10
        de = g.kernel()
        assert abs(de.sum(axis=0)).max() < 1e-10
        assert _fd_error(de, mol, 1, 1., 1., density_fit=True) < 2e-7

    def test_grad_double_hybrid(self):
        # B2PLYP
        _check_double_hybrid('0.53*HF + 0.47*B88, 0.73*LYP', .27, .27, 1)

    def test_grad_double_hybrid_rsh(self):
        # a range-separated hybrid reference, finite differences on H1 only
        _check_double_hybrid('CAMB3LYP', .3, .1, 1, FD_COORDS[2:])

    def test_grad_double_hybrid_high_cost(self):
        # a DSD-type functional with PBE correlation and no frozen core, and
        # the range-separated reference on all coordinates
        _check_double_hybrid('0.69*HF + 0.31*PBE, 0.44*PBE', .52, .23, None)
        _check_double_hybrid('CAMB3LYP', .3, .1, 1)

    def test_grad_fp32(self):
        # fp_type='FP32': only (ia|jb) and Tt B in single precision
        mp = _make_mp(mol, 1, 1.2, 1/3)
        de64 = mp.Gradients().kernel()
        e64 = mp.e_corr
        mp.fp_type = 'FP32'
        de32 = mp.Gradients().kernel()
        assert abs(mp.e_corr - e64) < 1e-7
        assert abs(de32 - de64).max() < 1e-8

if __name__ == "__main__":
    print("Tests for DF-MP2 gradients")
    unittest.main()
