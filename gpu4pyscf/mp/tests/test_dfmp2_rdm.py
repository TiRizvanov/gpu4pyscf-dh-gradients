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
import cupyx
import pyscf
from pyscf.mp import dfmp2_native
from gpu4pyscf.lib import multi_gpu
from gpu4pyscf.mp import dfmp2, dfmp2_rdm

atom = '''
O    0.000   0.000   0.117
H    0.000   0.757  -0.469
H    0.000  -0.757  -0.469
'''

def setUpModule():
    global mf_sph, mf_cart
    mol = pyscf.M(atom=atom, basis='def2-svp', output='/dev/null', verbose=0)
    mf_sph = mol.RHF().run(conv_tol=1e-12)
    mol = pyscf.M(atom=atom, basis='def2-svp', cart=True, output='/dev/null', verbose=0)
    mf_cart = mol.RHF().run(conv_tol=1e-12)

def tearDownModule():
    global mf_sph, mf_cart
    mf_sph.mol.stdout.close()
    mf_cart.mol.stdout.close()
    del mf_sph, mf_cart

def _y_full(mp, inter):
    active = mp.get_frozen_mask()
    occ = cp.asnumpy(mp.mo_occ) > 0
    act = np.where(active & occ)[0]
    vir = np.where(~occ)[0]
    nmo = len(occ)
    y = np.zeros((nmo, nmo))
    y[:,act] = inter['y_occ'].get()
    y[:,vir] = inter['y_vir'].get()
    return y

def _check_y(mp, inter, pairs, eps=1e-4):
    '''Y_pq is the derivative of the PT2 energy at fixed orbital energies
    when orbital q is rotated by orbital p'''
    y = _y_full(mp, inter)
    c = cp.asarray(mp.mo_coeff)
    err = 0
    for p, q in pairs:
        e = []
        for s in (eps, -eps):
            c1 = c.copy()
            c1[:,q] += s * c[:,p]
            e.append(mp.kernel(mo_coeff=c1)[0])
        err = np.maximum(err, abs((e[0] - e[1]) / (2*eps) - y[p,q]))
    return err

class KnownValues(unittest.TestCase):
    def test_rdm1_unrelaxed(self):
        for mf in (mf_sph, mf_cart):
            for frozen in (None, 1):
                for c_os, c_ss in ((1., 1.), (1.2, 1/3)):
                    mp = dfmp2.DFMP2(mf.to_gpu(), frozen=frozen, auxbasis='def2-svp-ri')
                    mp.c_os, mp.c_ss = c_os, c_ss
                    ref = dfmp2_native.DFRMP2(mf, frozen=frozen, auxbasis='def2-svp-ri')
                    ref.ps, ref.pt = c_os, c_ss
                    ref = ref.make_rdm1()
                    rdm1 = mp.make_rdm1()
                    assert abs(rdm1.get() - ref).max() < 1e-10
                    rdm1_ao = mp.make_rdm1(ao_repr=True).get()
                    ref_ao = mf.mo_coeff.dot(ref).dot(mf.mo_coeff.T)
                    assert abs(rdm1_ao - ref_ao).max() < 1e-10

    def test_energy_components(self):
        mp = dfmp2.DFMP2(mf_sph.to_gpu(), frozen=1, auxbasis='def2-svp-ri')
        mp.c_os, mp.c_ss = 1.2, 1/3
        mp.kernel()
        inter = dfmp2_rdm.kernel(mp, with_y=False)
        assert abs(inter['e_os'] - mp.e_corr_os) < 1e-12
        assert abs(inter['e_ss'] - mp.e_corr_ss) < 1e-12
        assert abs(1.2*mp.e_corr_os + mp.e_corr_ss/3 - mp.e_corr) < 1e-12

    def test_y(self):
        # frozen-active, active-active, virtual-active, occupied-virtual and
        # virtual-virtual rotations
        pairs = [(0, 2), (3, 1), (7, 4), (1, 9), (2, 6), (12, 8)]
        for mf in (mf_sph, mf_cart):
            mp = dfmp2.DFMP2(mf.to_gpu(), frozen=1, auxbasis='def2-svp-ri')
            mp.c_os, mp.c_ss = 1.2, 1/3
            inter = dfmp2_rdm.kernel(mp)
            assert _check_y(mp, inter, pairs) < 1e-8

            mp.j2c_decomp_alg = 'eig'
            inter_eig = dfmp2_rdm.kernel(mp)
            for key in ('p_occ', 'p_vir', 'y_occ', 'y_vir'):
                assert abs(inter_eig[key] - inter[key]).max() < 1e-8

    def test_high_l(self):
        # f functions in the AO basis, g and h functions in the auxiliary basis
        mol = pyscf.M(atom=atom, basis='def2-tzvp', output='/dev/null', verbose=0)
        auxbasis = {'O': pyscf.gto.load('def2-tzvp-ri', 'O') + [[5, [1.1, 1.]]],
                    'H': 'def2-tzvp-ri'}
        mf = mol.RHF().run(conv_tol=1e-12)
        mp = dfmp2.DFMP2(mf.to_gpu(), frozen=1, auxbasis=auxbasis)
        assert max(mp.auxmol._bas[:,1]) == 5
        assert max(mol._bas[:,1]) == 3
        mp.c_os, mp.c_ss = 1.2, 1/3
        inter = dfmp2_rdm.kernel(mp)
        assert _check_y(mp, inter, [(0, 2), (7, 4), (1, 9)]) < 1e-8

        ref = dfmp2_native.DFRMP2(mf, frozen=1, auxbasis=auxbasis)
        ref.ps, ref.pt = 1.2, 1/3
        assert abs(mp.make_rdm1().get() - ref.make_rdm1()).max() < 1e-10
        mol.stdout.close()

    def test_host_pair_loop(self):
        # B in pinned host memory, streamed in blocks of j, against the GPU loop
        rng = np.random.default_rng(4)
        nact, nvir, naux = 9, 23, 41
        b = cp.asarray(rng.random((nact, nvir, naux)) * 1e-1)
        e_act = cp.asarray(np.sort(rng.random(nact)) - 1.5)
        e_vir = cp.asarray(np.sort(rng.random(nvir)) + .2)
        b_host = cupyx.empty_pinned(b.shape)
        b_host[:] = b.get()
        for fp32 in (False, True):
            ref = dfmp2_rdm.pair_loop(b, e_act, e_vir, 1.2, 1/3, fp32)
            # 3 blocks of j (3+3+3 in FP64, 4+4+1 in FP32): both upload buffers are reused
            out = dfmp2_rdm.pair_loop(b_host, e_act, e_vir, 1.2, 1/3, fp32,
                                      mem_avail=3*(2*nvir*naux*8 + nvir*nvir*28))
            # FP32: cuBLAS may pick another SGEMM for the shorter blocks of j
            # (L40S and H200 move e_os by 5e-8 and 1e-7, V100 by nothing)
            tol = 1e-6 if fp32 else 1e-12
            assert abs(out[0] - ref[0]) < tol and abs(out[1] - ref[1]) < tol
            assert abs(cp.asarray(out[2]) - ref[2]).max() < tol
            assert abs(out[3] - ref[3]).max() < tol
            assert abs(out[4] - ref[4]).max() < tol

    @unittest.skipIf(multi_gpu.num_devices == 1, 'needs more than one GPU')
    def test_multi_gpu_pair_loop(self):
        # occupied orbitals split over the GPUs against one GPU for all of them
        rng = np.random.default_rng(5)
        nact, nvir, naux = 11, 23, 41
        b = cp.asarray(rng.random((nact, nvir, naux)) * 1e-1)
        e_act = np.sort(rng.random(nact)) - 1.5
        e_vir = np.sort(rng.random(nvir)) + .2
        for fp32 in (False, True):
            gh_ref = cp.empty_like(b)
            energy, p_occ, p_vir = dfmp2_rdm._pair_loop(
                b, e_act, e_vir, 1.2, 1/3, fp32, None, 0, nact, gh_ref)
            out = dfmp2_rdm.pair_loop(b, e_act, e_vir, 1.2, 1/3, fp32)
            assert abs(out[0] - energy[0].get()) < 1e-12
            assert abs(out[1] - energy[1].get()) < 1e-12
            assert abs(out[2] - gh_ref).max() < 1e-12
            assert abs(out[3] - p_occ).max() < 1e-12
            assert abs(out[4] - p_vir).max() < 1e-12

    def test_force_outcore(self):
        mp = dfmp2.DFMP2(mf_sph.to_gpu(), frozen=1, auxbasis='def2-svp-ri')
        mp.c_os, mp.c_ss = 1.2, 1/3
        ref = dfmp2_rdm.kernel(mp, with_gamma=True)
        mp.force_outcore = True
        inter = dfmp2_rdm.kernel(mp, with_gamma=True)
        assert isinstance(inter['gam'], np.ndarray)
        for key in ('p_occ', 'p_vir', 'y_occ', 'y_vir', 'gamma', 'gam'):
            assert abs(cp.asnumpy(inter[key]) - cp.asnumpy(ref[key])).max() < 1e-12

if __name__ == "__main__":
    print("Tests for the DF-MP2 unrelaxed density and orbital derivatives")
    unittest.main()
