# Copyright 2021-2024 The PySCF Developers. All Rights Reserved.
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
from pyscf.df.incore import aux_e2
from gpu4pyscf.df import int3c2e_bdiv as int3c2e
from gpu4pyscf.df.grad import rhf as df_rhf_grad
from gpu4pyscf.df.grad import uhf as df_uhf_grad
from gpu4pyscf.df.grad.rhf import _jk_energy_per_atom, _int3c2e_ip1_per_atom
from gpu4pyscf.lib.cupy_helper import tag_array, contract

atom = '''
O       0.0000000000    -0.0000000000     0.1174000000
H      -0.7570000000    -0.0000000000    -0.4696000000
H       0.7570000000     0.0000000000    -0.4696000000
'''

bas0 = 'def2-tzvpp'
auxbasis0 = 'def2-tzvpp-jkfit'

def setUpModule():
    global mol_cart, mol_sph, mol, auxmol
    mol_sph = pyscf.M(atom=atom, basis=bas0, max_memory=32000, cart=0,
                      output='/dev/null', verbose=1)

    mol_cart = pyscf.M(atom=atom, basis=bas0, max_memory=32000, cart=1,
                       output='/dev/null', verbose=1)
    mol = pyscf.M(
        atom='''C1   1.3    .2       .3
                C2   .19   .1      1.1
                O3  -.5   -.14     0.5
        ''',
        basis={'C1': ('ccpvdz',
                      [[3, [1.1, 1.]],
                       [4, [2., 1.]]]
                     ),
               'C2': 'ccpvdz',
               'O3': 'ccpvdz'}
    )
    auxmol = mol.copy(False)
    auxmol.basis = {
        'C1':'''
C    S
 50.0000000000           1.0000000000
C    S
 18.338091700            0.60189974570
C    S
  9.5470634000           0.19165883840
C    S
  5.1584143000           1.0000000
C    S
  2.8816701000           1.0000000
C    S
  1.6573522000           1.0000000
C    S
  0.97681020000          1.0000000
C    S
  0.35779270000          1.0000000
C    S
  0.21995500000          1.0000000
C    S
  0.13560770000          1.0000000
C    P
102.9917624900           1.0000000000
 28.1325940100           1.0000000000
  9.8364318200           1.0000000000
C    P
  3.3490545000           1.0000000000
C    P
  1.4947618600           1.0000000000
C    P
  0.4000000000           1.0000000000
C    D
  0.1995412500           1.0000000000 ''',
        'C2':'unc-weigend',
        'O3': [[0, [9.5, 1.]],
              [0, [3.5, 1.]],
              [0, [1.5, 1.]],
              [0, [.8, 1.]],
              [0, [.5, 1.]],
              [0, [.3, 1.]],
              [0, [.2, 1.]],
              [0, [.1, 1.]]
             ],
    }
    auxmol.build()

eps = 1e-3

def tearDownModule():
    global mol_sph, mol_cart
    mol_sph.stdout.close()
    mol_cart.stdout.close()
    del mol_sph, mol_cart

def _check_grad(mol, grid_response=False, tol=1e-6):
    mol = mol.copy()
    mf = mol.RHF().to_gpu().density_fit(auxbasis=auxbasis0)
    mf.conv_tol = 1e-14
    mf.direct_scf_tol = 1e-20
    mf.verbose = 1
    mf.kernel()

    g = mf.nuc_grad_method()
    g.auxbasis_response = True
    g.grid_response = grid_response

    g_scanner = g.as_scanner()
    g_analy = g_scanner(mol)[1]
    print('analytical gradient:')
    print(g_analy)

    f_scanner = mf.as_scanner()
    coords = mol.atom_coords()
    grad_fd = np.zeros_like(coords)
    for i in range(len(coords)):
        for j in range(3):
            coords = mol.atom_coords()
            coords[i,j] += eps
            mol.set_geom_(coords, unit='Bohr')
            e0 = f_scanner(mol)

            coords[i,j] -= 2.0 * eps
            mol.set_geom_(coords, unit='Bohr')
            e1 = f_scanner(mol)

            coords[i,j] += eps
            mol.set_geom_(coords, unit='Bohr')
            grad_fd[i,j] = (e0-e1)/2.0/eps
    grad_fd = np.array(grad_fd).reshape(-1,3)
    print('finite difference gradient:')
    print(grad_fd)
    print('difference between analytical and finite difference gradient:', np.linalg.norm(g_analy - grad_fd))
    assert(np.linalg.norm(g_analy - grad_fd) < tol)

def _vs_cpu(mol, grid_response=False, tol=1e-9):
    mf = mol.RHF().to_gpu().density_fit(auxbasis=auxbasis0)
    mf.verbose = 1
    mf.kernel()

    g = mf.nuc_grad_method()
    g.auxbasis_response = True
    g.grid_response = grid_response
    g_analy = g.kernel()

    g_cpu = g.to_cpu()
    ref = g_cpu.kernel()
    print('CPU - GPU:', abs(g_analy - ref).max())
    assert abs(g_analy - ref).max() < tol

def _fd_per_atom(energy, mol, disp=1e-4):
    '''Central finite differences of energy(coords) for every atom coordinate'''
    coords = mol.atom_coords()
    grad = np.empty_like(coords)
    for i in range(mol.natm):
        for x in range(3):
            coords[i,x] += disp
            e1 = energy(coords)
            coords[i,x] -= 2*disp
            e2 = energy(coords)
            coords[i,x] += disp
            grad[i,x] = (e1 - e2) / (2*disp)
    return grad

def _with_h_shell(auxmol, cart=False):
    '''auxmol plus an h (l = 5) shell on the last atom'''
    auxmol = auxmol.copy(deep=False)
    auxmol.cart = cart
    basis = dict(auxmol._basis)
    last = auxmol.atom_symbol(auxmol.natm-1)
    basis[last] = basis[last] + [[5, [1.1, 1.]]]
    auxmol.basis = basis
    return auxmol.build()

class KnownValues(unittest.TestCase):

    def test_grad_sph(self):
        _vs_cpu(mol_sph)

    def test_grad_cart(self):
        _vs_cpu(mol_cart, tol=1e-7)

    def test_j_energy_per_atom(self):
        np.random.seed(8)
        nao = mol.nao
        nocc = 5
        mo_coeff = cp.array(np.random.rand(nao, nao) - .5)
        mo_occ = cp.zeros(nao)
        mo_occ[:nocc] = 2
        dm = mo_coeff[:,:nocc].dot(mo_coeff[:,:nocc].T) * 2
        opt = int3c2e.Int3c2eOpt(mol, auxmol).build()
        ej = _jk_energy_per_atom(opt, dm, k_factor=0)
        assert abs(ej.sum(axis=0)).max() < 1e-12

        dm = dm.get()
        disp = 1e-3
        atom_coords = mol.atom_coords()
        mol0 = mol.copy()
        auxmol0 = auxmol.copy()
        def eval_j(i, x, disp):
            atom_coords[i,x] += disp
            mol1 = mol0.set_geom_(atom_coords, unit='Bohr')
            auxmol1 = auxmol0.set_geom_(atom_coords, unit='Bohr')
            j3c = aux_e2(mol1, auxmol1)
            j2c = auxmol1.intor('int2c2e')
            jaux = np.einsum('ijp,ji->p', j3c, dm)
            atom_coords[i,x] -= disp
            return np.linalg.solve(j2c, jaux).dot(jaux) * .5

        for i, x in [(0, 0), (0, 1), (0, 2)]:
            e1 = eval_j(i, x, disp)
            e2 = eval_j(i, x, -disp)
            assert abs((e1 - e2)/(2*disp) - ej[i,x]) < 3e-5

    def test_jk_energy_per_atom(self):
        np.random.seed(8)
        nao = mol.nao
        nocc = 5
        mo_coeff = np.random.rand(nao, nao) - .5
        mo_occ = np.zeros(nao)
        mo_occ[:nocc] = 2
        opt = int3c2e.Int3c2eOpt(mol, auxmol).build()
        dm = (mo_coeff*mo_occ).dot(mo_coeff.T)
        ek = _jk_energy_per_atom(opt, dm, j_factor=1, k_factor=1, hermi=1)
        assert abs(ek.sum(axis=0)).max() < 1e-12
        ek0 = _jk_energy_per_atom(opt, dm, j_factor=1, k_factor=1, hermi=0)
        assert abs(ek - ek0).max() < 1e-9
        ek1 = _jk_energy_per_atom(opt, tag_array(dm, mo_coeff=mo_coeff, mo_occ=mo_occ),
                                  j_factor=1, k_factor=1, hermi=1)
        assert abs(ek - ek1).max() < 1e-9
        assert abs(lib.fp(ek) - -24.366562704166753) < 3e-9

        # mimic insufficent memory, processing in small batches
        with lib.temporary_env(df_rhf_grad, get_avail_mem=(lambda **kw: 3000000)):
            ek = _jk_energy_per_atom(opt, dm, j_factor=1, k_factor=1, hermi=1)
        assert abs(lib.fp(ek) - -24.366562704166753) < 3e-9

        disp = 1e-3
        atom_coords = mol.atom_coords()
        mol0 = mol.copy()
        auxmol0 = auxmol.copy()
        def eval_jk(i, x, disp):
            atom_coords[i,x] += disp
            mol1 = mol0.set_geom_(atom_coords, unit='Bohr')
            auxmol1 = auxmol0.set_geom_(atom_coords, unit='Bohr')
            j3c = aux_e2(mol1, auxmol1)
            j2c = auxmol1.intor('int2c2e')
            eri = lib.einsum('ijp,pq,klq->ijkl', j3c, np.linalg.inv(j2c), j3c)
            ref = .5 * np.einsum('ijkl,ji,lk->', eri, dm, dm)
            ref -= .25 * np.einsum('ijkl,jk,li->', eri, dm, dm)
            atom_coords[i,x] -= disp
            return ref

        for i, x in [(0, 0), (0, 1), (0, 2)]:
            e1 = eval_jk(i, x, disp)
            e2 = eval_jk(i, x, -disp)
            assert abs((e1 - e2)/(2*disp)- ek1[i,x]) < 3e-5

        dm = np.random.rand(nao, nao)
        dm = dm - dm.T
        ek = _jk_energy_per_atom(opt, dm, j_factor=1, k_factor=1, hermi=2)
        assert abs(ek.sum(axis=0)).max() < 1e-12
        ek0 = _jk_energy_per_atom(opt, dm, j_factor=1, k_factor=1)
        assert abs(ek - ek0).max() < 3e-11
        assert abs(lib.fp(ek) - -2.4880988769692016) < 1e-9

        for i, x in [(0, 0), (0, 1), (0, 2)]:
            e1 = eval_jk(i, x, disp)
            e2 = eval_jk(i, x, -disp)
            assert abs((e1 - e2)/(2*disp)- ek[i,x]) < 3e-6

    def test_uhf_jk_energy_per_atom(self):
        from gpu4pyscf.df.grad.uhf import _jk_energy_per_atom
        np.random.seed(8)
        nao = mol.nao
        nocc = 4
        mo_coeff = cp.array(np.random.rand(2, nao, nao) - .5)
        mo_occ = cp.zeros((2, nao))
        mo_occ[0,:nocc+1] = 1
        mo_occ[1,:nocc] = 1
        opt = int3c2e.Int3c2eOpt(mol, auxmol).build()
        dm = cp.einsum('spi,si,sqi->spq', mo_coeff, mo_occ, mo_coeff)
        ek = _jk_energy_per_atom(opt, dm, j_factor=1, k_factor=1, hermi=1)
        assert abs(lib.fp(ek) - -43.07892861949899) < 1e-9
        assert abs(ek.sum(axis=0)).max() < 3e-11

        # mimic insufficent memory, processing in small batches
        with lib.temporary_env(df_uhf_grad, get_avail_mem=(lambda **kw: 3000000)):
            ek = _jk_energy_per_atom(opt, dm, j_factor=1, k_factor=1, hermi=1)
        assert abs(lib.fp(ek) - -43.07892861949899) < 1e-9

        ek0 = _jk_energy_per_atom(opt, dm, j_factor=1, k_factor=1, hermi=0)
        assert abs(ek - ek0).max() < 3e-10
        ek1 = _jk_energy_per_atom(opt, tag_array(dm, mo_coeff=mo_coeff, mo_occ=mo_occ),
                                  j_factor=1, k_factor=1, hermi=1)
        assert abs(ek - ek1).max() < 3e-10

        dm = dm.get()
        disp = 1e-3
        atom_coords = mol.atom_coords()
        mol0 = mol.copy()
        auxmol0 = auxmol.copy()
        def eval_jk(i, x, disp):
            atom_coords[i,x] += disp
            mol1 = mol0.set_geom_(atom_coords, unit='Bohr')
            auxmol1 = auxmol0.set_geom_(atom_coords, unit='Bohr')
            j3c = aux_e2(mol1, auxmol1)
            j2c = auxmol1.intor('int2c2e')
            eri = lib.einsum('ijp,pq,klq->ijkl', j3c, np.linalg.inv(j2c), j3c)
            ref = .5 * np.einsum('ijkl,mji,nlk->', eri, dm, dm)
            ref -= .5 * np.einsum('ijkl,sjk,sli->', eri, dm, dm)
            atom_coords[i,x] -= disp
            return ref

        for i, x in [(0, 0), (0, 1), (0, 2)]:
            e1 = eval_jk(i, x, disp)
            e2 = eval_jk(i, x, -disp)
            assert abs((e1 - e2)/(2*disp)- ek1[i,x]) < 2e-5

        disp = .5e-2
        mol0 = mol.copy()
        auxmol0 = mol.copy()
        mol0.omega = .15
        auxmol0.omega = .15
        opt = int3c2e.Int3c2eOpt(mol0, auxmol0).build()
        dm = np.einsum('spi,si,sqi->spq', mo_coeff, mo_occ, mo_coeff)
        ek = _jk_energy_per_atom(opt, dm, j_factor=1, k_factor=1, hermi=1)
        assert abs(ek.sum(axis=0)).max() < 1e-12

        def inv(s):
            e, c = np.linalg.eigh(s)
            mask = e > 1e-7
            return (c[:,mask]/e[mask]).dot(c[:,mask].T)
        def eval_jk(i, x, disp):
            atom_coords[i,x] += disp
            mol1 = mol0.set_geom_(atom_coords, unit='Bohr')
            auxmol1 = auxmol0.set_geom_(atom_coords, unit='Bohr')
            j3c = aux_e2(mol1, auxmol1)
            j2c = auxmol1.intor('int2c2e')
            eri = lib.einsum('ijp,pq,klq->ijkl', j3c, inv(j2c), j3c)
            ref = .5 * np.einsum('ijkl,mji,nlk->', eri, dm, dm)
            ref -= .5 * np.einsum('ijkl,sjk,sli->', eri, dm, dm)
            atom_coords[i,x] -= disp
            return ref

        for i, x in [(0, 0), (0, 1), (0, 2)]:
            e1 = eval_jk(i, x, disp)
            e2 = eval_jk(i, x, -disp)
            assert abs((e1 - e2)/(2*disp)- ek[i,x]) < 2e-4

    def test_int3c2e_ip1_per_atom(self):
        # E = sum D^P_{mu nu} (mu nu|P) for a random D symmetric in mu nu,
        # spherical and Cartesian AOs, f and g AOs, an h auxiliary shell
        for cart in (False, True):
            mol1 = mol.copy(deep=False)
            mol1.cart = cart
            mol1.build()
            auxmol1 = _with_h_shell(auxmol, cart)
            assert max(auxmol1._bas[:,1]) == 5
            np.random.seed(5)
            dm = np.random.rand(auxmol1.nao, mol1.nao, mol1.nao) - .5
            dm = dm + dm.transpose(0,2,1)

            opt = int3c2e.Int3c2eOpt(mol1, auxmol1).build()
            c = opt.mol.ctr_coeff
            c_aux = opt.auxmol.ctr_coeff
            pair_addresses = opt.pair_and_diag_indices(
                cart=True, original_ao_order=False)[0]
            dm_sorted = contract('Pmn,um->Pun', cp.asarray(dm), c)
            dm_sorted = contract('Pun,vn->Puv', dm_sorted, c)
            dm_sorted = contract('Puv,QP->Quv', dm_sorted, c_aux)
            dm_sorted = dm_sorted.reshape(len(c_aux), -1)[:,pair_addresses]

            de = {}
            for batch_size in (40, c_aux.shape[0]):
                aux_sorting = opt.int3c2e_evaluator(
                    aux_batch_size=batch_size, reorder_aux=True, cart=True)[1]
                dm_pairs = cp.empty_like(dm_sorted)
                dm_pairs[aux_sorting] = dm_sorted
                dm_pairs = dm_pairs.T.copy()
                def get_dm_block(p0, p1, out):
                    out[:] = dm_pairs[:,p0:p1]
                de[batch_size] = [x.get() for x in _int3c2e_ip1_per_atom(
                    opt, get_dm_block, batch_size)]
            de_ao, de_aux = de[40]
            assert abs(de_ao - de[c_aux.shape[0]][0]).max() < 1e-11
            assert abs(de_aux - de[c_aux.shape[0]][1]).max() < 1e-11
            assert abs((de_ao + de_aux).sum(axis=0)).max() < 1e-12

            def energy(mol_coords, aux_coords):
                j3c = aux_e2(mol1.set_geom_(mol_coords, unit='Bohr', inplace=False),
                             auxmol1.set_geom_(aux_coords, unit='Bohr', inplace=False))
                return np.einsum('ijp,pij->', j3c, dm)
            coords = mol1.atom_coords()
            ref_ao = _fd_per_atom(lambda x: energy(x, coords), mol1)
            ref_aux = _fd_per_atom(lambda x: energy(coords, x), mol1)
            assert abs(de_ao - ref_ao).max() < 2e-6
            assert abs(de_aux - ref_aux).max() < 2e-6

    def test_int2c2e_ip1_per_atom(self):
        # int2c2e_ip1_per_atom gives the derivatives of 1/2 sum D_PQ (P|Q)
        auxmol1 = _with_h_shell(auxmol)
        np.random.seed(6)
        dm = np.random.rand(auxmol1.nao, auxmol1.nao) - .5
        dm = dm + dm.T
        sorted_auxmol = int3c2e.Int3c2eOpt(mol, auxmol1).build().auxmol
        c_aux = sorted_auxmol.ctr_coeff
        de = int3c2e.int2c2e_ip1_per_atom(sorted_auxmol, c_aux.dot(cp.asarray(dm)).dot(c_aux.T))
        de = cp.asnumpy(de)
        assert abs(de.sum(axis=0)).max() < 1e-12

        def energy(coords):
            j2c = auxmol1.set_geom_(coords, unit='Bohr', inplace=False).intor('int2c2e')
            return .5 * np.einsum('pq,pq->', j2c, dm)
        assert abs(de - _fd_per_atom(energy, auxmol1)).max() < 2e-7

    # issue 754
    def test_quasi_lindep_auxbasis(self):
        mol = pyscf.M(atom=[('H', (0, 0, i*.7)) for i in range(4)],
                      basis='sto-3g', verbose=0)
        dm = np.eye(4) + .2

        # Use delta=1e-3 as a better-conditioned, approximate reference.
        delta = 1e-3
        auxmol_ref = pyscf.df.addons.make_auxmol(mol, {
            'H': [[0, [.5*(1-delta), 1.]],
                  [0, [.5*(1+delta), 1.]], [0, [2., 1.]]],
        })
        opt_ref = int3c2e.Int3c2eOpt(mol, auxmol_ref).build()

        # At delta=1e-4, forming the inverse metric amplifies roundoff errors.
        delta = 1e-4
        auxmol = pyscf.df.addons.make_auxmol(mol, {
            'H': [[0, [.5*(1-delta), 1.]],
                  [0, [.5*(1+delta), 1.]], [0, [2., 1.]]],
        })
        opt = int3c2e.Int3c2eOpt(mol, auxmol).build()

        ref = df_rhf_grad._jk_energy_per_atom(opt_ref, dm, hermi=1)
        grad = df_rhf_grad._jk_energy_per_atom(opt, dm, hermi=1)
        assert abs(grad - ref).max() < 1e-8

        dm_uhf = np.array([.6*dm, .4*dm])
        ref = df_uhf_grad._jk_energy_per_atom(opt_ref, dm_uhf, hermi=1)
        grad = df_uhf_grad._jk_energy_per_atom(opt, dm_uhf, hermi=1)
        assert abs(grad - ref).max() < 1e-8

if __name__ == "__main__":
    print("Full Tests for DF RHF Gradient")
    unittest.main()
