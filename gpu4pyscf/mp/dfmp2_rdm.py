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

'''
Unrelaxed one-particle density of DF-MP2 and the orbital derivatives of the
DF-MP2 energy for a restricted reference with frozen occupied orbitals.

Notation: i, j active occupied, a, b virtual, p any orbital, mu, nu AOs,
P, Q auxiliary functions. B^Q_ia = sum_P (L^-1)_QP (ia|P) with (P|Q) = L L^T,
t_ij^ab = (ia|jb) / (e_i + e_j - e_a - e_b) and
Tt_ij^ab = (c_os + c_ss) t_ij^ab - c_ss t_ij^ba. The energy is
E = c_os E_os + c_ss E_ss with E_os = sum (ia|jb) t_ij^ab and
E_ss = sum (ia|jb) (t_ij^ab - t_ij^ba).
'''

import ctypes
import numpy as np
import cupy as cp
import cupyx.scipy.linalg
from pyscf import lib
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.utils import load_library
from gpu4pyscf.lib.cupy_helper import contract, get_avail_mem, ndarray
from gpu4pyscf.df.int3c2e_bdiv import Int3c2eOpt
from gpu4pyscf.df.df_jk import _make_factorized_dm
from gpu4pyscf.mp import dfmp2_addons
from gpu4pyscf.scf import cphf

libmp = load_library('libmp')


def _amplitudes(v, t, tt, energy, e_act, e_vir, e_i, c_os, c_ss):
    nvir, nact = v.shape[:2]
    err = libmp.dfmp2_amplitudes(
        ctypes.cast(t.data.ptr, ctypes.c_void_p),
        ctypes.cast(tt.data.ptr, ctypes.c_void_p),
        ctypes.cast(energy.data.ptr, ctypes.c_void_p),
        ctypes.cast(v.data.ptr, ctypes.c_void_p),
        ctypes.cast(e_act.data.ptr, ctypes.c_void_p),
        ctypes.cast(e_vir.data.ptr, ctypes.c_void_p),
        ctypes.c_double(e_i), ctypes.c_int(nact), ctypes.c_int(nvir),
        ctypes.c_double(c_os), ctypes.c_double(c_ss),
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    if err != 0:
        raise RuntimeError('dfmp2_amplitudes failed')


def pair_loop(cderi, e_act, e_vir, c_os, c_ss):
    '''The O(N^5) loop over the active occupied orbitals.

    Args:
        cderi : (nact, nvir, naux) array, B^Q_ia
        e_act, e_vir : orbital energies of the active occupied and the
            virtual orbitals

    Returns:
        e_os, e_ss, gh, p_occ, p_vir: gh[i,a,Q] = sum_jb Tt_ij^ab B^Q_jb;
        p_occ and p_vir are the active-occupied and virtual blocks of the
        unrelaxed PT2 density.
    '''
    nact, nvir, naux = cderi.shape
    e_act = cp.asarray(e_act, dtype=np.float64)
    e_vir = cp.asarray(e_vir, dtype=np.float64)
    e_act_cpu = e_act.get()
    cderi_2d = cderi.reshape(nact*nvir, naux)
    v = cp.empty((nvir, nact, nvir))
    t = cp.empty_like(v)
    tt = cp.empty_like(v)
    v_2d = v.reshape(nvir, nact*nvir)
    t_2d = t.reshape(nvir, nact*nvir)
    tt_2d = tt.reshape(nvir, nact*nvir)
    gh = cp.empty_like(cderi)
    energy = cp.zeros(2)
    p_vir = cp.zeros((nvir, nvir))
    # Accumulating P_occ per virtual a, one batched product of nvir
    # (nact x nvir) blocks per i, is faster than one product over (a, b).
    p_occ = cp.zeros((nvir, nact, nact))
    for i in range(nact):
        cp.cublas.gemm('N', 'T', cderi[i], cderi_2d, out=v_2d)
        _amplitudes(v, t, tt, energy, e_act, e_vir, e_act_cpu[i], c_os, c_ss)
        cp.cublas.gemm('N', 'N', tt_2d, cderi_2d, out=gh[i])
        cp.cublas.gemm('N', 'T', tt_2d, t_2d, out=p_vir, alpha=2., beta=1.)
        contract('ajb,alb->ajl', tt, t, alpha=-2., beta=1., out=p_occ)
    p_occ = p_occ.sum(axis=0)
    e_os, e_ss = energy.get()
    return e_os, e_ss, gh, p_occ, p_vir


def solve_metric_transpose(j2c_decomp, cderi):
    '''L^-T applied to the auxiliary index (the last one) of cderi. Returns
    the result; cderi may be overwritten'''
    shape = cderi.shape
    naux = shape[-1]
    if j2c_decomp['tag'] == 'cd':
        out = cupyx.scipy.linalg.solve_triangular(
            j2c_decomp['j2c_l'], cderi.reshape(-1, naux).T, trans='T', lower=True,
            overwrite_b=True)
        return out.T.reshape(shape)
    elif j2c_decomp['tag'] == 'eig':
        # j2c_l_inv is symmetric
        return cp.matmul(cderi.reshape(-1, naux), j2c_decomp['j2c_l_inv']).reshape(shape)
    raise ValueError(f'Unknown j2c decomposition tag: {j2c_decomp["tag"]}')


def sort_gamma(intopt, gam, verbose=None):
    '''Gamma with its auxiliary index in the sorted Cartesian basis of
    intopt.auxmol, in the order of the batched three-center integrals.

    The conversion runs over blocks of (i, a) rows, so besides gam it needs
    one copy of Gamma, after which the caller can drop gam.

    Returns:
        gam_sorted (nact, nvir, naux_cart) and the auxiliary batch size that
        defines its order, int3c2e_evaluator(aux_batch_size=batch_size,
        reorder_aux=True); the batch size fits the loops of get_y and of
        grad.dfmp2.get_grad_ns.
    '''
    mol = intopt.mol
    auxmol = intopt.auxmol
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()
    nact, nvir, naux = gam.shape
    nrow = nact * nvir
    nao = mol.nao
    naux_cart = auxmol.nao
    nao_pair = len(intopt.pair_and_diag_indices(cart=True, original_ao_order=False)[0])
    # Free memory once gam_sorted exists and gam is dropped, per auxiliary
    # function of the batched loops
    mem_avail = get_avail_mem() - 8 * nrow * naux_cart + gam.nbytes
    unit = 2 * nao_pair + nao * (nao + nact)
    # a batch holds at least one shell of the highest angular momentum, which
    # the integral evaluator never splits
    laux = auxmol.uniq_l_ctr[:,0].max()
    batch_size = max((laux+1)*(laux+2)//2, min(naux_cart, int(mem_avail*.5 / (8*unit))))
    aux_sorting = intopt.int3c2e_evaluator(
        aux_batch_size=batch_size, reorder_aux=True, cart=True)[1]
    gam = gam.reshape(nrow, naux)
    gam_sorted = cp.empty((nrow, naux_cart))
    blksize = max(1, int(2e8 / (8 * (naux + naux_cart))))
    for r0, r1 in lib.prange(0, nrow, blksize):
        gam_sorted[r0:r1,aux_sorting] = auxmol.apply_C_dot(gam[r0:r1], axis=1)
    log.timer_debug1('sort_gamma', *t0)
    return gam_sorted.reshape(nact, nvir, naux_cart), batch_size


def get_y(intopt, mo_coeff, act, vir, gam, batch_size, verbose=None):
    '''Orbital derivatives of the PT2 energy at fixed orbital energies.

    Y_pi = 4 sum_aP (pa|P) Gamma^P_ia and Y_pa = 4 sum_iP (pi|P) Gamma^P_ia,
    evaluated through the AO three-center integrals.

    Args:
        intopt : Int3c2eOpt of the AO and the auxiliary basis
        act, vir : indices of the active occupied and the virtual orbitals
        gam, batch_size : Gamma^P_ia = sum_Q (L^-T)_PQ gh[i,a,Q] and its
            auxiliary batch size from sort_gamma

    Returns:
        y_occ (nmo, nact) and y_vir (nmo, nvir)
    '''
    mol = intopt.mol
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()
    nact, nvir, naux_cart = gam.shape
    mo_coeff = mol.apply_C_dot(cp.asarray(mo_coeff), axis=0)
    c_act = cp.asarray(mo_coeff[:,act], order='C')
    c_vir = cp.asarray(mo_coeff[:,vir], order='C')
    nao = mo_coeff.shape[0]

    pair_addresses = intopt.pair_and_diag_indices(cart=True, original_ao_order=False)[0]
    i_addr, j_addr = divmod(pair_addresses, nao)
    nao_pair = len(pair_addresses)
    eval_j3c, _, _, aux_offsets = intopt.int3c2e_evaluator(
        aux_batch_size=batch_size, reorder_aux=True, cart=True)
    batch_size = int((aux_offsets[1:] - aux_offsets[:-1]).max())
    log.debug1('get_y: nao_pair=%d naux=%d batch_size=%d', nao_pair, naux_cart, batch_size)

    x = cp.zeros((nao, nact))
    z = cp.zeros((nao, nvir))
    buf = cp.empty(nao_pair * batch_size)
    j3c_full = cp.zeros((nao, nao, batch_size))
    buf1 = cp.empty(nao * batch_size * nact)
    for kbatch in range(len(aux_offsets) - 1):
        p0, p1 = aux_offsets[kbatch], aux_offsets[kbatch+1]
        dk = p1 - p0
        compressed = eval_j3c(aux_batch_id=kbatch, out=buf)
        j3c = j3c_full[:,:,:dk]
        j3c[j_addr,i_addr] = j3c[i_addr,j_addr] = compressed
        j3c = cp.ascontiguousarray(j3c).reshape(nao, nao*dk)
        gam_k = gam[:,:,p0:p1]
        # X_mu,i = sum_nu,P (mu nu|P) g[nu,P,i] with g[nu,P,i] = sum_a C_nu,a Gamma^P_ia
        g = contract('va,iaP->vPi', c_vir, gam_k, out=ndarray((nao, dk, nact), buffer=buf1))
        x += j3c.dot(g.reshape(nao*dk, nact))
        # Z_mu,a = sum_i,P (mu i|P) Gamma^P_ia: the occupied index first keeps
        # the product with the pair index at nao^2 nact instead of nao^2 nvir
        h = contract('uvP,vi->uiP', j3c.reshape(nao, nao, dk), c_act,
                     out=ndarray((nao, nact, dk), buffer=buf1))
        z += contract('uiP,iaP->ua', h, gam_k)
    log.timer_debug1('get_y', *t0)
    y_occ = mo_coeff.T.dot(x) * 4
    y_vir = mo_coeff.T.dot(z) * 4
    return y_occ, y_vir


def kernel(mp, mo_energy=None, mo_coeff=None, mo_occ=None, frozen_mask=None,
           with_y=True, with_gamma=False, intopt=None, verbose=None):
    '''PT2 energy components, unrelaxed density blocks and, with with_y, the
    orbital derivatives of the energy.

    intopt is an Int3c2eOpt of mp.mol and mp.auxmol to reuse, built if None.

    Returns:
        A dict with e_os, e_ss, p_occ (nact, nact), p_vir (nvir, nvir) and,
        with with_y, y_occ (nmo, nact) and y_vir (nmo, nvir). with_gamma
        adds the intermediates of the integral derivatives: gam and
        aux_batch_size, Gamma^P_ia = sum_Q (L^-T)_PQ gh[i,a,Q] in the layout
        of sort_gamma, and gamma (naux, naux), gamma_PQ =
        sum_ia Gamma^P_ia (L^-T B)^Q_ia, symmetrized.
    '''
    log = logger.new_logger(mp, verbose)
    t0 = t1 = log.init_timer()
    mol = mp.mol
    if mo_energy is None:
        mo_energy = mp.mo_energy
    if mo_coeff is None:
        mo_coeff = mp.mo_coeff
    if mp._scf.istype('ROHF'):
        raise NotImplementedError('DF-MP2 densities need a closed-shell RHF reference')
    masks = dfmp2_addons.mo_splitter_restricted(mp, frozen_mask=frozen_mask, mo_occ=mo_occ)
    if masks[3].any():
        raise NotImplementedError('DF-MP2 densities with frozen virtual orbitals')
    act = np.where(masks[1])[0]
    vir = np.where(masks[2])[0]
    mo_coeff = cp.asarray(mo_coeff)
    mo_energy = cp.asarray(mo_energy)
    nact = len(act)
    nvir = len(vir)

    if intopt is None:
        intopt = Int3c2eOpt(mol, mp.auxmol).build()
    j2c = dfmp2_addons.get_j2c_bdiv(intopt)
    j2c_decomp = dfmp2_addons.get_j2c_decomp_gpu(mp, j2c, alg=mp.j2c_decomp_alg, log=log)
    j2c = None
    cderi = cp.empty((nact, nvir, mp.auxmol.nao_cart()))
    cderi = dfmp2_addons.get_j3c_ovl_gpu_bdiv(
        mp, intopt, [mo_coeff[:,act]], [mo_coeff[:,vir]], [cderi], log=log)[0]
    cderi = dfmp2_addons.decompose_j3c_gpu(mp, j2c_decomp, [cderi], log=log)[0]
    t1 = log.timer('DF-MP2 densities: B', *t1)

    e_os, e_ss, gh, p_occ, p_vir = pair_loop(
        cderi, mo_energy[act], mo_energy[vir], mp.c_os, mp.c_ss)
    t1 = log.timer('DF-MP2 densities: pair loop', *t1)
    result = {'e_os': e_os, 'e_ss': e_ss, 'p_occ': p_occ, 'p_vir': p_vir}
    if not (with_y or with_gamma):
        return result

    gam = solve_metric_transpose(j2c_decomp, gh)
    gh = None
    if with_gamma:
        # (Gamma^T B) L^-1 needs one triangular solve of size naux
        naux = gam.shape[2]
        gamma = gam.reshape(-1, naux).T.dot(cderi.reshape(-1, naux))
        gamma = solve_metric_transpose(j2c_decomp, gamma)
        result['gamma'] = (gamma + gamma.T) * .5
    cderi = None
    gam, batch_size = sort_gamma(intopt, gam, log)
    if with_gamma:
        result['gam'] = gam
        result['aux_batch_size'] = batch_size
    if with_y:
        result['y_occ'], result['y_vir'] = get_y(intopt, mo_coeff, act, vir, gam, batch_size, log)
        t1 = log.timer('DF-MP2 densities: Y', *t1)
    log.timer('DF-MP2 densities', *t0)
    return result


def relaxed_densities(mp, inter, max_cycle=50, tol=1e-8, verbose=None):
    '''Relaxed PT2 density P and energy-weighted density W, MO basis, without
    the reference parts.

    The frozen-active block is P_Ii = -Y_Ii / (2 (e_I - e_i)); the
    virtual-occupied block solves the Z-vector equations
    (e_a - e_o) P_ao + 2 G[P_vo]_ao = -1/2 (Y_ao - Y_oa) - 2 G[P_fixed]_ao,
    where G[D] is the response of the reference Fock matrix
    (mf.gen_response).

    Args:
        inter : the result of kernel(mp, with_y=True)
    '''
    log = logger.new_logger(mp, verbose)
    mf = mp._scf
    mo_coeff = cp.asarray(mp.mo_coeff)
    mo_energy = cp.asarray(mp.mo_energy)
    mo_occ = cp.asarray(mp.mo_occ)
    masks = dfmp2_addons.mo_splitter_restricted(mp)
    frz = np.where(masks[0])[0]
    act = np.where(masks[1])[0]
    vir = np.where(masks[2])[0]
    occ = np.where(masks[0] | masks[1])[0]
    nmo = mo_coeff.shape[1]
    nocc = len(occ)
    nvir = len(vir)
    e = mo_energy

    p = cp.zeros((nmo, nmo))
    p[np.ix_(act, act)] = inter['p_occ']
    p[np.ix_(vir, vir)] = inter['p_vir']
    y = cp.zeros((nmo, nmo))
    y[:,act] = inter['y_occ']
    y[:,vir] = inter['y_vir']
    if len(frz) > 0:
        p_fa = -.5 * y[np.ix_(frz, act)] / (e[frz,None] - e[act])
        p[np.ix_(frz, act)] = p_fa
        p[np.ix_(act, frz)] = p_fa.T

    vresp = mf.gen_response(singlet=None, hermi=1)
    c_occ = mo_coeff[:,occ]
    c_vir = mo_coeff[:,vir]
    v_fixed = vresp(mo_coeff.dot(p).dot(mo_coeff.T))
    h1 = .5 * (y[np.ix_(vir, occ)] - y[np.ix_(occ, vir)].T)
    h1 += 2 * c_vir.T.dot(v_fixed).dot(c_occ)

    # The trial densities C_vir x C_occ^T + transpose have rank <= 2 nocc;
    # their factors let density-fitted exchange work on the low rank.
    def fvind(x):
        dm = _make_factorized_dm(contract('pa,xai->xpi', c_vir, x.reshape(-1, nvir, nocc)),
                                 c_occ, symmetrize=1)
        v = contract('xpq,qi->xpi', vresp(dm), c_occ)
        return contract('pa,xpi->xai', c_vir, v) * 2
    p_vo = cphf.solve(fvind, mo_energy, mo_occ, h1, max_cycle=max_cycle,
                      tol=tol, verbose=log)[0]
    p[np.ix_(vir, occ)] = p_vo
    p[np.ix_(occ, vir)] = p_vo.T

    # G[P] = G[P_fixed] + G[P_vo]; the second term again has rank <= 2 nocc
    v_rel = v_fixed + vresp(_make_factorized_dm(c_vir.dot(p_vo), c_occ, symmetrize=1))
    w = cp.zeros((nmo, nmo))
    w[np.ix_(occ, occ)] = 2 * c_occ.T.dot(v_rel).dot(c_occ)
    for idx in (act, vir):
        blk = np.ix_(idx, idx)
        w[blk] += .25 * (y[blk] + y[blk].T) + .5 * (e[idx,None] + e[idx]) * p[blk]
    w[np.ix_(vir, occ)] = .5 * y[np.ix_(occ, vir)].T + e[occ] * p_vo
    w[np.ix_(occ, vir)] = w[np.ix_(vir, occ)].T
    if len(frz) > 0:
        w_fa = e[act] * p[np.ix_(frz, act)]
        w[np.ix_(frz, act)] += w_fa
        w[np.ix_(act, frz)] += w_fa.T
    return p, w


def make_rdm1(mp, relaxed=False, ao_repr=False):
    '''DF-MP2 one-particle density matrix, the reference part included.

    The MO representation follows pyscf.mp.dfmp2_native.DFRMP2.make_rdm1.
    '''
    masks = dfmp2_addons.mo_splitter_restricted(mp)
    occ = np.where(masks[0] | masks[1])[0]
    act = np.where(masks[1])[0]
    vir = np.where(masks[2])[0]
    if relaxed:
        inter = kernel(mp, with_y=True)
        rdm1 = relaxed_densities(mp, inter)[0]
    else:
        inter = kernel(mp, with_y=False)
        nmo = mp.mo_coeff.shape[1]
        rdm1 = cp.zeros((nmo, nmo))
        rdm1[np.ix_(act, act)] = inter['p_occ']
        rdm1[np.ix_(vir, vir)] = inter['p_vir']
    rdm1[occ,occ] += 2.
    if ao_repr:
        mo_coeff = cp.asarray(mp.mo_coeff)
        rdm1 = mo_coeff.dot(rdm1).dot(mo_coeff.T)
    return rdm1
