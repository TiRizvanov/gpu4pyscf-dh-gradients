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
Analytic nuclear gradients of DF-MP2 and SCS-MP2 on an RHF reference and of
double hybrids on an RKS reference.

The gradient of E_ref + c_os E_os + c_ss E_ss is the gradient of the
reference plus

    sum_A [Tr(P F^A) - 2 Tr(W S^A)]
    + 4 sum Gamma^P_{mu nu} d(mu nu|P)/dA - 2 sum gamma_PQ d(P|Q)/dA

with the relaxed density P and the energy-weighted density W of
gpu4pyscf.mp.dfmp2_rdm.relaxed_densities and F^A the derivative of the
reference Fock matrix at fixed orbitals.

Reference: F. Weigend and M. Haser, Theor. Chem. Acc. 97, 331 (1997),
doi:10.1007/s002140050269 (RI-MP2 first derivatives).
'''

import numpy as np
import cupy as cp
from pyscf import lib, __config__
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import contract, get_avail_mem, ndarray, tag_array
from gpu4pyscf.grad import rhf as rhf_grad
from gpu4pyscf.grad import tdrhf as tdrhf_grad
from gpu4pyscf.grad.tdrks import _contract_xc_kernel
from gpu4pyscf.df import df_jk
from gpu4pyscf.df.int3c2e_bdiv import Int3c2eOpt, int2c2e_ip1_per_atom, int2c2e
from gpu4pyscf.df.grad.rhf import _int3c2e_ip1_per_atom, _gen_metric_solver
from gpu4pyscf.df.grad import tdrhf as df_tdrhf_grad
from gpu4pyscf.gto.mole import SortedMole
from gpu4pyscf.scf.jk import _VHFOpt
from gpu4pyscf.mp import dfmp2_rdm, dfmp2_addons


def get_grad_ns(intopt, mo_coeff, act, vir, gam, batch_size, gamma, verbose=None):
    '''Derivatives of the PT2 energy through the Coulomb integrals,

        4 sum Gamma^P_{mu nu} d(mu nu|P) - 2 sum gamma_PQ d(P|Q),

    with Gamma^P_{mu nu} = sum_ia C_{mu i} Gamma^P_ia C_{nu a}.

    Args:
        intopt : Int3c2eOpt of the AO and the auxiliary basis
        act, vir : indices of the active occupied and the virtual orbitals
        gam, batch_size, gamma : the intermediates gam, aux_batch_size and
            gamma of dfmp2_rdm.kernel(with_gamma=True)

    Returns:
        An array of shape (natm, 3)
    '''
    mol = intopt.mol
    auxmol = intopt.auxmol
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()
    naux_cart, nact, nvir = gam.shape
    mo_coeff = mol.apply_C_dot(cp.asarray(mo_coeff), axis=0)
    c_act = cp.asarray(mo_coeff[:,act], order='C')
    c_vir = cp.asarray(mo_coeff[:,vir], order='C')
    nao = mo_coeff.shape[0]
    pair_addresses = intopt.pair_and_diag_indices(cart=True, original_ao_order=False)[0]
    i_addr, j_addr = divmod(pair_addresses, nao)
    pair_addresses_t = j_addr * nao + i_addr
    log.debug1('get_grad_ns: nao_pair=%d naux=%d batch_size=%d',
               len(pair_addresses), naux_cart, batch_size)

    buf = cp.empty(nact * nao * batch_size)
    def get_dm_block(p0, p1, out):
        # D = 2 (Gamma + Gamma^T) for the symmetric density of _int3c2e_ip1_per_atom
        dk = p1 - p0
        tmp = contract('va,Pia->ivP', c_vir, cp.asarray(gam[p0:p1]),
                       out=ndarray((nact, nao, dk), buffer=buf))
        tmp = contract('ui,ivP->uvP', c_act, tmp, alpha=2.)
        tmp = tmp.reshape(nao*nao, dk)
        cp.take(tmp, pair_addresses, axis=0, out=out)
        out += tmp[pair_addresses_t]
    de_ao, de_aux = _int3c2e_ip1_per_atom(intopt, get_dm_block, batch_size)
    buf = None
    t0 = log.timer_debug1('get_grad_ns: int3c2e_ip1', *t0)

    de_2c = int2c2e_ip1_per_atom(auxmol, auxmol.apply_C_mat_CT(gamma))
    t0 = log.timer_debug1('get_grad_ns: int2c2e_ip1', *t0)
    return (de_ao + de_aux).get() - 4 * cp.asnumpy(de_2c)


def grad_elec(mp_grad, verbose=None):
    '''The PT2 part of the gradient, for all atoms'''
    mp = mp_grad.base
    mf = mp._scf
    log = logger.new_logger(mp_grad, verbose)
    t0 = t1 = log.init_timer()

    intopt = Int3c2eOpt(mp.mol, mp.auxmol).build()
    inter = dfmp2_rdm.kernel(mp, with_y=True, with_gamma=True, intopt=intopt, verbose=log)
    mp.e_corr_os = inter['e_os']
    mp.e_corr_ss = inter['e_ss']
    mp.e_corr = mp.c_os * mp.e_corr_os + mp.c_ss * mp.e_corr_ss
    if mp.e_hf is None:
        mp.e_hf = mp.get_e_hf()
    t1 = log.timer('DF-MP2 gradients: densities and Y', *t1)

    masks = dfmp2_addons.mo_splitter_restricted(mp)
    act = np.where(masks[1])[0]
    vir = np.where(masks[2])[0]
    de = get_grad_ns(intopt, mp.mo_coeff, act, vir, inter.pop('gam'),
                     inter.pop('aux_batch_size'), inter.pop('gamma'), log)
    t1 = log.timer('DF-MP2 gradients: Coulomb integral derivatives', *t1)

    p, w = dfmp2_rdm.relaxed_densities(
        mp, inter, mp_grad.cphf_max_cycle, mp_grad.cphf_conv_tol, log)
    t1 = log.timer('DF-MP2 gradients: Z-vector', *t1)

    mo_coeff = cp.asarray(mp.mo_coeff)
    p_ao = mo_coeff.dot(p).dot(mo_coeff.T)
    w_ao = mo_coeff.dot(w).dot(mo_coeff.T)
    mf_grad = mf.nuc_grad_method()
    de += cp.asnumpy(mf_grad._hcore_energy(p_ao, w_ao))
    de += _veff_derivative(mp_grad, p_ao)
    t1 = log.timer('DF-MP2 gradients: Fock and overlap derivatives', *t1)
    log.timer('DF-MP2 gradients (PT2 part)', *t0)
    return de


def _jk_pair_per_atom(mf, p_ao, j_factor=1., k_factor=1., omega=None):
    '''Tr(P G^A[D0]) for the two-electron operator G[D] = j_factor J[D] -
    k_factor K[D] / 2 of the reference (direct or density fitted), K with
    the range separation omega, through the density-pair contractions of the
    TDDFT gradients. D0 enters through its occupied orbitals, so that
    density-fitted exchange works on nocc columns.'''
    mol = mf.mol
    if isinstance(mf, df_jk._DFHF) and omega is None and k_factor != 0:
        return _df_jk_pair_per_atom(mf, p_ao, j_factor, k_factor)
    pairs = [[p_ao, tag_array(cp.asarray(mf.make_rdm1()), mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ)]]
    if isinstance(mf, df_jk._DFHF):
        auxmol = mf.with_df.auxmol
        with mol.with_range_coulomb(omega), auxmol.with_range_coulomb(omega):
            opt = Int3c2eOpt(SortedMole.from_mol(mol, decontract=True), auxmol).build()
        de = df_tdrhf_grad._jk_energies_per_atom(
            opt, pairs, [j_factor], [k_factor], sum_results=True, omega=omega)
    else:
        vhfopt = mf._opt_gpu.get(omega)
        if vhfopt is None:
            with mol.with_range_coulomb(omega):
                vhfopt = mf._opt_gpu[omega] = _VHFOpt(mol, mf.direct_scf_tol).build()
        de = tdrhf_grad._jk_energies_per_atom(
            vhfopt, pairs, [j_factor], [k_factor], omega, sum_results=True)
    # The pair contraction is the derivative of Tr(P G[D0]) / 2
    return 2 * cp.asnumpy(de)


def _df_jk_pair_per_atom(mf, p_ao, j_factor=1., k_factor=1., verbose=None):
    '''Tr(P G^A[D0]) of a density-fitted reference, G[D] = j_factor J[D] -
    k_factor K[D] / 2 without range separation.

    D0 = L0 L0^T enters through its occupied orbitals. With
    A^P_{mu i} = sum_nu (mu nu|P) L0_{nu i}, Abar = M A and M = (P|Q)^-1,
    Tr(P K[D0]) = sum_i sum_PQ A^P_i^T P A^Q_i M_PQ, so each step costs
    O(naux nao^2 nocc) as the reference gradient does (the density-pair
    contractions of df.grad.tdrhf factorize P, whose rank is nao).
    '''
    log = logger.new_logger(mf, verbose)
    t0 = log.init_timer()
    mol = mf.with_df.mol
    opt = Int3c2eOpt(SortedMole.from_mol(mol, decontract=True), mf.with_df.auxmol).build()
    smol = opt.mol
    auxmol = opt.auxmol
    mo_occ = cp.asarray(mf.mo_occ)
    l0 = cp.asarray(mf.mo_coeff)[:,mo_occ>0] * cp.sqrt(mo_occ[mo_occ>0])
    l0 = cp.asarray(smol.apply_C_dot(l0, axis=0), order='C')
    p = smol.apply_C_mat_CT(cp.asarray(p_ao))
    d0 = l0.dot(l0.T)
    nao, nocc = l0.shape
    naux = auxmol.nao
    pair_addresses = opt.pair_and_diag_indices(cart=True, original_ao_order=False)[0]
    i_addr, j_addr = divmod(pair_addresses, nao)
    nao_pair = len(pair_addresses)

    # The exchange part is a sum over occupied orbitals, so A is formed for a
    # block of them at a time (one block unless naux nao nocc is too large).
    # Buffers are allocated once: per auxiliary function the integral pass
    # needs nao_pair + nao^2, the derivative pass nao_pair + 2 nao^2 + nao nocc_blk
    mem_avail = get_avail_mem() - naux * naux * 8
    nocc_blk = int(max(1, min(nocc, mem_avail * .3 / (8 * naux * nao))))
    mem_avail -= naux * nao * nocc_blk * 8
    unit = nao_pair + 2 * nao * nao + nao * nocc_blk
    # a batch holds at least one shell of the highest angular momentum
    laux = auxmol.uniq_l_ctr[:,0].max()
    batch_size = max((laux+1)*(laux+2)//2, min(naux, int(mem_avail*.4 / (8*unit))))
    eval_j3c, aux_sorting, _, aux_offsets = opt.int3c2e_evaluator(
        aux_batch_size=batch_size, reorder_aux=True, cart=True)
    log.debug1('_df_jk_pair_per_atom: nao_pair=%d naux=%d nocc=%d nocc_blk=%d batch_size=%d',
               nao_pair, naux, nocc, nocc_blk, batch_size)

    # M = (P|Q)^-1 of the user auxiliary basis; the integral layout is the
    # sorted Cartesian basis permuted by aux_sorting
    j2c = int2c2e(auxmol)
    metric_solve = _gen_metric_solver(j2c, 'CD' if not auxmol.mol.cart else 'ED')
    j2c = None
    def apply_metric(x):
        x = auxmol.CT_dot_mat(x[aux_sorting])
        return auxmol.C_dot_mat(metric_solve(x, overwrite=True))

    a3_buf = cp.empty(naux * nao * nocc_blk)
    buf = cp.empty(nao_pair * batch_size)
    buf1 = cp.empty(nao * nao * batch_size)
    buf2 = cp.empty(nao * nao * batch_size)
    buf3 = cp.empty(batch_size * nao * nocc_blk)
    w_k = cp.zeros((naux, naux))
    de = 0
    jvec = None
    for i0, i1 in lib.prange(0, nocc, nocc_blk):
        l0_blk = cp.ascontiguousarray(l0[:,i0:i1])
        nb = i1 - i0
        with_j = jvec is None
        # A[P,mu,i] and, with the first block, (P|P_dens), (P|D0) for the Coulomb part
        a3 = ndarray((naux, nao, nb), buffer=a3_buf)
        if with_j:
            jvec = cp.empty((2, naux))
            dms = cp.stack([p, d0]).reshape(2, nao*nao)
        for kbatch in range(len(aux_offsets) - 1):
            p0, p1 = aux_offsets[kbatch], aux_offsets[kbatch+1]
            compressed = eval_j3c(aux_batch_id=kbatch, out=buf)
            j3c = ndarray((nao, nao, p1-p0), buffer=buf1)
            j3c[:] = 0.
            j3c[j_addr,i_addr] = j3c[i_addr,j_addr] = compressed
            contract('uvP,vi->Pui', j3c, l0_blk, out=a3[p0:p1])
            if with_j:
                jvec[:,p0:p1] = dms.dot(j3c.reshape(nao*nao, p1-p0))
        j3c = compressed = dms = None
        if with_j:
            jvec[:,aux_sorting] = apply_metric(jvec.T).T
        a3 = a3.reshape(naux, nao*nb)
        blksize = max(1, int(2e8 / (8 * naux)))
        for c0, c1 in lib.prange(0, nao*nb, blksize):
            a3[aux_sorting,c0:c1] = apply_metric(a3[:,c0:c1])
        t0 = log.timer_debug1('_df_jk_pair_per_atom: A', *t0)

        def get_dm_block(p0, p1, out):
            # D^P = j ((M b)_P P + (M a)_P D0) - k sym(sum_i (P Abar^P)_{mu i} L0_{nu i})
            dk = p1 - p0
            pa = contract('uv,Pvi->Pui', p, a3[p0:p1].reshape(dk, nao, nb),
                          out=ndarray((dk, nao, nb), buffer=buf3))
            # the two-center weights of the exchange part, sum_i Abar^R_i^T P Abar^S_i
            w_k[:,p0:p1] += a3.dot(pa.reshape(dk, nao*nb).T)
            k3 = contract('Pui,vi->uvP', pa, l0_blk, alpha=-.5*k_factor,
                          out=ndarray((nao, nao, dk), buffer=buf1))
            dm = cp.add(k3, k3.transpose(1,0,2), out=ndarray((nao, nao, dk), buffer=buf2))
            if with_j:
                contract('uv,P->uvP', p, j_factor * jvec[1,p0:p1], beta=1., out=dm)
                contract('uv,P->uvP', d0, j_factor * jvec[0,p0:p1], beta=1., out=dm)
            cp.take(dm.reshape(nao*nao, dk), pair_addresses, axis=0, out=out)
        de_ao, de_aux = _int3c2e_ip1_per_atom(opt, get_dm_block, batch_size)
        de += de_ao + de_aux
        t0 = log.timer_debug1('_df_jk_pair_per_atom: int3c2e_ip1', *t0)
    a3 = a3_buf = buf = buf1 = buf2 = buf3 = None

    # sum_RS (R|S)^A W_RS with W = -j sym((M a)(M b)^T) + (k/2) W_k
    w = jvec[0][:,None] * jvec[1]
    w = (w + w.T) * (-.5 * j_factor) + (w_k + w_k.T) * (.25 * k_factor)
    w = w[aux_sorting[:,None],aux_sorting]
    de_2c = int2c2e_ip1_per_atom(auxmol, w)
    log.timer_debug1('_df_jk_pair_per_atom: int2c2e_ip1', *t0)
    # int2c2e_ip1_per_atom gives the derivatives of (1/2) sum W_RS (R|S)
    return de.get() + 2 * cp.asnumpy(de_2c)



def _veff_derivative(mp_grad, p_ao):
    '''Tr(P V^A[D0]): the derivative of the two-electron part of the reference
    Fock matrix at fixed orbitals, contracted with P'''
    mf = mp_grad.base._scf
    mol = mf.mol
    jk_terms = [(1., 1., None)]
    if mf.istype('KohnShamDFT'):
        ni = mf._numint
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
        # The factors of grad.rks.energy_ee: exchange alpha erf(w r)/r +
        # hyb erfc(w r)/r as full range plus a short-range (omega < 0) term
        if not ni.libxc.is_hybrid_xc(mf.xc):
            jk_terms = [(1., 0., None)]
        elif omega == 0:
            jk_terms = [(1., hyb, None)]
        elif alpha == 0:
            jk_terms = [(1., 0., None), (0., hyb, -omega)]
        else:
            jk_terms = [(1., alpha, None), (0., hyb - alpha, -omega)]
    de = 0
    for j_factor, k_factor, omega in jk_terms:
        if j_factor != 0 or k_factor != 0:
            de += _jk_pair_per_atom(mf, p_ao, j_factor, k_factor, omega)

    if mf.istype('KohnShamDFT'):
        # <nabla mu|v_xc|nu> contracted with P, and the response of v_xc to the
        # density change of the moving basis functions, int f_xc rho_P rho^A[D0].
        # _contract_xc_kernel builds the f_xc term from 2 rho[dmvo] (a spin-
        # adapted transition density of TDDFT), so dmvo = P/2 gives rho_P.
        f1, _, v1 = _contract_xc_kernel(mp_grad, mf.xc, p_ao * .5, None, True, False, True)[:3]
        de += rhf_grad.contract_h1e_dm(mol, v1[1:], p_ao, hermi=1)
        de += rhf_grad.contract_h1e_dm(mol, f1[1:], cp.asarray(mf.make_rdm1()), hermi=1)
    return de


class Gradients(rhf_grad.GradientsBase):
    '''Nuclear gradients of DF-MP2 on an RHF reference and of double hybrids
    (DFMP2 or DoubleHybrid on an RKS reference).

    The energy is e_tot of the DFMP2 or DoubleHybrid object; frozen occupied
    orbitals are allowed. grid_response applies to the reference gradient.
    '''

    cphf_max_cycle = getattr(__config__, 'grad_dfmp2_Gradients_cphf_max_cycle', 50)
    cphf_conv_tol = getattr(__config__, 'grad_dfmp2_Gradients_cphf_conv_tol', 1e-8)
    grid_response = False

    _keys = {'cphf_max_cycle', 'cphf_conv_tol', 'grid_response'}

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info('\n')
        log.info('******** %s gradients for %s ********',
                 self.base.__class__, self.base._scf.__class__)
        log.info('c_os = %g, c_ss = %g', self.base.c_os, self.base.c_ss)
        log.info('cphf_conv_tol = %g', self.cphf_conv_tol)
        log.info('cphf_max_cycle = %d', self.cphf_max_cycle)
        return self

    grad_elec = grad_elec

    def kernel(self, atmlst=None):
        if atmlst is None:
            atmlst = self.atmlst
        else:
            self.atmlst = atmlst
        # check_sanity rejects the unsupported references, at any verbosity
        self.check_sanity()
        if self.verbose >= logger.INFO:
            self.dump_flags()

        log = logger.new_logger(self)
        t0 = log.init_timer()
        mf_grad = self.base._scf.nuc_grad_method()
        mf_grad.verbose = self.verbose
        if hasattr(mf_grad, 'grid_response'):
            mf_grad.grid_response = self.grid_response
        de = mf_grad.kernel() + self.grad_elec()
        log.timer('DF-MP2 gradients', *t0)
        if atmlst is not None:
            de = de[list(atmlst)]
        self.de = de
        self._finalize()
        return self.de

    def as_scanner(self):
        raise NotImplementedError('Gradient scanner of DF-MP2')

    def check_sanity(self):
        mf = self.base._scf
        if not mf.istype('RHF') or mf.istype('ROHF'):
            raise NotImplementedError('DF-MP2 gradients need a closed-shell restricted reference')
        if mf.istype('KohnShamDFT'):
            if mf.do_nlc():
                raise NotImplementedError('Double-hybrid gradients with NLC')
            if mf._numint._xc_type(mf.xc) not in ('LDA', 'GGA'):
                raise NotImplementedError('Double-hybrid gradients need an LDA or GGA functional')
        return self

Grad = Gradients
