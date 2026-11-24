#!/usr/bin/env python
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

########################################
#  DF-MP2 and SCS-MP2 relaxed densities and nuclear gradients
########################################

import pyscf
from gpu4pyscf.scf import RHF
from gpu4pyscf.mp import dfmp2

atom = '''
O       0.0000000000    -0.0000000000     0.1174000000
H      -0.7570000000    -0.0000000000    -0.4696000000
H       0.7570000000     0.0000000000    -0.4696000000
'''

mol = pyscf.M(atom=atom, basis='def2-svp')
# The reference can be direct or density fitted; its gradient is part of the result
mf = RHF(mol).density_fit()
mf.kernel()

# The PT2 part uses its own RI basis; frozen=1 freezes the oxygen 1s orbital
ptobj = dfmp2.DFMP2(mf, frozen=1, auxbasis='def2-svp-ri')
g = ptobj.Gradients().kernel()
print('MP2 total energy', ptobj.e_tot)

# The relaxed density (AO basis, reference part included) gives MP2 properties
rdm1 = ptobj.make_rdm1(relaxed=True, ao_repr=True)
dip = mf.dip_moment(dm=rdm1.get(), unit='Debye')

# SCS-MP2: the opposite- and same-spin scaling factors define the energy
# e_corr = c_os * e_corr_os + c_ss * e_corr_ss whose gradient is computed
ptobj.c_os, ptobj.c_ss = 6/5, 1/3
g = ptobj.Gradients().kernel()
print('SCS-MP2 total energy', ptobj.e_tot)

# Large systems: fp_type='FP32' runs the two O(N^5) products of the pair loop
# in single precision (the rest stays FP64), and force_outcore keeps the
# three-index arrays in host memory, streamed through the GPU; it is chosen
# automatically when they do not fit on the GPU.
ptobj.fp_type = 'FP32'
ptobj.force_outcore = True
g = ptobj.Gradients().kernel()
