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
#  Double-hybrid energy and nuclear gradients
########################################

import pyscf
from gpu4pyscf import dft
from gpu4pyscf.mp import dfmp2

atom = '''
O       0.0000000000    -0.0000000000     0.1174000000
H      -0.7570000000    -0.0000000000    -0.4696000000
H       0.7570000000     0.0000000000    -0.4696000000
'''

mol = pyscf.M(atom=atom, basis='def2-svp')

# B2PLYP (Grimme, J. Chem. Phys. 124, 034108 (2006)): the SCF is the hybrid
# part, 53% HF and 47% B88 exchange with 73% LYP correlation; PySCF does not
# parse the name 'B2PLYP', so the functional is given explicitly.
mf = dft.RKS(mol, xc='0.53*HF + 0.47*B88, 0.73*LYP').density_fit()
mf.kernel()

# E = E_SCF + c_os E_os + c_ss E_ss with c_os = c_ss = 0.27 (no dispersion)
dh = dfmp2.DoubleHybrid(mf, c_os=0.27, c_ss=0.27, frozen=1, auxbasis='def2-svp-ri')
dh.kernel()
print('B2PLYP total energy', dh.e_tot)

g = dh.Gradients()
# grid_response applies to the gradient of the SCF part
g.grid_response = True
de = g.kernel()
