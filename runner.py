#this file executes NPL Simulations and fetches some parameters
# Usage: 'python runner.py [initial concentration] [equilibrium concentration] [Attempt frequency]'

import sys
import numpy as np

import nplSimusFinal

if len(sys.argv) != 4:
    sys.exit('Usage: python runner.py <initial concentration> <cstar> <kP>\n'
             '  initial concentration: Z.modelSetup[\'y0\'][0]\n'
             '  cstar: equilibrium concentration, Z.physicalProperties[\'cstar\']\n'
             '  kP: attempt frequency, Z.params[1]')

Z = nplSimusFinal.nplSimus()

Z.modelSetup['y0'][0] = float(sys.argv[1])
Z.physicalProperties['cstar'] = float(sys.argv[2])
Z.params[1] = float(sys.argv[3])

Z.solve()

#quick check
print(Z.output['c'])

#save the output
savestring = 'final.cstar'+sys.argv[2]+'kP'+str(Z.params[1])+'.npy'
np.save(savestring,Z.output)

#to load the saved output: np.load('my_file.npy', allow_pickle=True).item()
