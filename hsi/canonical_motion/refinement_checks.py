"""Frame-local contact timing, numerical posture checks and revision regression audit."""
import numpy as np




def unchanged(proposal,parent):
    return proposal['constraints']==parent['constraints'] and all(np.allclose(proposal['targets'][k],parent['targets'][k],atol=1e-7,rtol=0) for k in parent['targets'])

