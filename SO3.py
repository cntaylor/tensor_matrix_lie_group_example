import numpy as np
from math import sin, cos, sqrt, asin, acos, pi, isclose

# The basis tensor for SO3 -- 3 skew symmetric matrices
basis_tensor = np.array([[[0, 0, 0.],
                          [0, 0, -1.],
                          [0, 1, 0]],
                         [[0, 0, 1.],
                          [0, 0, 0],
                          [-1, 0, 0]],
                         [[0, -1, 0.],
                          [1, 0, 0],
                          [0, 0, 0]]
                         ])

P = np.einsum('ijk,ljk -> li', basis_tensor, basis_tensor) # This is a projection matrix
Pinv = np.linalg.inv(P)

# These functions help make things more numerically stable -- Thanks to Google Gemini!
def sinx_over_x(x : float) -> float:
    if abs(x) < 1E-8:
        return 1 - x**2 / 6 + x**4 / 120 # a Taylor series expansion
    else:
        return sin(x)/x

def one_minus_cosx_over_xsq(x : float) -> float:
    if abs(x) < 1E-5:
        return (1 - x**2 / 12)/2 # a Taylor series expansion
    else:
        return (1-cos(x))/x**2

def cosx_over_x_minus_sinx_over_xsq(x : float) -> float:
    if abs(x) < 1E-5:
        return x*(-1/3 + x**2 * (1/30 - x**2/840)) # a Taylor series expansion
    else:
        return cos(x)/x - sin(x)/x**2
    
def xsinx_minus_twice_one_minus_cosx_over_xcube(x : float) -> float:
    if abs(x) < 1E-3:
        return x*(-1/12 + x**2* (1/180 - x**2/6720)) # a Taylor series expansion
    else:
        return (x*sin(x) - 2*(1-cos(x)))/x**3
    
####### Actual SO3 worker functions #######

def Exp(v: np.array) -> np.array:
    '''
    take in a 3-vector and create an SO3 assuming it is a Rodrigues vector
    (the vector is the axis of rotation times the angle of rotation)

    Args:  a single 3-vector (np.array)

    Returns: a 3x3 matrix
    '''
    # What is the skew symmetric matrix to be "exponentiated"
    SS = np.einsum('i,ijk -> jk', v, basis_tensor)
    # The more general method would be to:
    # V = np.expm(SS)
    # but more efficient and precise is to use the following (with numerical stability parameters) 
    theta = np.linalg.norm(v)
    V = np.eye(3) + sinx_over_x(theta)*SS + one_minus_cosx_over_xsq(theta)*(SS @ SS)
    return V

def dExp_dv(v: np.array) -> np.array:
    '''
    Takes in a 3-vector and creates the 3x3x3 tensor expressing the derivative of the exponential

    Args:  a single 3-vector (np.array)

    Returns: a 3x3x3 tensor. First index is v, next two are for Exp(v) (row,col)
    '''
    # Compute the derivative, breaking it apart into theta and non-theta parts
    # theta parts
    SS = np.einsum('i,ijk -> jk', v, basis_tensor)
    theta = np.linalg.norm(v)
    dtheta_dv = v/theta if theta > 1E-8 else np.ones(3)
        
    dV_dtheta = cosx_over_x_minus_sinx_over_xsq(theta) * SS +\
                xsinx_minus_twice_one_minus_cosx_over_xcube(theta) * (SS @ SS)
    # Non-theta parts
    dSSsquared_dv = np.einsum('ijk,kl -> ijl', basis_tensor, SS) +\
                    np.einsum('jk,ikl -> ijl', SS, basis_tensor)
    # Combine it all together
    return np.einsum('i,jk -> ijk', dtheta_dv, dV_dtheta) +\
            sinx_over_x(theta)*basis_tensor + \
            one_minus_cosx_over_xsq(theta)*dSSsquared_dv
                        

def Log(V: np.array) -> np.array:
    '''
    take in a 3x3 matrix and compute the Rodrigues vector.  To be numerically
    stable, uses two methods depending on the trace of V

    Args:  a single 3x3 matrix (np.array)

    Returns: a 3-vector (np.array)
    '''
    trace_V = min(max(np.trace(V),-1),3) # Just to be sure...
    two_times_off_diag = np.einsum('ijk,jk->i',basis_tensor,V)
    if trace_V < 0: # more numerically stable as trace_V -> -1
        sin_theta = 1/2 * sqrt((3-trace_V)*(1+trace_V))
        theta = pi - asin(sin_theta)
        n_squared = (2. * np.diag(V) + (1-trace_V))/(3-trace_V)
        return np.sign(two_times_off_diag) * np.sqrt(n_squared) * theta
    else:
        gamma = (trace_V - 1)/2
        theta = acos(gamma)
        s = 1/(2*sinx_over_x(theta))
        return s*two_times_off_diag

################# Unit tests #################
def ut_Exp():
    # This is relatively hard to do. Best is to put in a few simple cases that we 
    # know something about ... but it's still hard
    
    #Check identity
    assert np.allclose(np.eye(3),Exp(np.zeros(3))), 'zeros does not give identity in Exp'
    # Check rotations around a single axis
    for axis in range(3):
        v = np.zeros(3)
        theta = np.random.randn()*.4
        v[axis] = theta
        M = Exp(v)
        # Check that this turned into a Givens rotation on the axes not being rotated around
        axis_p = (axis+1) %3  #axis +1
        axis_pp = (axis+2) %3  #axis +2
        assert isclose(M[axis_p,axis_p], cos(theta)), 'Exp not working as expected'
        assert isclose(M[axis_pp,axis_pp],  cos(theta)), 'Exp not working as expected'
        assert isclose(M[axis_p,axis_pp], -sin(theta)), 'Exp not working as expected'
        assert isclose(M[axis_pp,axis_p], sin(theta)), 'Exp not working as expected'
    #TODO: (maybe)  Think of a good unit test that is more than one axis that is not just
    # "I know the answer"  Or maybe add a couple "I know the answer".  Maybe do really small
    # rotations and make sure you basically get I+[small vector]^  ?

def ut_exp_and_log():
    '''
    Unit test for the Exp and Log functions.

    Verifies that if you start with a random 3-vector, convert it to a SO3 matrix using Exp,
    and then convert it back to a 3-vector using Log, that the two 3-vectors are the same.

    Also does some testing close to 0 and pi
    '''
    for scale in [0.2, 0.4, 0.6, 0.8, 1, 1.2]:
        # print('------- scale',scale,'-------------')
        for i in range(5):
            v = np.array([pi+2,0,0])
            while np.linalg.norm(v) > pi:
                v = np.random.randn(3) * scale
            M = Exp(v)
            v_reconstructed = Log(M)
            assert np.allclose(v, v_reconstructed), "Exp and Log functions do not invert each other properly"

    for i in range(5):
        v = np.random.randn(3) * 1E-9
        M = Exp(v)
        v_reconstructed = Log(M)
        assert np.allclose(v, v_reconstructed), "Exp and Log functions do not invert each other properly with a small v"

    for i in range(5):
        v = np.random.randn(3) 
        v = v/np.linalg.norm(v) * (pi-1E-9) 
        M = Exp(v)
        v_reconstructed = Log(M)
        assert np.allclose(v, v_reconstructed), "Exp and Log functions do not invert each other close to pi"

def ut_dExp_dv():
    num_delta = 1E-6
    for i in range(15):
        scale = 0.7 if i<5 else ( 1E-4 if i < 10 else (pi-1E-9) )
        v = np.random.randn(3)
        if i >= 5:
            v = v/np.linalg.norm(v)
        v *= scale

        dV_dv_computed = dExp_dv(v)
        dV_dv_numerical = np.zeros((3,3,3))
        V = Exp(v)
        for j in range(3):
            dv = np.zeros(3)
            dv[j] = num_delta
            dV_dv_numerical[j,:,:] = (Exp(v + dv) - V)/num_delta
        assert np.allclose(dV_dv_computed, dV_dv_numerical, atol=num_delta), "dExp_dv does not give the right derivative"

if __name__ == '__main__':
    ut_Exp()
    ut_exp_and_log()
    ut_dExp_dv()
    print ("Unit tests passed.  SO3 functions appear to be working.")