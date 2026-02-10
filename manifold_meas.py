''' 
This file simulates a factor graph where there is a rotation (SO3) measurement
at each time step, and a differential rotation measurement between each 
state.  This is be considered like a spacecraft with a star tracker and 
gyroscopes.  The more factor combined (assuming very high quality gyros),
the better the individual estimates will be.

This file has 2 main functions:
- create_measurements:  Simulates the described scenario, returning rotation 
    measurements, gyros, and the truth

- opt_rotations: Finds the optimal rotations given the measurements.
'''

import numpy as np
import SO3

def create_measurements(gyro_sig: float = 1E-5, 
                        meas_sig: float = 1E-3, 
                        n: int = 10, 
                        seed: int|None = None) \
                    -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    '''
    Function simulates a set of "n" rotation matrices, each with a measurement, 
    differential rotation measurements between time steps.  It also returns the
    true rotation matrices.

    Args:
        gyro_sig: Standard deviation of the gyro noise (should be very small)
        meas_sig: Standard deviation of the measurement noise (bigger -- the maximum noise of the output)
        n: Number of time steps
        seed: If you want to run a specific run, pass this in

    Returns:
        rotation measurements: n x 3 x 3 array of rotation measurements
        gyro measurements: (n-1) x 3 array of measurements
        Rs: The true 3x3 Rotation matrices: n x 3 x 3
    '''
    assert n>1, "n must be greater than 1"
    
    if seed is not None:
        np.random.seed(seed)

    Rs = np.zeros((n,3,3))
    gyro_meas = np.zeros((n-1,3))
    R_meas = np.zeros((n,3,3))
    v = np.random.randn(3) * .4
    Rs[0] = SO3.Exp(v) # Some random rotation
    R_meas[0] = SO3.Exp(v + np.random.randn(3) * meas_sig)
    for i in range(1,n):
        true_gyro = np.random.randn(3) * .05
        Rs[i] = Rs[i-1] @ SO3.Exp(true_gyro)
        R_meas[i] = SO3.Exp(SO3.Log(Rs[i]) + np.random.randn(3) * meas_sig)
        gyro_meas[i-1] = true_gyro + np.random.randn(3) * gyro_sig
    return R_meas, gyro_meas, Rs

def pinv_tens(T: np.ndarray) -> np.ndarray:
    '''
    Computes the "pseudoinverse" of a 3D tensor.  This is equivalent to
    forming a matrix of (rows) the 1st dimention of the tensor and (columns)
    the combined 2nd and 3rd dimension of the tensor.
    '''
    P = np.einsum('ijk,ljk -> il', T, T)
    Pinv = np.linalg.inv(P)
    return np.einsum('il,ljk -> ijk', Pinv, T)

def opt_rotations(R_meas: np.ndarray, gyro_meas: np.ndarray, meas_sd: float, gyro_sd: float) -> np.ndarray:
    n = R_meas.shape[0]
    curr_Vs = R_meas.copy()
    curr_vs = np.zeros((n,3)) # TODO:  do I need this?
    for i in range(n):  # To do measurements "on the manifold", need the "v" values
        curr_vs[i] = SO3.Log(curr_Vs[i])
    num_iters = 0
    delta = 1000
    while delta > 1E-5 and num_iters < 100:
        num_iters += 1
        # Create the residual (y) vector -- measuremnets first, then gyros
        y = np.zeros(3*n + 3*(n-1))
        # And the Least Squares Jacobian -- residual size x state size
        L = np.zeros((3*n + 3*(n-1), 3*n))
        # Rotation measurement residuals and their derivatives
        for i in range(n):
            diff_mat = R_meas[i].T @ curr_Vs[i]
            tmp_res = SO3.Log(diff_mat) # residual = manifold difference between rotation matrix and measurement
            y[3*i:3*(i+1)] = tmp_res
            # The derivative of this measurement
            dLog_dV = pinv_tens( SO3.dExp_dv(tmp_res) ) # first dimension is log, 2nd and 3rd are V
            dV_dx = np.einsum('jk,ikl -> ijl', diff_mat, SO3.basis_tensor) # first dimsion is x, 2nd and 3rd are V
            L[3*i:3*(i+1), 3*i:3*(i+1)] = np.einsum('ijk,ljk -> li', dLog_dV, dV_dx) # First dimension is y (log), 2nd is x
        # Gyro residuals
        gsi = 3*n # gsi = gyro_start_idx -- to make indexing more readable, hopefully!
        for i in range(n-1):
            diff_mat = curr_Vs[i].T @ curr_Vs[i+1] # compute the differential rotation
            diff_v = SO3.Log(diff_mat)
            tmp_res = diff_v - gyro_meas[i] # map to manifold and subtract gyro measurement
            y[gsi+3*i:gsi+3*(i+1)] = tmp_res
            # The derivative of this measurement, w.r.t. two different states
            dLog_dV = pinv_tens( SO3.dExp_dv(diff_v) ) # first dimension is log, 2nd and 3rd are V
            # First state is easier because we are doing "right multiplies"
            dV2_dx = np.einsum('jk,ikl -> ijl', diff_mat, SO3.basis_tensor) # first dimsion is x, 2nd and 3rd are V1 (second state)
            # Second state has to include the transpose in the Einstein notation
            dV1_dx = np.einsum('ijk,jl -> ikl', SO3.basis_tensor, diff_mat) # first dimsion is x, 2nd and 3rd are V2 (second state)
            #derivative for first state
            L[gsi+3*i:gsi+3*(i+1), 3*i:3*(i+1)] = np.einsum('ijk,ljk -> li', dLog_dV, dV1_dx) # First dimension is y (log), 2nd is x
            #And the second state
            L[gsi+3*i:gsi+3*(i+1), 3*(i+1):3*(i+2)] = np.einsum('ijk,ljk -> li', dLog_dV, dV2_dx) # First dimension is y (log), 2nd is x
        # Apply weighting to do the proper least squares
        y[:gsi] /= meas_sd
        L[:gsi] /= meas_sd
        y[gsi:] /= gyro_sd
        L[gsi:] /= gyro_sd
        # Solve the least squares problem
        delta_v = np.linalg.solve(L.T @ L, L.T @ y)
        # Update the rotations
        for i in range(n):
            curr_Vs[i] = curr_Vs[i] @ SO3.Exp(-delta_v[3*i:3*(i+1)])
        delta = np.linalg.norm(delta_v) # Check for convergence
    
    return curr_Vs

if __name__ == "__main__":
    n_MC = 1000
    n_states = 16
    gyro_sd = 1E-3
    meas_sd = 1E-1
    

    opt_true_diff = np.zeros((n_MC, n_states, 3))
    meas_true_diff = np.zeros((n_MC, n_states, 3))
    from tqdm import tqdm
    for i in tqdm(range(n_MC), desc='Running MC simulations', total=n_MC):
        R_meas, gyro_meas, truth = create_measurements(gyro_sig = gyro_sd, meas_sig = meas_sd, n = n_states)
        Rs_opt = opt_rotations(R_meas, gyro_meas, meas_sd, gyro_sd)
        for j in range(n_states):
            opt_true_diff[i,j] = SO3.Log(truth[j].T @ Rs_opt[j])
            meas_true_diff[i,j] = SO3.Log(R_meas[j].T @ truth[j])
    
    print(f'Average log diff true-opt: {np.mean(opt_true_diff)}')
    print(f'Average log diff meas-true: {np.mean(meas_true_diff)}')
    print(f'std_log diff true-opt: {np.std(opt_true_diff)}')
    print(f'std_log diff meas-true: {np.std(meas_true_diff)}')
    
    # print('Printing the 0th and some other random rotation matrix')
    # random_idx = np.random.randint(0, len(R_meas), 1)[0]
    # print("Measured rotations[0]:\n", R_meas[0])
    # print("Optimal rotations[0]:\n", Rs_opt[0])
    # print("True rotations[0]:\n", truth[0])
    # print("Log diff true-opt[0]:\n", SO3.Log(truth[0].T @ Rs_opt[0]))
    # print("Log diff meas-opt[0]:\n", SO3.Log(R_meas[0].T @ Rs_opt[0]))
    # print(f"Measured rotations[{ random_idx }]:\n", R_meas[random_idx])
    # print(f"Optimal rotations[{ random_idx }]:\n", Rs_opt[random_idx])
    # print(f"True rotations[{ random_idx }]:\n", truth[random_idx])
    # print(f"Log diff true-opt[{ random_idx }]:\n", SO3.Log(truth[random_idx].T @ Rs_opt[random_idx]))
    # print(f"Log diff meas-opt[{ random_idx }]:\n", SO3.Log(R_meas[random_idx].T @ Rs_opt[random_idx]))