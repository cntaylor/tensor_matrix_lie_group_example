import SO3
import numpy as np

'''
This file contains three main functions:
    create_X_Y:  Creates simulated data to test out the opimization methods described
                 in th next two functions and in the paper.  Basically, make two sets of
                 points, each a rotation away from each other.  Then, find that rotation.

    opt_rotation_dV_dv:  This function takes in two lists of points (Nx3 arrays) and finds the optimal rotation between them.
                        Corresponds with section 4.2.1 of the paper, the first rotation method (directly using dV_dv).

    opt_rotation_diff_mat:  This function takes in two lists of points (Nx3 arrays) and finds the optimal rotation between them.
                        Corresponds with section 4.2.1 of the paper, the second rotation method (using a difference matrix D).
'''

def create_X_Y(n: int = 10, box_size: float = 20.0, noise_sd : float = 0.1, seed: int|None = None) \
            -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    '''
    Creates a cube (box) with each edge of size box_edge, centered on 0.  Then puts n points in the box,
    uniformly distributed.  This truth.  Then creates X by just adding noise to the true points.  Y is
    created by rotating the points by a rotation (random) and then adding noise.

    Args:
        n: number of points
        box_size: size of the cube
        noise_sd: standard deviation of the noise
        seed: If you want to run a specific run, pass this in

    Returns:  Tuple containing
        X: n x 3 array of points
        Y: n x 3 array of points
        R: The true 3x3 Rotation matrix mapping Y to X
    
    '''
    if seed is not None:
        np.random.seed(seed)
    true_points = np.random.rand(n,3) * box_size - box_size/2
    X = true_points + np.random.randn(n,3) * noise_sd
    R = SO3.Exp(np.random.randn(3) * .5) # Random rotation matrix
    Y = (R@X.T).T + np.random.randn(n,3) * noise_sd
    return X, Y, R.T

def opt_rotation_dV_dv(X: np.ndarray,Y: np.ndarray, init_rot: np.ndarray = np.eye(3)) -> np.ndarray:
    '''
    This function takes in two lists of points (Nx3 arrays) and finds the optimal rotation between them.
    Corresponds with section 4.2.1 of the paper, the first rotation method (directly using dV_dv).

    Args:
        X: N x 3 array of points
        Y: N x 3 array of points
        init_rot: 3x3 initial rotation matrix.  Default is identity

    Returns:
        3x3 rotation matrix (C) that minimizes X - C_x_y @ Y
    '''
    assert X.shape == Y.shape and X.shape[1] == 3, "X and Y must be N x 3 arrays"
    num_iters = 0
    delta = 1000
    curr_C_x_y = init_rot
    curr_v = SO3.Log(curr_C_x_y) # Only required for this method
    L = np.zeros((3*X.shape[0], 3))
    while delta > 1E-5 and num_iters < 100:
        num_iters += 1
        y = (X.T - curr_C_x_y @ Y.T).T.flatten()
        for i in range(len(X)):
            L[3*i:3*(i+1),:] = -np.einsum('ijk,k -> ji', SO3.dExp_dv(curr_v), Y[i])
        M = L.T @ L
        delta_v = np.linalg.solve(M, L.T @ y)
        curr_v -= delta_v # Compute new vector directly
        curr_C_x_y = SO3.Exp(curr_v)
        delta = np.linalg.norm(delta_v)
    print("Number of iterations, dVdv: ", num_iters)
    return curr_C_x_y

def opt_rotation_diff_mat(X: np.ndarray,Y: np.ndarray, init_rot: np.ndarray = np.eye(3)) -> np.ndarray:
    '''
    This function takes in two lists of points (Nx3 arrays) and finds the optimal rotation between them.
    Corresponds with section 4.2.1 of the paper, the second rotation method (using a difference matrix D).

    Args:
        X: N x 3 array of points
        Y: N x 3 array of points
        init_rot: 3x3 initial rotation matrix.  Default is identity

    Returns:
        3x3 rotation matrix (C) that minimizes X - C_x_y @ Y
    '''
    assert X.shape == Y.shape and X.shape[1] == 3, "X and Y must be N x 3 arrays"
    num_iters = 0
    delta = 1000
    curr_C_x_y = init_rot
    L = np.zeros((3*X.shape[0], 3))
    while delta > 1E-5 and num_iters < 100:
        num_iters += 1
        y = (X.T - curr_C_x_y @ Y.T).T.flatten()
        for i in range(len(X)):
            L[3*i:3*(i+1),:] = -np.einsum('jk,ikl,l -> ji', curr_C_x_y, SO3.basis_tensor, Y[i])
        M = L.T @ L
        delta_v = np.linalg.solve(M, L.T @ y)
        curr_C_x_y = curr_C_x_y @ SO3.Exp(-delta_v)
        delta = np.linalg.norm(delta_v)
    print('Number of iterations, Diff Mat: ', num_iters)
    return curr_C_x_y

if __name__ == '__main__':
    X, Y, R = create_X_Y(n=10, noise_sd=0.1)
    C1 = opt_rotation_dV_dv(X, Y)
    C2 = opt_rotation_diff_mat(X, Y)
    print ('Truth: \n', R)
    print ('dV_dv: \n', C1)
    print ('Diff Mat: \n', C2)