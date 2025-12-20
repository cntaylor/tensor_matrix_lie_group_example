The goal of this repository is to demonstrate how to perform optimization in matrix Lie groups using tensor notation.  This demonstration is associated with the tutorial paper describing these methods found at [TO BE ADDED]().  

There are two basic types of optimizations using manifolds.  The first is where the state or thing being optimized is on the manifold.  This is demonstrated in [manifold_state.py](manifold_state.py). The scenario in this case is finding the optimal rotation (SO3) between two sets of associated points. The second is where the measurements themselves are on the manifold. This is demonstrated in [manifold_meas.py](manifold_meas.py).  The scenario in this case is where there is a rotation measurement at each timestep, plus some gyro measurements between the time steps (both measurements on the manifold).  The goal is to find the best rotation estimates at each step.  All code is written in Python using the built-in tensor computation library numpy.  

There is a basic file [SO3.py](SO3.py) that defines some basic functions used for manipulating SO3 matrices.  The other two files create an optimization problems and then solve them.

# Optimtization
All optimization is done using a Gauss-Newton method.  This means that we compute a residual which is the difference between a predicted measurement and the actual measurement.  Then, we compute a Jacobian which is the derivative of the residual (rows) with respect to the state (columns).  We use the Jacobian to find a movement in the state that should minimize the residual on the next iteration.  We then repeat this process until the change in state is small enough (i.e. the optimization has converged.)

