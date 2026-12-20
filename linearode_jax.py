import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt

def func(a, k ,x):
    """implict function dk/dx

    Args:
        a (float): constant
        k (float): dependent variable
        x (float): independent variable

    Returns:
        float: new rate of change
    """
    return -k * x * a

def euler_step(a, k, x, dx):
    """numerical step for dk/dx

    Args:
        a (float): constant
        k (float): current value of dependent variable for k_n
        x (float): current value of independent variable for x_n
        dx (float): step_size

    Returns:
        float: new dependent variable (Kn)
    """
    return k + func(a, k, x) * dx

def final_k(steps, a, k, x, dx):
    """_summary_

    Args:
        steps (int): number of times euler integration goes through
        a (float): constant 
        k (float): dependent variable
        x (float): independent variable
        dx (float): step size

    Returns:
        float : final solution
    """
    for i in range(steps):
        k = euler_step(a, k, x, dx)
        x += dx
        
        
    return k

dk_da = jax.grad(final_k, argnums=1)(10, 1.0, 2.0, 1.0, 0.1)
print(dk_da)