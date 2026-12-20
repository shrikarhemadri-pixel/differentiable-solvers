import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
"""DOES NOT USE AUTOGRAD"""


def func(k, x):
    """Linear ODE

    Args:
        k (float): a variable k
        x (float): a variable x

    Returns:
        float: returns the differentiable function dk/dx
    """
    return -k * x

def euler_step( k, x, dx):
    """numerical step for dk/dx

    Args:
        k (float): current value of dependent variable for k_n
        x (float): current value of independent variable for x_n
        dx (float): step_size

    Returns:
        float: new dependent variable (Kn)
    """
    return k + func(k, x) * dx


def K(x, K0):
    """analytical solution for dk/dx

    Args:
        x (float): independent variable
        K0 (float): initial condition

    Returns:
        float: dependent variable
    """
    return jnp.e**K0 * jnp.exp(jnp.e, (-0.5 * x**2))

