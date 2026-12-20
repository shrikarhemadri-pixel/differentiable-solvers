import linearode_test
import numpy as np
import matplotlib.pyplot as plt

def test_case_one(steps):
    """Running an euler loop for a certain number of steps

    Args:
        steps (int): number of times the euler step is repeated

    Returns:
        array: of all of the dependent, independent, and rates of change values in each step
    """
    k_values = []
    x_values = []
    dk_values = []
    k = 1
    x = 0
    for i in range(steps):
        euler_k = linearode_test.euler_step(k, x, 0.1)
        x_new = x + 0.1

        dk = linearode_test.func(k, x)
        k_values.append(k)
        x_values.append(x)

        dk_values.append(dk)

        k = euler_k
        x = x_new
    
    return k_values, x_values, dk_values

k_values, x_values, dk_values = test_case_one(10)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

# Left: derivative dk/dx
ax1.plot(x_values, dk_values, marker="o")
ax1.set_xlabel("x")
ax1.set_ylabel("dk/dx")
ax1.set_title("Derivative dk/dx")
ax1.grid(True)

# Right: Euler step values
ax2.plot(x_values, k_values, marker="o")
ax2.set_xlabel("x")
ax2.set_ylabel("k")
ax2.set_title("Euler Step")
ax2.grid(True)

plt.tight_layout()
plt.show()

