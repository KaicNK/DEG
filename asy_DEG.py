import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
plt.style.use('seaborn-v0_8-whitegrid')

def deg_cdf(y: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    return 1 - beta**alpha / (beta + y + 1)**alpha

def geom_cdf(y: np.ndarray, p: float) -> np.ndarray:
    return 1 - (1 - p)**(y + 1)

mu = 1.0
p_geom = 1 - np.exp(-mu)
alpha_list = [2, 5, 10]
alpha_error = np.linspace(2, 10, 50)
y_range = np.linspace(0, 5, 6)

cdf_geom = geom_cdf(y_range, p_geom)
cdf_deg_dict = {}
for alpha in alpha_list:
    beta = alpha / mu
    cdf_deg_dict[alpha] = deg_cdf(y_range, alpha, beta)

max_error = []
for alpha in alpha_error:
    beta = alpha / mu
    cdf_deg = deg_cdf(y_range, alpha, beta)
    max_error.append(np.max(np.abs(cdf_deg - cdf_geom)))
max_error = np.array(max_error)

C = np.median(max_error * alpha_error)
reference_error = C / alpha_error

plt.figure(figsize=(12, 5))
plt.subplots_adjust(wspace=0.35)

ax1 = plt.subplot(121)
ax1.plot(y_range, cdf_geom, color='black', linewidth=2.5, label=f'Geometric CDF\n(p={p_geom:.3f})')
colors = cm.viridis(np.linspace(0.2, 0.8, len(alpha_list)))
for i, alpha in enumerate(alpha_list):
    ax1.plot(y_range, cdf_deg_dict[alpha], color=colors[i], linestyle='--', linewidth=1.8,
             label=f'DEG CDF\n(α={alpha})')
ax1.set_xlabel(r'Count $y$', fontsize=11)
ax1.set_ylabel(r'CDF Value', fontsize=11)
ax1.legend(loc='lower right', fontsize=9, frameon=True, facecolor='white', edgecolor='lightgray')
ax1.tick_params(axis='both', labelsize=10)
ax2 = plt.subplot(122)
ax2.plot(alpha_error, max_error, color='#FF7F0E', linewidth=1.8, marker='o', markersize=4,
         markerfacecolor='white', markeredgecolor='#FF7F0E', label='Maximum CDF Error')
ax2.plot(alpha_error, reference_error, color='#333333', linestyle='--', linewidth=1.5,
         label=f'Reference: $O(1/α)$\n(C={C:.3f})')
ax2.set_xlabel(r'Shape Parameter $α$', fontsize=11)
ax2.set_ylabel(r'Maximum CDF Error', fontsize=11)
ax2.legend(loc='upper right', fontsize=9, frameon=True, facecolor='white', edgecolor='lightgray')
ax2.tick_params(axis='both', labelsize=10)
ax2.grid(True, alpha=0.2)
plt.savefig('deg_asymptotic_final.pdf', dpi=300, bbox_inches='tight')
