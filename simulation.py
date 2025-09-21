import numpy as np
import scipy.optimize as optimize
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

def deg_pmf(y: int, alpha: float, beta: float) -> float:
    if y < 0 or not isinstance(y, int):
        raise ValueError("y must be a non-negative integer")
    if alpha <= 0 or beta <= 0:
        raise ValueError("alpha and beta must be positive")
    term1 = 1.0 / ((beta + y) ** alpha)
    term2 = 1.0 / ((beta + y + 1) ** alpha)
    return (beta ** alpha) * (term1 - term2)


def deg_cdf(y: int, alpha: float, beta: float) -> float:
    if y < 0 or not isinstance(y, int):
        raise ValueError("y must be a non-negative integer")
    if alpha <= 0 or beta <= 0:
        raise ValueError("alpha and beta must be positive")
    return 1.0 - (beta ** alpha) / ((beta + y + 1) ** alpha)


def generate_deg_sample(n: int, alpha: float, beta: float, max_y: int = 500) -> np.ndarray:
    samples = []
    for _ in range(n):
        U = np.random.uniform(0, 1)
        y = 0
        while y <= max_y:
            cdf_val = deg_cdf(y, alpha, beta)
            if cdf_val >= U:
                samples.append(y)
                break
            y += 1
        else:
            samples.append(max_y)
    return np.array(samples)



def mom_estimate(data: np.ndarray) -> tuple:
    bar_y = np.mean(data)
    var_y = np.var(data)
    if bar_y <= 0 or var_y <= 0:
        return (2.0, 1.0)

    def equations(x):
        alpha, beta = x
        if alpha <= 1.0001 or alpha <= 2.0001:
            return [1e6, 1e6]
        mean = beta / (alpha - 1)
        var = beta ** 2 / ((alpha - 1) ** 2 * (alpha - 2))
        return [mean - bar_y, var - var_y]

    try:
        result = optimize.root(equations, x0=[2.0, 1.0], method='lm')
        if result.success and result.x[0] > 1.0001 and result.x[1] > 0:
            return tuple(result.x)
        else:
            return (2.0, 1.0)
    except:
        return (2.0, 1.0)


def log_likelihood(params: tuple, data: np.ndarray) -> float:
    alpha, beta = params
    if alpha <= 1e-6 or beta <= 1e-6:
        return -np.inf
    n = len(data)
    ll = n * alpha * np.log(beta)
    for y in data:
        term = 1 / (beta + y) ** alpha - 1 / (beta + y + 1) ** alpha
        if term <= 1e-12:
            return -np.inf
        ll += np.log(term)
    return ll


def mle_estimate(data: np.ndarray) -> tuple:
    initial_guesses = [mom_estimate(data), (0.5, 1.0), (1.0, 1.0), (2.0, 1.0), (1.0, 2.0)]
    best_ll = -np.inf
    best_params = (np.nan, np.nan)
    best_nit = -1
    best_hess = None

    for guess in initial_guesses:
        alpha0, beta0 = guess
        if alpha0 <= 1e-6 or beta0 <= 1e-6:
            continue

        def neg_log_likelihood(params):
            return -log_likelihood(params, data)

        result = optimize.minimize(
            neg_log_likelihood,
            x0=[alpha0, beta0],
            method='L-BFGS-B',
            bounds=[(1e-6, None), (1e-6, None)],
            options={'maxiter': 500, 'ftol': 1e-8}
        )

        if result.success:
            current_ll = -result.fun
            if current_ll > best_ll:
                best_ll = current_ll
                best_params = result.x
                best_nit = result.nit
                best_hess = result.hess_inv

    if best_ll == -np.inf:
        return (np.nan, np.nan), -1, None
    return best_params, best_nit, best_hess



def run_simulation(alpha_beta_list: list, n_list: list, replications: int = 1000) -> dict:
    results = {}
    for (alpha_true, beta_true) in alpha_beta_list:
        for n in n_list:
            print(f"\n=== Simulating (alpha={alpha_true}, beta={beta_true}), n={n} ===")
            alpha_estimates = []
            beta_estimates = []
            coverages_alpha = []
            coverages_beta = []
            iterations = []
            non_converge = 0

            for _ in tqdm(range(replications)):
                data = generate_deg_sample(n, alpha_true, beta_true)
                (alpha_mle, beta_mle), nit, hess_inv = mle_estimate(data)

                if np.isnan(alpha_mle) or np.isnan(beta_mle) or nit == -1:
                    non_converge += 1
                    continue

                if hasattr(hess_inv, 'todense'):
                    cov = hess_inv.todense()
                else:
                    cov = hess_inv
                se_alpha = np.sqrt(cov[0, 0]) if cov.shape[0] >= 1 else np.nan
                se_beta = np.sqrt(cov[1, 1]) if cov.shape[0] >= 2 else np.nan

                if np.isnan(se_alpha) or np.isnan(se_beta):
                    coverage_alpha = 0
                    coverage_beta = 0
                else:
                    ci_alpha = (alpha_mle - 1.96 * se_alpha, alpha_mle + 1.96 * se_alpha)
                    ci_beta = (beta_mle - 1.96 * se_beta, beta_mle + 1.96 * se_beta)
                    coverage_alpha = 1 if (ci_alpha[0] <= alpha_true <= ci_alpha[1]) else 0
                    coverage_beta = 1 if (ci_beta[0] <= beta_true <= ci_beta[1]) else 0

                alpha_estimates.append(alpha_mle)
                beta_estimates.append(beta_mle)
                coverages_alpha.append(coverage_alpha)
                coverages_beta.append(coverage_beta)
                iterations.append(nit)

            if not alpha_estimates:
                continue

            avg_alpha = np.mean(alpha_estimates)
            avg_beta = np.mean(beta_estimates)
            bias_alpha = avg_alpha - alpha_true
            bias_beta = avg_beta - beta_true
            mse_alpha = np.var(alpha_estimates) + bias_alpha ** 2
            mse_beta = np.var(beta_estimates) + bias_beta ** 2
            avg_iter = np.mean(iterations)
            coverage_alpha = np.mean(coverages_alpha) * 100
            coverage_beta = np.mean(coverages_beta) * 100
            non_converge_rate = (non_converge / replications) * 100

            results[(alpha_true, beta_true, n)] = {
                'avg_alpha': avg_alpha,
                'avg_beta': avg_beta,
                'bias_alpha': bias_alpha,
                'bias_beta': bias_beta,
                'mse_alpha': mse_alpha,
                'mse_beta': mse_beta,
                'avg_iter': avg_iter,
                'non_converge_rate': non_converge_rate,
                'coverage_alpha': coverage_alpha,
                'coverage_beta': coverage_beta
            }
    return results


def plot_mse_vs_n(results: dict, alpha_beta_list: list, n_list: list, param: str = 'alpha'):
    plt.figure(figsize=(10, 6))
    for (alpha, beta) in alpha_beta_list:
        mses = []
        for n in n_list:
            key = (alpha, beta, n)
            if key in results:
                mses.append(results[key][f'mse_{param}'])
        plt.plot(n_list, mses, marker='o', label=f'α={alpha}, β={beta}')
    plt.xlabel('Sample Size $n$')
    plt.ylabel(f'MSE of $\hat{{{param}}}$')
    plt.title(f'MSE of $\hat{{{param}}}$ vs Sample Size')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'mse_{param}_vs_n.png', dpi=300)



def plot_coverage_vs_n(results: dict, alpha_beta_list: list, n_list: list, param: str = 'alpha'):
    plt.figure(figsize=(10, 6))
    for (alpha, beta) in alpha_beta_list:
        coverages = []
        for n in n_list:
            key = (alpha, beta, n)
            if key in results:
                coverages.append(results[key][f'coverage_{param}'])
        plt.plot(n_list, coverages, marker='s', label=f'α={alpha}, β={beta}')
    plt.axhline(y=95, color='black', linestyle='--', label='Nominal 95%')
    plt.xlabel('Sample Size $n$')
    plt.ylabel(f'Coverage Probability of $\hat{{{param}}}$ (%)')
    plt.title(f'Coverage Probability of $\hat{{{param}}}$ vs Sample Size')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'coverage_{param}_vs_n.png', dpi=300)



if __name__ == "__main__":
    ALPHA_BETA_LIST = [(0.5, 1), (1.0, 1), (2.0, 1), (2.0, 2)]
    N_LIST = [50, 100, 200, 500]
    REPLICATIONS = 1000

    simulation_results = run_simulation(ALPHA_BETA_LIST, N_LIST, REPLICATIONS)

    table_data = []
    for (alpha, beta) in ALPHA_BETA_LIST:
        for n in N_LIST:
            key = (alpha, beta, n)
            if key in simulation_results:
                res = simulation_results[key]
                table_data.append({
                    'True α': alpha,
                    'True β': beta,
                    'n': n,
                    'Avg α̂': round(res['avg_alpha'], 3),
                    'Avg β̂': round(res['avg_beta'], 3),
                    'Bias α': round(res['bias_alpha'], 3),
                    'Bias β': round(res['bias_beta'], 3),
                    'MSE α': round(res['mse_alpha'], 3),
                    'MSE β': round(res['mse_beta'], 3),
                    'Coverage α': round(res['coverage_alpha'], 1),
                    'Coverage β': round(res['coverage_beta'], 1)
                })
    df_table = pd.DataFrame(table_data)
    print("\n=== MLE Performance Table ===")
    print(df_table.to_string(index=False))
    df_table.to_excel("mle_performance_deg.xlsx", index=False)

    plot_mse_vs_n(simulation_results, ALPHA_BETA_LIST, N_LIST, param='alpha')
    plot_mse_vs_n(simulation_results, ALPHA_BETA_LIST, N_LIST, param='beta')
    plot_coverage_vs_n(simulation_results, ALPHA_BETA_LIST, N_LIST, param='alpha')
    plot_coverage_vs_n(simulation_results, ALPHA_BETA_LIST, N_LIST, param='beta')