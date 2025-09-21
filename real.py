import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import NegativeBinomialP
from statsmodels.genmod.families import Poisson
from statsmodels.genmod.generalized_linear_model import GLM
import scipy.stats as stats


def safe_log(x):
    return np.log(np.maximum(x, 1e-12))

def deg_mom(y: np.ndarray) -> tuple:
    mean = np.mean(y)
    var = np.var(y)
    if mean == 0 or var == 0:
        return (2.0, 1.0)
    k = var / (var - mean ** 2) if var > mean ** 2 else 2.0
    alpha = k + 1
    beta = mean * k
    return (alpha, beta)

def deg_log_likelihood(params: list, y: np.ndarray) -> float:
    alpha, beta = params
    if alpha <= 0 or beta <= 0:
        return -np.inf
    log_term1 = alpha * np.log(beta) - alpha * np.log(beta + y)
    log_term2 = alpha * np.log(beta) - alpha * np.log(beta + y + 1)
    delta = log_term2 - log_term1
    if np.any(delta >= 0):
        return -np.inf
    log_diff = log_term1 + np.log1p(-np.exp(delta))
    return np.sum(log_diff)

def deg_mle(y: np.ndarray) -> tuple:
    def neg_log_likelihood(params: list) -> float:
        return -deg_log_likelihood(params, y)
    initial_alpha, initial_beta = deg_mom(y)
    result = minimize(neg_log_likelihood, [initial_alpha, initial_beta],
                     method='L-BFGS-B', bounds=[(1e-6, None), (1e-6, None)])
    if not result.success:
        result = minimize(neg_log_likelihood, [2.0, 1.0],
                         method='L-BFGS-B', bounds=[(1e-6, None), (1e-6, None)])
    if not result.success:
        raise ValueError("DEG模型MLE优化失败！")
    return result.x

def discrete_weibull_pmf(y: np.ndarray, q: float, beta: float) -> np.ndarray:
    return q ** (y ** beta) - q ** ((y + 1) ** beta)

def discrete_weibull_mle(y: np.ndarray) -> tuple:
    def neg_log_likelihood(params: list) -> float:
        q, beta = params
        if q <= 1e-4 or q >= 1 - 1e-4 or beta <= 1e-4:
            return np.inf
        pmf = discrete_weibull_pmf(y, q, beta)
        return -np.sum(safe_log(pmf))
    initial_params = [0.9, 1.0]
    result = minimize(neg_log_likelihood, initial_params,
                     method='L-BFGS-B', bounds=[(1e-4, 1 - 1e-4), (1e-4, None)])
    if not result.success:
        raise ValueError("Discrete Weibull模型MLE优化失败！")
    return result.x

def process_dataset1(path: str) -> np.ndarray:
    data = pd.read_csv(path)
    return data['failures'].astype(int).values

def fit_dataset1(y: np.ndarray) -> dict:
    models = {}
    X = sm.add_constant(np.ones_like(y))

    alpha_deg, beta_deg = deg_mle(y)
    log_lik_deg = deg_log_likelihood([alpha_deg, beta_deg], y)
    aic_deg = 2 * 2 - 2 * log_lik_deg
    bic_deg = np.log(len(y)) * 2 - 2 * log_lik_deg
    models['DEG'] = {'params': (alpha_deg, beta_deg), 'log_lik': log_lik_deg, 'aic': aic_deg, 'bic': bic_deg}

    poisson_model = GLM(y, X, family=Poisson())
    poisson_results = poisson_model.fit()
    lambda_poisson = np.exp(poisson_results.params[0])
    log_lik_poisson = np.sum(stats.poisson.logpmf(y, lambda_poisson))
    aic_poisson = 2 * 1 - 2 * log_lik_poisson
    bic_poisson = np.log(len(y)) * 1 - 2 * log_lik_poisson
    models['Poisson'] = {'params': lambda_poisson, 'log_lik': log_lik_poisson, 'aic': aic_poisson, 'bic': bic_poisson}

    def pg_pmf(k, p):
        mu = (1 - p) / p
        return p / (1 + mu) * (mu / (1 + mu))**k

    def pg_loglik(p, y):
        if not (1e-4 < p < 1 - 1e-4):
            return -np.inf
        pmf = pg_pmf(y, p)
        return np.sum(safe_log(pmf))

    p0 = 1 / (1 + np.mean(y) + 1e-3)
    res_pg = minimize(lambda p: -pg_loglik(p[0], y), [p0],
                     method='L-BFGS-B', bounds=[(1e-4, 1 - 1e-4)])
    p_pg = res_pg.x[0]
    log_lik_pg = pg_loglik(p_pg, y)
    aic_pg = 2 * 1 - 2 * log_lik_pg
    bic_pg = np.log(len(y)) * 1 - 2 * log_lik_pg
    models['Geometric-Poisson'] = {'params': p_pg, 'log_lik': log_lik_pg, 'aic': aic_pg, 'bic': bic_pg}

    return models

def process_dataset2(path: str) -> np.ndarray:
    data = pd.read_csv(path)
    return data[data['Machine failure'] == 1]['Tool wear [min]'].astype(int).values

def fit_dataset2(y: np.ndarray) -> dict:
    models = {}
    alpha_deg, beta_deg = deg_mle(y)
    log_lik_deg = deg_log_likelihood([alpha_deg, beta_deg], y)
    aic_deg = 2 * 2 - 2 * log_lik_deg
    bic_deg = np.log(len(y)) * 2 - 2 * log_lik_deg
    models['DEG'] = {'params': (alpha_deg, beta_deg), 'log_lik': log_lik_deg, 'aic': aic_deg, 'bic': bic_deg}
    mean_y = np.mean(y)
    p_geom = 1.0 / (1.0 + mean_y) if mean_y != 0 else 0.5
    p_geom = np.clip(p_geom, 1e-4, 1 - 1e-4)
    pmf_geom = stats.geom.pmf(y, p_geom)
    log_lik_geom = np.sum(safe_log(pmf_geom))
    aic_geom = 2 * 1 - 2 * log_lik_geom
    bic_geom = np.log(len(y)) * 1 - 2 * log_lik_geom
    models['Geometric'] = {'params': p_geom, 'log_lik': log_lik_geom, 'aic': aic_geom, 'bic': bic_geom}
    q_dw, beta_dw = discrete_weibull_mle(y)
    pmf_dw = discrete_weibull_pmf(y, q_dw, beta_dw)
    log_lik_dw = np.sum(safe_log(pmf_dw))
    aic_dw = 2 * 2 - 2 * log_lik_dw
    bic_dw = np.log(len(y)) * 2 - 2 * log_lik_dw
    models['Discrete Weibull'] = {'params': (q_dw, beta_dw), 'log_lik': log_lik_dw, 'aic': aic_dw, 'bic': bic_dw}

    return models

def plot_dataset1(y: np.ndarray, models: dict):
    emp_pmf = pd.Series(y).value_counts(normalize=True).sort_index()
    y_vals = emp_pmf.index.values
    alpha_deg, beta_deg = models['DEG']['params']
    pmf_deg = [(beta_deg/(beta_deg + y))**alpha_deg - (beta_deg/(beta_deg + y + 1))**alpha_deg for y in y_vals]
    pmf_poisson = [stats.poisson.pmf(y, models['Poisson']['params']) for y in y_vals]
    p_pg = models['Geometric-Poisson']['params']
    mu_pg = (1 - p_pg) / p_pg
    pmf_pg = [p_pg / (1 + mu_pg) * (mu_pg / (1 + mu_pg))**y for y in y_vals]
    plt.figure(figsize=(10, 6))
    plt.bar(y_vals, emp_pmf.values, alpha=0.3, label='Empirical')
    plt.plot(y_vals, pmf_deg, marker='o', linestyle='-', linewidth=2, label='DEG')
    plt.plot(y_vals, pmf_pg, marker='s', linestyle='--', alpha=0.7, label='Geometric-Poisson')
    plt.plot(y_vals, pmf_poisson, marker='^', linestyle='-.', alpha=0.7, label='Poisson')
    plt.xlabel('Number of Failures')
    plt.ylabel('Probability')
    plt.title('DEG vs Classical Models: Student Performance', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('dataset1_pmf.pdf', dpi=300, bbox_inches='tight')


def plot_dataset2(y: np.ndarray, models: dict):
    y_sorted = np.sort(y)
    emp_survival = np.arange(len(y_sorted), 0, -1) / len(y_sorted)
    alpha_deg, beta_deg = models['DEG']['params']
    surv_deg = [(beta_deg / (beta_deg + y + 1)) ** alpha_deg for y in y_sorted]
    surv_geom = [stats.geom.sf(y, models['Geometric']['params']) for y in y_sorted]
    q_dw, beta_dw = models['Discrete Weibull']['params']
    surv_dw = [q_dw ** (y ** beta_dw) for y in y_sorted]
    plt.figure(figsize=(10, 6))
    plt.step(y_sorted, emp_survival, where='post', alpha=0.3, label='Empirical')
    plt.plot(y_sorted, surv_deg, marker='o', linestyle='-', linewidth=2, label='DEG')
    plt.plot(y_sorted, surv_geom, marker='s', linestyle='--', alpha=0.7, label='Geometric')
    plt.plot(y_sorted, surv_dw, marker='^', linestyle='-.', alpha=0.7, label='Discrete Weibull')
    plt.xlabel('Tool Wear [min]')
    plt.ylabel('Survival Probability')
    plt.title('DEG vs Classical Models: Machine Maintenance', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('dataset2_survival.pdf', dpi=300, bbox_inches='tight')

if __name__ == "__main__":
    dataset1_path = r"D:\论文\DEP\student-mat_cleaned.csv"
    dataset2_path = r"D:\论文\DEP\ai4i2020.csv"
    print("\n=== Dataset 1: Student Failures ===")
    y1 = process_dataset1(dataset1_path)
    models1 = fit_dataset1(y1)
    print("模型性能（AIC升序）:")
    for name in sorted(models1.keys(), key=lambda x: models1[x]['aic']):
        res = models1[name]
        print(f"{name:15} AIC: {res['aic']:.2f}  Log-Likelihood: {res['log_lik']:.2f}")
    plot_dataset1(y1, models1)
    print("\n=== Dataset 2: Tool Wear Lifetime ===")
    y2 = process_dataset2(dataset2_path)
    models2 = fit_dataset2(y2)
    print("模型性能（AIC升序）:")
    for name in sorted(models2.keys(), key=lambda x: models2[x]['aic']):
        res = models2[name]
        print(f"{name:15} AIC: {res['aic']:.2f}  Log-Likelihood: {res['log_lik']:.2f}")
    plot_dataset2(y2, models2)