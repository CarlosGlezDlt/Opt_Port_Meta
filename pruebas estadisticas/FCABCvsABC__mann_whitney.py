import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu
from algorithms import PortfolioABC, PortfolioFuzzyABC

def load_data(filepath):
    precios_ipc = pd.read_csv(filepath, index_col=0, parse_dates=True)
    retornos_df = precios_ipc.pct_change().dropna()
    mu = retornos_df.mean().values
    sigma_matrix = retornos_df.cov().values
    tickers = list(retornos_df.columns)
    return mu, sigma_matrix, tickers, len(tickers)

def main():
    data_filepath = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'precios_ipc_mensuales.csv'))
    print(f"Cargando datos desde {data_filepath}...")
    mu_ipc, sigma_matrix_ipc, tickers, N_ipc = load_data(data_filepath)

    R_star_ipc_list = [0.0084, 0.0125, 0.017]
    K_ipc_list = [5, 10]

    n_executions = 50
    iterations = 250
    population_size = 100

    results_summary = []

    for R_star in R_star_ipc_list:
        for K in K_ipc_list:
            print(f"Evaluando R_star={R_star}, K={K}...")
            abc_variances = []
            fcabc_variances = []
            
            for i in range(n_executions):
                # ABC
                abc = PortfolioABC(dim=N_ipc, lower_bound=0, upper_bound=1, sigma_matrix=sigma_matrix_ipc, mu=mu_ipc, R_star=R_star, K=K, nPop=population_size, a=1.0)
                abc.fit(iteraciones=iterations)
                abc_res = abc.mejores_resultados()
                abc_variances.append(abc_res['Varianza'])
                
                # FCABC
                fcabc = PortfolioFuzzyABC(dim=N_ipc, lower_bound=0, upper_bound=1, sigma_matrix=sigma_matrix_ipc, mu=mu_ipc, R_star=R_star, K=K, nPop=population_size)
                fcabc.fit(iteraciones=iterations)
                fcabc_res = fcabc.mejores_resultados()
                fcabc_variances.append(fcabc_res['Varianza'])
                
            # Mann-Whitney U test
            stat, p_value = mannwhitneyu(fcabc_variances,abc_variances, alternative='less')
            
            results_summary.append({
                'R_star': R_star,
                'K': K,
                'ABC_Mean_Var': np.mean(abc_variances),
                'ABC_Std_Var': np.std(abc_variances),
                'FCABC_Mean_Var': np.mean(fcabc_variances),
                'FCABC_Std_Var': np.std(fcabc_variances),
                'U_Statistic': stat,
                'p_value': p_value
            })
            
            # Boxplot
            data = pd.DataFrame({
                'Algoritmo': ['ABC']*n_executions + ['FCABC']*n_executions,
                'Varianza': abc_variances + fcabc_variances
            })
            
            plt.figure(figsize=(8, 6))
            sns.boxplot(x='Algoritmo', y='Varianza', data=data)
            plt.title(f'ABC vs FCABC (R*={R_star}, K={K})\nMann-Whitney p-value: {p_value:.4e}')
            plt.tight_layout()
            
            plot_filename = f'boxplot_R{R_star}_K{K}_FCABCvsABC.png'
            plt.savefig(plot_filename)
            plt.close()
            print(f"Gráfica guardada como {plot_filename}")

    results_df = pd.DataFrame(results_summary)
    
    excel_filename = 'Resultados_Mann_Whitney_FCABC_vs_ABC.xlsx'
    try:
        results_df.to_excel(excel_filename, index=False)
        print(f"Resultados guardados exitosamente en '{excel_filename}'.")
    except ModuleNotFoundError:
        print("Módulo 'openpyxl' no encontrado, guardando como CSV...")
        csv_filename = 'Resultados_Mann_Whitney_FCABC_vs_ABC.csv'
        results_df.to_csv(csv_filename, index=False)
        print(f"Resultados guardados exitosamente en '{csv_filename}'.")

if __name__ == '__main__':
    main()
