import pandas as pd
import numpy as np
import argparse
import statistics
import time
import os
from algorithms import PortfolioABC, PortfolioFuzzyABC, PortfolioFCPSO, PortfolioGA, PortfolioPSO, PortfolioSA

def load_data(filepath='precios_ipc_mensuales.csv'):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"No se encontró el archivo de datos: {filepath}")
    precios_ipc = pd.read_csv(filepath, index_col=0, parse_dates=True)
    retornos_df = precios_ipc.pct_change().dropna()
    mu = retornos_df.mean().values
    sigma_matrix = retornos_df.cov().values
    tickers = list(retornos_df.columns)
    return mu, sigma_matrix, tickers, len(tickers)

def run_benchmark(n_executions, iterations, population_size, R_star, K, data_filepath='precios_ipc_mensuales.csv'):
    print(f"Cargando datos desde {data_filepath}...")
    mu, sigma_matrix, tickers, dim = load_data(data_filepath)
    
    algorithms = [
        {
            "name": "ABC",
            "class": PortfolioABC,
            "params": {
                "dim": dim, "lower_bound": 0, "upper_bound": 1,
                "sigma_matrix": sigma_matrix, "mu": mu, "R_star": R_star, "K": K,
                "nPop": population_size, "a": 1.0
            }
        },
        {
            "name": "FCABC",
            "class": PortfolioFuzzyABC,
            "params": {
                "dim": dim, "lower_bound": 0, "upper_bound": 1,
                "sigma_matrix": sigma_matrix, "mu": mu, "R_star": R_star, "K": K,
                "nPop": population_size
            }
        },
        {
            "name": "FCPSO",
            "class": PortfolioFCPSO,
            "params": {
                "size": population_size, "dim": dim, "lower_bound": 0, "upper_bound": 1,
                "sigma_matrix": sigma_matrix, "mu": mu, "R_star": R_star, "K": K
            }
        },
        {
            "name": "GA",
            "class": PortfolioGA,
            "params": {
                "size": population_size, "dim": dim, "lower_bound": 0, "upper_bound": 1,
                "C": 0.9, "M": 0.5,
                "sigma_matrix": sigma_matrix, "mu": mu, "R_star": R_star, "K": K
            }
        },
        {
            "name": "PSO",
            "class": PortfolioPSO,
            "params": {
                "size": population_size, "dim": dim, "lower_bound": 0, "upper_bound": 1,
                "sigma_matrix": sigma_matrix, "mu": mu, "R_star": R_star, "K": K
            }
        },
        {
            "name": "SA",
            "class": PortfolioSA,
            "params": {
                "dim": dim, "lower_bound": 0, "upper_bound": 1,
                "sigma_matrix": sigma_matrix, "mu": mu, "R_star": R_star, "K": K,
                "T_inicial": 10.0, "cooling_rate": 0.995
            }
        }
    ]

    results_summary = []

    print(f"\\n--- Iniciando Comparativa ---")
    print(f"Ejecuciones: {n_executions}, Iteraciones: {iterations}, Población: {population_size}, R*: {R_star}, K: {K}\\n")
    
    for algo in algorithms:
        print(f"Ejecutando {algo['name']}...")
        start_time = time.time()
        variances = []
        returns = []
        
        for i in range(n_executions):
            # Inicializar el modelo con sus parámetros respectivos
            model = algo['class'](**algo['params'])
            # Ejecutar el proceso de optimización
            model.fit(iteraciones=iterations)
            # Extraer resultados
            res = model.mejores_resultados()
            varianzas_exec = res['Varianza']
            variances.append(varianzas_exec)
            returns.append(res['Retorno esperado'])
            
        elapsed = time.time() - start_time
        
        mean_var = statistics.mean(variances)
        median_var = statistics.median(variances)
        std_var = statistics.stdev(variances) if len(variances) > 1 else 0.0
        
        mean_ret = statistics.mean(returns)
        median_ret = statistics.median(returns)
        std_ret = statistics.stdev(returns) if len(returns) > 1 else 0.0
        
        results_summary.append({
            "Algoritmo": algo['name'],
            "Promedio Varianza": mean_var,
            "Mediana Varianza": median_var,
            "Desv. Est. Varianza": std_var,
            "Mejor Varianza": min(variances),
            "Peor Varianza": max(variances),
            "Promedio Retorno": mean_ret,
            "Mediana Retorno": median_ret,
            "Desv. Est. Retorno": std_ret,
            "Mejor Retorno": max(returns),
            "Peor Retorno": min(returns),
            "Tiempo Total (s)": elapsed
        })
        print(f"  Completado {n_executions} ejecuciones en {elapsed:.2f}s.")
        print(f"  Varianza Promedio: {mean_var:.6f}")
        print(f"  Retorno Promedio: {mean_ret:.6f}\n")
        
    print("--- Resultados Finales ---\\n")
    df_results = pd.DataFrame(results_summary)
    print(df_results.to_string(index=False))
    
    df_results.to_csv("benchmark_resultados.csv", index=False)
    print("\\nResultados guardados exitosamente en 'benchmark_resultados.csv'.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Script para comparar algoritmos metaheurísticos de optimización de portafolios')
    parser.add_argument('--executions', type=int, default=50, help='Número de ejecuciones completas (default: 50)')
    parser.add_argument('--iterations', type=int, default=250, help='Número de iteraciones por ejecución (default: 250)')
    parser.add_argument('--population', type=int, default=100, help='Tamaño de la población, ignorado en SA (default: 100)')
    parser.add_argument('--target_return', type=float, default=0.017, help='Rendimiento objetivo R* (default: 0.017)')
    parser.add_argument('--k_assets', type=int, default=5, help='Número de activos seleccionados K (default: 5)')
    parser.add_argument('--data', type=str, default='precios_ipc_mensuales.csv', help='Ruta al set de datos CSV (default: precios_ipc_mensuales.csv)')
    
    args = parser.parse_args()
    
    run_benchmark(
        n_executions=args.executions,
        iterations=args.iterations,
        population_size=args.population,
        R_star=args.target_return,
        K=args.k_assets,
        data_filepath=args.data
    )
