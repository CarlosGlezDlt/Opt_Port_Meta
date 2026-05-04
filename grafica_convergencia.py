import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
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

def run_single_execution(iterations, population_size, R_star, K, data_filepath='precios_ipc_mensuales.csv'):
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

    plt.figure(figsize=(12, 8))
    
    print(f"\n--- Iniciando Ejecución Única para Gráfica ---")
    print(f"Iteraciones: {iterations}, Población: {population_size}, R*: {R_star}, K: {K}\n")
    
    for algo in algorithms:
        print(f"Ejecutando {algo['name']}...")
        model = algo['class'](**algo['params'])
        model.fit(iteraciones=iterations)
        
        # Extraer el historial de fitness
        history = []
        if hasattr(model, 'best_fit_history') and model.best_fit_history is not None and len(model.best_fit_history) > 0:
            history = model.best_fit_history
        elif hasattr(model, 'best_fit_iter') and model.best_fit_iter is not None and len(model.best_fit_iter) > 0:
            history = model.best_fit_iter
        elif hasattr(model, 'iter_hist') and model.iter_hist is not None:
            # Para GA y PSO, necesitamos calcular el fitness de cada iteración
            iterations_keys = sorted(list(model.iter_hist.keys()))
            history = [model.portfolio_fitness(model.iter_hist[it]) for it in iterations_keys]
        else:
            print(f"No se pudo extraer historial para {algo['name']}")
            continue
            
        plt.plot(range(len(history)), history, label=algo['name'], linewidth=2)

    plt.title('Convergencia de Algoritmos (K=10, R*=0.0084)')
    plt.xlabel('Iteraciones')
    plt.ylabel('Varianza')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.ylim(0.0007, 0.005)

    # plt.yscale('log') # Opcional: usar escala logarítmica si las penalizaciones iniciales son muy altas
    plt.tight_layout()
    plt.savefig('convergencia_algoritmos.png', dpi=300)
    print("\nGráfica generada y guardada como 'convergencia_algoritmos.png'")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generar gráfica de convergencia (1 ejecución por algoritmo)')
    parser.add_argument('--iterations', type=int, default=250, help='Número de iteraciones por ejecución (default: 250)')
    parser.add_argument('--population', type=int, default=100, help='Tamaño de la población, ignorado en SA (default: 100)')
    parser.add_argument('--target_return', type=float, default=0.0084, help='Rendimiento objetivo R*')
    parser.add_argument('--k_assets', type=int, default=10, help='Número de activos seleccionados K')
    parser.add_argument('--data', type=str, default='precios_ipc_mensuales.csv', help='Ruta al set de datos CSV (default: precios_ipc_mensuales.csv)')
    
    args = parser.parse_args()
    
    run_single_execution(
        iterations=args.iterations,
        population_size=args.population,
        R_star=args.target_return,
        K=args.k_assets,
        data_filepath=args.data
    )
