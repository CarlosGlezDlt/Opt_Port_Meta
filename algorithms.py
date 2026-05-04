import numpy as np
import pandas as pd
import random
import math
import matplotlib.pyplot as plt
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from typing import List, Tuple, Dict, Any

class PortfolioABC:
    """
    Implementa el algoritmo Artificial Bee Colony (ABC) para la optimización
    de portafolios, incorporando las restricciones de GA/SA.
    
    Restricciones:
    1. Suma de pesos = 1
    2. Retorno esperado = R_star
    3. Exactamente K activos con peso > 0
    """
    
    def __init__(self, dim: int, lower_bound: float, upper_bound: float,
                 sigma_matrix: np.ndarray, mu: np.ndarray, R_star: float, K: int,
                 nPop: int = 50, a: float = 1.0):
        """
        Args:
            dim: Número de activos (dimensiones del problema).
            lower_bound: Límite inferior para los pesos (ej. 0).
            upper_bound: Límite superior para los pesos (ej. 1).
            sigma_matrix: Matriz de covarianza (dim x dim).
            mu: Vector de retornos esperados (dim).
            R_star: Retorno objetivo.
            K: Número de activos a seleccionar (sum(z_i) = K).
            nPop: Tamaño de la población (Colonia).
            a: Coeficiente de aceleración (límite para phi).
        """
        self.dim = dim
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.sigma_matrix = sigma_matrix
        self.mu = mu
        self.R_star = R_star
        self.K = K
        
        # Parámetros de ABC
        self.nPop = nPop
        self.nOnlooker = nPop
        self.L = round(self.dim * self.nPop) # Límite de abandono
        self.a = a

        self.FAccess = 0
        self.iter_hist: Dict[int, List[float]] = {}
        self.best_fit_history: List[float] = []
        self.globalBest: Dict[str, Any] = {'Position': [], 'Cost': float('inf')}
        
        # Estructura de la población: lista de diccionarios
        # Cada 'abeja' es un dict: {'Position': [...], 'Cost': ...}
        self.pop: List[Dict[str, Any]] = []
        self.C = np.zeros(self.nPop) # Contador de abandono


    def portfolio_fitness(self, weights: List[float]) -> float:
        """
        Función objetivo: Minimizar varianza + penalización por restricciones.
        (Exactamente como en la clase PortfolioGA/SA)
        """
        self.FAccess += 1 # Incrementar el contador de acceso a fitness
        
        # 1. Calcular varianza de la cartera
        total_risk = np.dot(weights, np.dot(self.sigma_matrix, weights))

        # 2. Inicializar penalización
        penalty = 1e6  # Valor alto para forzar restricciones
        penalty_term = 0

         # Restricción 1: Suma de pesos = 1
        # sum_weights = sum(weights)
        # if abs(sum_weights - 1) > 1e-6:
        #     penalty_term += penalty * (sum_weights - 1)**2

        # Restricción 2: Retorno esperado = R*
        expected_return = np.dot(weights, self.mu)
        if abs(expected_return - self.R_star) > 1e-6:
            penalty_term += penalty * (expected_return - self.R_star)**2

         # Restricción 3: Exactamente K activos con w_i > 0
        z = [1 if w > 1e-6 else 0 for w in weights]
        sum_z = sum(z)
        if sum_z != self.K:
            penalty_term += penalty * (sum_z - self.K)**2

        return total_risk + penalty_term


    def _crear_solucion_inicial(self) -> List[float]:
        """
        Inicializa una solución (individuo) con exactamente K activos 
        no nulos y pesos normalizados.
        """
        individuo = [0.0] * self.dim
        selected_indices = random.sample(range(self.dim), self.K)
        
        for idx in selected_indices:
            individuo[idx] = random.uniform(self.lower_bound + 1e-6, self.upper_bound)
            
        total = sum(individuo)
        if total > 1e-6:
            individuo = [w / total for w in individuo]
        else:
            for idx in selected_indices:
                individuo[idx] = 1.0 / self.K
                
        return individuo


    def _proyectar_y_normalizar(self, raw_weights: np.ndarray) -> List[float]:
        """
        Toma un vector de pesos "en bruto" (denso, no normalizado) y 
        lo fuerza a cumplir las restricciones K y suma=1.
        """
        # 1. Asegurar que los pesos estén entre 0 y 1
        weights = np.clip(raw_weights, self.lower_bound, self.upper_bound)
        
        # 2. Forzar K activos no nulos (seleccionar los K mayores pesos)
        # Si hay más de K, poner a cero los más pequeños
        if np.count_nonzero(weights > 1e-6) > self.K:
            top_k_indices = np.argsort(weights)[-self.K:]
            new_weights = np.zeros_like(weights)
            new_weights[top_k_indices] = weights[top_k_indices]
            weights = new_weights

        # 3. Normalizar
        total = np.sum(weights)
        if total > 1e-6:
            weights_list = (weights / total).tolist()
        else:
            # Fallback si la suma colapsa (improbable)
            # Re-crear una solución aleatoria válida
            weights_list = self._crear_solucion_inicial()
            
        return weights_list
        

    def _RouletteWheelSelection(self, P: np.ndarray) -> int:
        """
        Traducción de RouletteWheelSelection.m
        """
        r = random.random()
        C = np.cumsum(P)
        # np.searchsorted encuentra el primer índice 'i' donde C[i] >= r
        i = np.searchsorted(C, r)
        return min(i, len(P) - 1) # Asegurar que esté dentro de los límites


    def fit(self, iteraciones: int) -> dict:
        """
        Ejecuta el algoritmo Artificial Bee Colony (ABC).
        """
        self.FAccess = 0
        self.pop = []
        self.C = np.zeros(self.nPop)
        self.globalBest = {'Position': [], 'Cost': float('inf')}
        
        # --- 1. Inicialización ---
        for _ in range(self.nPop):
            pos = self._crear_solucion_inicial()
            cost = self.portfolio_fitness(pos) # FAccess se incrementa dentro
            bee = {'Position': pos, 'Cost': cost}
            self.pop.append(bee)
            if cost < self.globalBest['Cost']:
                self.globalBest = bee.copy()

        # Historial
        self.iter_hist = {0: list(self.globalBest['Position'])}
        self.best_fit_history = [self.globalBest['Cost']]

        # --- 2. Bucle Principal de ABC ---
        for it in range(1, iteraciones + 1):
            
            # --- Fase de Abejas Empleadas (Recruited) ---
            for i in range(self.nPop):
                # Elegir k al azar, diferente de i
                K = list(range(i)) + list(range(i + 1, self.nPop))
                k = random.choice(K)
                
                # Definir phi
                phi = np.random.uniform(-self.a, self.a, self.dim)
                
                # Posición de la nueva abeja (en bruto)
                pos_i = np.array(self.pop[i]['Position'])
                pos_k = np.array(self.pop[k]['Position'])
                new_pos_raw = pos_i + phi * (pos_i - pos_k)
                
                # Proyectar y normalizar para cumplir restricciones
                new_pos = self._proyectar_y_normalizar(new_pos_raw)
                
                # Evaluación
                new_cost = self.portfolio_fitness(new_pos)
                
                # Comparación (Selección Greedy)
                if new_cost <= self.pop[i]['Cost']:
                    self.pop[i] = {'Position': new_pos, 'Cost': new_cost}
                    self.C[i] = 0
                else:
                    self.C[i] += 1

            # --- Calcular Probabilidades para Observadoras ---
            costs = np.array([bee['Cost'] for bee in self.pop])
            mean_cost = np.mean(costs)
            # Añadir 1e-9 para evitar división por cero si mean_cost es 0
            F = np.exp(-costs / (mean_cost + 1e-9)) 
            P = F / (np.sum(F) + 1e-9)

            # --- Fase de Abejas Observadoras (Onlooker) ---
            for _ in range(self.nOnlooker):
                # Seleccionar fuente de alimento (abeja) por ruleta
                i = self._RouletteWheelSelection(P)
                
                # Elegir k al azar, diferente de i
                K = list(range(i)) + list(range(i + 1, self.nPop))
                k = random.choice(K)
                
                # Definir phi
                phi = np.random.uniform(-self.a, self.a, self.dim)
                
                # Posición de la nueva abeja (en bruto)
                pos_i = np.array(self.pop[i]['Position'])
                pos_k = np.array(self.pop[k]['Position'])
                new_pos_raw = pos_i + phi * (pos_i - pos_k)

                # Proyectar y normalizar
                new_pos = self._proyectar_y_normalizar(new_pos_raw)
                
                # Evaluación
                new_cost = self.portfolio_fitness(new_pos)
                
                # Comparación (Selección Greedy)
                if new_cost <= self.pop[i]['Cost']:
                    self.pop[i] = {'Position': new_pos, 'Cost': new_cost}
                    self.C[i] = 0
                else:
                    self.C[i] += 1

            # --- Fase de Abejas Exploradoras (Scout) ---
            for i in range(self.nPop):
                if self.C[i] >= self.L:
                    # Crear una nueva solución aleatoria (válida)
                    pos = self._crear_solucion_inicial()
                    cost = self.portfolio_fitness(pos)
                    self.pop[i] = {'Position': pos, 'Cost': cost}
                    self.C[i] = 0
            
            # --- Actualizar la Mejor Solución Global ---
            for bee in self.pop:
                if bee['Cost'] < self.globalBest['Cost']:
                    self.globalBest = bee.copy()

            # Guardar historial del mejor global
            self.iter_hist[it] = list(self.globalBest['Position'])
            self.best_fit_history.append(self.globalBest['Cost'])

        return self.iter_hist


    def grafica(self, title: str = "Optimización de Cartera (ABC)"):
        """Grafica el mejor fitness por iteración."""
        iterations = list(range(len(self.best_fit_history)))
        
        plt.figure(figsize=(10, 6))
        plt.plot(iterations, self.best_fit_history, 'g-', label='Mejor fitness (ABC)')
        # Usar escala logarítmica si los cambios son muy grandes al inicio
        # plt.semilogy(iterations, self.best_fit_history, 'g-', label='Mejor fitness (ABC)')
        plt.xlabel('Iteración')
        plt.ylabel('Varianza + Penalización')
        plt.title(title)
        plt.legend()
        plt.grid()
        plt.show()


    def mejores_resultados(self) -> dict:
        """Muestra los resultados óptimos encontrados."""
        mejor_solucion = list(self.globalBest['Position'])
        activos_seleccionados = [1 if w > 1e-6 else 0 for w in mejor_solucion]
        
        return {
            "Pesos óptimos": mejor_solucion,
            "Varianza": np.dot(mejor_solucion, np.dot(self.sigma_matrix, mejor_solucion)),
            "Retorno esperado": np.dot(mejor_solucion, self.mu),
            "Activos seleccionados": activos_seleccionados,
            "Suma de Activos (K)": sum(activos_seleccionados)
        }

class PortfolioFuzzyABC:
    """
    Implementa Artificial Bee Colony (ABC) con Lógica Difusa para adaptar
    dinámicamente el parámetro de aceleración 'a'.
    """
    
    def __init__(self, dim: int, lower_bound: float, upper_bound: float,
                 sigma_matrix: np.ndarray, mu: np.ndarray, R_star: float, K: int,
                 nPop: int = 50):
        
        self.dim = dim
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.sigma_matrix = sigma_matrix
        self.mu = mu
        self.R_star = R_star
        self.K = K
        
        # Parámetros Base ABC
        self.nPop = nPop
        self.nOnlooker = nPop
        self.L = round(self.dim * self.nPop) # Límite de abandono
        
        # Parámetro adaptativo 'a' (inicializado en 1.0)
        self.a = 1.0 

        # Historiales
        self.iter_hist: Dict[int, List[float]] = {}
        self.best_fit_history: List[float] = []
        self.a_history: List[float] = [] # Para graficar cómo cambia 'a'
        self.globalBest: Dict[str, Any] = {'Position': [], 'Cost': float('inf')}
        
        self.pop: List[Dict[str, Any]] = []
        self.C = np.zeros(self.nPop) # Contador de abandono

        # Configurar sistema difuso
        self._setup_fuzzy_system()

    def _setup_fuzzy_system(self):
        """Configuración del controlador difuso con 9 reglas y 5 niveles de salida."""
        # 1. Antecedentes (Entradas)
        self.stuck = ctrl.Antecedent(np.linspace(0, 100, 100), 'stuck')
        self.diversity = ctrl.Antecedent(np.linspace(0, 100, 100), 'diversity')
        
        # Funciones de pertenencia para Stuck (triangulares)
        self.stuck['bajo'] = fuzz.trimf(self.stuck.universe, [0, 0, 40])
        self.stuck['medio'] = fuzz.trimf(self.stuck.universe, [20, 50, 80])
        self.stuck['alto'] = fuzz.trimf(self.stuck.universe, [60, 100, 100])

        # Funciones de pertenencia para Diversity (gaussianas suaves)
        self.diversity['bajo'] = fuzz.gaussmf(self.diversity.universe, 0, 20)
        self.diversity['medio'] = fuzz.gaussmf(self.diversity.universe, 50, 20)
        self.diversity['alto'] = fuzz.gaussmf(self.diversity.universe, 100, 20)

        # 2. Consecuente (salida: parámetro 'a')
        # Rango de a: 0.1 (explotación fina) a 1.5 (exploración muy amplia)
        self.a_param = ctrl.Consequent(np.linspace(0.1, 1.5, 100), 'a_param')
        
        # 5 niveles con trapecios bien definidos y transiciones simétricas
        self.a_param['bajo']         = fuzz.trimf(self.a_param.universe, [0.1, 0.1, 0.4])
        self.a_param['medio-bajo']  = fuzz.trapmf(self.a_param.universe, [0.2, 0.4, 0.6, 0.8]) 
        self.a_param['medio']      = fuzz.trimf(self.a_param.universe, [0.6, 0.8, 1.0])
        self.a_param['medio-alto'] = fuzz.trapmf(self.a_param.universe, [0.8, 1.0, 1.2, 1.4]) 
        self.a_param['alto']        = fuzz.trimf(self.a_param.universe, [1.2, 1.5, 1.5])

        # 3. Reglas (9 combinaciones completas)
        rules = [
            # --- stuck = bajo ---
            ctrl.Rule(self.stuck['bajo'] & self.diversity['bajo'], self.a_param['bajo']),  #si el stuck es bajo y la diversidad es baja, entonces el parametro a es bajo para fomentar explotación local
            ctrl.Rule(self.stuck['bajo'] & self.diversity['medio'], self.a_param['medio']),    #si el stuck es bajo y la diversidad es media, entonces el parametro a es medio para balancear exploración y explotación
            ctrl.Rule(self.stuck['bajo'] & self.diversity['alto'], self.a_param['alto']),  #si el stuck es bajo y la diversidad es alta, entonces el parametro a es alto para fomentar exploración global
            
            # --- stuck = medio ---
            ctrl.Rule(self.stuck['medio'] & self.diversity['bajo'], self.a_param['medio-alto']), #si el stuck es medio y la diversidad es baja, entonces el parametro a es medio-alto para intentar salir del estancamiento con una exploración más agresiva
            ctrl.Rule(self.stuck['medio'] & self.diversity['medio'], self.a_param['medio']),  #si el stuck es medio y la diversidad es media, entonces el parametro a es medio para mantener un equilibrio
            ctrl.Rule(self.stuck['medio'] & self.diversity['alto'], self.a_param['medio-bajo']), #si el stuck es medio y la diversidad es alta, entonces el parametro a es medio-bajo para aprovechar la diversidad sin ser demasiado agresivo
            
            # --- stuck = alto ---
            ctrl.Rule(self.stuck['alto'] & self.diversity['bajo'], self.a_param['alto']),  #si el stuck es alto y la diversidad es baja, entonces el parametro a es alto para intentar romper el estancamiento con una exploración global intensa
            ctrl.Rule(self.stuck['alto'] & self.diversity['medio'], self.a_param['medio']), #si el stuck es alto y la diversidad es media, entonces el parametro a es medio para intentar mejorar sin ser demasiado agresivo
            ctrl.Rule(self.stuck['alto'] & self.diversity['alto'], self.a_param['medio-alto']) #si el stuck es alto y la diversidad es alta, entonces el parametro a es medio-alto para aprovechar la alta diversidad y salir del estancamiento con una exploración más agresiva     
        ]

        self.fis_sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))

        self.fis_sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))


    def _calculate_diversity(self, pop_positions: np.ndarray, max_div_obs: float) -> float:
        """Calcula la diversidad poblacional basada en la distancia Euclidiana al centroide."""
        # 1. Centroide de la población (vector de dimensión D)
        mean_pos = np.mean(pop_positions, axis=0)
        
        # 2. Distancia Euclidiana (L2) de cada abeja al centroide
        # axis=1 asegura que calculemos la distancia por cada abeja, no globalmente
        distances = np.linalg.norm(pop_positions - mean_pos, axis=1)
        
        # 3. Promedio de las distancias de todas las abejas
        return np.mean(distances)

    def portfolio_fitness(self, weights: List[float]) -> float:
        """Función objetivo: Minimizar varianza + penalización."""
        # 1. Riesgo
        total_risk = np.dot(weights, np.dot(self.sigma_matrix, weights))

        # 2. Penalizaciones
        penalty = 1e6
        penalty_term = 0
        
        # # Suma = 1
        # sum_weights = sum(weights)
        # if abs(sum_weights - 1) > 1e-4:
        #     penalty_term += penalty * (sum_weights - 1)**2

        # Retorno = R*
        expected_return = np.dot(weights, self.mu)
        if abs(expected_return - self.R_star) > 1e-4:
            penalty_term += penalty * (expected_return - self.R_star)**2

        # # Cardinalidad K
        # z = [1 if w > 1e-4 else 0 for w in weights]
        # if sum(z) != self.K:
        #     penalty_term += penalty * (sum(z) - self.K)**2

        return total_risk + penalty_term

    def _crear_solucion_inicial(self) -> List[float]:
        """Crea solución aleatoria válida."""
        individuo = [0.0] * self.dim
        indices = random.sample(range(self.dim), self.K)
        for idx in indices:
            individuo[idx] = random.uniform(0.01, 1.0)
        total = sum(individuo)
        return [x/total for x in individuo]

    def _proyectar_y_normalizar(self, raw_weights: np.ndarray) -> List[float]:
        """Proyección para cumplir restricciones K y suma=1."""
        weights = np.clip(raw_weights, self.lower_bound, self.upper_bound)
        if np.count_nonzero(weights > 1e-5) > self.K:
            top_k_indices = np.argsort(weights)[-self.K:]
            new_weights = np.zeros_like(weights)
            new_weights[top_k_indices] = weights[top_k_indices]
            weights = new_weights
        total = np.sum(weights)
        if total > 1e-6:
            return (weights / total).tolist()
        return self._crear_solucion_inicial()

    def _RouletteWheelSelection(self, P: np.ndarray) -> int:
        r = random.random()
        C = np.cumsum(P)
        return min(np.searchsorted(C, r), len(P) - 1)

    def fit(self, iteraciones: int) -> dict:
        self.pop = []
        self.C = np.zeros(self.nPop)
        self.globalBest = {'Position': [], 'Cost': float('inf')}
        self.a_history = []
        
        # Inicialización
        for _ in range(self.nPop):
            pos = self._crear_solucion_inicial()
            cost = self.portfolio_fitness(pos)
            bee = {'Position': pos, 'Cost': cost}
            self.pop.append(bee)
            if cost < self.globalBest['Cost']:
                self.globalBest = bee.copy()

        stuck_counter = 0
        max_diversity_observed = 1e-9 # Para normalizar

        # Bucle Principal
        for it in range(1, iteraciones + 1):
            
            # --- LÓGICA DIFUSA: Actualizar 'a' ---
            # 1. Calcular diversidad actual
            current_positions = np.array([bee['Position'] for bee in self.pop])
            div = self._calculate_diversity(current_positions, max_diversity_observed)
            if div > max_diversity_observed: max_diversity_observed = div
            
            div_percent = (div / max_diversity_observed) * 100 if max_diversity_observed > 0 else 0
            stuck_percent = min(stuck_counter, 20) * 5 # Escalar contador (ej. 20 iters = 100%)

            # 2. Inferencia Difusa
            try:
                self.fis_sim.input['stuck'] = stuck_percent
                self.fis_sim.input['diversity'] = div_percent
                self.fis_sim.compute()
                self.a = self.fis_sim.output['a_param']
            except:
                self.a = 1.0 # Fallback
            
            self.a_history.append(self.a)

            # --- Fase Abejas Empleadas ---
            for i in range(self.nPop):
                K_idxs = list(range(self.nPop)); K_idxs.remove(i)
                k = random.choice(K_idxs)
                
                # Usar el parámetro 'a' adaptativo aquí
                phi = np.random.uniform(-self.a, self.a, self.dim)
                
                pos_i = np.array(self.pop[i]['Position'])
                pos_k = np.array(self.pop[k]['Position'])
                new_pos = self._proyectar_y_normalizar(pos_i + phi * (pos_i - pos_k))
                
                new_cost = self.portfolio_fitness(new_pos)
                if new_cost <= self.pop[i]['Cost']:
                    self.pop[i] = {'Position': new_pos, 'Cost': new_cost}
                    self.C[i] = 0
                else:
                    self.C[i] += 1

            # --- Probabilidades ---
            costs = np.array([bee['Cost'] for bee in self.pop])
            mean_cost = np.mean(costs)
            F = np.exp(-costs / (mean_cost + 1e-9))
            P = F / np.sum(F)

            # --- Fase Abejas Observadoras ---
            for _ in range(self.nOnlooker):
                i = self._RouletteWheelSelection(P)
                K_idxs = list(range(self.nPop)); K_idxs.remove(i)
                k = random.choice(K_idxs)
                
                # Usar el parámetro 'a' adaptativo aquí también
                phi = np.random.uniform(-self.a, self.a, self.dim)
                
                pos_i = np.array(self.pop[i]['Position'])
                pos_k = np.array(self.pop[k]['Position'])
                new_pos = self._proyectar_y_normalizar(pos_i + phi * (pos_i - pos_k))
                
                new_cost = self.portfolio_fitness(new_pos)
                if new_cost <= self.pop[i]['Cost']:
                    self.pop[i] = {'Position': new_pos, 'Cost': new_cost}
                    self.C[i] = 0
                else:
                    self.C[i] += 1

            # --- Fase Abejas Exploradoras ---
            for i in range(self.nPop):
                if self.C[i] >= self.L:
                    pos = self._crear_solucion_inicial()
                    self.pop[i] = {'Position': pos, 'Cost': self.portfolio_fitness(pos)}
                    self.C[i] = 0

            # --- Actualizar Mejor Global ---
            improved = False
            for bee in self.pop:
                if bee['Cost'] < self.globalBest['Cost']:
                    self.globalBest = bee.copy()
                    improved = True
            
            if improved:
                stuck_counter = 0
            else:
                stuck_counter += 1

            self.best_fit_history.append(self.globalBest['Cost'])

        return self.mejores_resultados()

    def grafica(self):
        """Grafica fitness y evolución de parámetro a."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1.plot(self.best_fit_history, 'g-')
        ax1.set_title('Convergencia de Fitness')
        ax1.set_xlabel('Iteración')
        ax1.set_ylabel('Costo')
        ax1.grid(True)
        
        ax2.plot(self.a_history, 'b-', alpha=0.6)
        ax2.set_title('Adaptación Difusa del Parámetro "a"')
        ax2.set_xlabel('Iteración')
        ax2.set_ylabel('Valor de a')
        ax2.grid(True)
        
        plt.show()

    def mejores_resultados(self) -> dict:
        best_w = np.array(self.globalBest['Position'])
        return {
            "Pesos óptimos": list(np.round(best_w, 6)),
            "Varianza": np.dot(best_w, np.dot(self.sigma_matrix, best_w)),
            "Retorno esperado": np.dot(best_w, self.mu),
            "Activos seleccionados": [1 if w > 1e-4 else 0 for w in best_w]
        }
    
    def graficar_funciones_pertenencia(self):
        """Muestra las gráficas de los inputs y el output del sistema difuso."""
        # Graficar input: Estancamiento
        self.stuck.view()
        plt.title("Funciones de Pertenencia: Estancamiento")
        
        # Graficar input: Diversidad
        self.diversity.view()
        plt.title("Funciones de Pertenencia: Diversidad")
        
        # Graficar output: Parámetro a
        self.a_param.view()
        plt.title("Funciones de Pertenencia: Parámetro de Aceleración (a)")
        
        plt.show()
    
    def graficar_superficie_control(self):
        """Genera una gráfica 3D de la superficie de control difusa con ejes intercambiados."""
        # 1. Crear una malla de valores posibles (0 a 100 para ambos inputs)
        x_diversity = np.arange(0, 101, 5) # Ahora el eje X es la Diversidad
        y_stuck = np.arange(0, 101, 5)     # Ahora el eje Y es el Estancamiento
        x, y = np.meshgrid(x_diversity, y_stuck)
        z = np.zeros_like(x, dtype=float)

        # 2. Evaluar el sistema difuso en cada punto de la malla
        # Nota: Creamos una nueva simulación para no interferir con la que usa el algoritmo
        sim = ctrl.ControlSystemSimulation(self.fis_sim.ctrl)

        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                # ¡Aquí está la clave del cambio! 
                # Asignamos x a diversity y y a stuck
                sim.input['diversity'] = x[i, j] 
                sim.input['stuck'] = y[i, j]     
                sim.compute()
                z[i, j] = sim.output['a_param']

        # 3. Graficar en 3D
        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection='3d')
        
        # cmap='viridis' da un buen contraste visual
        surf = ax.plot_surface(x, y, z, cmap='viridis', edgecolor='none')
        
        ax.set_title('Superficie del Controlador Difuso')
        # Actualizamos las etiquetas para que coincidan con la nueva asignación
        ax.set_xlabel('Diversidad (%)')     
        ax.set_ylabel('Estancamiento (%)')  
        ax.set_zlabel('Parámetro "phi"')
        
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5, label='Valor de "phi"')
        plt.show()

import numpy as np
import random
import matplotlib.pyplot as plt
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from typing import List, Dict, Any

class PortfolioFCPSO:
    """
    Implementación de Fuzzy Adaptive PSO (FCPSO) adaptada para Optimización de Portafolios.
    Incluye reparación probabilística en los operadores para garantizar restricciones discretas.
    """
    
    def __init__(self, size: int, dim: int, lower_bound: float, upper_bound: float, 
                 sigma_matrix: np.ndarray, mu: np.ndarray, R_star: float, K: int):
        self.n_pop = size
        self.dims = dim
        self.var_min = np.ones(dim) * lower_bound
        self.var_max = np.ones(dim) * upper_bound
        
        self.sigma_matrix = sigma_matrix
        self.mu = mu
        self.R_star = R_star
        self.K = K
        
        self.c1 = 1.0
        self.c2 = 1.0
        
        # Límites de velocidad (10% del rango de búsqueda)
        self.vel_max = 0.1 * (self.var_max - self.var_min)
        self.vel_min = -self.vel_max
        
        self.best_fit_iter = []
        self.div_iter = []
        self.global_best = {'Position': None, 'Cost': np.inf}
        
        self._setup_fuzzy_system()

    def _setup_fuzzy_system(self):
        """Configuración del controlador difuso para adaptar la inercia (w)."""
        stuck = ctrl.Antecedent(np.arange(0, 101, 1), 'stuck')
        diversity = ctrl.Antecedent(np.arange(0, 101, 1), 'diversity')
        
        stuck['low'] = fuzz.trimf(stuck.universe, [-40, 0, 40])
        stuck['medium'] = fuzz.trimf(stuck.universe, [10, 50, 90])
        stuck['high'] = fuzz.trimf(stuck.universe, [59.58, 99.58, 139.6])

        diversity['low'] = fuzz.gbellmf(diversity.universe, 19.19, 3.005, -1.02)
        diversity['medium'] = fuzz.gauss2mf(diversity.universe, 42.2, 10.37, 57.8, 10.37)
        diversity['high'] = fuzz.gbellmf(diversity.universe, 20, 2.5, 100.4)

        w = ctrl.Consequent(np.arange(-1, 1.01, 0.01), 'w')
        w['low'] = fuzz.trimf(w.universe, [-1.8, -1, -0.6047])
        w['medium'] = fuzz.trimf(w.universe, [-0.296, 0.00846, 0.296])
        w['high'] = fuzz.trimf(w.universe, [0.6131, 1, 1.8])
        w['medium-low'] = fuzz.trapmf(w.universe, [-0.728, -0.5158, -0.356, -0.0972])
        w['medium-high'] = fuzz.trapmf(w.universe, [0.1226, 0.33, 0.5, 0.71])

        rules = [
            ctrl.Rule(stuck['low'] & diversity['low'], w['medium-high']),
            ctrl.Rule(stuck['low'] & diversity['medium'], w['medium-low']),
            ctrl.Rule(stuck['low'] & diversity['high'], w['high']),
            ctrl.Rule(stuck['medium'] & diversity['low'], w['medium-high']),
            ctrl.Rule(stuck['medium'] & diversity['medium'], w['medium-low']),
            ctrl.Rule(stuck['medium'] & diversity['high'], w['low']),
            ctrl.Rule(stuck['high'] & diversity['low'], w['medium']),
            ctrl.Rule(stuck['high'] & diversity['medium'], w['medium-low']),
            ctrl.Rule(stuck['high'] & diversity['high'], w['high'])
        ]

        self.fis_sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))

    def _repair_particles(self, positions: np.ndarray, velocities: np.ndarray) -> tuple:
        """
        Repara la matriz de posiciones y velocidades para garantizar 
        exactamente K activos y que la suma de pesos sea 1.
        """
        repaired_pos = np.zeros_like(positions)
        repaired_vel = velocities.copy()

        for i in range(self.n_pop):
            pos = positions[i]
            
            # 1. Blindaje: Dar a todas las dimensiones una probabilidad minúscula (1e-8)
            # Esto evita que 'probs' tenga menos de K valores distintos a cero.
            pos_for_probs = np.maximum(pos, 1e-8) 
            total_probs = np.sum(pos_for_probs)
            
            # 2. Selección Probabilística segura
            probs = pos_for_probs / total_probs
            # Normalización fuerte de numpy para evitar problemas de coma flotante
            probs = probs / np.sum(probs) 
            
            selected_indices = np.random.choice(self.dims, self.K, replace=False, p=probs)

            # 3. Extraer solo los pesos seleccionados (usando los valores reales)
            pos_real = np.maximum(pos, 0.0) # Aquí sí queremos los ceros reales
            repaired_pos[i, selected_indices] = pos_real[selected_indices]
            
            # 4. Normalizar para que sumen exactamente 1
            sum_repaired = np.sum(repaired_pos[i])
            if sum_repaired > 1e-6:
                repaired_pos[i] /= sum_repaired
            else:
                # Fallback: Si por azar eligió puros activos que eran negativos, 
                # los inicializamos equitativamente
                repaired_pos[i, selected_indices] = 1.0 / self.K

            # 5. Resetear "Inercia Fantasma"
            mask = np.ones(self.dims, dtype=bool)
            mask[selected_indices] = False
            repaired_vel[i, mask] = 0.0

        return repaired_pos, repaired_vel
    def _evaluate_fitness(self, weights: np.ndarray) -> float:
        """
        Calcula: Varianza (Riesgo) + Penalización por Retorno.
        (Las restricciones Suma=1 y Cardinalidad=K ya están garantizadas)
        """
        # 1. Riesgo (Varianza) = w * Sigma * w^T
        risk = np.dot(weights, np.dot(self.sigma_matrix, weights))
        
        penalty = 0
        big_P = 1e6 # Factor de penalización estricto
        
        # 2. Única restricción viva: Retorno = R_star
        ret = np.dot(weights, self.mu)
        if abs(ret - self.R_star) > 1e-4:
            penalty = big_P * (ret - self.R_star)**2
            
        return risk + penalty

    def _calculate_diversity(self, particles_pos: np.ndarray, max_div: float) -> float:
        median_dim = np.median(particles_pos, axis=0)
        abs_dev = np.abs(particles_pos - median_dim)
        avg_dev = np.mean(abs_dev, axis=0)
        div = np.sum(avg_dev) / self.dims
        return div

    def fit(self, iteraciones: int) -> List[float]:
        """Ejecuta la optimización."""
        self.max_it = iteraciones
        self.best_fit_iter = np.zeros(iteraciones)
        self.div_iter = np.zeros(iteraciones)
        
        # --- Inicialización Segura ---
        positions = np.random.uniform(0.01, 1.0, (self.n_pop, self.dims))
        velocities = np.zeros((self.n_pop, self.dims))
        
        # Reparamos desde el inicio para que la Generación 0 sea 100% válida
        positions, velocities = self._repair_particles(positions, velocities)
        
        # Evaluación inicial
        costs = np.array([self._evaluate_fitness(ind) for ind in positions])
        
        pbest_pos = positions.copy()
        pbest_cost = costs.copy()
        
        min_idx = np.argmin(costs)
        self.global_best['Cost'] = costs[min_idx]
        self.global_best['Position'] = positions[min_idx].copy()
        
        # Control Adaptativo
        c_stuck = 0
        max_div = 1e-4 # Evitar división por cero
        w = 0.5 # Valor inicial
        
        for it in range(iteraciones):
            # Calcular diversidad
            div = self._calculate_diversity(positions, max_div)
            if div > max_div: max_div = div
            div_percent = div / max_div if max_div > 0 else 0
            
            # Ajuste Fuzzy de W
            try:
                self.fis_sim.input['stuck'] = min(c_stuck, 100)
                self.fis_sim.input['diversity'] = div_percent * 100
                self.fis_sim.compute()
                w = self.fis_sim.output['w']
            except:
                w = 0.7 # Fallback
            
            # Mecanismo de explosión si diversidad es muy baja
            if div_percent <= 0.01:
                self.vel_max = (self.var_max - self.var_min) * 0.5
                self.vel_min = -self.vel_max
            else:
                self.vel_max = 0.1 * (self.var_max - self.var_min)
                self.vel_min = -self.vel_max
                
            # --- Fase Operativa PSO ---
            r1 = np.random.rand(self.n_pop, self.dims)
            r2 = np.random.rand(self.n_pop, self.dims)
            
            velocities = (w * velocities + 
                          self.c1 * r1 * (pbest_pos - positions) + 
                          self.c2 * r2 * (self.global_best['Position'] - positions))
            
            velocities = np.clip(velocities, self.vel_min, self.vel_max)
            positions = positions + velocities
            
            # --- Fase de Reparación (El secreto del éxito) ---
            positions, velocities = self._repair_particles(positions, velocities)
            
            # Evaluar nueva generación
            costs = np.array([self._evaluate_fitness(ind) for ind in positions])
            
            # Actualizar Best Locales
            improved_idx = costs < pbest_cost
            pbest_pos[improved_idx] = positions[improved_idx]
            pbest_cost[improved_idx] = costs[improved_idx]
            
            # Actualizar Best Global
            current_best_idx = np.argmin(pbest_cost)
            if pbest_cost[current_best_idx] < self.global_best['Cost']:
                self.global_best['Cost'] = pbest_cost[current_best_idx]
                self.global_best['Position'] = pbest_pos[current_best_idx].copy()
                c_stuck = 0
            else:
                c_stuck += 1
                
            self.best_fit_iter[it] = self.global_best['Cost']
            self.div_iter[it] = w
            
        return self.best_fit_iter

    def grafica(self):
        fitness_history = self.best_fit_iter
        w_history = self.div_iter
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1.plot(fitness_history, 'g-') 
        ax1.set_title('Convergencia de Fitness')
        ax1.set_xlabel('Iteración')
        ax1.set_ylabel('Costo (Fitness)')
        ax1.grid(True, linestyle='--', alpha=0.7)
        
        ax2.plot(w_history, 'b-', alpha=0.6)
        ax2.set_title('Adaptación Difusa del Parámetro "w" (Inercia)')
        ax2.set_xlabel('Iteración')
        ax2.set_ylabel('Valor de w')
        ax2.grid(True, linestyle='--', alpha=0.7)
        
        plt.tight_layout()
        plt.show()

    def mejores_resultados(self) -> Dict[str, Any]:
        best_w = self.global_best['Position']
        best_w = np.where(best_w < 1e-4, 0.0, best_w)
        
        if best_w.sum() > 0:
            best_w = best_w / best_w.sum()
            
        varianza = np.dot(best_w, np.dot(self.sigma_matrix, best_w))
        retorno = np.dot(best_w, self.mu)
        activos_sel = (best_w > 1e-4).astype(int)
        
        return {
            "Pesos óptimos": list(np.round(best_w, 6)),
            "Varianza": varianza,
            "Retorno esperado": retorno,
            "Activos seleccionados": list(activos_sel)
        }

import numpy as np
import random
import matplotlib.pyplot as plt
from typing import List, Tuple

class PortfolioGA:
    def __init__(self, size: int, dim: int, lower_bound: float, upper_bound: float,
                 C: float, M: float, sigma_matrix: np.ndarray,
                 mu: np.ndarray, R_star: float, K: int):
        """
        Args:
            size: Tamaño de la población.
            dim: Número de activos (dimensiones del problema).
            lower_bound: Límite inferior para los pesos (ej. 0).
            upper_bound: Límite superior para los pesos (ej. 1).
            C: Probabilidad de cruza.
            M: Probabilidad de mutación.
            pm: Probabilidad de mutación por gen (opcional en esta estructura).
            sigma_matrix: Matriz de covarianza (dim x dim).
            mu: Vector de retornos esperados (dim).
            R_star: Retorno objetivo (Restricción de Igualdad).
            K: Número de activos a seleccionar.
        """
        self.size = size
        self.dim = dim
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.C = C
        self.M = M
        self.sigma_matrix = sigma_matrix
        self.mu = mu
        self.R_star = R_star
        self.K = K
        self.iter_hist = {}
        self.poblacion_f = []

    def portfolio_fitness(self, weights: List[float]) -> float:
        """Función objetivo: Minimizar varianza + penalización por restricciones."""
        # 1. Calcular varianza de la cartera
        total_risk = np.dot(weights, np.dot(self.sigma_matrix, weights))

        # 2. Inicializar penalización
        penalty = 1e6  # Valor alto para forzar restricciones
        penalty_term = 0

        # # Restricción 1: Suma de pesos = 1
        # sum_weights = sum(weights)
        # if abs(sum_weights - 1) > 1e-6:
        #     penalty_term += penalty * (sum_weights - 1)**2

        # Restricción 2: Retorno esperado = R* (IGUALDAD MANTENIDA)
        expected_return = np.dot(weights, self.mu)
        if abs(expected_return - self.R_star) > 1e-6:
            penalty_term += penalty * (expected_return - self.R_star)**2

        # # Restricción 3: Exactamente K activos con w_i > 0
        # z = [1 if w > 1e-6 else 0 for w in weights]
        # sum_z = sum(z)
        # if sum_z != self.K:
        #     penalty_term += penalty * (sum_z - self.K)**2

        return total_risk + penalty_term

    def poblacion_inicial(self) -> List[Tuple[float, ...]]:
        """Inicializa población con exactamente K activos no nulos y pesos normalizados."""
        poblacion = []
        for _ in range(self.size):
            individuo = [0.0] * self.dim
            selected_indices = random.sample(range(self.dim), self.K)
            for idx in selected_indices:
                individuo[idx] = random.uniform(max(0.01, self.lower_bound), self.upper_bound)
            
            total = sum(individuo)
            individuo = [w / total for w in individuo]
            poblacion.append(tuple(individuo))
        return poblacion

    def fitness(self, poblacion: List[Tuple[float, ...]]) -> List[Tuple[Tuple[float, ...], float]]:
        """Evalúa y ordena la población por fitness (ascendente, minimización)."""
        poblacion_fitness = [(ind, self.portfolio_fitness(list(ind))) for ind in poblacion]
        poblacion_fitness.sort(key=lambda x: x[1])
        return poblacion_fitness

    def generar_hijos(self, parent1: Tuple[float, ...], parent2: Tuple[float, ...]) -> List[Tuple[float, ...]]:
        """Cruza que preserva la diversidad de activos extrayendo de la unión de los padres."""
        # Encontrar los activos activos en ambos padres
        active1 = [i for i, w in enumerate(parent1) if w > 1e-6]
        active2 = [i for i, w in enumerate(parent2) if w > 1e-6]
        union_active = list(set(active1 + active2))

        hijos = []
        for _ in range(2):
            child = [0.0] * self.dim
            # Seleccionar K activos de la unión de los padres
            if len(union_active) >= self.K:
                child_active = random.sample(union_active, self.K)
            else:
                # Fallback de seguridad (casi nunca ocurre)
                faltantes = self.K - len(union_active)
                inactivos = [i for i in range(self.dim) if i not in union_active]
                child_active = union_active + random.sample(inactivos, faltantes)

            # Asignar pesos (combinación convexa)
            alpha = random.uniform(0, 1)
            for idx in child_active:
                # Si el activo estaba en el padre, toma la combinación, si no, toma un valor pequeño
                w1 = parent1[idx] if idx in active1 else 0.05
                w2 = parent2[idx] if idx in active2 else 0.05
                child[idx] = max(1e-5, alpha * w1 + (1 - alpha) * w2)

            # Normalizar
            total = sum(child)
            child = [w / total for w in child]
            hijos.append(tuple(child))
            
        return hijos

    def mutar_individuo(self, individuo_tuple: Tuple[float, ...]) -> Tuple[float, ...]:
        """Modifica un peso y asegura que se mantengan K activos."""
        individuo = list(individuo_tuple)
        nonzero_indices = [i for i, w in enumerate(individuo) if w > 1e-6]
        
        if not nonzero_indices:
            return individuo_tuple

        # Seleccionar un gen activo para mutar
        mut_idx = random.choice(nonzero_indices)
        individuo[mut_idx] += random.uniform(-0.15, 0.15)

        # Si el peso baja a cero, activar uno nuevo
        if individuo[mut_idx] <= 1e-6:
            individuo[mut_idx] = 0.0
            zero_indices = [i for i, w in enumerate(individuo) if w <= 1e-6]
            if zero_indices:
                new_idx = random.choice(zero_indices)
                individuo[new_idx] = random.uniform(0.05, 0.2)

        # Asegurar no negatividad y normalizar
        individuo = [max(0.0, w) for w in individuo]
        total = sum(individuo)
        if total > 0:
            individuo = [w / total for w in individuo]
        else:
            return individuo_tuple

        return tuple(individuo)

    def fit(self, iteraciones: int) -> dict:
        """Ejecuta el algoritmo genético creando generaciones completas."""
        poblacion = self.poblacion_inicial()
        self.poblacion_f = self.fitness(poblacion)
        self.iter_hist = {0: list(self.poblacion_f[0][0])}

        for i in range(1, iteraciones + 1):
            nueva_poblacion = []
            
            # Elitismo: Conservar los 2 mejores directamente
            nueva_poblacion.extend([ind[0] for ind in self.poblacion_f[:2]])

            # Preparar ruleta para selección
            fitness_inv = [1 / (x[1] + 1e-6) for x in self.poblacion_f]
            total_fit = sum(fitness_inv)
            probabilidades = [f / total_fit for f in fitness_inv]

            # Generar el resto de la población
            while len(nueva_poblacion) < self.size:
                if random.random() < self.C:
                    p1_idx, p2_idx = np.random.choice(len(self.poblacion_f), size=2, p=probabilidades, replace=False)
                    p1 = self.poblacion_f[p1_idx][0]
                    p2 = self.poblacion_f[p2_idx][0]
                    hijos = self.generar_hijos(p1, p2)
                    nueva_poblacion.extend(hijos)
                else:
                    # Selección de uno aleatorio sin cruza
                    idx = np.random.choice(len(self.poblacion_f), p=probabilidades)
                    nueva_poblacion.append(self.poblacion_f[idx][0])

            # Recortar si generamos de más
            nueva_poblacion = nueva_poblacion[:self.size]

            # Mutación (saltándose a los 2 élites para no perder la mejor solución)
            for j in range(2, len(nueva_poblacion)):
                if random.random() < self.M:
                    nueva_poblacion[j] = self.mutar_individuo(nueva_poblacion[j])

            # Evaluar y ordenar la nueva generación
            self.poblacion_f = self.fitness(nueva_poblacion)
            self.iter_hist[i] = list(self.poblacion_f[0][0])

        return self.iter_hist

    def grafica(self, title: str = "Optimización de Cartera"):
        """Grafica el mejor fitness por iteración."""
        iterations = list(self.iter_hist.keys())
        best_fitness = [self.portfolio_fitness(self.iter_hist[i]) for i in iterations]
        
        plt.figure(figsize=(10, 6))
        plt.plot(iterations, best_fitness, 'b-', label='Mejor fitness (Varianza + Penalización)')
        plt.xlabel('Generación')
        plt.ylabel('Fitness')
        plt.title(title)
        #plt.yscale('log') # Escala logarítmica recomendada para ver los saltos de las penalizaciones
        plt.legend()
        plt.grid()
        plt.show()

    def mejores_resultados(self) -> dict:
        """Muestra los resultados óptimos encontrados."""
        mejor_solucion = list(self.poblacion_f[0][0])
        return {
            "Pesos óptimos": mejor_solucion,
            "Varianza": np.dot(mejor_solucion, np.dot(self.sigma_matrix, mejor_solucion)),
            "Retorno esperado": np.dot(mejor_solucion, self.mu),
            "Activos seleccionados": [1 if w > 1e-6 else 0 for w in mejor_solucion]
        }

class PortfolioPSO:
    def __init__(self, size: int, dim: int, lower_bound: float, upper_bound: float,
                 sigma_matrix: np.ndarray, mu: np.ndarray, R_star: float, K: int):
        """
        Args:
            size: Tamaño de la población (enjambre).
            dim: Número de activos (dimensiones del problema).
            lower_bound: Límite inferior para los pesos (ej. 0).
            upper_bound: Límite superior para los pesos (ej. 1).
            sigma_matrix: Matriz de covarianza (dim x dim).
            mu: Vector de retornos esperados (dim).
            R_star: Retorno objetivo.
            K: Número de activos a seleccionar (sum(z_i) = K).
        """
        self.size = size
        self.dim = dim
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.sigma_matrix = sigma_matrix
        self.mu = mu
        self.R_star = R_star
        self.K = K
        self.iter_hist = {}
        self.poblacion = []
        self.best_locals = []
        self.best_global = ((), float('inf'))
        self.v = []

    def portfolio_fitness(self, weights: List[float]) -> float:
        """Función objetivo: Minimizar varianza + penalización por restricciones."""
        # 1. Calcular varianza de la cartera
        total_risk = np.dot(weights, np.dot(self.sigma_matrix, weights))

        # 2. Inicializar penalización
        penalty = 1e6  # Valor alto para forzar restricciones
        penalty_term = 0

        # # Restricción 1: Suma de pesos = 1
        # sum_weights = sum(weights)
        # if abs(sum_weights - 1) > 1e-6:
        #     penalty_term += penalty * (sum_weights - 1)**2

        # Restricción 2: Retorno esperado = R*
        expected_return = np.dot(weights, self.mu)
        if abs(expected_return - self.R_star) > 1e-6:
            penalty_term += penalty * (expected_return - self.R_star)**2

        # Restricción 3: Exactamente K activos con w_i > 0
        z = [1 if w > 1e-6 else 0 for w in weights]
        sum_z = sum(z)
        if sum_z != self.K:
            penalty_term += penalty * (sum_z - self.K)**2

        return total_risk + penalty_term

    def _crear_individuo_valido(self) -> Tuple[float]:
        """Helper para crear un individuo que cumple K activos y suma 1."""
        # Inicializar todos los pesos en 0
        individuo = [0.0] * self.dim
        # Seleccionar K índices aleatorios sin repetición
        selected_indices = random.sample(range(self.dim), self.K)
        # Asignar pesos aleatorios a los K activos seleccionados
        for idx in selected_indices:
            individuo[idx] = random.uniform(self.lower_bound, self.upper_bound)
        # Normalizar para que sumen 1
        total = sum(individuo)
        if total > 1e-6:
            individuo = [w / total for w in individuo]
        else:
            # Si la suma es 0, reintenta (poco probable con bounds > 0)
            return self._crear_individuo_valido()
        return tuple(individuo)

    def poblacion_inicial(self) -> list:
        """Inicializa población con exactamente K activos no nulos y pesos normalizados."""
        poblacion = []
        for _ in range(self.size):
            individuo = self._crear_individuo_valido()
            poblacion.append(individuo)
        
        # Calculamos el fitness de cada individuo
        fitness_values = [self.portfolio_fitness(list(ind)) for ind in poblacion]
        # Juntamos cada individuo de la poblacion con su fitness
        poblacion_fitness = list(zip(poblacion, fitness_values))
        return poblacion_fitness

    def fitness(self, poblacion: list) -> list:
        """Metodo para actualizar fitness"""
        for i in range(len(poblacion)):
            fit_value = self.portfolio_fitness(list(poblacion[i][0]))
            individuo = (poblacion[i][0], fit_value)
            poblacion[i] = individuo
        return poblacion

    def mejor_local(self, best_locals: list, poblacion: list) -> list:
        """Metodo para guardar en memoria el mejor local de cada individuo"""
        for i in range(len(best_locals)):
            if poblacion[i][1] < best_locals[i][1]:
                best_locals[i] = poblacion[i]
        return best_locals

    def mejor_global(self, best_global: list, poblacion: list) -> list:
        """Metodo para guardar en memoria el mejor global"""
        pob = poblacion.copy()
        pob.sort(key=lambda x: x[1], reverse=False)
        best = list(pob[0])
        # Si el mejor de la actual poblacion es mejor que el mejor global historico, se actualiza
        if best[1] < best_global[1]:
            best_global = best
        return best_global

    def velocidad(self, poblacion: list, best_locals: list, best_global: list, v_prev: list):
        """Cálculo de velocidad"""
        velocidad_calc = []
        for i in range(len(poblacion)):
            # Mejor posicion historica propia de cada particula
            pbest_i = np.array(best_locals[i][0])
            # Mejor posicion historica de entre todas las particulas
            gbest = np.array(best_global[0]) # best_global es (individuo, fitness), tomamos solo el individuo
            # Velocidad previa
            v_prev_i = np.array(v_prev[i])
            r1 = np.random.rand()
            r2 = np.random.rand()
            # Calculamos nueva velocidad
            v_i = v_prev_i + r1 * (pbest_i - np.array(poblacion[i][0])) + r2 * (gbest - np.array(poblacion[i][0]))
            v_i = tuple([float(x) for x in v_i])
            velocidad_calc.append(v_i)
        return velocidad_calc

    def actualizar_posicion(self, poblacion: list, velocidad: list):
        """Actualizar posicion CON REPARACIÓN"""
        for i in range(len(poblacion)):
            # Calculamos la nueva posicion con la poscion actual y la velocidad calculada
            p_aux = np.array(poblacion[i][0])
            v_aux = np.array(velocidad[i])
            aux = list(p_aux + v_aux)

            # --- INICIO DE MECANISMO DE REPARACIÓN ---

            # 1. Forzar K activos no nulos (seleccionar los K mayores pesos)
            nonzero_indices = np.argsort(aux)[-self.K:]
            aux = [w if j in nonzero_indices else 0.0 for j, w in enumerate(aux)]

            # 2. Asegurar límites (ej. no negatividad)
            aux = [max(self.lower_bound, w) for w in aux]

            # 3. Normalizar para que sumen 1
            total = sum(aux)
            if total > 1e-6:
                aux = [w / total for w in aux]
            else:
                # Si la suma es 0 (p.ej. todos los K mayores eran negativos y se volvieron 0)
                # Re-inicializamos esta partícula para mantener la validez
                aux = list(self._crear_individuo_valido())
            
            # --- FIN DE MECANISMO DE REPARACIÓN ---

            aux = tuple(aux)
            poblacion[i] = (aux, poblacion[i][1]) # Actualizamos solo la posición
        return poblacion

    def fit(self, iteraciones: int):
        """Ejecuta el algoritmo PSO"""
        # Inicializamos la poblacion
        self.poblacion = self.poblacion_inicial()
        # Seteamos en memoria el objeto que guarda los mejores locales:
        self.best_locals = self.poblacion.copy()
        # Seteamos en memoria al mejor global
        auxiliar = self.poblacion.copy()
        auxiliar.sort(key=lambda x: x[1], reverse=False)
        self.best_global = list(auxiliar[0])
        # Seteamos la velocidad incicial
        v_inicial = []
        for _ in range(self.size):
            v_inicial.append(tuple(float(x) for x in np.zeros(self.dim)))
        self.v = v_inicial
        # historico de iteraciones de mejor individuo
        self.iter_hist = {0: list(self.best_global[0])}
        
        # Iniciamos el bucle
        for i in range(1, iteraciones + 1):
            # Calculamos velocidades
            self.v = self.velocidad(self.poblacion, self.best_locals, self.best_global, self.v)
            # Actualizamos poblacion (con reparación)
            self.poblacion = self.actualizar_posicion(self.poblacion, self.v)
            # Actualizamos fitness
            self.poblacion = self.fitness(self.poblacion)
            # Actualizamos mejores locales
            self.best_locals = self.mejor_local(self.best_locals, self.poblacion)
            # Actualizamos mejor global
            self.best_global = self.mejor_global(self.best_global, self.poblacion)
            # Registramos el mejor individuo
            self.iter_hist[i] = list(self.best_global[0])
            
        return self.iter_hist

    def grafica(self, title: str = "Optimización de Cartera PSO"):
        """Grafica el mejor fitness por iteración"""
        iterations = list(self.iter_hist.keys())
        best_fitness = [self.portfolio_fitness(self.iter_hist[i]) for i in iterations]
        plt.figure(figsize=(10, 6))
        plt.plot(iterations, best_fitness, 'b-', label='Mejor fitness (Global Best)')
        plt.xlabel('Iteración')
        plt.ylabel('Varianza + Penalización')
        plt.title(title)
        plt.legend()
        plt.grid()
        plt.show()

    def mejores_resultados(self) -> dict:
        """Muestra los resultados óptimos encontrados"""
        mejor_solucion = list(self.best_global[0])
        return {
            "Pesos óptimos": mejor_solucion,
            "Varianza": np.dot(mejor_solucion, np.dot(self.sigma_matrix, mejor_solucion)),
            "Retorno esperado": np.dot(mejor_solucion, self.mu),
            "Activos seleccionados": [1 if w > 1e-6 else 0 for w in mejor_solucion]
        }



class PortfolioSA:
    """
    Implementa el algoritmo de Simulated Annealing (SA) para la optimización
    de portafolios, incorporando las mismas restricciones que el GA.
    
    Restricciones:
    1. Suma de pesos = 1
    2. Retorno esperado = R_star
    3. Exactamente K activos con peso > 0
    """
    
    def __init__(self, dim: int, lower_bound: float, upper_bound: float,
                 sigma_matrix: np.ndarray, mu: np.ndarray, R_star: float, K: int,
                 T_inicial: float = 1.0, cooling_rate: float = 0.98):
        """
        Args:
            dim: Número de activos (dimensiones del problema).
            lower_bound: Límite inferior para los pesos (ej. 0).
            upper_bound: Límite superior para los pesos (ej. 1).
            sigma_matrix: Matriz de covarianza (dim x dim).
            mu: Vector de retornos esperados (dim).
            R_star: Retorno objetivo.
            K: Número de activos a seleccionar (sum(z_i) = K).
            T_inicial: Temperatura inicial para SA.
            cooling_rate: Tasa de enfriamiento (beta) para SA.
        """
        self.dim = dim
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.sigma_matrix = sigma_matrix
        self.mu = mu
        self.R_star = R_star
        self.K = K
        self.T_inicial = T_inicial
        self.cooling_rate = cooling_rate

        self.FAccess = 0
        self.iter_hist: Dict[int, List[float]] = {}
        self.best_fit_history: List[float] = []
        self.globalBest: Dict[str, Any] = {'Sol': [], 'Fitness': float('inf')}


    def portfolio_fitness(self, weights: List[float]) -> float:
        """
        Función objetivo: Minimizar varianza + penalización por restricciones.
        (Exactamente como en la clase PortfolioGA)
        """
        # 1. Calcular varianza de la cartera
        total_risk = np.dot(weights, np.dot(self.sigma_matrix, weights))

        # 2. Inicializar penalización
        penalty = 1e6  # Valor alto para forzar restricciones
        penalty_term = 0

        # # Restricción 1: Suma de pesos = 1
        # sum_weights = sum(weights)
        # if abs(sum_weights - 1) > 1e-6:
        #     penalty_term += penalty * (sum_weights - 1)**2

        # Restricción 2: Retorno esperado = R*
        expected_return = np.dot(weights, self.mu)
        if abs(expected_return - self.R_star) > 1e-6:
            penalty_term += penalty * (expected_return - self.R_star)**2

        # # Restricción 3: Exactamente K activos con w_i > 0
        # z = [1 if w > 1e-6 else 0 for w in weights]
        # sum_z = sum(z)
        # if sum_z != self.K:
        #     penalty_term += penalty * (sum_z - self.K)**2

        return total_risk + penalty_term


    def _crear_solucion_inicial(self) -> List[float]:
        """
        Inicializa una solución (individuo) con exactamente K activos 
        no nulos y pesos normalizados (basado en 'poblacion_inicial' de GA).
        """
        individuo = [0.0] * self.dim
        # Seleccionar K índices aleatorios sin repetición
        selected_indices = random.sample(range(self.dim), self.K)
        
        # Asignar pesos aleatorios a los K activos seleccionados
        for idx in selected_indices:
            # Asegurarse de que el peso inicial no sea cero
            individuo[idx] = random.uniform(self.lower_bound + 1e-6, self.upper_bound)
            
        # Normalizar para que sumen 1
        total = sum(individuo)
        if total > 1e-6:
            individuo = [w / total for w in individuo]
        else:
            # Fallback en caso de que la suma sea cero (muy improbable)
            for idx in selected_indices:
                individuo[idx] = 1.0 / self.K
                
        return individuo

    
    def _generar_vecino(self, xo: List[float], T: float) -> List[float]:
        """
        Genera una solución vecina 'xn' combinando exploración (Swap de activos)
        y explotación (Ajuste de pesos), escalado por la temperatura.
        """
        xn = list(xo)
        
        # Identificar activos vivos e inactivos
        active_indices = [i for i, w in enumerate(xn) if w > 1e-6]
        inactive_indices = [i for i, w in enumerate(xn) if w <= 1e-6]
        
        # Si por alguna rareza perdimos activos, evitamos colapsar
        if len(active_indices) < 2:
            return xo

        # Probabilidad de explorar (cambiar activos) vs explotar (ajustar pesos)
        # Ejemplo: Si T/T_inicial es 0.9, hay 45% de probar un nuevo activo.
        # Si T/T_inicial es 0.1, solo hay 5% de probabilidad.
        prob_exploracion = 0.5 * (T / self.T_inicial)

        if random.random() < prob_exploracion and inactive_indices:
            # --- FASE 1: DIVERSIFICACIÓN (SWAP) ---
            # Apagamos un activo actual
            idx_out = random.choice(active_indices)
            # Encendemos un activo inactivo
            idx_in = random.choice(inactive_indices)
            
            # Le transferimos el peso íntegro al nuevo activo
            xn[idx_in] = xn[idx_out]
            xn[idx_out] = 0.0
            
            # Actualizamos la lista de activos vivos para la normalización
            active_indices.remove(idx_out)
            active_indices.append(idx_in)
            
        else:
            # --- FASE 2: INTENSIFICACIÓN (AJUSTE FINO) ---
            idx1, idx2 = random.sample(active_indices, 2)
            
            # Transferimos una fracción del peso (máximo 50% inicial, disminuyendo con T)
            max_transfer = xn[idx1] * 0.5 * (T / self.T_inicial)
            transfer_amount = random.uniform(0, max_transfer)
            
            xn[idx1] -= transfer_amount
            xn[idx2] += transfer_amount

        # --- REPARACIÓN FINAL (Garantía Matemática) ---
        # Normalizar exclusivamente los K activos vivos para asegurar Suma = 1
        total_k = sum(xn[i] for i in active_indices)
        if total_k > 1e-6:
            for i in active_indices:
                xn[i] = xn[i] / total_k
                
        return xn


    def fit(self, iteraciones: int) -> dict:
        """
        Ejecuta el algoritmo Simulated Annealing
        """
        self.FAccess = 0
        
        # --- 1. Inicialización (como en sa_init) ---
        xo = self._crear_solucion_inicial()
        zo = self.portfolio_fitness(xo)
        self.FAccess += 1
        
        self.globalBest = {'Sol': list(xo), 'Fitness': zo}
        T = self.T_inicial
        
        # Historial
        self.iter_hist = {0: list(xo)}
        self.best_fit_history = [zo]

        # --- 2. Bucle Principal de SA ---
        for i in range(1, iteraciones + 1):
            
            # Generar Vecino (xn)
            # Usamos nuestra función de vecino que respeta K y suma=1
            xn = self._generar_vecino(xo, T)
            
            # Evaluar Vecino (zn)
            zn = self.portfolio_fitness(xn)
            self.FAccess += 1
            
            # Decidir Aceptación (Metropolis-Hastings)
            Delta = zo - zn  # (fitness_viejo - fitness_nuevo)
            
            if Delta > 0:
                # Si es mejor (zn < zo), aceptar siempre
                xo = xn
                zo = zn
            elif np.exp(Delta / T) > random.random():
                # Si es peor, aceptar con probabilidad exp(Delta/T)
                xo = xn
                zo = zn
            
            # Actualizar el mejor global encontrado
            if zo < self.globalBest['Fitness']:
                self.globalBest['Fitness'] = zo
                self.globalBest['Sol'] = list(xo)
            
            # Enfriar la temperatura
            T = T * self.cooling_rate
            
            # Guardar historial del mejor global
            self.iter_hist[i] = list(self.globalBest['Sol'])
            self.best_fit_history.append(self.globalBest['Fitness'])

        return self.iter_hist


    def grafica(self, title: str = "Optimización de Cartera (SA)"):
        """Grafica el mejor fitness por iteración."""
        # El historial ya guarda el mejor fitness de cada iteración
        iterations = list(range(len(self.best_fit_history)))
        
        plt.figure(figsize=(10, 6))
        plt.plot(iterations, self.best_fit_history, 'r-', label='Mejor fitness (SA)')
        plt.xlabel('Iteración')
        plt.ylabel('Varianza + Penalización')
        plt.title(title)
        plt.legend()
        plt.grid()
        plt.show()


    def mejores_resultados(self) -> dict:
        """Muestra los resultados óptimos encontrados."""
        mejor_solucion = list(self.globalBest['Sol'])
        activos_seleccionados = [1 if w > 1e-6 else 0 for w in mejor_solucion]
        
        return {
            "Pesos óptimos": mejor_solucion,
            "Varianza": np.dot(mejor_solucion, np.dot(self.sigma_matrix, mejor_solucion)),
            "Retorno esperado": np.dot(mejor_solucion, self.mu),
            "Activos seleccionados": activos_seleccionados,
            "Suma de Activos (K)": sum(activos_seleccionados)
        }

