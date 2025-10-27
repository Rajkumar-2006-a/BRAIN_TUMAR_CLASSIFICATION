# adscfgwo.py
import numpy as np
import random
from copy import deepcopy

class ADSCFGWO:
    """
    Adaptive Dynamic Sine-Cosine Fitness Grey Wolf Optimizer.
    This implementation optimizes a vector of continuous hyperparameters.
    You will wrap discrete choices (batch_size) by mapping continuous -> discrete.
    """
    def __init__(self, fitness_func, dim, bounds, pop_size=10, max_iter=50, seed=42):
        """
        fitness_func: callable(x_vector) -> scalar (lower better OR higher? we expect higher accuracy -> we will use negative loss)
        dim: dimensionality
        bounds: list of (min,max) per dimension
        pop_size, max_iter: algorithm params
        """
        random.seed(seed)
        np.random.seed(seed)
        self.fitness = fitness_func
        self.dim = dim
        self.bounds = np.array(bounds)
        self.pop_size = pop_size
        self.max_iter = max_iter

    def _init_population(self):
        pop = []
        for i in range(self.pop_size):
            x = np.random.uniform(self.bounds[:,0], self.bounds[:,1])
            pop.append(x)
        return np.array(pop)

    def optimize(self):
        X = self._init_population()  # shape (pop_size, dim)
        fitness_vals = np.array([self.fitness(x) for x in X])
        # consider higher fitness better (e.g., accuracy). We'll keep that convention.
        idx_sorted = np.argsort(-fitness_vals)
        S_alpha = X[idx_sorted[0]].copy()
        S_beta  = X[idx_sorted[1]].copy() if self.pop_size>1 else S_alpha.copy()
        S_delta = X[idx_sorted[2]].copy() if self.pop_size>2 else S_beta.copy()
        best_fit = fitness_vals[idx_sorted[0]]
        for t in range(1, self.max_iter+1):
            a = 2 - t * (2/self.max_iter)  # linearly decreases
            for i in range(self.pop_size):
                r1, r2, r3, r4 = np.random.rand(), np.random.rand(), np.random.rand(), np.random.rand()
                A1 = 2*a*r1 - a
                A2 = 2*a*np.random.rand() - a
                A3 = 2*a*np.random.rand() - a
                C1 = 2*np.random.rand()
                C2 = 2*np.random.rand()
                C3 = 2*np.random.rand()
                # compute D
                F_alpha = 1.0  # for simplicity; could be weighted
                D = np.abs(C1*(F_alpha*S_alpha + F_alpha*S_beta + F_alpha*S_delta)/3 - X[i])
                T1 = S_alpha - A1 * D
                T2 = S_beta  - A2 * D
                T3 = S_delta - A3 * D
                X_new = (T1 + T2 + T3) / 3.0
                # sine-cosine kick sometimes
                if r4 < 0.5:
                    X_new = X[i] + r1 * np.sin(r2) * np.abs(r3*S_alpha - X[i])
                else:
                    X_new = X[i] + r1 * np.cos(r2) * np.abs(r3*S_alpha - X[i])
                # clip
                X_new = np.clip(X_new, self.bounds[:,0], self.bounds[:,1])
                X[i] = X_new
            # evaluate
            fitness_vals = np.array([self.fitness(x) for x in X])
            idx_sorted = np.argsort(-fitness_vals)
            if fitness_vals[idx_sorted[0]] > best_fit:
                best_fit = fitness_vals[idx_sorted[0]]
                S_alpha = X[idx_sorted[0]].copy()
            S_beta = X[idx_sorted[1]].copy() if self.pop_size>1 else S_alpha.copy()
            S_delta = X[idx_sorted[2]].copy() if self.pop_size>2 else S_beta.copy()
            # dynamic adjust not implemented in depth for simplicity
            print(f"ADSCFGWO iter {t}/{self.max_iter} best_fitness={best_fit:.5f}")
        return S_alpha, best_fit
