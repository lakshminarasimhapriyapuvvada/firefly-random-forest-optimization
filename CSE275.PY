# ==========================================================
# IEEE PROJECT:
# Firefly Algorithm for Random Forest Optimization
# UCI Wine Dataset
# ==========================================================

import numpy as np                              # Numerical operations
import time                                     # Time measurement
import matplotlib.pyplot as plt                # Plot graphs

from sklearn.datasets import load_wine         # Load Wine dataset
from sklearn.model_selection import train_test_split, GridSearchCV   # Split data + GridSearch
from sklearn.ensemble import RandomForestClassifier   # Random Forest model
from sklearn.metrics import accuracy_score, confusion_matrix   # Accuracy + Confusion Matrix


# ==========================================================
# 1. DATA LOADING
# ==========================================================
def load_data():
    data = load_wine()                         # Load built-in wine dataset
    return data.data, data.target             # Return features and labels


# ==========================================================
# 2. FITNESS FUNCTION (VALIDATION BASED)
# ==========================================================
fitness_cache = {}                            # Store already evaluated results

def fitness(params, X_train, y_train, X_val, y_val):
    key = tuple(params)                       # Convert params to tuple key

    if key in fitness_cache:                 # If already calculated
        return fitness_cache[key]            # Return saved result

    model = RandomForestClassifier(          # Create RF model
        n_estimators=params[0],             # Number of trees
        max_depth=params[1],                # Tree depth
        min_samples_split=params[2],        # Min split samples
        min_samples_leaf=params[3],         # Min leaf samples
        n_jobs=-1                           # Use all CPU cores
    )

    model.fit(X_train, y_train)             # Train model

    from sklearn.model_selection import cross_val_score   # Cross validation

    acc = cross_val_score(model, X_val, y_val, cv=3).mean()  # Mean accuracy

    fitness_cache[key] = acc               # Save result in cache
    return acc                             # Return fitness score


# ==========================================================
# 3. FIREFLY OPTIMIZATION ALGORITHM
# ==========================================================
def firefly_algorithm(X_train, y_train, X_val, y_val,
                      n_fireflies=12,       # Population size
                      iterations=3,         # Total iterations
                      alpha=0.3,            # Random movement
                      beta0=1,              # Attraction strength
                      gamma=1):             # Light absorption factor

    fireflies = np.random.rand(n_fireflies, 4)   # Random population
    best_curve = []                              # Store best fitness history

    # Convert normalized solution into RF parameters
    def scale(f):
        return [
            int(10 + f[0] * 290),   # Trees: 10 to 300
            int(1 + f[1] * 9),      # Depth: 1 to 10
            int(2 + f[2] * 8),      # Split: 2 to 10
            int(1 + f[3] * 9)       # Leaf: 1 to 10
        ]

    def distance(i, j):
        return np.linalg.norm(fireflies[i] - fireflies[j])   # Euclidean distance

    for t in range(iterations):         # Loop through generations

        scores = []                    # Store fitness values

        for i in range(n_fireflies):   # Evaluate each firefly
            params = scale(fireflies[i])
            scores.append(fitness(params, X_train, y_train, X_val, y_val))

        best_curve.append(max(scores)) # Save best score of iteration

        # Firefly movement process
        for i in range(n_fireflies):
            for j in range(n_fireflies):

                fi = scale(fireflies[i])   # Params of firefly i
                fj = scale(fireflies[j])   # Params of firefly j

                if fitness(fj, X_train, y_train, X_val, y_val) > \
                   fitness(fi, X_train, y_train, X_val, y_val):

                    r = distance(i, j)     # Distance between fireflies

                    beta = beta0 * np.exp(-gamma * r ** 2)   # Attraction formula

                    fireflies[i] += beta * (fireflies[j] - fireflies[i])  # Move toward brighter
                    fireflies[i] += alpha * (np.random.rand(4) - 0.5)     # Random movement

                    fireflies[i] = np.clip(fireflies[i], 0, 1)            # Keep values in range

    best = max(
        fireflies,
        key=lambda f: fitness(scale(f), X_train, y_train, X_val, y_val)
    )   # Select final best firefly

    return scale(best), best_curve   # Return best params + convergence data


# ==========================================================
# 4. BASELINE MODEL
# ==========================================================
def baseline_model(X_train, y_train, X_test, y_test):
    model = RandomForestClassifier()     # Default RF model
    model.fit(X_train, y_train)          # Train model
    pred = model.predict(X_test)         # Predict test data
    return accuracy_score(y_test, pred) # Return accuracy


# ==========================================================
# 5. GRID SEARCH BASELINE
# ==========================================================
def grid_search_baseline(X_train, y_train, X_test, y_test):

    param_grid = {
        "n_estimators": [50, 100, 150],     # Tree options
        "max_depth": [5, 10, 20],          # Depth options
        "min_samples_split": [2, 5],       # Split options
        "min_samples_leaf": [1, 2]         # Leaf options
    }

    grid = GridSearchCV(RandomForestClassifier(), param_grid, cv=3)  # GridSearch object
    grid.fit(X_train, y_train)                                       # Search best params

    pred = grid.best_estimator_.predict(X_test)                      # Predict best model

    return accuracy_score(y_test, pred), grid.best_params_           # Return accuracy + params


# ==========================================================
# 6. RUN SINGLE EXPERIMENT
# ==========================================================
def run_experiment(seed=0):

    np.random.seed(seed)            # Fix randomness

    X, y = load_data()             # Load dataset

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.7, random_state=seed
    )   # 30% train, 70% temp

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=seed
    )   # Split temp into validation + test

    global fitness_cache
    fitness_cache = {}             # Reset cache

    # --------------------------
    # Baseline
    # --------------------------
    t0 = time.time()                               # Start timer
    base_acc = baseline_model(X_train, y_train, X_test, y_test)
    base_time = time.time() - t0                  # Execution time

    # --------------------------
    # Grid Search
    # --------------------------
    t1 = time.time()
    grid_acc, grid_params = grid_search_baseline(
        X_train, y_train, X_test, y_test
    )
    grid_time = time.time() - t1

    # --------------------------
    # Firefly Optimization
    # --------------------------
    t2 = time.time()

    best_params, curve = firefly_algorithm(
        X_train, y_train, X_val, y_val
    )

    model = RandomForestClassifier(
        n_estimators=best_params[0],        # Best trees
        max_depth=best_params[1],           # Best depth
        min_samples_split=best_params[2],   # Best split
        min_samples_leaf=best_params[3],    # Best leaf
        max_features=2,                     # Use 2 features
        n_jobs=-1
    )

    model.fit(X_train, y_train)             # Train optimized model
    pred = model.predict(X_test)           # Predict test set
    firefly_acc = accuracy_score(y_test, pred)  # Accuracy
    firefly_time = time.time() - t2             # Time taken

    cm = confusion_matrix(y_test, pred)    # Confusion matrix

    return {
        "baseline": base_acc,
        "grid": grid_acc,
        "firefly": firefly_acc,
        "best_params": best_params,
        "grid_params": grid_params,
        "curve": curve,
        "cm": cm,
        "times": (base_time, grid_time, firefly_time)
    }


# ==========================================================
# 7. MULTI-RUN STATISTICS
# ==========================================================
def multi_run(n_runs=5):

    results = [run_experiment(i) for i in range(n_runs)]   # Run multiple times

    def stats(key):
        vals = [r[key] for r in results]   # Collect values
        return np.mean(vals), np.std(vals) # Mean + Std deviation

    print("\n================ IEEE RESULTS ================")
    print(f"Baseline Accuracy  : {stats('baseline')}")
    print(f"GridSearch Accuracy: {stats('grid')}")
    print(f"Firefly Accuracy   : {stats('firefly')}")

    return results


# ==========================================================
# 8. PLOTS
# ==========================================================
def plot_curve(result):

    plt.figure()                        # Create figure
    plt.plot(result["curve"])          # Plot convergence
    plt.title("Firefly Convergence Curve")
    plt.xlabel("Iteration")
    plt.ylabel("Best Fitness")
    plt.show()


def plot_comparison(result):

    labels = ["Baseline", "GridSearch", "Firefly"]   # Labels
    values = [result["baseline"], result["grid"], result["firefly"]]  # Values

    plt.figure()
    plt.bar(labels, values)             # Bar chart
    plt.title("Model Comparison")
    plt.ylabel("Accuracy")
    plt.show()


# ==========================================================
# 9. MAIN EXECUTION
# ==========================================================
if __name__ == "__main__":

    results = multi_run(5)             # Run 5 experiments
    best = results[-1]                # Select last result

    print("\nBest Firefly Parameters:", best["best_params"])
    print("Grid Best Parameters:", best["grid_params"])
    print("Confusion Matrix:\n", best["cm"])
    print("Execution Times (Baseline, Grid, Firefly):", best["times"])

    plot_curve(best)                  # Show convergence graph
    plot_comparison(best)            # Show comparison chart