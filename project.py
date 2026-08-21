# ==========================================================
# Firefly Algorithm for Random Forest Optimization
# UCI Wine Dataset
# ==========================================================

import numpy as np #numercial calculations
import time #execution time measurement
import matplotlib.pyplot as plt #graphs

from sklearn.datasets import load_wine #built-in wine dataset
from sklearn.model_selection import train_test_split, GridSearchCV 
#data splitting and grid search for hyperparameter tuning
from sklearn.ensemble import RandomForestClassifier 
#Machine learning model
from sklearn.metrics import accuracy_score, confusion_matrix 
#classification performance metrics


# ==========================================================
# 1. DATA LOADING #A dataset = organized data in a structured form.
# ==========================================================
def load_data(): #178 samples, 13 features, 3 classes(alocholic, magnesium, color intensity, etc)
    data = load_wine()
    return data.data, data.target #outputs are the 3 classes of wine, inputs are the 13 features of the wine)


# ==========================================================
# 2. FITNESS FUNCTION (VALIDATION BASED) #A fitness function = evaluates how good a solution is in an optimization problem.
# ==========================================================
fitness_cache = {} #uses to store previously evaluated hyperparameter sets to avoid redundant computations and speed up the optimization process.

def fitness(params, X_train, y_train, X_val, y_val): #shows how well a given set of hyperparameters performs on the validation set.
    #It trains a Random Forest model with the specified hyperparameters and evaluates its accuracy using cross-validation on the validation set.
    #The function also uses caching to store results for previously evaluated hyperparameter sets, improving efficiency.
    key = tuple(params)

    if key in fitness_cache:
        return fitness_cache[key]

    model = RandomForestClassifier( # these are random forest hyperparaemeters
        n_estimators=params[0],
        max_depth=params[1],
        min_samples_split=params[2],
        min_samples_leaf=params[3],
        n_jobs=-1
    )

    model.fit(X_train, y_train) #train model
    from sklearn.model_selection import cross_val_score
    acc = cross_val_score(model, X_val, y_val, cv=3).mean()
    #Returns average accuracy.
    #Uses 3-fold cross validation on validation set.
    #That accuracy = fitness score for the given hyperparameters.
    
    fitness_cache[key] = acc
    return acc


# ==========================================================
# 3. FIREFLY OPTIMIZATION ALGORITHM 
#Fireflies move toward brighter fireflies.
#and it is nature inspired metaheuristic optimization algorithm.
# ==========================================================
def firefly_algorithm(X_train, y_train, X_val, y_val,
                      n_fireflies=12, #candidate solutions
                      iterations=3,
                      alpha=0.3, #randomness factor that controls the degree of random movement in the firefly algorithm.
                      beta0=1, #the attractiveness at distance 0, which determines how strongly fireflies are attracted to each other based on their brightness.
                      gamma=1): #the light absorption coefficient that controls the decrease in attractiveness with distance.

    fireflies = np.random.rand(n_fireflies, 4) #Creates 12 fireflies with 4 values each.
#Because 4 RF parameters are optimized.
    best_curve = []

    # Convert normalized solution to hyperparameters
    def scale(f): #converts values from 0 to 1 into real RF hyperparameters
        return [
            int(10 + f[0] * 290),   # n_estimators
            int(1 + f[1] * 9),                                                                                   # max_depth
            int(2 + f[2] * 8),      # min_samples_split
            int(1 + f[3] * 9)       # min_samples_leaf
        ]

    def distance(i, j):
        return np.linalg.norm(fireflies[i] - fireflies[j]) #euclidean distance between two fireflies in the solution space, 
     #which is used to determine their attractiveness and movement towards each other.

    for t in range(iterations):

        scores = []

        # Evaluate population
        for i in range(n_fireflies):
            params = scale(fireflies[i])
            scores.append(fitness(params, X_train, y_train, X_val, y_val)) #each firefly's accuracy is checked.

        best_curve.append(max(scores)) #stores the best scores. (used for convergence graph)

        # Firefly movement
        for i in range(n_fireflies):
            for j in range(n_fireflies):

                fi = scale(fireflies[i])
                fj = scale(fireflies[j])

                if fitness(fj, X_train, y_train, X_val, y_val) > \
                   fitness(fi, X_train, y_train, X_val, y_val):

                    r = distance(i, j)

                    beta = beta0 * np.exp(-gamma * r ** 2)

                    fireflies[i] += beta * (fireflies[j] - fireflies[i]) #move towards brighter firefly and add some randomness
                    fireflies[i] += alpha * (np.random.rand(4) - 0.5)

                    fireflies[i] = np.clip(fireflies[i], 0, 1)

    best = max(
        fireflies,
        key=lambda f: fitness(scale(f), X_train, y_train, X_val, y_val)
    ) #returns best hyperparameters

    return scale(best), best_curve


# ==========================================================
# 4. BASELINE MODEL
# ==========================================================
def baseline_model(X_train, y_train, X_test, y_test): #uses default random forest, no tuning.
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return accuracy_score(y_test, pred)


# ==========================================================
# 5. GRID SEARCH BASELINE
# ==========================================================
def grid_search_baseline(X_train, y_train, X_test, y_test): #3x3x2x2 = 36 combinations of hyperparameters, evaluates each combination using cross-validation 
    #and returns the best accuracy and corresponding hyperparameters. (slow but exhaustive search)

    param_grid = {
        "n_estimators": [50, 100, 150],
        "max_depth": [5, 10, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2]
    }

    grid = GridSearchCV(RandomForestClassifier(), param_grid, cv=3)
    grid.fit(X_train, y_train)

    pred = grid.best_estimator_.predict(X_test)

    return accuracy_score(y_test, pred), grid.best_params_


# ==========================================================
# 6. RUN SINGLE EXPERIMENT
# ==========================================================
def run_experiment(seed=0): #runs complete pipeline once, including data loading, baseline evaluation, grid search, and firefly optimization. 
    #It returns a dictionary with all results and metrics for analysis and comparison.

    np.random.seed(seed)

    X, y = load_data()

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.7,random_state=seed
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=seed
    )

    global fitness_cache
    fitness_cache = {}

    # --------------------------
    # Baseline
    # --------------------------
    t0 = time.time()
    base_acc = baseline_model(X_train, y_train, X_test, y_test)
    base_time = time.time() - t0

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
    n_estimators=best_params[0],
    max_depth=best_params[1],
    min_samples_split=best_params[2],
    min_samples_leaf=best_params[3],
    max_features=2,
    n_jobs=-1
)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    firefly_acc = accuracy_score(y_test, pred)
    firefly_time = time.time() - t2

    cm = confusion_matrix(y_test, pred) 
    #shows class-wise performance of the model, indicating how many samples from each class were correctly or incorrectly classified.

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
# 7. MULTI-RUN STATISTICS (IEEE REQUIRED)
# ==========================================================
def multi_run(n_runs=5): #runs the entire experiment multiple times with different random seeds to obtain average performance metrics
    #and variability for the baseline,grid search, and firefly optimization methods. (single time can be lucky/unlucky. so multiple runs give a better picture of overall 
    #performance and robustness of the algorithms.)

    results = [run_experiment(i) for i in range(n_runs)]

    def stats(key):
        vals = [r[key] for r in results]
        return np.mean(vals), np.std(vals) #reports average accuracy and stability (standard deviation) for each method across multiple runs.

    print("\n================ IEEE RESULTS ================")
    print(f"Baseline Accuracy  : {stats('baseline')}")
    print(f"GridSearch Accuracy: {stats('grid')}")
    print(f"Firefly Accuracy   : {stats('firefly')}")

    return results
 #firefly accuracy is (0.96, 0.02) means 96% average accuracy with a standard deviation of 2%.

# ==========================================================
# 8. PLOTS
# ==========================================================
def plot_curve(result):

    plt.figure()
    plt.plot(result["curve"])
    plt.title("Firefly Convergence Curve")
    plt.xlabel("Iteration")
    plt.ylabel("Best Fitness")
    plt.show()


def plot_comparison(result): #bar chart of baseline, grid search, and firefly accuracies for visual comparison of their performance on the test set.

    labels = ["Baseline", "GridSearch", "Firefly"]
    values = [result["baseline"], result["grid"], result["firefly"]]

    plt.figure()
    plt.bar(labels, values)
    plt.title("Model Comparison")
    plt.ylabel("Accuracy")
    plt.show()


# ==========================================================
# 9. MAIN EXECUTION
# ==========================================================
if __name__ == "__main__":   #program starts here.

    results = multi_run(5) #best firefly parameters, grid best parameters, confusuion matrix. 
    best = results[-1]

    print("\nBest Firefly Parameters:", best["best_params"])
    print("Grid Best Parameters:", best["grid_params"])
    print("Confusion Matrix:\n", best["cm"])
    print("Execution Times (Baseline, Grid, Firefly):", best["times"])

    plot_curve(best)
    plot_comparison(best)