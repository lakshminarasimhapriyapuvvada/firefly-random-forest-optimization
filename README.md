# firefly-random-forest-optimization
Firefly Algorithm-based hyperparameter optimization of Random Forest using the UCI Wine Dataset.

# Firefly Algorithm for Random Forest Optimization

## Overview

This project uses the Firefly Algorithm to optimize Random Forest
hyperparameters for multiclass classification using the UCI Wine Dataset.

## Dataset

- 178 samples
- 13 features
- 3 classes

## Methodology

1. Load Wine Dataset
2. Split data into training, validation and testing sets
3. Initialize Firefly population
4. Evaluate Random Forest fitness
5. Move fireflies toward brighter solutions
6. Select optimal hyperparameters
7. Train optimized Random Forest
8. Compare with Baseline Random Forest and Grid Search

## Hyperparameters Optimized

- n_estimators
- max_depth
- min_samples_split
- min_samples_leaf

## Algorithms Compared

- Default Random Forest
- Grid Search
- Firefly-optimized Random Forest

## Evaluation

- Accuracy
- Confusion Matrix
- Convergence Curve
- Execution Time
- Mean and Standard Deviation

## Results

[Put your actual results here]

## Flowchart

![Project Flowchart](images/flowchart.png)

## Convergence Curve

![Convergence Curve](images/convergence_curve.png)

## Model Comparison

![Model Comparison](images/model_comparison.png)

## Installation

```bash
pip install -r requirements.txt
