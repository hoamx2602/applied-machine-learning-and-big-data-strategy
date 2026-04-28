# London Property Market: Price Prediction & Segmentation

This repository contains the coursework for the **Applied Machine Learning and Big Data Strategy** module. The project focuses on predicting real estate prices and conducting market segmentation for properties in London using a curated dataset of listings enriched with local amenities and crime data.

## Project Overview

The core objective of this project is to analyze the London housing market through both supervised and unsupervised machine learning techniques. It explores the relationships between physical property characteristics, geographical location, access to amenities, local crime rates, and property values.

### Key Components

1. **Exploratory Data Analysis (EDA)**
   - Descriptive statistics, distribution analysis, and outlier detection/removal (using IQR and domain-based capping).
   - Correlation analysis and geographical scatter mapping of London properties.

2. **Supervised Learning (Price Prediction)**
   - **Target Variable:** Log-transformed price (`log1p(price)`) to stabilize variance.
   - **Models Evaluated:** Baseline Ridge Regression and Random Forest.
   - **Optimization:** Hyperparameter tuning using `RandomizedSearchCV` to optimize the Random Forest model. 
   - **Classification Perspective:** ROC Curve and AUROC evaluation by converting the continuous target into binary segments (Premium vs. Affordable).

3. **Explainable AI (XAI)**
   - **Global Explanations:** SHAP (SHapley Additive exPlanations) for feature importance ranking and dependence plots.
   - **Model-Agnostic Explanations:** Permutation Feature Importance (PFI) to measure performance drops.
   - **Local Explanations:** LIME (Local Interpretable Model-agnostic Explanations) for individual listing predictions.

4. **Unsupervised Learning (Market Segmentation)**
   - Applying **K-Means Clustering** on standardized features to define distinct market profiles.
   - Evaluation using Elbow curves and Silhouette scores.
   - 2D visualization of the clusters using PCA (Principal Component Analysis).

## Dataset

The analysis uses `london_enriched_raw - london_enriched.csv`, which provides a snapshot of London property listings (originally from Zoopla), enriched with supplementary features including:
- **Physical Characteristics:** Bedrooms, bathrooms, living rooms, and square footage.
- **Location:** Latitude, longitude, distance to the city center, and macro-zones.
- **Crime Data:** Local crime counts and sub-categories (e.g., violent crime, burglary).
- **Amenities (POIs):** Proximity to transit stations, schools, hospitals, supermarkets, parks, and gyms.

*Note: This data represents a specific snapshot of London listings and is not representative of the broader UK real estate market.*

## Setup & Execution

### Prerequisites

Ensure you have Python installed along with the required packages. You can install the dependencies via pip:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn shap lime scipy
```

### Running the Analysis

The complete analysis pipeline, including modeling and visualizations, is contained within the Jupyter Notebook:
- `cw2_london_ml_analysis.ipynb`

Executing this notebook will automatically generate and save all relevant charts to the `/figures` directory.
