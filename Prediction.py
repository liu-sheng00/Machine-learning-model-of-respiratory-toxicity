import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

if __name__ == '__main__':
    print("Starting data loading...")
    # Load training data
    train_data = pd.read_excel('respiratory_toxicity_dataset.xlsx')
    print("Training data loaded successfully.")

    # Extract features and labels
    features = train_data.iloc[:, 1:-1]  # Columns 2 to second-last are features
    labels = train_data.iloc[:, -1]      # Last column is label

    # Standardize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(features_scaled, labels, test_size=0.2, random_state=42)

    # Define models and hyperparameters
    model_params = {
        'RF': {
            'model': RandomForestClassifier(random_state=42),
            'params': {'n_estimators': [50, 100, 200]}
        },
        'GBoost': {
            'model': GradientBoostingClassifier(random_state=42),
            'params': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.5]}
        },
        'LR': {
            'model': LogisticRegression(max_iter=1000, random_state=42),
            'params': {'C': [0.1, 1, 10]}
        },
        'SVM': {
            'model': SVC(probability=True, random_state=42),
            'params': {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
        }
    }

    # Store trained models
    trained_models = {}

    # Train models
    for model_name, mp in model_params.items():
        print(f"Training model: {model_name}...")
        grid_search = GridSearchCV(mp['model'], mp['params'], cv=5, n_jobs=-1, scoring='accuracy')
        grid_search.fit(X_train, y_train)

        # Save best model
        best_model = grid_search.best_estimator_
        trained_models[model_name] = best_model

        # Output best parameters
        print(f"{model_name} best parameters: {grid_search.best_params_}")

        # Output AUC on test set
        y_proba = best_model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_proba)
        print(f"{model_name} test AUC: {auc:.4f}")

    print("Model training completed!")

    # Load prediction data
    print("Loading prediction data...")
    predict_data = pd.read_excel('pollutant_morgan_fingerprints.xlsx')
    print("Prediction data loaded successfully.")

    # Extract compound names and Morgan fingerprints
    compounds = predict_data.iloc[:, 0]          # First column: compound names
    fingerprints = predict_data.iloc[:, 1:]      # Remaining columns: 1024-bit Morgan fingerprints

    # Standardize fingerprints
    fingerprints_scaled = scaler.transform(fingerprints)

    # Initialize results list
    results = []

    # Predict with each model
    for model_name, model in trained_models.items():
        print(f"Predicting using model: {model_name}...")
        probabilities = model.predict_proba(fingerprints_scaled)[:, 1]  # Probability of positive class
        results.append(probabilities)

    # Build results DataFrame
    results_df = pd.DataFrame({
        "Compound": compounds,
        "RandomForest_Probability": results[0],
        "GradientBoosting_Probability": results[1],
        "LogisticRegression_Probability": results[2],
        "SVM_Probability": results[3],
    })

    # Save results to Excel
    results_df.to_excel("air_pollutant_prediction_probabilities.xlsx", index=False, engine='openpyxl')
    print("Prediction results saved to 'air_pollutant_prediction_probabilities.xlsx'")