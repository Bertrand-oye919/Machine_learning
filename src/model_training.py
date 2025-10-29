import joblib
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from data_preprocessing import load_data, preprocess_data
from utils import evaluate_model, inverse_log_transform


def train_and_model():
    # load and preprocess data
    data_path = 'C:\\Users\\MASTER\\Desktop\\Machine_learning\\data\\nigeria_houses_data.csv'  # Update with your data path
    df = load_data(data_path)
    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)

    # Save the preprocessor
    os.makedirs('./models', exist_ok=True)
    joblib.dump(preprocessor, './models/preprocessor.pkl')
    print("Preprocessor saved.")

    # Initialize models
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(),
        'XGBoost': XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42, objective='reg:squarederror')
    }

    results = {}
    best_model = None
    best_rmse = float('inf')
    best_model_name = ""

    for model_name, model in models.items():
        # Train the model
        model.fit(X_train, y_train)

        # Make predictions
        y_pred_log = model.predict(X_test)
        y_pred = inverse_log_transform(y_pred_log)
        y_test_original = inverse_log_transform(y_test)

        # Evaluate the model
        metrics = evaluate_model(y_test_original, y_pred)
        results[model_name] = metrics

        print(f"{model_name} Evaluation Metrics: {metrics}")

        # Save the best model based on RMSE
        if metrics['RMSE'] < best_rmse:
            best_rmse = metrics['RMSE']
            best_model = model
            best_model_name = model_name

        # print model metrics
        print(f"{model_name} - MAE: {metrics['MAE']}, MSE: {metrics['MSE']}, RMSE: {metrics['RMSE']}, R2: {metrics['R2']}")


    # Save the best model
    if best_model:
        joblib.dump(best_model, f'./models/best_model_{best_model_name.replace(" ", "_").lower()}.pkl')
        print(f"Best model ({best_model_name}) saved with RMSE: {best_rmse}")

if __name__ == "__main__":
    train_and_model()