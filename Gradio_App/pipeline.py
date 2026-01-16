import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import numpy as np
import joblib
import os


def load_data(csv_path='vehicle_emissions.csv'):
    """
    Load the vehicle emissions dataset from CSV file.
    
    Args:
        csv_path (str): Path to the CSV file
        
    Returns:
        pd.DataFrame: Loaded dataset
    """
    if not os.path.isabs(csv_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        csv_path = os.path.join(script_dir, csv_path)
    
    data = pd.read_csv(csv_path)
    return data


def get_feature_columns():
    """
    Define and return numerical and categorical feature columns.
    
    Returns:
        tuple: (numerical_cols, categorical_cols)
    """
    numerical_cols = ['Model_Year', 'Engine_Size', 'Cylinders', 
                      'Fuel_Consumption_in_City(L/100 km)',
                      'Fuel_Consumption_in_City_Hwy(L/100 km)', 
                      'Fuel_Consumption_comb(L/100km)']
    categorical_cols = ['Make', 'Model', 'Vehicle_Class', 'Transmission', 'Smog_Level']
    
    return numerical_cols, categorical_cols


def create_pipeline(random_state=42):
    """
    Create the preprocessing and model pipeline.
    
    Args:
        random_state (int): Random state for reproducibility
        
    Returns:
        sklearn.pipeline.Pipeline: Complete pipeline with preprocessing and model
    """
    numerical_cols, categorical_cols = get_feature_columns()
    
    numerical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])
    
    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer([
        ('num', numerical_pipeline, numerical_cols), 
        ('cat', categorical_pipeline, categorical_cols) 
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', RandomForestRegressor(random_state=random_state))
    ])
    
    return pipeline


def train_pipeline(pipeline, X_train, y_train):
    """
    Train the pipeline on training data.
    
    Args:
        pipeline: sklearn Pipeline object
        X_train: Training features
        y_train: Training target
        
    Returns:
        sklearn.pipeline.Pipeline: Trained pipeline
    """
    pipeline.fit(X_train, y_train)
    return pipeline


def evaluate_model(pipeline, X_test, y_test):
    """
    Evaluate the trained model and return metrics.
    
    Args:
        pipeline: Trained sklearn Pipeline object
        X_test: Test features
        y_test: Test target
        
    Returns:
        dict: Dictionary containing evaluation metrics (r2, rmse, mae, mse)
    """
    y_pred = pipeline.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    metrics = {
        'r2': r2,
        'rmse': rmse,
        'mae': mae,
        'mse': mse,
        'y_pred': y_pred,
        'y_test': y_test
    }
    
    return metrics


def save_model(pipeline, model_path='vehicle_emissions_pipeline.joblib'):
    """
    Save the trained pipeline to disk.
    
    Args:
        pipeline: Trained sklearn Pipeline object
        model_path (str): Path where to save the model
    """
    if not os.path.isabs(model_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, model_path)
    
    joblib.dump(pipeline, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path='vehicle_emissions_pipeline.joblib'):
    """
    Load a trained pipeline from disk.
    
    Args:
        model_path (str): Path to the saved model
        
    Returns:
        sklearn.pipeline.Pipeline: Loaded pipeline
    """
    if not os.path.isabs(model_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, model_path)
    
    pipeline = joblib.load(model_path)
    return pipeline


def visualize_metrics(metrics, save_path=None):
    """
    Create visualization of model performance metrics.
    
    Args:
        metrics (dict): Dictionary containing evaluation metrics
        save_path (str, optional): Path to save the figure
    """
    metrics_names = ['R²', 'RMSE', 'MAE']
    values = [metrics['r2'], metrics['rmse'], metrics['mae']]
    
    plt.bar(metrics_names, values, color=['blue', 'orange', 'green'])
    plt.title('Model Performance Metrics')
    plt.ylabel('Value')
    for i, v in enumerate(values):
        plt.text(i, v + 0.02, f"{v:.2f}", ha='center')
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    plt.close()


def visualize_predictions(metrics, save_path=None):
    """
    Create scatter plot of actual vs predicted values.
    
    Args:
        metrics (dict): Dictionary containing y_test and y_pred
        save_path (str, optional): Path to save the figure
    """
    y_test = metrics['y_test']
    y_pred = metrics['y_pred']
    
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
             color='red', linestyle='--')
    plt.title('Actual vs Predicted CO₂ Emissions')
    plt.xlabel('Actual CO₂ Emissions')
    plt.ylabel('Predicted CO₂ Emissions')
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    plt.close()


def visualize_correlation(data, save_path=None):
    """
    Create correlation heatmap for numerical features.
    
    Args:
        data (pd.DataFrame): Dataset
        save_path (str, optional): Path to save the figure
    """
    numerical_cols, _ = get_feature_columns()
    corr_matrix = data[numerical_cols + ['CO2_Emissions']].corr()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Correlation Heatmap')
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    plt.close()


def main():
    """
    Main function to run the complete ML pipeline: load data, train model, evaluate, and save.
    """
    data = load_data()
    print("Data loaded successfully!")
    print(data.head())
    
    X = data.drop(['CO2_Emissions'], axis=1)
    y = data['CO2_Emissions']
    
    pipeline = create_pipeline()
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f'Training data shape: {X_train.shape}')
    print(f'Test data shape: {X_test.shape}')
    
    pipeline = train_pipeline(pipeline, X_train, y_train)
    print("Model trained successfully!")
    
    metrics = evaluate_model(pipeline, X_test, y_test)
    
    print("\nModel Performance Metrics:")
    print(f"R² Score: {metrics['r2']:.4f}")
    print(f"Root Mean Squared Error: {metrics['rmse']:.2f}")
    print(f"Mean Absolute Error: {metrics['mae']:.2f}")
    
    save_model(pipeline)
    
    visualize_metrics(metrics)
    visualize_predictions(metrics)
    visualize_correlation(data)
    
    return pipeline, metrics


if __name__ == "__main__":
    pipeline, metrics = main()
