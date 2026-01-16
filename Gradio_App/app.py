import gradio as gr
import pandas as pd
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Import ML pipeline functions
from pipeline import (
    load_data, 
    create_pipeline, 
    train_pipeline, 
    save_model, 
    load_model,
)

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Define paths relative to script directory
CSV_PATH = os.path.join(SCRIPT_DIR, 'vehicle_emissions.csv')
MODEL_PATH = os.path.join(SCRIPT_DIR, 'vehicle_emissions_pipeline.joblib')


def train_model():
    """Train the model using pipeline functions"""
    print("Training new model...")
    data = load_data(CSV_PATH)
    
    X = data.drop(['CO2_Emissions'], axis=1)
    y = data['CO2_Emissions']
    
    pipeline = create_pipeline(random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline = train_pipeline(pipeline, X_train, y_train)
    
    save_model(pipeline, MODEL_PATH)
    print(f"Model trained and saved to {MODEL_PATH}")
    
    return pipeline, X_test, y_test


def load_or_train_model():
    """Load the model if it exists, otherwise train it"""
    if os.path.exists(MODEL_PATH):
        print(f"Loading model from {MODEL_PATH}")
        model = load_model(MODEL_PATH)
        data = load_data(CSV_PATH)
        X = data.drop(['CO2_Emissions'], axis=1)
        y = data['CO2_Emissions']
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        return model, X_test, y_test
    else:
        return train_model()


model, X_test, y_test = load_or_train_model()

data = load_data(CSV_PATH)

makes = sorted(data['Make'].unique().tolist())
models = sorted(data['Model'].unique().tolist())
vehicle_classes = sorted(data['Vehicle_Class'].unique().tolist())
transmissions = sorted(data['Transmission'].unique().tolist())
smog_levels = sorted(data['Smog_Level'].unique().tolist())

engine_size_min = float(data['Engine_Size'].min())
engine_size_max = float(data['Engine_Size'].max())
cylinders_min = int(data['Cylinders'].min())
cylinders_max = int(data['Cylinders'].max())
fuel_city_min = float(data['Fuel_Consumption_in_City(L/100 km)'].min())
fuel_city_max = float(data['Fuel_Consumption_in_City(L/100 km)'].max())
fuel_hwy_min = float(data['Fuel_Consumption_in_City_Hwy(L/100 km)'].min())
fuel_hwy_max = float(data['Fuel_Consumption_in_City_Hwy(L/100 km)'].max())
fuel_comb_min = float(data['Fuel_Consumption_comb(L/100km)'].min())
fuel_comb_max = float(data['Fuel_Consumption_comb(L/100km)'].max())
model_year_min = int(data['Model_Year'].min())
model_year_max = int(data['Model_Year'].max())


# Code w/ Gradio Under This...