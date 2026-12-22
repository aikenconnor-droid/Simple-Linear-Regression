import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
#Question: Which vehicle characteristics have the greatest influence on automobile fuel efficiency?
#Hypothesis: Vehicle characteristics, including weight, horsepower, displacement, number of cylinders, acceleration, model year, and origin, significantly influence a vehicle's fuel efficiency (MPG).

# Import the dataset
car_data = pd.read_csv("automobile.csv")
#Manually fixed horse power data for "ford Pinto", "ford maverick", "renault lecar deluxe", "ford mustand cobra", "renault 18i". This was the only data missing.
#Data can be found online reliably about advertized horsepower for all cars
# Encode categorical variables
car_data = pd.get_dummies(car_data, columns=["origin"], drop_first=True, dtype=int)
#Encodes "origin" to be 0 first column for USA and 1 first column for Japan. Both colomns showing 0 mean europe.

def data_statistics():
        print("\n-----STATS-----")
        print(car_data.describe())

#MPG distribution plot
def mpg_plot():
    plt.figure(figsize=(8, 5))
    sns.histplot(data=car_data, x="mpg", bins=20, kde=True)
    plt.title("Distribution of Vehicle Fuel Efficiency")
    plt.xlabel("Miles Per Gallon (MPG)")
    plt.ylabel("Number of Vehicles")
    plt.show()

def weight_vs_mpg():
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=car_data, x="weight", y="mpg")
    plt.title("Vehicle Weight vs. Fuel Efficiency")
    plt.xlabel("Vehicle Weight (lbs)")
    plt.ylabel("Miles Per Gallon (MPG)")
    plt.show()

def horsepower_vs_mpg():
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=car_data, x="horsepower", y="mpg")
    plt.title("Horsepower vs. Fuel Efficiency")
    plt.xlabel("Horsepower")
    plt.ylabel("Miles Per Gallon (MPG)")
    plt.show()

def prepare_data():
    X = car_data.drop(columns=["mpg", "name"])
    y = car_data["mpg"]
    return X, y

def split_data(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return X_train, X_test, y_train, y_test

def train_model(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)

    return model

def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    print("\n-----MODEL EVALUATION-----")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²: {r2:.3f}")
    return predictions

def show_coefficients(model, X):
    coefficients = pd.DataFrame({
        "Feature": X.columns,
        "Coefficient": model.coef_
    })

    # Add the reference category
    coefficients.loc[len(coefficients)] = ["origin_europe", 0.0]
    coefficients["Absolute Value"] = coefficients["Coefficient"].abs()
    print("\n-----MODEL COEFFICIENTS-----")
    print(coefficients.to_string(index=False))

def feature_importance(model, X_test, y_test):
    importance = permutation_importance(
        model, X_test, y_test,
        n_repeats=10,
        random_state=42
    )
#Uses permutation importance instead of feature importance since this is linear regression, not decision tree
    importance = pd.Series(
        importance.importances_mean,
        index=X_test.columns
    )
    importance = importance.sort_values()
    plt.figure(figsize=(8, 5))
    importance.plot(kind="barh")
    plt.xlabel("Feature Importance")
    plt.ylabel("Feature")
    plt.title("Linear Regression Feature Importance")
    plt.tight_layout()
    plt.show()


def scenario_analysis(model, X):
    scenarios = pd.DataFrame([
        {
            "Scenario": " 78' Lightweight Vehicle",
            "cylinders": 4,
            "displacement": 120,
            "horsepower": 85,
            "weight": 2000,
            "acceleration": 16,
            "model_year": 78,
            "origin_japan": 0,
            "origin_usa": 0
        },
        {
            "Scenario": "77' Heavy Vehicle",
            "cylinders": 8,
            "displacement": 350,
            "horsepower": 180,
            "weight": 4000,
            "acceleration": 12,
            "model_year": 77,
            "origin_japan": 0,
            "origin_usa": 1
        },
        {
            "Scenario": "79' Medium Vehicle",
            "cylinders": 6,
            "displacement": 150,
            "horsepower": 115,
            "weight": 2600,
            "acceleration": 14,
            "model_year": 79,
            "origin_japan": 1,
            "origin_usa": 0
        }
    ])
    predictions = model.predict(scenarios.drop(columns=["Scenario"]))
    scenarios["Predicted MPG"] = predictions
    print("\n-----SCENARIO ANALYSIS-----")
    print(scenarios[["Scenario", "Predicted MPG"]].to_string(index=False))



def main():
    data_statistics()
    mpg_plot()
    weight_vs_mpg()
    horsepower_vs_mpg()
    prepare_data()
    X, y = prepare_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = train_model(X_train, y_train)
    predictions = evaluate_model(model, X_test, y_test)
    show_coefficients(model, X)
    feature_importance(model, X_test, y_test)
    scenario_analysis(model, X)

main()