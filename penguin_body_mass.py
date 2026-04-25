# CMP310 Fundamentals Of Machine learning
# Jayden Robertson 2407659
# Marker Note: Comments throughout the code highlight key talking points for the in person demo.
from audioop import minmax

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import root_mean_squared_error, r2_score, mean_absolute_error

print("CMP310 - Penguin Body Mass Predictor (Regression)")

# -- Load the data from the CSV --
try:
    data = pd.read_csv("modified_penguins.csv")
    print("Dataset loaded") # If dataset successfully loads display success message.
except Exception as e:
    print("Dataset failed to load", e) # If dataset fails to load, handle errors and display failure message.
    exit()

# -- Initial EDA --
pd.set_option('display.max_columns', None)

# Display the dataset rows
print ("\nFirst 5 dataset rows:")
print(data.head())

# Display the data types to identify numerical and categorical features
print("\nDataset types:")
print(data.dtypes)

# Display any missing values per column - Helps identify what data needs cleaning
print("\nMissing values per column:")
print(data.isnull().sum())

# Missing values bar chart
try:
    missing_before = data.isnull().sum() # Calculates the number of missing values per column in the dataset
    missing_before = missing_before[missing_before > 0] # Before adding this line of code I was getting irrelevant information from rows that did not contain any missing data this now filters to only columns that have missing values
    missing_before.plot(kind='bar', color='blue', edgecolor='white')
    plt.title("Missing Values Before Cleaning")
    plt.ylabel("Count")
    plt.xticks(rotation=30, ha='right') # Added styling as text was being cut off in the diagram
    plt.tight_layout()
    plt.savefig("diagrams/missing_values_before.png", dpi=150)
    plt.show() # Displays the chart
    print("\nSuccessfully generated missing values after cleaning chart")
except Exception as e:
    print("Failed to generate missing values after cleaning chart", e)

# Check island distributions - finding out how many distinct values are in each column of the dataset.
print("\nIsland distribution:")
print(data['Island'].value_counts(dropna=False))

# Check sex distributions
print("\n Sex distribution:")
print(data['Sex'].value_counts(dropna=False))

# CHeck clutch completion distributions
print("\nClutch completion distribution:")
print(data['Clutch Completion'].value_counts(dropna=False))

# Check for useless columns - Checks how often each value appears in an exact column.
print("\nUnique values per column:")
print(data.nunique())

# Get the body mass stats
print(data['Body Mass (g)'].describe())

# -- Data Cleaning --
# Drop columns with only one unique value, provides no data.
cleaned_data = data.drop(columns=['Region', 'Stage']) # Region is always "Anvers" and stage is always "Adult, 1 Egg Stage"
cleaned_data = cleaned_data.drop(columns=['studyName', 'Individual ID', 'Date Egg', 'Comments']) # ID and date columns are not useful for prediction

print("Columns after cleaning:\n", cleaned_data.columns, "\n",cleaned_data.shape)

# -- EDA, Finding patterns --

# Tried using PairPlot first but was extremely messy to read with this many columns
# sns.pairplot(cleaned_data) # Creating a PairPlot to visualise every feature against all other features to identify relationships.
# plt.show()

# Missing values bar chart after cleaning data
try:
    missing_after = cleaned_data.isnull().sum() # Calculates the number of missing values per column in the dataset
    missing_after = missing_after[missing_after > 0] # Filters to only columns that have missing values
    missing_after.plot(kind='bar', color='blue', edgecolor='white')
    plt.title("Missing Values After Cleaning")
    plt.ylabel("Count")
    plt.xticks(rotation=30, ha='right') # Added styling as text was being cut off in the diagram
    plt.tight_layout()
    plt.savefig("diagrams/missing_values_after.png", dpi=150)
    plt.show() # Displays the chart
    print("\nSuccessfully generated missing values after cleaning chart")
except Exception as e:
    print("Failed to generate missing values after cleaning chart", e)

# Correlation heatmap, helps identify numerical features relationships
try:
    sns.heatmap(cleaned_data.corr(numeric_only=True),
                annot=True, # Display correlation values in each square
                fmt='.2f', # Values to two decimal places
                cmap='coolwarm',
                square=True
                )
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("diagrams/corr_heatmap.png", dpi=150)
    plt.show() # Display the heatmap
    print("\nSuccessfully generated correlation heatmap")
except Exception as e:
    print("Failed to generate correlation heatmap", e)

# Scatter Plot, After identifying that culmen length has the strongest relationship with body pass
try:
    plt.scatter(cleaned_data['Culmen Length (mm)'], cleaned_data['Body Mass (g)'])
    plt.title("Scatter Plot Culmen Length vs Body Mass")
    plt.xlabel("Culmen Length (mm)")
    plt.ylabel("Body Mass (g)")
    plt.grid(True)
    plt.savefig("diagrams/scatter_plot.png", dpi=150)
    plt.show() # Display the scatter plot
except Exception as e:
    print("Failed to generate scatter plot", e)

# -- Pre Processing --
try:
    Target = "Body Mass (g)" # Target column to predict
    X = cleaned_data.drop(columns=[Target]) # All the columns except body mass
    Y = cleaned_data[Target] # Body mass

    # Missing cells for number columns are filled in with the average
    num_cols = X.select_dtypes(include='number').columns
    X[num_cols] = X[num_cols].fillna(X[num_cols].mean())

    # Missing cells for word columns are filled in with the most common average
    for col in ['Island', 'Clutch Completion', 'Sex']:
        X[col] = X[col].fillna(X[col].mode()[0])

    # . appears as a value in the sex column, replace it wath the most common value
    X['Sex'] = X['Sex'].replace('.', X['Sex'].mode()[0])

    # Converting words to a number
    le = LabelEncoder()
    for col in ['Island', 'Clutch Completion', 'Sex']:
        X[col] = le.fit_transform(X[col])

    # Scaling all features to 0 - 1 range using Mix-Max scaling
    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    print("\n Pre-processing complete")
except Exception as e:
    print("Failed to preprocess data", e)

# -- Holdout Samples --
try:
    np.random.seed(42) # Set seed
    holdout_idx = np.random.choice(X_scaled.index, size=3, replace=False) # Randomly select 3 unique samples from the dataset

    x_holdout = X_scaled.loc[holdout_idx] # The 3 sample inputs
    y_holdout = Y.loc[holdout_idx] # The 3 actual body mass values

    # Remove the holdout samples from the main dataset
    X_main = X_scaled.drop(index=holdout_idx)
    Y_main = Y.drop(holdout_idx)

    print("\n Holdout samples: ", len(holdout_idx))
except Exception as e:
    print("Failed create holdout samples", e)

# -- Train/Test Split --
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X_main, Y_main, test_size=0.2, random_state=42)

print("Train: ", len(X_train), " Test: ", len(X_test)) # Display the number of samples in each set

# -- Model Random Forest + GridSearchCV --
try:
    rf_params = {
                'n_estimators': [100, 200, 350, 500], # Number of trees to build, more trees provides better accuracy
                'max_depth': [None, 10, 20, 30], # Controls the tree depth, limits overfitting
                }

    rf_grid = GridSearchCV(
        estimator = RandomForestRegressor(random_state=42),
        param_grid = rf_params,
        cv = 5, # Splitting training data into 5 parts, train on 4 test on 1 and rotate 5 times
        scoring = 'neg_mean_squared_error', # Pick the best model by lowest root mean squared error
        refit = True, # Retrain the best model on the full training data
        verbose = 1, # Print the progress
        n_jobs = -1 # Use all CPU cores
    )

    # Train model and find the best hyperparameters
    rf_grid.fit(X_train, y_train)

    print("\nBest Parameters:", rf_grid.best_params_) # Display the best parameter found

    best_rf = rf_grid.best_estimator_ # Get the best performing model found by GridSearchCV
    y_pred_rf = best_rf.predict(X_test) # Generate predictions on unseen test data

    # Models performance on the test data
    rsme_rf = root_mean_squared_error(y_test, y_pred_rf) # Average prediction error
    mae_rf = mean_absolute_error(y_test, y_pred_rf) # Average difference between actual and predicated values
    r2_rf = r2_score(y_test, y_pred_rf) # How much variance the model explains

    # Display the evaluation results.
    print(f"Random Forest - RMSE: {rsme_rf}, MAE: {mae_rf}, R2: {r2_rf}")
except Exception as e:
    print("Failed to create model", e)
rf_params = {
            'n_estimators': [100, 200, 350, 500], # Number of trees to build, more trees provides better accuracy
            'max_depth': [None, 10, 20, 30], # Controls the tree depth, limits overfitting
            }

rf_grid = GridSearchCV(
    estimator = RandomForestRegressor(random_state=42),
    param_grid = rf_params,
    cv = 5, # Splitting training data into 5 parts, train on 4 test on 1 and rotate 5 times
    scoring = 'neg_mean_squared_error', # Pick the best model by lowest root mean squared error
    refit = True, # Retrain the best model on the full training data
    verbose = 1, # Print the progress
    n_jobs = -1 # Use all CPU cores
)

# Train model and find the best hyperparameters
rf_grid.fit(X_train, y_train)

print("\nBest Parameters:", rf_grid.best_params_) # Display the best parameter found

best_rf = rf_grid.best_estimator_ # Get the best performing model found by GridSearchCV
y_pred_rf = best_rf.predict(X_test) # Generate predictions on unseen test data

# Models performance on the test data
rsme_rf = root_mean_squared_error(y_test, y_pred_rf) # Average prediction error
mae_rf = mean_absolute_error(y_test, y_pred_rf) # Average difference between actual and predicated values
r2_rf = r2_score(y_test, y_pred_rf) # How much variance the model explains

# Display the evaluation results.
print(f"Random Forest - RMSE: {rsme_rf}, MAE: {mae_rf}, R2: {r2_rf}")

# -- Result Plots --

# Actual Vs Predicated Scatter Plot
try:
    plt.scatter(y_test, y_pred_rf)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r', label='Perfect Prediction')
    plt.title("Actual Vs Predicated Body Mass")
    plt.xlabel("Actual Body Mass (g)")
    plt.ylabel("Predicted Body Mass (g)")
    plt.legend()
    plt.tight_layout()
    plt.grid(True)
    plt.savefig("diagrams/predicted_vs_actual.png", dpi=150)
    plt.show() # Display the scatter plot

    print("Successfully generated scatter plot")
except Exception as e:
    print("Failed to plot predicted vs actual", e)

# Residual Plot
try:
    residuals = y_test - y_pred_rf # Calculate the residuals
    plt.scatter(y_pred_rf, residuals)
    plt.axhline(0, color='r', label='Zero Error')
    plt.title("Residual Plot")
    plt.xlabel("Predicted Body Mass (g)")
    plt.ylabel("Residuals (g)")
    plt.tight_layout()
    plt.legend()
    plt.grid(True)
    plt.savefig("diagrams/residuals.png", dpi=150)
    plt.show() # Display the residual plot

    print("Successfully generated residuals plot")
except Exception as e:
    print("Failed to plot residuals", e)

# ADDING THESE CHARTS TO HELP WITH THE REPORT
# Feature Importance
importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': best_rf.feature_importances_,
    }).sort_values(by='Importance', ascending=False)

sns.barplot(data=importance_df, x='Importance', y='Feature', color='blue')
plt.title("Feature Importance")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("diagrams/feature_importance.png", dpi=150)
plt.show() # Display the importance chart

# Prediction Error Distribution
residuals = y_test - y_pred_rf
plt.hist(residuals, bins=20, color='blue', edgecolor='white')
plt.axvline(0, color='r')
plt.title("Prediction Error Distribution")
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("diagrams/prediction_error.png", dpi=150)
plt.show() # Display the prediction error distribution

# -- Demo --
y_holdout_pred = best_rf.predict(x_holdout) # Samples saved before training the model has never seen them

for i in range(len(y_holdout)):
    actual = y_holdout.iloc[i]
    predicted = y_holdout_pred[i]
    error = abs(actual - predicted) / actual * 100
    print(f"Actual: {actual}, Predicted: {predicted}, Error: {error}%") # Print the actual results with the predicated and error percentage

# Actual: 4493, Predicted: 4465, Error: 0.6%
# Actual: 4508, Predicted: 4411, Error: 2.1%
# Actual: 5587, Predicted: 5663, Error: 1.3%
