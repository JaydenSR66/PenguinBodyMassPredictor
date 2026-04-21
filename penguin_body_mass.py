# CMP310 Fundamentals Of Machine learning
# Jayden Robertson 2407659
# Marker Note: Comments throughout the code highlight key talking points for the in person demo.
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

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

# -- Data Cleaning --
# Drop columns with only one unique value, provides no data.
cleaned_data = data.drop(columns=['Region', 'Stage']) # Region is always "Anvers" and stage is always "Adult, 1 Egg Stage"
cleaned_data = cleaned_data.drop(columns=['studyName', 'Individual ID', 'Date Egg', 'Comments']) # ID and date columns are not useful for prediction

print("Columns after cleaning:\n", cleaned_data.columns, "\n",cleaned_data.shape)

# -- EDA, Finding patterns --

sns.pairplot(cleaned_data) # Creating a PairPlot to visualise every feature against all other features to identify relationships.
plt.show()