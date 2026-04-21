# CMP310 Fundamentals Of Machine learning
# Jayden Robertson 2407659
import pandas as pd

print("CMP310 - Penguin Body Mass Predictor (Regression)")

# -- Load the data from the CSV --
try:
    data = pd.read_csv("modified_penguins.csv")
    print("Dataset loaded") # If dataset successfully loads display success message.

except Exception as e:
    print("Dataset failed to load", e) # If dataset fails to load, handle errors and display failure message.
    exit()



