import pandas as pd

def load_data():
    data = pd.read_csv("data\student_data.csv.csv")
    print("Dataset loaded successfully")
    print(data.head())
    return data