import pandas as pd

def load_ratings():
    return pd.read_csv("data/ratings.csv")

def load_products():
    return pd.read_csv("data/products.csv")