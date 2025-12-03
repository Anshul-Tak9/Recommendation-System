import pandas as pd
import joblib
from surprise import Dataset, Reader, SVD

df = pd.read_csv("data/ratings.csv")

reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(df[['user_id', 'product_id', 'rating']], reader)
trainset = data.build_full_trainset()

svd = SVD(n_factors=50)
svd.fit(trainset)

joblib.dump(svd, "models/svd.pkl")

print(" SVD Model Trained Successfully")