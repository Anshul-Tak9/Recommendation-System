import pandas as pd
import joblib
from surprise import Dataset, Reader, KNNBasic

df = pd.read_csv("data/ratings.csv")

reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(df[['user_id', 'product_id', 'rating']], reader)
trainset = data.build_full_trainset()

#  USER-USER KNN
user_sim = {"name": "cosine", "user_based": True}
user_knn = KNNBasic(sim_options=user_sim)
user_knn.fit(trainset)
joblib.dump(user_knn, "models/knn_user.pkl")

#  ITEM-ITEM KNN
item_sim = {"name": "cosine", "user_based": False}
item_knn = KNNBasic(sim_options=item_sim)
item_knn.fit(trainset)
joblib.dump(item_knn, "models/knn_item.pkl")

print(" KNN Models Trained Successfully")