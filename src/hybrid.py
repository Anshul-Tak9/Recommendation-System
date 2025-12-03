import joblib
import pandas as pd
from content_based import recommend_content

# Load models
svd = joblib.load("models/svd.pkl")
user_knn = joblib.load("models/knn_user.pkl")
item_knn = joblib.load("models/knn_item.pkl")

ratings = pd.read_csv("data/ratings.csv")

def get_knn_score(model, user_id, product_id):
    try:
        return model.predict(user_id, product_id).est
    except:
        return 0

def recommend_hybrid(user_id, product_id):
    user_knn_score = get_knn_score(user_knn, user_id, product_id)
    item_knn_score = get_knn_score(item_knn, user_id, product_id)
    svd_score = svd.predict(user_id, product_id).est
    content_boost = len(recommend_content(product_id))

    final_score = (
        0.3 * user_knn_score +
        0.3 * item_knn_score +
        0.3 * svd_score +
        0.1 * content_boost
    )

    return {
        "user_knn": user_knn_score,
        "item_knn": item_knn_score,
        "svd": svd_score,
        "content_boost": content_boost,
        "final_score": final_score
    }