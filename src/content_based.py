import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

products = pd.read_csv("data/products.csv")
products["text"] = products["category"] + " " + products["tags"]

vectorizer = TfidfVectorizer()
tfidf = vectorizer.fit_transform(products["text"])
similarity = cosine_similarity(tfidf)

def recommend_content(product_id, top_n=3):
    idx = products[products["product_id"] == product_id].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    recommendations = []
    for i in scores[1:top_n+1]:
        recommendations.append(products.iloc[i[0]]["product_id"])

    return recommendations