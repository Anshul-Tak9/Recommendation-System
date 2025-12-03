from src.hybrid import recommend_hybrid

user_id = 1
product_id = 101

result = recommend_hybrid(user_id, product_id)

print("\n✅ HYBRID RECOMMENDATION RESULT\n")
print("User-User KNN:", result["user_knn"])
print("Item-Item KNN:", result["item_knn"])
print("SVD Score:", result["svd"])
print("Content Boost:", result["content_boost"])
print("\n✅ FINAL HYBRID SCORE:", result["final_score"])