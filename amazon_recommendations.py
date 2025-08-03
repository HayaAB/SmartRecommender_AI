import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split

# Load and prepare data
zon = pd.read_csv('/Users/hayaalbuhaisi/Desktop/AIP/Recom Sys/AmzReviews.csv')
amazon_data = zon[['UserId', 'ProductId', 'Score']]
reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(amazon_data, reader)
trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

# Train model
model = SVD()
model.fit(trainset)

# Main function to call from app.py
def get_amazon_recommendations(user_id):
    all_products = zon['ProductId'].unique()
    user_products = zon[zon['UserId'] == user_id]['ProductId'].tolist()
    unrated = [p for p in all_products if p not in user_products]

    predicted_scores = [(p, model.predict(user_id, p).est) for p in unrated]
    top_recommendations = sorted(predicted_scores, key=lambda x: x[1], reverse=True)[:10]

    return top_recommendations