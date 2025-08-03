import pandas as pd

def get_movie_recommendations(user_id):
    from surprise import Dataset, Reader, SVD
    import pandas as pd

    # بيانات الأفلام وتقييمات المستخدمين
    Mov = pd.read_csv('/Users/hayaalbuhaisi/Desktop/AIP/Recom Sys/MovieRec.csv')  # ← عدّل هذا حسب اسم ملفك
    movie_titles = pd.read_csv('/Users/hayaalbuhaisi/Desktop/AIP/Recom Sys/Movie_Id_Titles.csv.xls')  # ← عدّل هذا حسب اسم ملفك

    # بناء النموذج
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(Mov[['user_id', 'item_id', 'rating']], reader)
    trainset = data.build_full_trainset()
    model = SVD()
    model.fit(trainset)

    # توصية أفلام جديدة للمستخدم
    all_movie_ids = Mov['item_id'].unique()
    user_movies = Mov[Mov['user_id'] == user_id]['item_id'].tolist()
    unwatched = [movie for movie in all_movie_ids if movie not in user_movies]
    predicted_ratings = [(movie, model.predict(user_id, movie).est) for movie in unwatched]
    top_recommendations = sorted(predicted_ratings, key=lambda x: x[1], reverse=True)[:10]

    # تجميع التوصيات مع العناوين
    recommendation_df = pd.DataFrame(top_recommendations, columns=['item_id', 'predicted_rating'])
    merged = recommendation_df.merge(movie_titles, on='item_id')
    return merged[['title', 'predicted_rating']]