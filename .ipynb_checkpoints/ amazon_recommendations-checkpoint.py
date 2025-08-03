elif rec_type == "Amazon":
    user_id = st.text_input("Enter Amazon User ID")

    if st.button("Get Amazon Recommendations"):
        from surprise import Dataset, Reader, SVD
        import pandas as pd

        # قراءة البيانات من المسار الصحيح
        zon = pd.read_csv('/Users/hayaalbuhaisi/Desktop/AIP/Recom Sys/AmzReviews.csv')

        # تجهيز البيانات
        amazon_data = zon[['UserId', 'ProductId', 'Score']]
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(amazon_data, reader)

        # بناء وتدريب النموذج
        trainset = data.build_full_trainset()
        model = SVD()
        model.fit(trainset)

        # اختيار المنتجات التي لم يقيّمها المستخدم
        all_products = zon['ProductId'].unique()
        user_products = zon[zon['UserId'] == user_id]['ProductId'].tolist()
        unrated = [p for p in all_products if p not in user_products]

        # التنبؤ بالتقييمات
        predicted_scores = [(p, model.predict(user_id, p).est) for p in unrated]
        top_recommendations = sorted(predicted_scores, key=lambda x: x[1], reverse=True)[:10]

        # عرض النتائج
        df = pd.DataFrame(top_recommendations, columns=["Product ID", "Predicted Score"])
        st.success(f"Showing top Amazon recommendations for User ID: {user_id}")
        st.table(df)