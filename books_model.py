import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load data
Boo = pd.read_csv('/Users/hayaalbuhaisi/Desktop/AIP/Recom Sys/Books_Data_Clean.csv')
Boo = Boo[['Book Name', 'genre']].dropna()

# Vectorize genres
vectorizer = TfidfVectorizer(stop_words='english')
genre_matrix = vectorizer.fit_transform(Boo['genre'])

# Compute similarity
cosine_sim = cosine_similarity(genre_matrix, genre_matrix)

# Recommendation function
def get_book_recommendations(book_name, cosine_sim=cosine_sim):
    indices = pd.Series(Boo.index, index=Boo['Book Name']).drop_duplicates()
    idx = indices.get(book_name)

    if idx is None:
        return pd.DataFrame({'Book Name': [], 'Similarity': []})

    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:11]
    book_indices = [i[0] for i in sim_scores]

    return Boo.iloc[book_indices][['Book Name']].assign(Similarity=[round(i[1], 2) for i in sim_scores])