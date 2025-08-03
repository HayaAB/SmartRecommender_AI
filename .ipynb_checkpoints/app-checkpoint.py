import streamlit as st
import pandas as pd

# دالة التوصية للأفلام
def get_movie_recommendations(user_id):
    # هنا تكتب منطق التوصية الخاص بك للأفلام حسب User ID
    recommendations = {
        "Movie": ["Shawshank Redemption", "Inception", "The Matrix"],
        "Predicted Rating": [4.9, 4.8, 4.7]
    }
    df = pd.DataFrame(recommendations)
    return df

# دالة التوصية بالكتب
def get_book_recommendations(genre):
    # هنا تكتب منطق التوصية الخاص بالكتب حسب النوع
    books = {
        "Book Name": ["The Great Gatsby", "1984", "To Kill a Mockingbird"],
        "Genre": ["Fiction", "Dystopian", "Classic"],
        "Predicted Rating": [4.7, 4.9, 4.8]
    }
    df = pd.DataFrame(books)
    
    # فلترة البيانات حسب النوع المدخل من المستخدم
    df_filtered = df[df['Genre'].str.contains(genre, case=False, na=False)]
    return df_filtered

# دالة التوصية لأمازون
def get_amazon_recommendations(product_category):
    # هنا تكتب منطق التوصية الخاص بأمازون حسب الفئة
    amazon_recommendations = {
        "Product Name": ["Wireless Mouse", "Bluetooth Speaker", "Smartphone"],
        "Category": ["Electronics", "Audio", "Electronics"],
        "Predicted Rating": [4.5, 4.8, 4.7]
    }
    df = pd.DataFrame(amazon_recommendations)
    
    # فلترة البيانات حسب الفئة المدخلة من المستخدم
    df_filtered = df[df['Category'].str.contains(product_category, case=False, na=False)]
    return df_filtered

# واجهة Streamlit
st.title("🎬 Smart Recommender System")

# اختيار نوع التوصية
rec_type = st.radio("Choose recommendation type:", ("Movies", "Books", "Amazon"))

# توصية الأفلام
if rec_type == "Movies":
    user_id = st.text_input("Enter User ID")

    if st.button("Get Recommendations"):
        if user_id:
            df = get_movie_recommendations(int(user_id))
            
            if not df.empty:
                st.subheader(f"🎬 Top Movie Recommendations for User {user_id}")
                st.table(df)
            else:
                st.warning(f"No recommendations found for User ID: {user_id}")
        else:
            st.warning("Please enter a User ID.")

# توصية الكتب
elif rec_type == "Books":
    genre = st.text_input("Enter book genre (e.g. Fiction, Romance, Mystery)")

    if st.button("Get Recommendations"):
        if genre:
            df = get_book_recommendations(genre)
            
            if not df.empty:
                st.subheader(f"📚 Top Books in Genre: {genre}")
                st.table(df)
            else:
                st.warning(f"No books found for genre: {genre}")
        else:
            st.warning("Please enter a genre.")

# توصية أمازون
elif rec_type == "Amazon":
    product_category = st.text_input("Enter product category (e.g. Electronics, Audio)")

    if st.button("Get Recommendations"):
        if product_category:
            df = get_amazon_recommendations(product_category)
            
            if not df.empty:
                st.subheader(f"🛍️ Top Products in Category: {product_category}")
                st.table(df)
            else:
                st.warning(f"No products found for category: {product_category}")
        else:
            st.warning("Please enter a product category.")