# 🎯 Smart Recommender System

A smart personalized recommendation system that suggests Movies, Books, and Amazon Products based on user input.  
The system uses different recommendation strategies for each type:

- 🎬 **Movies**: Collaborative filtering based on user ID
- 📚 **Books**: Content-based filtering using genre similarity
- 🛒 **Amazon Products**: Collaborative filtering based on ratings using Surprise SVD

---

## 📂 Project Structure

```
SmartRecommender_AI/
│
├── app.py                      # Streamlit user interface
├── recommendation_model.py    # Movie recommender (SVD)
├── books_model.py             # Book recommender (content-based on genre)
├── amazon_recommendations.py  # Amazon recommender (SVD)
│
├── data/
│   ├── MovieRec.csv
│   ├── Books_Data_Clean.csv
│   └── AmzReviews.csv
│
├── Notebooks/
│   ├── Movies.ipynb
│   ├── Books.ipynb
│   └── Amazon.ipynb
│
├── assets/                     # Screenshots (optional for README visuals)
│   ├── movies.png
│   ├── books.png
│   └── amazon.png
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Features

- 📌 Unified interface for 3 recommendation types
- 🧠 Machine Learning: Surprise SVD, content filtering
- 🔎 Search bar with input validation
- 🚫 Error handling when input not found
- 📊 Custom-styled UI using Streamlit dark theme

---

## 💻 1. Clone the Repository

```bash
git clone https://github.com/HayaAB/SmartRecommender_AI.git
cd SmartRecommender_AI
```
📦 2. Install Required Packages

Create a virtual environment (optional but recommended), then install dependencies:
```
pip install -r requirements.txt
```
If you don’t have a requirements.txt, here are the main packages used:
```
pip install streamlit pandas scikit-learn numpy surprise
```
▶️ 3. Run with Streamlit
```
streamlit run app.py
```
Then open the app in your browser (usually at http://localhost:8501).

---
🧠 How It Works

🔹 Movie Recommender

Uses collaborative filtering to recommend movies based on a specific user’s preferences. The model is trained using historical rating data.

🔹 Book Recommender

Uses content-based filtering: recommends similar books based on genre similarity using cosine similarity.

🔹 Amazon Product Recommender

Collaborative filtering (SVD from surprise) based on product ratings. It suggests the top products the user hasn’t rated yet.

---
🧪 Example Inputs
	•	🎬 Movie: 2 (user ID)
	•	📚 Book: Red Queen
	•	🛒 Amazon user ID: A3SGXH7AUHU8GW

 ---
 🔗 Links:
 
 🔗 GitHub Repo(https://github.com/HayaAB/SmartRecommender_AI)
  
 🔗 LinkedIn (https://www.linkedin.com/in/haya-albhaisi-085232237/)

 ---
 🏷️ Credits

Developed by Haya Albhaisi

Powered by Python, Streamlit, and Surprise














