{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "1a53f655-0021-4d33-8e0e-a26f3f79961a",
   "metadata": {},
   "source": [
    "# 🎯 AI Recommendation System Project\n",
    "\n",
    "Welcome to the **AI-Powered Recommendation System** notebook!  \n",
    "This project aims to build an intelligent engine that suggests **movies, books, and products** based on user preferences.\n",
    "\n",
    "---\n",
    "\n",
    "## 📁 Project Overview\n",
    "In this notebook, we will:\n",
    "- 📥 Import and clean datasets\n",
    "- 📊 Explore data through visualizations\n",
    "- 🧠 Build recommendation models\n",
    "- 🧪 Evaluate model performance\n",
    "- 🧾 Prepare for real-world deployment\n",
    "\n",
    "---\n",
    "\n",
    "## 📌 Domain Focus (Phase 1)\n",
    "🎬 **Movie Recommendation System using the MovieLens Dataset**  \n",
    "(We'll expand to books and products in later phases.)\n",
    "\n",
    "---\n",
    "\n",
    "## 🛠️ Tools & Libraries\n",
    "- `pandas`, `numpy` for data handling  \n",
    "- `matplotlib`, `seaborn` for visualization  \n",
    "- `scikit-learn`, `Surprise` for modeling  \n",
    "- `Jupyter Notebook` for experimentation\n",
    "\n",
    "---\n",
    "\n",
    "> 👩‍💻 Author: Haya Albhaisi  \n",
    "> 🗓️ Start Date: July 2025  \n",
    "> 📌 Dataset Source: Kaggle"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 5,
   "id": "50bc1db0-e1c3-4ae4-b996-103b44163506",
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 6,
   "id": "ba144ac8-a5ff-4a22-bb93-2a414a97bff8",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/html": [
       "<div>\n",
       "<style scoped>\n",
       "    .dataframe tbody tr th:only-of-type {\n",
       "        vertical-align: middle;\n",
       "    }\n",
       "\n",
       "    .dataframe tbody tr th {\n",
       "        vertical-align: top;\n",
       "    }\n",
       "\n",
       "    .dataframe thead th {\n",
       "        text-align: right;\n",
       "    }\n",
       "</style>\n",
       "<table border=\"1\" class=\"dataframe\">\n",
       "  <thead>\n",
       "    <tr style=\"text-align: right;\">\n",
       "      <th></th>\n",
       "      <th>user_id</th>\n",
       "      <th>item_id</th>\n",
       "      <th>rating</th>\n",
       "      <th>timestamp</th>\n",
       "    </tr>\n",
       "  </thead>\n",
       "  <tbody>\n",
       "    <tr>\n",
       "      <th>0</th>\n",
       "      <td>0</td>\n",
       "      <td>50</td>\n",
       "      <td>5</td>\n",
       "      <td>881250949</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>1</th>\n",
       "      <td>0</td>\n",
       "      <td>172</td>\n",
       "      <td>5</td>\n",
       "      <td>881250949</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>2</th>\n",
       "      <td>0</td>\n",
       "      <td>133</td>\n",
       "      <td>1</td>\n",
       "      <td>881250949</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>3</th>\n",
       "      <td>196</td>\n",
       "      <td>242</td>\n",
       "      <td>3</td>\n",
       "      <td>881250949</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>4</th>\n",
       "      <td>186</td>\n",
       "      <td>302</td>\n",
       "      <td>3</td>\n",
       "      <td>891717742</td>\n",
       "    </tr>\n",
       "  </tbody>\n",
       "</table>\n",
       "</div>"
      ],
      "text/plain": [
       "   user_id  item_id  rating  timestamp\n",
       "0        0       50       5  881250949\n",
       "1        0      172       5  881250949\n",
       "2        0      133       1  881250949\n",
       "3      196      242       3  881250949\n",
       "4      186      302       3  891717742"
      ]
     },
     "execution_count": 6,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "Mov = pd.read_csv('/Users/hayaalbuhaisi/Desktop/AIP/Recom Sys/MovieRec.csv')\n",
    "Mov.head()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 7,
   "id": "a013e3ec-5110-4661-94c6-8d10ab453b61",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "(100003, 4)"
      ]
     },
     "execution_count": 7,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "Mov.shape"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 11,
   "id": "982573f0-4e68-4198-8897-5eaf83efb34f",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "<class 'pandas.core.frame.DataFrame'>\n",
      "RangeIndex: 100003 entries, 0 to 100002\n",
      "Data columns (total 4 columns):\n",
      " #   Column     Non-Null Count   Dtype\n",
      "---  ------     --------------   -----\n",
      " 0   user_id    100003 non-null  int64\n",
      " 1   item_id    100003 non-null  int64\n",
      " 2   rating     100003 non-null  int64\n",
      " 3   timestamp  100003 non-null  int64\n",
      "dtypes: int64(4)\n",
      "memory usage: 3.1 MB\n"
     ]
    }
   ],
   "source": [
    "Mov.info()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 13,
   "id": "ab34d35b-59a4-48e5-926c-d6e95d4de930",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/html": [
       "<div>\n",
       "<style scoped>\n",
       "    .dataframe tbody tr th:only-of-type {\n",
       "        vertical-align: middle;\n",
       "    }\n",
       "\n",
       "    .dataframe tbody tr th {\n",
       "        vertical-align: top;\n",
       "    }\n",
       "\n",
       "    .dataframe thead th {\n",
       "        text-align: right;\n",
       "    }\n",
       "</style>\n",
       "<table border=\"1\" class=\"dataframe\">\n",
       "  <thead>\n",
       "    <tr style=\"text-align: right;\">\n",
       "      <th></th>\n",
       "      <th>user_id</th>\n",
       "      <th>item_id</th>\n",
       "      <th>rating</th>\n",
       "      <th>timestamp</th>\n",
       "    </tr>\n",
       "  </thead>\n",
       "  <tbody>\n",
       "    <tr>\n",
       "      <th>count</th>\n",
       "      <td>100003.000000</td>\n",
       "      <td>100003.000000</td>\n",
       "      <td>100003.000000</td>\n",
       "      <td>1.000030e+05</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>mean</th>\n",
       "      <td>462.470876</td>\n",
       "      <td>425.520914</td>\n",
       "      <td>3.529864</td>\n",
       "      <td>8.835288e+08</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>std</th>\n",
       "      <td>266.622454</td>\n",
       "      <td>330.797791</td>\n",
       "      <td>1.125704</td>\n",
       "      <td>5.343791e+06</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>min</th>\n",
       "      <td>0.000000</td>\n",
       "      <td>1.000000</td>\n",
       "      <td>1.000000</td>\n",
       "      <td>8.747247e+08</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>25%</th>\n",
       "      <td>254.000000</td>\n",
       "      <td>175.000000</td>\n",
       "      <td>3.000000</td>\n",
       "      <td>8.794487e+08</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>50%</th>\n",
       "      <td>447.000000</td>\n",
       "      <td>322.000000</td>\n",
       "      <td>4.000000</td>\n",
       "      <td>8.828269e+08</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>75%</th>\n",
       "      <td>682.000000</td>\n",
       "      <td>631.000000</td>\n",
       "      <td>4.000000</td>\n",
       "      <td>8.882600e+08</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>max</th>\n",
       "      <td>943.000000</td>\n",
       "      <td>1682.000000</td>\n",
       "      <td>5.000000</td>\n",
       "      <td>8.932866e+08</td>\n",
       "    </tr>\n",
       "  </tbody>\n",
       "</table>\n",
       "</div>"
      ],
      "text/plain": [
       "             user_id        item_id         rating     timestamp\n",
       "count  100003.000000  100003.000000  100003.000000  1.000030e+05\n",
       "mean      462.470876     425.520914       3.529864  8.835288e+08\n",
       "std       266.622454     330.797791       1.125704  5.343791e+06\n",
       "min         0.000000       1.000000       1.000000  8.747247e+08\n",
       "25%       254.000000     175.000000       3.000000  8.794487e+08\n",
       "50%       447.000000     322.000000       4.000000  8.828269e+08\n",
       "75%       682.000000     631.000000       4.000000  8.882600e+08\n",
       "max       943.000000    1682.000000       5.000000  8.932866e+08"
      ]
     },
     "execution_count": 13,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "Mov.describe()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 15,
   "id": "75fc0249-631b-47ba-99a0-2da81605f202",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "user_id      0\n",
       "item_id      0\n",
       "rating       0\n",
       "timestamp    0\n",
       "dtype: int64"
      ]
     },
     "execution_count": 15,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "Mov.isnull().sum()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 17,
   "id": "2dfc20bb-eb8b-4a8c-ad98-1016c7bb1b62",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "image/png": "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0aNHG2OMCQgIMD179rS+78UXXzSSzC+//GLzeU8//bSxWCxm586dxhhjnn32WVO6dOmb1vDZZ58ZSWbVqlU3HfdnH3zwgZFk3n33XWOMMefPnzclS5Y099xzj8243r17G29vb7Nt27Ybfta6deuMJDNr1qxcx679+Vxz5coVExoaanr06GEzbvjw4cbHx8ecOnXKGGPMzz//bCSZyZMn24w7fPiw8fPzM8OHD79pf3++LnmpXbu2adGihfV1hw4dTP369W/6mW3btjUVK1Y0aWlpNvufffZZU6JECXPmzBljjDGrVq0yksy9996b6zOio6NN586db3oeAI7HbQkACsTKlSsVEBCQa9b12ioC3333nc3+1q1b28zOeXp6qmvXrtqzZ4+OHDnisLpu9m1+e77p//DDD8vHx0cfffSRFi9erNTU1BuukLBy5UrVqlVLd999t83+Xr16yRhj/RLe3XffrXPnzql79+763//+d8Nv/9trxowZ8vPzU7du3STJemvGjz/+qN27d1vHLVmyRLGxsapZs6ZDzuvl5aXHHntMX375pdLS0iRJ2dnZmjt3rjp16qSQkBBJ0jfffCOLxaLHHntMV69etW5hYWGqV6+ew1fcuPvuu/X7779rwIABWrZsmdLT022OX758Wd999526dOkif39/m5ruv/9+Xb58WWvXrrV5zz/+8Y88z7NkyRK9+OKL+v7775WRkeHQPgDkjXALoECcPn1aYWFhuQJj+fLl5eXlletXs2FhYbk+49o+R/0aNyQkJM/POnPmjCSpTJky+f6sgIAAde3aVTNnztSMGTMUFxenypUr5zn29OnTqlChQq794eHh1uOS9Pjjj2vmzJk6ePCg/vGPf6h8+fJq2rSpzb299tqzZ49++OEHtW/fXsYYnTt3TufOnbP+R8e1FRSkP26fcPQXwnr37q3Lly9b759etmyZUlJS9OSTT1rHHD9+XMYYhYaGytvb22Zbu3btX4b8a7eZZGdn53n86tWrNitYjBgxQq+//rrWrl2rdu3aKSQkRK1bt9b69esl/XE9rl69qn//+9+56rn//vslKVdNeV3fqVOn6oUXXtBXX32l2NhYlSlTRp07d7b5DwoAjke4BVAgQkJCrKHlz06cOKGrV6+qbNmyNvtTU1Nzfca1fddm+G5XnTp1tH37dl29etVm/+bNmyXJ7vVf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QknSTz/9pNq1a+ubb77RlStXtHjxYkVHR+vnn392cZWOV1z7/uKLL3Tp0iVXl+ESxhjt379fV69elSRlZWXpk08+0QcffKBTp065uLqC8fXXX+e5/fDDD/rmm2+sr91RkbzeBk7j4eFhjh8/bowxZtiwYSYyMtIkJycbY4zZvHmzqVmzphk8eLArSywQxbXvX375xQQFBRmLxWKCg4PN+vXrTWRkpImKijLVqlUzfn5+1j8Hd9KxY0fTqlUrc+zYsVzHjh07Zlq1amU6derk/MIKWOnSpc2ePXuMMca0aNEi18/0v/71L9O8eXNXlFagimvfFovFlCpVyvTr18+sXbvW1eU4zY4dO0zlypWNh4eHqVatmtm3b59p1KiRCQgIMP7+/qZs2bJm165dri7T4SwWi/Hw8DAWi+WGm4eHh6vLdLiier0Jt05ksVisIa927drmk08+sTm+aNEiExUV5YrSClRx7TsuLs707dvXpKenm0mTJpmKFSuavn37Wo/36dPHdO7c2YUVFoyAgACzcePGGx7/7bffTEBAgBMrco6AgACzfft2Y4wxoaGhuf4M9uzZY0qWLOmK0gpUce3bYrGYsWPHmgYNGhiLxWJq165t3njjDXPq1ClXl1agOnXqZDp27Gg2bdpkEhISTK1atUynTp1MVlaWyczMNJ06dTKPPfaYq8t0uPvuu8+0b9/e+m/ZNV5eXmbr1q0uqqrgFdXrTbh1IovFYk6cOGGMMaZs2bK5/kIcOHDAlChRwhWlFaji2ndwcLDZtm2bMcaYrKws4+HhYX755Rfr8d9++83ccccdriqvwJQtW9asXLnyhse/++47U7ZsWSdW5BytWrUyEydONMYYExMTY+bMmWNz/PPPPzeVKlVyRWkFqrj2/ef/aF+/fr15+umnTenSpY2vr695+OGHzfLly11cYcEoV66c2bBhgzHGmAsXLhiLxWJ+/PFH6/GkpCS3vN7GGDNlyhRTqVIls3DhQus+dw+3RfV684UyJ3v55Zfl7+8vDw8PpaamqlatWtZjp06dUsmSJV1YXcEpjn1nZWXJz89PkuTt7S1/f3+VLVvWejwkJESnT592VXkFplu3burZs6emTJmi+Ph4BQUFSZLS0tK0YsUKDR06VD169HBxlY43btw4tWvXThcvXlT37t01dOhQ7d69WzVr1tTOnTs1depUjRgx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5ORk6/HNmzeb0NBQV5VXYIrr3++ier09XD1zXNw0adJEycnJOnnypBo3bqzNmze79TeKJaldu3aaPn26JKlFixb6/PPPbY5/+umnqlatmitKQwEpjj/nGRkZub5o8fbbb6tjx45q0aKFdu3a5aLKCl5xvN7S/1vbODMzU6GhoTbHQkNDdfLkSVeU5TQeHh4qUaKEzS0ppUqVUlpamuuKKiDF+e/3NUXpevOFMhcoWbKk5syZo/nz5ys+Pt7t7tG53oQJE9S8eXO1aNFCjRs31uTJk/X9999b77ldu3at2z2PG8Xv57xGjRpav359rtUB/v3vf8sYo44dO7qoMucobtdbklq3bi0vLy+lp6dr165dql27tvXYoUOH3HKd2ypVqmjPnj3WCYmff/5ZlSpVsh4/fPiwzXq/7qK4/v0uqtebcOtC3bp109///nclJyff8Ok+7iA8PFwbNmzQa6+9poULF8oYo19//VWHDx9W8+bN9dNPP6lx48auLhMFpLj8nHfp0kXz5s3T448/nuvYtGnTlJOTo3fffdcFlTlXcbneo0aNsnnt7+9v83rhwoW65557nFmSUzz99NM2/+ESHR1tc3zJkiWF78tFDlBc/34X1evNagkAAABwG9xzCwAAALdBuAUAAIDbINwCAADAbRBuAQAA4DYItwDgIi1btlRCQkKu/V999ZVL1ont1auXOnfubPPaYrHIYrHI29tboaGhio+P18yZM5WTk+P0+gAgPwi3AFDMZGVl5Xvsfffdp5SUFB04cEBLlixRbGysnnvuOXXo0EFXr14twCoB4NYQbgGgkPv9998VGxurUqVKKTAwUI0aNdL69eutx5OSknTvvffKz89PERERGjRokC5evGg9XqVKFY0bN069evVSUFCQ+vXrl+9z+/r6KiwsTHfccYcaNmyokSNH6n//+5+WLFmi2bNnO7JNAHAIwi0AFHKPPvqoKlasqHXr1ik5OVkvvviivL29JUmbN29W27Zt9eCDD2rTpk365JNPtGbNGj377LM2nzFp0iRFR0crOTlZL7/88m3V06pVK9WrV09ffvnlbX0OABQEnlAGAIXcoUOH9Pzzz6tGjRqSpKioKOuxSZMmqUePHtZ7d6OiojR16lS1aNFC06dPV4kSJST9EUiHDRvmsJpq1KihTZs2OezzAMBRmLkFgEJuyJAh6tu3r+Li4vTaa69p79691mPJycmaPXu2SpYsad3atm2rnJwc7d+/3zrO0Y+4Nsa45EtvAPBXCLcA4CKBgYFKS0vLtf/cuXMKDAy0vh49erS2bt2q9u3ba+XKlapVq5YWLFggScrJyVH//v21ceNG6/b7779r9+7dqlq1qvUzAgICHFr79u3bFRkZ6dDPBABH4LYEAHCRGjVqaMmSJbn2r1u3TnfddZfNvurVq6t69eoaPHiwunfvrlmzZqlLly5q2LChtm7dqmrVqjmrbK1cuVKbN2/W4MGDnXZOAMgvZm4BwEUGDBigvXv36plnntHvv/+uXbt26e2339aMGTP0/PPPS5IyMjL07LPP6vvvv9fBgwf1008/ad26dapZs6Yk6YUXXtDPP/+sZ555Rhs3btTu3bv19ddfa+DAgQ6pMTMzU6mpqTp69Kh+++03JSYmqlOnTurQoYOeeOIJh5wDAByJmVsAcJEqVaroxx9/1EsvvaQ2bdro8uXLql69umbPnq2HH35YkuTp6anTp0/riSee0PHjx1W2bFk9+OCDGjNmjCSpbt26Wr16tV566SXdc889MsaoatWq6tq1q0NqXLp0qSpUqCAvLy8FBwerXr16mjp1qnr27CkPD+ZHABQ+FmOMcXURAAAAgCPwn90AAABwG4RbAAAAuA3CLQAAANwG4RYAAABug3ALAAAAt0G4BQAAgNsg3AIAAMBtEG4BAADgNgi3AAAAcBuEWwAAALgNwi0AAADcBuEWAAAAbuP/A4RJt+ld98muAAAAAElFTkSuQmCC",
      "text/plain": [
       "<Figure size 800x400 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "top_users = Mov['user_id'].value_counts().head(10)\n",
    "top_users.plot(kind='bar', figsize=(8, 4), title='Top 10 Most Active Users', xlabel='User ID', ylabel='Number of Ratings', color='blue');"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "306bc6d5-12c0-46b1-bb09-0d8a223d4836",
   "metadata": {},
   "source": [
    "This bar chart shows the top 10 users who gave the most ratings. These users may have a large influence on the system’s recommendation behavior."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 20,
   "id": "d8e8be10-c249-4a61-83ef-1c25d6bea954",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "image/png": "iVBORw0KGgoAAAANSUhEUgAAArcAAAGUCAYAAAAvTQpyAAAAOXRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjkuMiwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy8hTgPZAAAACXBIWXMAAA9hAAAPYQGoP6dpAABQ40lEQVR4nO3de3zO9f/H8ee1o5kZhh0QKxMaESX0/RobUqJUhEIkZ+YQybfQYUo5lFNf5TAJJRSVY0nJWcnxW86H7EqYzWF2fP/+cNv167KNXWy7uPa4327X7eZ6f97Xdb3e167r47nP3p/3x2KMMQIAAABcgJuzCwAAAADyCuEWAAAALoNwCwAAAJdBuAUAAIDLINwCAADAZRBuAQAA4DIItwAAAHAZhFsAAAC4DMItAAAAXAbhFsgnFoslV7cffvgh32uZM2eOnnnmGd19991yc3NTpUqVcux74cIFRUdHKyQkREWKFFGtWrW0YMGCXL3OqFGjZLFY5ObmpkOHDmXZfvHiRRUvXlwWi0VdunS5wdFc2969ezVq1CgdOXIkV/1nz55t9/Pw8PBQcHCwnnnmGe3fv/+G64iJidGXX355w4/PyZEjR2SxWDR79uxr9vvhhx9sY8qpb5MmTWSxWK75ecgLlSpVyref97WcO3dOpUuXtvv8dunSRcWKFcv3146IiFBERITt/qVLlzRq1KgC+b7fjMzvcG5c/XP97rvvVKxYMf3555/5VB2QOx7OLgBwVRs3brS7/8Ybb2jt2rX6/vvv7dqrV6+e77V88sknslqteuCBB5SRkaHU1NQc+7Zp00Zbt27V22+/rSpVqmjevHlq3769MjIy1KFDh1y9XrFixTRr1iy98cYbdu0LFy5UamqqPD09b2o817J3716NHj1aERERDoW2WbNmqWrVqrp8+bJ+/vlnvfXWW1q7dq3+97//qWTJkg7XERMTo6eeekqPP/64w4/NS35+fpoxY0aWcHn48GH98MMPKl68eL7XsGTJkgJ5nauNHj1aISEhateuXYG/9tSpU+3uX7p0SaNHj5Yku9B7q3nhhRf08MMP39BjIyMj9cADD+iVV15RbGxsHlcG5B7hFsgnDz74oN39MmXKyM3NLUt7QVi5cqXc3K78oaZly5bavXt3tv2+/fZbrV692hZoJalx48Y6evSoXnrpJbVr107u7u7Xfb127dopNjZWo0ePtr2uJM2YMUNPPPGEli5dmgejylvh4eGqW7eupCvhIz09XSNHjtSXX36p559/3snV3bh27drp448/1v79+xUWFmZrnzlzpsqVK6caNWpo7969+VpD7dq18/X5s3P27Fn997//1YQJE3J9JDIvFcQvrfmhfPnyKl++/A0/vk+fPmrXrp3efPNNVahQIQ8rA3KPaQmAE509e1a9e/dWuXLl5OXlpTvvvFMjRoxQcnKyXT+LxaK+ffvqv//9r6pUqSJvb29Vr14919MF/hkwr2XJkiUqVqyYnn76abv2559/XidPntTmzZtz9Txdu3bV8ePHtXr1alvbH3/8ofXr16tr167ZPubYsWN69tlnVbZsWXl7e6tatWoaN26cMjIy7PpNmzZN9957r4oVKyY/Pz9VrVpVr7zyiqQrUwwya2/cuPF1/yx/LZlB96+//rK1Xb58WYMHD1atWrXk7++vUqVKqX79+vrqq6/sHmuxWHTx4kXFxsbaavjn0Tqr1aoePXqofPny8vLyUmhoqEaPHq20tDS75zl58qTatm0rPz8/+fv7q127drJarQ6No2nTpqpQoYJmzpxpa8vIyFBsbKw6d+6c7Wfj8uXLGj58uEJDQ+Xl5aVy5cqpT58+OnfunK3P448/rooVK2b5+UhSvXr1dN9999nuZzctITExUUOGDLF7jejoaF28eNGu38KFC1WvXj35+/uraNGiuvPOO3P8DP3T7NmzlZaWluNR2z179igyMlK+vr4qU6aM+vbtq0uXLtm2R0ZGqmrVqjLG2D3OGKPKlSvr0Ucfvebr/3NawpEjR1SmTBlJV44mZ34m/vme7N+/Xx06dLD7/E+ZMsXuOTOnmsybN0/Dhg1TcHCwihUrpscee0x//fWXzp8/rxdffFGlS5dW6dKl9fzzz+vChQvXfa/+KbtpCampqRo6dKiCgoJUtGhRPfTQQ9qyZUu2j3/sscdUrFgxffTRRw69LpCXCLeAk1y+fFmNGzfWnDlzNGjQIH3zzTd69tlnNXbsWLVp0yZL/6VLl+qDDz7Q66+/ri+++EIVK1ZU+/bt9cUXX+RZTbt371a1atXk4WH/R52aNWvatudGWFiY/vWvf9kFqpkzZ6pSpUqKjIzM0v/vv/9WgwYNtGrVKr3xxhtaunSpoqKiNGTIEPXt29fWb8GCBerdu7caNWqkJUuW6Msvv9TAgQNtgejRRx9VTEyMJGnKlCnauHGjNm7ceN0gkp3Dhw9LkqpUqWJrS05O1tmzZzVkyBB9+eWXmj9/vh566CG1adNGc+bMsfXbuHGjfHx89Mgjj9hqyPwzdeb0kJUrV+q1117T8uXL1a1bN40ZM0bdu3e3PUdSUpKioqK0atUqjRkzRgsXLlRQUJDDf2J3c3NTly5dNGfOHKWnp0uSVq1apRMnTmR7RNoYo8cff1zvvfeennvuOX3zzTcaNGiQYmNj1aRJE9svXl27dtWxY8eyTLP53//+py1btlzzaPelS5fUqFEjxcbGqn///lq+fLmGDRum2bNnq1WrVrZAuXHjRrVr10533nmnFixYoG+++UavvfZall8CsvPNN9+odu3aKlGiRJZtqampeuSRRxQZGakvv/zS9ovjP9/bAQMG6Pfff9d3331n99jly5fr4MGD6tOnz3VryBQcHKwVK1ZIkrp162b7TLz66quSrkyluf/++7V7926NGzdOX3/9tR599FH179/fNpXhn1555RWdOnVKs2fP1rhx4/TDDz+offv2evLJJ+Xv76/58+dr6NCh+uSTT2y/+N2M7t2767333lOnTp301Vdf6cknn1SbNm0UHx+fpa+Xl5caNGigb7755qZfF7hhBkCB6Ny5s/H19bXd//DDD40k8/nnn9v1e+edd4wks2rVKlubJOPj42OsVqutLS0tzVStWtVUrlzZoToeffRRU7FixWy3hYWFmebNm2dpP3nypJFkYmJirvncI0eONJLM33//bWbNmmW8vb3NmTNnTFpamgkODjajRo0yxhjj6+trOnfubHvcyy+/bCSZzZs32z1fr169jMViMb///rsxxpi+ffuaEiVKXLOGhQsXGklm7dq11+yXadasWUaS2bRpk0lNTTXnz583K1asMEFBQebf//63SU1NzfGxaWlpJjU11XTr1s3Url3bbtvVY8zUo0cPU6xYMXP06FG79vfee89IMnv27DHGGDNt2jQjyXz11Vd2/bp3724kmVmzZl1zXGvXrjWSzMKFC82hQ4eMxWIxX3/9tTHGmKefftpEREQYY7J+HlasWGEkmbFjx9o932effWYkmenTpxtjjElNTTWBgYGmQ4cOdv2GDh1qvLy8zOnTp21tFStWtHsvxowZY9zc3MzWrVvtHvvFF18YSebbb7+1e0/OnTt3zbFmp2jRoqZnz55Z2jt37mwkmffff9+u/a233jKSzPr1640xxqSnp5s777zTtG7d2q5fixYtzF133WUyMjKu+fqNGjUyjRo1st3/+++/jSQzcuTILH2bN29uypcvbxISEuza+/bta4oUKWLOnj1rjPn/n+ljjz1m1y86OtpIMv3797drf/zxx02pUqWuWefVMr/Dmfbt22ckmYEDB9r1+/TTT42kbD/jI0aMMG5ububChQsOvTaQVzhyCzjJ999/L19fXz311FN27Zl/qrz6iFFkZKQCAwNt993d3dWuXTsdOHBAJ06cyLO6rjU/0ZG5i08//bS8vLz06aef6ttvv5XVas3xjPnvv/9e1atX1wMPPGDX3qVLFxljbEcHH3jgAZ07d07t27fXV199pdOnT+e6nut58MEH5enpKT8/Pz388MMqWbKkvvrqqyxHsRcuXKiGDRuqWLFi8vDwkKenp2bMmKF9+/bl6nW+/vprNW7cWCEhIUpLS7PdWrRoIUlat26dJGnt2rXy8/NTq1at7B6f25P6/ik0NFQRERGaOXOmzpw5o6+++irHP+1nvtdX/6yefvpp+fr62j6XHh4eevbZZ7V48WIlJCRIktLT0/XJJ5+odevWCggIuOZ7EB4erlq1atm9B82bN7dbQeT++++XJLVt21aff/55rs/CP3funC5duqSyZcvm2Kdjx4529zPf17Vr10q6csS7b9+++vrrr3Xs2DFJ0sGDB7VixQr17t07z+bxXr58Wd99952eeOIJFS1a1O79eOSRR3T58mVt2rTJ7jEtW7a0u1+tWjVJyvIXimrVquns2bMOT034p8z34+r3q23btlm+G5nKli2rjIwMh6fQAHmFcAs4yZkzZxQUFJTlP8myZcvKw8NDZ86csWsPCgrK8hyZbVf3vVEBAQHZPtfZs2clSaVKlcr1c/n6+qpdu3aaOXOmZsyYoaioKFWsWDHbvmfOnFFwcHCW9pCQENt2SXruuec0c+ZMHT16VE8++aTKli2revXq2c3tvVFz5szR1q1b9f3336tHjx7at2+f7aS6TIsXL1bbtm1Vrlw5zZ07Vxs3btTWrVvVtWtXXb58OVev89dff2nZsmXy9PS0u91zzz2SZAvsZ86csftlJlN2n4Pc6Natm5YtW6bx48fLx8cnyy9Vmc6cOSMPDw/bHNFMFotFQUFBdp+PzHFnzv1euXKl4uLirnsC3l9//aWdO3dmeQ/8/PxkjLG9B//+97/15ZdfKi0tTZ06dVL58uUVHh6u+fPnX/P5k5KSJElFihTJdruHh0eW8J3dd6lr167y8fHRhx9+KOnKVBcfH59czfnNrTNnzigtLU2TJk3K8n488sgjkpTll7irv4deXl7XbM/tZzOn+qSsn7vs3sNMme975s8BKGislgA4SUBAgDZv3ixjjF3APXXqlNLS0lS6dGm7/tkdBclsu9ZRMkfUqFFD8+fPV1pamt1RmV27dkm6sqKAI7p27aqPP/5YO3fu1Keffppjv4CAAMXFxWVpP3nypCTZvRfPP/+8nn/+eV28eFE//vijRo4cqZYtW+qPP/7IMTznRrVq1WwnkTVu3Fjp6en6+OOP9cUXX9iC4Ny5cxUaGqrPPvvM7md29QmA11K6dGnVrFlTb731VrbbMwN9QEBAtift3OjRsDZt2qhPnz56++231b17d/n4+GTbLyAgQGlpafr777/tAq4xRlar1XY0VZLtaPusWbPUo0cPzZo1SyEhIWrWrNk1ayldurR8fHzs5mRfvT1T69at1bp1ayUnJ2vTpk0aM2aMOnTooEqVKql+/fo5jkH6/1/KrpaWlqYzZ87YfW+y+y75+/urc+fO+vjjjzVkyBDNmjVLHTp0yHYe740qWbKk3N3d9dxzz+U4jzc0NDTPXs9Rme+H1WpVuXLlbO2Z72F2Mt/3q/dhQEHhyC3gJJGRkbpw4UKWhf4zT0y6+sSr7777zu7M/fT0dH322We66667bmrpnn964okndOHCBS1atMiuPTY2ViEhIapXr55Dz1e/fn117dpVTzzxhJ544okc+0VGRmrv3r365Zdf7NrnzJkji8Wixo0bZ3mMr6+vWrRooREjRiglJUV79uyRJHl7e0u6+aNGY8eOVcmSJfXaa6/ZVgSwWCzy8vKyC7ZWqzXLagmZdWRXQ+ZSbHfddZfq1q2b5ZYZbhs3bqzz589nWTZt3rx5NzQeHx8fvfbaa3rsscfUq1evHPtlfu7mzp1r175o0SJdvHgxy+fy+eef1+bNm7V+/XotW7ZMnTt3vu5ycS1bttTBgwcVEBCQ7XuQ3frE3t7eatSokd555x1J0q+//prj82euPHLw4MEc+1z9y1bm+3r1GrT9+/fX6dOn9dRTT+ncuXN2Jzg6IqfPZdGiRdW4cWP9+uuvqlmzZrbvR1798nojMt+Pq9+vzz//PMcT+w4dOqSAgIBs//IAFASO3AJO0qlTJ02ZMkWdO3fWkSNHVKNGDa1fv14xMTF65JFHFBUVZde/dOnSatKkiV599VX5+vpq6tSp+t///per5cD27t1rW8vUarXq0qVLtlUWqlevbluTs0WLFmratKl69eqlxMREVa5cWfPnz9eKFSs0d+7cXK1xe7UZM2Zct8/AgQM1Z84cPfroo3r99ddVsWJFffPNN5o6dap69eplW7Eg84hjw4YNFRwcLKvVqjFjxsjf3992RDHz6PL06dPl5+enIkWKKDQ01OGAULJkSQ0fPlxDhw7VvHnz9Oyzz6ply5ZavHixevfuraeeekrHjx/XG2+8oeDg4CxXM6tRo4Z++OEHLVu2TMHBwfLz89Pdd9+t119/XatXr1aDBg3Uv39/3X333bp8+bKOHDmib7/9Vh9++KHKly+vTp06acKECerUqZPeeusthYWF6dtvv9XKlSsdGsc/DRo0SIMGDbpmn6ZNm6p58+YaNmyYEhMT1bBhQ+3cuVMjR45U7dq19dxzz9n1b9++vQYNGqT27dsrOTk5V1cii46O1qJFi/Tvf/9bAwcOVM2aNZWRkaFjx45p1apVGjx4sOrVq6fXXntNJ06cUGRkpMqXL69z587p/fffl6enpxo1anTN14iIiNDy5cuz3ebl5aVx48bpwoULuv/++7Vhwwa9+eabatGihR566CG7vlWqVNHDDz+s5cuX66GHHtK999573fFlx8/PTxUrVtRXX32lyMhIlSpVSqVLl1alSpX0/vvv66GHHtK//vUv9erVS5UqVdL58+d14MABLVu2LMuKFAWpWrVqevbZZzVx4kR5enoqKipKu3fv1nvvvZfjhTk2bdqkRo0aOWV9YUASqyUABeXq1RKMMebMmTOmZ8+eJjg42Hh4eJiKFSua4cOHm8uXL9v1k2T69Oljpk6dau666y7j6elpqlataj799NNcvXbmGdDZ3a4+e/v8+fOmf//+JigoyHh5eZmaNWua+fPnO/Q6f//99zX7ZbeSwNGjR02HDh1MQECA8fT0NHfffbd59913TXp6uq1PbGysady4sQkMDDReXl4mJCTEtG3b1uzcudPuuSZOnGhCQ0ONu7v7dVcWyFwt4eoz940xJikpydxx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1TRgwADdddddeV0fAAAAkGsOr3O7cuVKVa9eXVu2bFHNmjUVHh6uzZs365577tHq1asdeq5p06apZs2aKl68uIoXL6769etr+fLltu3GGI0aNUohISHy8fFRRESE9uzZY/ccycnJ6tevn0qXLi1fX1+1atVKJ06ccHRYAAAAcAEOh9uXX35ZAwcO1ObNmzV+/HhNmDBBmzdvVnR0tIYNG+bQc5UvX15vv/22tm3bpm3btqlJkyZq3bq1LcCOHTtW48eP1+TJk7V161YFBQWpadOmOn/+vO05oqOjtWTJEi1YsEDr16/XhQsX1LJlS6Wnpzs6NAAAANzmHA63+/btU7du3bK0d+3aVXv37nXouR577DE98sgjqlKliqpUqaK33npLxYoV06ZNm2SM0cSJEzVixAi1adNG4eHhio2N1aVLlzRv3jxJUkJCgmbMmKFx48YpKipKtWvX1ty5c7Vr1y6tWbPG0aEBAADgNudwuC1Tpox27NiRpX3Hjh03tYJCenq6FixYoIsXL6p+/fo6fPiwrFarmjVrZuvj7e2tRo0aacOGDZKk7du3KzU11a5PSEiIwsPDbX2yk5ycrMTERLsbAAAAbn8On1DWvXt3vfjiizp06JAaNGggi8Wi9evX65133tHgwYMdLmDXrl2qX7++Ll++rGLFimnJkiWqXr26LZwGBgba9Q8MDNTRo0clSVarVV5eXipZsmSWPlarNcfXHDNmjEaPHu1wrQAAALi1ORxuX331Vfn5+WncuHEaPny4pCtHS0eNGqX+/fs7XMDdd9+tHTt26Ny5c1q0aJE6d+6sdevW2bZbLBa7/saYLG1Xu16f4cOHa9CgQbb7iYmJqlChgsO1AwAA4NbicLi1WCwaOHCgBg4caDuxy8/P74YL8PLyUuXKlSVJdevW1datW/X+++/bTk6zWq0KDg629T916pTtaG5QUJBSUlIUHx9vd/T21KlTatCgQY6v6e3tLW9v7xuuGQAAALcmh+fc/pOfn99NBdvsGGOUnJys0NBQBQUF2S0vlpKSonXr1tmCa506deTp6WnXJy4uTrt3775muAUAAIBruqGLOOSVV155RS1atFCFChV0/vx5LViwQD/88INWrFghi8Wi6OhoxcTEKCwsTGFhYYqJiVHRokXVoUMHSZK/v7+6deumwYMHKyAgQKVKldKQIUNUo0YNRUVFOXNoAAAAcAKnhtu//vpLzz33nOLi4uTv76+aNWtqxYoVatq0qSRp6NChSkpKUu/evRUfH6969epp1apVdkeLJ0yYIA8PD7Vt21ZJSUmKjIzU7Nmz5e7u7qxhAQAAwEmcGm5nzJhxze0Wi0WjRo3SqFGjcuxTpEgRTZo0SZMmTcrj6gAAAHC7cWjObWpqqho3bqw//vgjv+oBAAAAbphD4dbT01O7d+++7lJcAAAAgDM4vFpCp06drjudAAAAAHAGh+fcpqSk6OOPP9bq1atVt25d+fr62m0fP358nhUHAAAAOMLhcLt7927dd999kpRl7i3TFQAAAOBMDofbtWvX5kcdAAAAwE274SuUHThwQCtXrlRSUpKkK1cWAwAAAJzJ4XB75swZRUZGqkqVKnrkkUcUFxcnSXrhhRc0ePDgPC8QAAAAyC2Hw+3AgQPl6empY8eOqWjRorb2du3aacWKFXlaHAAAAOAIh+fcrlq1SitXrlT58uXt2sPCwnT06NE8KwwAAABwlMNHbi9evGh3xDbT6dOn5e3tnSdFAQAAADfC4XD773//W3PmzLHdt1gsysjI0LvvvqvGjRvnaXEAAACAIxyelvDuu+8qIiJC27ZtU0pKioYOHao9e/bo7Nmz+vnnn/OjRgAAACBXHD5yW716de3cuVMPPPCAmjZtqosXL6pNmzb69ddfddddd+VHjQAAAECuOHzkVpKCgoI0evTovK4FAAAAuCk3FG7j4+M1Y8YM7du3TxaLRdWqVdPzzz+vUqVK5XV9AAAAQK45PC1h3bp1Cg0N1QcffKD4+HidPXtWH3zwgUJDQ7Vu3br8qBEAAADIFYeP3Pbp00dt27bVtGnT5O7uLklKT09X79691adPH+3evTvPiwQAAAByw+EjtwcPHtTgwYNtwVaS3N3dNWjQIB08eDBPiwMAAAAc4XC4ve+++7Rv374s7fv27VOtWrXyoiYAAADghuRqWsLOnTtt/+7fv78GDBigAwcO6MEHH5Qkbdq0SVOmTNHbb7+dP1UCAAAAuZCrcFurVi1ZLBYZY2xtQ4cOzdKvQ4cOateuXd5VBwAAADggV+H28OHD+V0HAAAAcNNyFW4rVqyY33UAAAAAN+2GLuLw559/6ueff9apU6eUkZFht61///55UhgAAADgKIfD7axZs9SzZ095eXkpICBAFovFts1isRBuAQAA4DQOh9vXXntNr732moYPHy43N4dXEgMAAADyjcPp9NKlS3rmmWcItgAAALjlOJxQu3XrpoULF+ZHLQAAAMBNcXhawpgxY9SyZUutWLFCNWrUkKenp9328ePH51lxAAAAgCMcDrcxMTFauXKl7r77bknKckIZAAAA4CwOh9vx48dr5syZ6tKlSz6UAwAAANw4h+fcent7q2HDhvlRCwAAAHBTHA63AwYM0KRJk/KjFgAAAOCmODwtYcuWLfr+++/19ddf65577slyQtnixYvzrDgAAADAEQ6H2xIlSqhNmzb5UQsAAABwU27o8rsAAADArYjLjAEAAMBlOHzkNjQ09Jrr2R46dOimCgIAAABulMNHbqOjozVgwADbrXfv3qpfv74SEhL04osvOvRcY8aM0f333y8/Pz+VLVtWjz/+uH7//Xe7PsYYjRo1SiEhIfLx8VFERIT27Nlj1yc5OVn9+vVT6dKl5evrq1atWunEiROODg0AAAC3OYeP3A4YMCDb9ilTpmjbtm0OPde6devUp08f3X///UpLS9OIESPUrFkz7d27V76+vpKksWPHavz48Zo9e7aqVKmiN998U02bNtXvv/8uPz8/SVcC97Jly7RgwQIFBARo8ODBatmypbZv3y53d3dHhwgAAIDbVJ7NuW3RooUWLVrk0GNWrFihLl266J577tG9996rWbNm6dixY9q+fbukK0dtJ06cqBEjRqhNmzYKDw9XbGysLl26pHnz5kmSEhISNGPGDI0bN05RUVGqXbu25s6dq127dmnNmjV5NTwAAADcBvIs3H7xxRcqVarUTT1HQkKCJNme5/Dhw7JarWrWrJmtj7e3txo1aqQNGzZIkrZv367U1FS7PiEhIQoPD7f1AQAAQOHg8LSE2rVr251QZoyR1WrV33//ralTp95wIcYYDRo0SA899JDCw8MlSVarVZIUGBho1zcwMFBHjx619fHy8lLJkiWz9Ml8/NWSk5OVnJxsu5+YmHjDdQMAAODW4XC4ffzxx+3uu7m5qUyZMoqIiFDVqlVvuJC+fftq586dWr9+fZZtV6/OYIy55ooN1+szZswYjR49+oZrBQAAwK3J4XA7cuTIPC+iX79+Wrp0qX788UeVL1/e1h4UFCTpytHZ4OBgW/upU6dsR3ODgoKUkpKi+Ph4u6O3p06dUoMGDbJ9veHDh2vQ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tWvXLoWHh9v9vHfv3q17771XS5cuVbly5ZxdaoFy1f/83NzcZLFYdK1dqsVicblxlyxZUtu2bdNdd92liIgI3XfffRo/frxt+6uvvqq1a9dq/fr1Tqwy7xXW/VpOv8RlOnTokAYPHuxyn3P259m7VffnhNsC1LhxYwUFBSk2NlZeXl5221JSUtSlSxfFxcVp7dq1TqowfxQrVky7d+9WpUqVZIyRt7e3tm/frho1aki6sjO89957df78eSdXmrdat26tCxcuaO7cuQoODrbbFhcXp2effVZ+fn768ssvnVNgPklMTLzm9p07d6pRo0a33M7wZrVo0ULu7u6aOXOmypYta2v39PTUb7/95nK/tGYqVqyYtm3bpqpVqyooKEgrV67Uvffea9t+8OBB1apVy+W+34V1v1ZYf4ljf569W3V/7uHsAgqTzZs3a9u2bVmCrSR5eXnplVde0QMPPOCEyvKXn5+fzpw5o0qVKuncuXNKS0vTmTNnbNvPnDmjYsWKObHC/PHdd9/p559/zrIjlKTg4GC99957+te//uWEyvJXiRIlrvnnOWOMS/75bvny5ZowYYLuv/9+TZkyRS1btnR2SQWiXr16WrZsmapWraq77rpLv/32m1243bFjh0qVKuXECvNHYd2vBQcHa8qUKXr88cez3b5jxw7VqVOnYIsqAOzPs3er7s8JtwWoZMmS2r9/f45HcA4cOKCSJUsWcFX5LyoqSn369FG/fv302WefqXnz5ho+fLhmzZoli8Wil156SQ899JCzy8xzPj4+Onv2bI7b4+Pj5ePjU4AVFQw/Pz+NGDFC9erVy3b7/v371aNHjwKuqmAMHDhQTZo0UYcOHbRs2TJNmDDB2SXluzfffFMtWrTQxYsX1b59ew0ePFj79+9XtWrV9Pvvv+uDDz7Q8OHDnV1mnius+7U6derol19+yTHcXu+o7u2K/flttj83KDAjR440/v7+5t133zU7duwwcXFxxmq1mh07dph3333XlCxZ0owePdrZZeY5q9VqoqKiTLFixUyLFi1MQkKC6du3r7FYLMbNzc2EhYWZAwcOOLvMPNe3b19ToUIFs3DhQnPu3Dlb+7lz58zChQvNHXfcYfr37+/ECvNHRESEeeedd3LcvmPHDmOxWAqwooJ36dIl06NHDxMWFmbc3d3Nnj17nF1SvtqwYYN58MEHjcVisbuVK1fOTJw40dnl5YvCul/78ccfzfLly3PcfuHCBfPDDz8UYEUFg/159m7V/TlzbgvYO++8o/fff992pqV05bB+UFCQoqOjNXToUCdXWHAOHTqkS5cuqWrVqvLwcL0/IqSkpGjAgAGaOXOm0tLSbNNRUlJS5OHhoW7dumnixInZTlO5nX300UdKSkpS//79s93+119/6cMPP9TIkSMLuLKCt3TpUq1du1bDhw+3m4frqv7++28dOnRIGRkZCg4OVqVKlZxdUoFz9f1aYcX+/PbanxNuneTw4cOyWq2SpKCgIIWGhjq5IuSXxMREbdu2TX/99ZekKz/vOnXqqHjx4k6uDADgCPbntwfCrRPFx8crNjZW+/fvV0hIiDp16mRbC9OVpaam6ptvvtH+/fsVHBysJ554wiXX90Xhk5SUpPnz52v9+vWKi4uTu7u7QkND9fjjjysyMtLZ5eWbZcuWadu2bXr44YdVv359ff/993rvvfeUkZGhNm3a6MUXX3R2ifmisI4buNURbgtQSEiIdu3apYCAAB0+fFgNGzaUMUY1atTQvn37dP78eW3atElVq1Z1dql5qkGDBvr2229VokQJ/f3334qMjNTvv/+uihUr6vjx4ypbtqw2bNjgkusDFsaLdkiF8z/9AwcOKCoqShcuXJCXl5esVqseeeQRnT59Wtu2bVObNm00b948l/tT9Ycffqh+/frp3nvv1f79+zV16lT16tVL7dq1k7u7u+bMmaMxY8ZowIABzi41TxXWcRdmhXV/LkknTpxQiRIlsqwAkpqaqo0bN+rf//63kyrLgbMm+xZGFovF/PXXX8YYY5555hkTERFhLl68aIwx5vLly6Zly5bmqaeecmaJ+eKf4+7evbupVauWiYuLM8YYc/r0adOgQQPTtWtXZ5aYL/bs2WNCQkJMiRIlTOvWrc2LL75ounfvblq3bm1KlChhypUr55InGk2bNs14eHiYOnXqmOLFi5u5c+caPz8/88ILL5gePXoYHx8flzzJqEWLFqZHjx4mPT3dGGPMmDFjTIsWLYwxxvzxxx+mUqVKZuTIkU6sMH9Uq1bNTJ8+3RhjzPfff2+KFClipkyZYts+a9YsU61aNWeVl28K67gLq8K6Pz958qS5//77jZubm3F3dzedOnUy58+ft223Wq3Gzc3NiRVmj3BbgP4Z8kJDQ813331nt33Tpk2mfPnyzigtX/1z3FWqVDFff/213fa1a9eaSpUqOaO0fBUREWGeeeYZk5ycnGVbcnKyad++vYmIiHBCZfmrsP6nX7RoUfPHH3/Y7icnJxtPT09z+vRpY4wxX375pUt+zn18fMzRo0dt9z09Pc2uXbts9w8fPmyKFi3qjNLyVWEdd2FVWPfnnTp1Mg8++KDZunWrWb16talbt66pU6eOOXv2rDHmSri9FVdLcHP2kePCJnOFhOTkZAUGBtptCwwM1N9//+2MsvJd5rjPnTuX5eS50NBQxcXFOaOsfLV582a9+uqr17xox+bNm51QWf46cuSImjdvLunKVfnS09Pt/mQVERGho0ePOqu8fFOiRAm7q1FdunTJ7qzqmjVruuTnPCAgwPbzPHnypNLS0nTs2DHb9qNHj7rkRRwK67gLq8K6P1+zZo3ef/991a1bV1FRUVq/fr3Kly+vJk2a2Nb95SIOUGRkpDw8PJSYmKg//vhD99xzj23bsWPHVLp0aSdWl3+6dOkib29vpaam6ujRo3YXsoiLi1OJEiWcV1w+KawX7cj8T/+OO+6w+08/PDxckuv+p9+0aVMNGjRIH374oby9vTV8+HDVqlVLfn5+kq58v11xObDWrVurW7du6ty5s5YuXapOnTpp8ODBtsu0vvTSS2rWrJmzy8xzhXXchVVh3Z8nJCTYjcvb21tffPGFnn76aTVu3Fhz5851YnU5I9wWoKvXgStatKjd/WXLlrnk5fs6d+5s+3fm9bn/adGiRapVq1YBV5X/unfvrs6dO+s///mPmjZtqsDAQFksFlmtVq1evVoxMTGKjo52dpl5rrD+pz927Fi1bt1a1atXl8Vi0R133KHFixfbtv/999966aWXnFhh/njnnXeUnJysBQsW6KGHHtIHH3yg999/X61bt1ZqaqoaNWqkMWPGOLvMPFdYx11YFdb9+Z133qmdO3cqLCzM1ubh4aGFCxfq6aefvmUvM85qCXC6ixcvyt3dXUWKFHF2KXmuMF604+LFi4qOjtamTZvs/tMfMWKE7T/9zz77zCWPYkpXLkeZnJxc6Bfxv3z5slJTU21HrguLwjruwqAw7s+HDRumHTt2aOXKlVm2paWl6cknn9SyZcuUkZHhhOpyRrgFCgAX7eA/fQCuoTDtz9PS0nTp0qUcL1KRnp6uEydOqGLFigVc2bVxQhkKRFJSktavX6+9e/dm2Xb58mXNmTPHCVUVnNDQUNWvX1/169e37QiPHz+url27OrmyglOkSBH5+fm59LgL6+eccReucRdW+/bt06xZs5SSkqL69eurZMmSGjt2rLp27arvv//e2eXlCw8Pj2tefe3kyZMaPXp0AVaUS85cqgGFw++//24qVqxoLBaLcXNzM40aNTInT560bb9V18nLbzt27GDcLqSwfs4Zd+Ead2G1fPly4+XlZUqVKmWKFClili9fbsqUKWOioqJMZGSk8fDwyLK8Z2Fwq+7PC++EMBSYYcOGqUaNGtq2bZvOnTunQYMGqWHDhvrhhx90xx13OLu8fLN06dJrbj906FABVVKwCuu4C+vnnHEXrnEXVq+//rpeeuklvfnmm1qwYIE6dOigXr166a233pIkjRgxQm+//baaNGni5Erz1u26P2fOLfJdYGCg1qxZoxo1atja+vTpo6+//lpr166Vr6+vQkJClJ6e7sQq817m6gDX+opZLBbG7SIK6+eccReucRdW/v7+2r59uypXrqyMjAx5e3tr8+bNuu+++yRJu3fvVlRUlG0urqu4XffnzLlFvktKSspy1viUKVPUqlUrNWrUSH/88YeTKstfwcHBWrRokTIyMrK9/fLLL84uMV8U1nEX1s854/5/hWHcuBL4ihQpYrc+u5+fnxISEpxXVD65XffnhFvku6pVq2rbtm1Z2idNmqTWrVurVatWTqgq/9WpU+eaX/zr/TZ8uyqs4y6sn3PGbc/Vx11YVapUSQcOHLDd37hxo930k+PHjys4ONgZpeWr23V/TrhFvnviiSc0f/78bLdNnjxZ7du3vyW/HDfrpZdeUoMGDXLcXrlyZa1du7YAKyoYhXXchfVzzrizcuVxF1a9evWy+9N7eHi43ZH75cuXu9x8W+n23Z8z5xYAAAAugyO3AAAAcBmEWwAAALgMwi0AAABcBuEWAFyUxWLRl19+6ewyAKBAEW4BoAB06dJFFotFPXv2zLKtd+/eslgs6tKlS56+ZlxcnFq0aHHDjz9y5IgsFot27Nhhdz/z5ufnp3vuuUd9+vTR/v3786hqALg5hFsAKCAVKlTQggULlJSUZGu7fPmy5s+fny+XbA0KCpK3t3eeP++aNWsUFxen3377TTExMdq3b5/uvfdefffdd3n+WgDgKMItABSQ++67T3fccYcWL15sa1u8eLEqVKig2rVr2/VNTk5W//79VbZsWRUpUkQPPfSQtm7dKknKyMhQ+fLl9eGHH9o95pdffpHFYrFd7/3qaQl//vmn2rVrp5IlSyogIECtW7fWkSNHHB5HQECAgoKCdOedd6p169Zas2aN6tWrp27dut1yl+EEUPgQbgGgAD3//POaNWuW7f7MmTPVtWvXLP2GDh2qRYsWKTY2Vr/88osqV66s5s2b6+zZs3Jzc9MzzzyjTz/91O4x8+bNU/369XXnnXdmeb5Lly6pcePGKlasmH788UetX79exYoV08MPP6yUlJSbGpObm5sGDBigo0ePavv27Tf1XABwswi3AFCAnnvuOa1fv15HjhzR0aNH9fPPP+vZZ5+163Px4kVNmzZN7777rlq0aKHq1avro48+ko+Pj2bMmCFJ6tixo37++WcdPXpU0pWjuQsWLMjyXJkWLFggNzc3ffzxx6pRo4aqVaumWbNm6dixY/rhhx9uelxVq1aVpBs6EgwAecnj+l0AAHmldOnSevTRRxUbGytjjB599FGVLl3ars/BgweVmpqqhg0b2to8PT31wAMPaN++fZKk2rVrq2rVqpo/f75efvllrVu3TqdOnVLbtm2zfd3t27frwIED8vPzs2u/fPmyDh48eNPjyrzYpcViuennAoCbQbgFgALWtWtX9e3bV5I0ZcqULNtzCorGGLu2jh07at68eXr55Zc1b948NW/ePEtQzpSRkaE6depkmcogSWXKlLnhsWTKDN2hoaE3/VwAcDOYlgAABSxznmtKSoqaN2+eZXvlypXl5eWl9evX29pSU1O1bds2VatWzdbWoUMH7dq1S9u3b9cXX3yhjh075via9913n/bv36+yZcuqcuXKdjd/f/+bGk9GRoY++OADhYaGZjkxDgAKGuEWAAqYu7u79u3bp3379snd3T3Ldl9fX/Xq1UsvvfSSVqxYob1796p79+66dOmSunXrZusXGhqqBg0aqFu3bkpLS1Pr1q1zfM2OHTuqdOnSat26tX766ScdPnxY69at04ABA3TixAmH6j9z5oysVqsOHTqkpUuXKioqSlu2bNGMGTOyHQ8AFCSmJQCAExQvXvya299++21lZGToueee0/nz51W3bl2tXLlSJUuWtOvXsWNH9enTR506dZKPj0+Oz1e0aFH9+OOPGjZsmNq0aaPz58+rXLlyioyMvG4tV4uKirI9Z8WKFdW4cWNNnz5dlStXduh5ACA/WEzm5C4AAADgNse0BAAAALgMwi0AAABcBuEWAAAALoNwCwAAAJdBuAUAAIDLINwCAADAZRBuAQAA4DIItwAAAHAZhFsAAAC4DMItAAAAXAbhFgAAAC6DcAsAAACX8X8K1iI2tAGY0wAAAABJRU5ErkJggg==",
      "text/plain": [
       "<Figure size 800x400 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "top_movies = Mov['item_id'].value_counts().head(10)\n",
    "top_movies.plot(kind='bar', figsize=(8, 4), title='Top 10 Most Rated Movies (by item_id)', xlabel='Movie ID', ylabel='Number of Ratings', color='orange');"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "e6606e94-2b9f-41b3-8a24-4a24535ba3c3",
   "metadata": {},
   "source": [
    "This chart shows the most frequently rated movies. These could be popular or widely watched films."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 23,
   "id": "f9676ea7-588b-4b05-a578-298c48695c3c",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "image/png": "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W7YoLCzMqNmxY4cWL15sPGU3a9YsbdiwwVgfFham3bt3a/78+Zo4caIiIiKUm5urp59+2vTxAACAW9cXCk3vvvuu8ffRo0cD7gHq7OyUx+PR3/zN35jent/v/9wai8WikpISlZSUXLVmwIABWr9+vdavX3/VmtjYWG3fvv2a+xo2bJhefvnlz+0JAAD0PV8oNN19992yWCyyWCxXvAwXERFxzeACAADQW32h0HTy5En5/X59+ctf1sGDBzVkyBBjXXh4uOx2e8AlMQAAgFvFFwpNw4cPlyR9+umnN6QZAACAUNXt35774x//qL1796qxsbFLiPrnf/7n624MAAAglHQrNG3evFnf//73FRcXJ4fD0eWt2oQmAABwq+lWaFq+fLlWrFihxx57rKf7AQAACEnderllU1OTvvGNb/R0LwAAACGrW6HpG9/4hsrLy3u6FwAAgJDVrctzd9xxh374wx+qqqpKKSkp6t+/f8D6xYsX90hzAAAAoaJboennP/+5br/9dlVUVKiioiJgncViITQBAIBbTrdC08mTJ3u6DwAAgJDWrXuaAAAA+ppujTR997vfveb6X/ziF91qBgAAIFR1KzQ1NTUFzHd0dKi2tlbNzc1X/CFfAACA3q5boWnXrl1dln366aeaP3++vvzlL193UwAAAKGmx+5puu222/SP//iPWrt2bU9tEgAAIGT06I3g//M//6OLFy/25CYBAABCQrcuzy1ZsiRg3u/3q76+Xrt371ZeXl6PNAYAABBKuhWa3nnnnYD52267TUOGDNHq1as/98k6AACA3qhboenNN9/s6T4AAABCWrdC02fOnj2r48ePy2KxaNSoURoyZEhP9QUAABBSunUjeFtbm7773e8qISFB9957r772ta/J6XRq7ty5+vjjj3u6RwAAgKDrVmhasmSJKioq9NJLL6m5uVnNzc363e9+p4qKChUVFfV0jwAAAEHXrctzO3fu1G9+8xtNmjTJWPb1r39dERERmjNnjjZu3NhT/QEAAISEbo00ffzxx4qPj++y3G63c3kOAADckroVmlwul370ox/pk08+MZZduHBBP/7xj+VyuXqsOQAAgFDRrctz69atU1ZWloYOHapx48bJYrGopqZGVqtV5eXlPd0jAABA0HUrNKWkpOjEiRPavn273n//ffn9fn3zm9/Ut7/9bUVERPR0jwAAAEHXrdBUWlqq+Ph4FRQUBCz/xS9+obNnz+qxxx7rkeYAAABCRbfuadq0aZPuvPPOLsvvuusuPfPMM9fdFAAAQKjpVmhqaGhQQkJCl+VDhgxRfX39dTcFAAAQaroVmhITE/X22293Wf7222/L6XRed1MAAAChplv3NH3ve99TYWGhOjo6NGXKFEnS66+/rqVLl/JGcAAAcEvqVmhaunSpzp07p/nz56u9vV2SNGDAAD322GNatmxZjzYIAAAQCroVmiwWi37yk5/ohz/8oY4dO6aIiAiNHDlSVqu1p/sDAAAICd0KTZ+5/fbbdc899/RULwAAACGrWzeCAwAA9DWEJgAAABMITQAAACYQmgAAAEwgNAEAAJgQ1ND01ltvKScnR06nUxaLRS+88ELA+vz8fFksloApPT09oMbn82nRokWKi4tTZGSkZs2apdOnTwfUNDU1ye12y2azyWazye12q7m5OaDm1KlTysnJUWRkpOLi4rR48WLjHVQAAABBDU1tbW0aN26cNmzYcNWaGTNmqL6+3pheeeWVgPWFhYXatWuXysrKVFlZqdbWVmVnZ6uzs9Ooyc3NVU1NjTwejzwej2pqauR2u431nZ2dmjlzptra2lRZWamysjLt3LmTt5sDAADDdb2n6XplZWUpKyvrmjVWq1UOh+OK67xer5599llt27ZN06ZNkyRt375diYmJeu2115SZmaljx47J4/GoqqpKaWlpkqTNmzfL5XLp+PHjSkpKUnl5uY4ePaq6ujrjt/NWr16t/Px8rVixQtHR0Vfcv8/nk8/nM+ZbWlq+8DkAAAC9Q8jf07R3717Z7XaNGjVKBQUFamxsNNZVV1ero6NDGRkZxjKn06nk5GTt27dPkrR//37ZbDYjMElSenq6bDZbQE1ycnLAjw1nZmbK5/Opurr6qr2VlpYal/xsNpsSExN77LgBAEBoCenQlJWVpR07duiNN97Q6tWrdejQIU2ZMsUY3WloaFB4eLhiYmICPhcfH6+Ghgajxm63d9m23W4PqImPjw9YHxMTo/DwcKPmSpYtWyav12tMdXV113W8AAAgdAX18tznefjhh42/k5OTNX78eA0fPly7d+/Wgw8+eNXP+f1+WSwWY/7Sv6+n5nJWq5Xf2wMAoI8I6ZGmyyUkJGj48OE6ceKEJMnhcKi9vV1NTU0BdY2NjcbIkcPh0JkzZ7ps6+zZswE1l48oNTU1qaOjo8sIFAAA6Jt6VWj66KOPVFdXp4SEBElSamqq+vfvrz179hg19fX1qq2t1YQJEyRJLpdLXq9XBw8eNGoOHDggr9cbUFNbW6v6+nqjpry8XFarVampqTfj0AAAQIgL6uW51tZWffDBB8b8yZMnVVNTo9jYWMXGxqqkpEQPPfSQEhIS9OGHH+rxxx9XXFycHnjgAUmSzWbT3LlzVVRUpMGDBys2NlbFxcVKSUkxnqYbPXq0ZsyYoYKCAm3atEmSNG/ePGVnZyspKUmSlJGRoTFjxsjtdmvVqlU6d+6ciouLVVBQcNUn5wAAQN8S1NB0+PBhTZ482ZhfsmSJJCkvL08bN27UkSNH9Mtf/lLNzc1KSEjQ5MmT9atf/UpRUVHGZ9auXat+/fppzpw5unDhgqZOnaotW7YoLCzMqNmxY4cWL15sPGU3a9asgHdDhYWFaffu3Zo/f74mTpyoiIgI5ebm6umnn77RpwAAAPQSQQ1NkyZNkt/vv+r63//+95+7jQEDBmj9+vVav379VWtiY2O1ffv2a25n2LBhevnllz93fwAAoG/qVfc0AQAABAuhCQAAwARCEwAAgAmEJgAAABMITQAAACYQmgAAAEwgNAEAAJhAaAIAADCB0AQAAGACoQkAAMAEQhMAAIAJhCYAAAATCE0AAAAmEJoAAABMIDQBAACYQGgCAAAwgdAEAABgAqEJAADABEITAACACYQmAAAAEwhNAAAAJhCaAAAATCA0AQAAmEBoAgAAMIHQBAAAYAKhCQAAwARCEwAAgAmEJgAAABMITQAAACYQmgAAAEzoF+wGgGC7e3lJsFvotWp+UBLsFgDgpmGkCQAAwARCEwAAgAmEJgAAABMITQAAACYQmgAAAEwgNAEAAJhAaAIAADCB0AQAAGACoQkAAMCEoIamt956Szk5OXI6nbJYLHrhhRcC1vv9fpWUlMjpdCoiIkKTJk3Se++9F1Dj8/m0aNEixcXFKTIyUrNmzdLp06cDapqamuR2u2Wz2WSz2eR2u9Xc3BxQc+rUKeXk5CgyMlJxcXFavHix2tvbb8RhAwCAXiiooamtrU3jxo3Thg0brrj+qaee0po1a7RhwwYdOnRIDodD06dP1/nz542awsJC7dq1S2VlZaqsrFRra6uys7PV2dlp1OTm5qqmpkYej0cej0c1NTVyu93G+s7OTs2cOVNtbW2qrKxUWVmZdu7cqaKioht38AAAoFcJ6m/PZWVlKSsr64rr/H6/1q1bpyeeeEIPPvigJGnr1q2Kj4/X888/r0ceeURer1fPPvustm3bpmnTpkmStm/frsTERL322mvKzMzUsWPH5PF4VFVVpbS0NEnS5s2b5XK5dPz4cSUlJam8vFxHjx5VXV2dnE6nJGn16tXKz8/XihUrFB0dfRPOBgAACGUhe0/TyZMn1dDQoIyMDGOZ1WrVfffdp3379kmSqqur1dHREVDjdDqVnJxs1Ozfv182m80ITJKUnp4um80WUJOcnGwEJknKzMyUz+dTdXX1VXv0+XxqaWkJmAAAwK0pZENTQ0ODJCk+Pj5geXx8vLGuoaFB4eHhiomJuWaN3W7vsn273R5Qc/l+YmJiFB4ebtRcSWlpqXGflM1mU2Ji4hc8SgAA0FuEbGj6jMViCZj3+/1dll3u8por1Xen5nLLli2T1+s1prq6umv2BQAAeq+QDU0Oh0OSuoz0NDY2GqNCDodD7e3tampqumbNmTNnumz/7NmzATWX76epqUkdHR1dRqAuZbVaFR0dHTABAIBbU8iGphEjRsjhcGjPnj3Gsvb2dlVUVGjChAmSpNTUVPXv3z+gpr6+XrW1tUaNy+WS1+vVwYMHjZoDBw7I6/UG1NTW1qq+vt6oKS8vl9VqVWpq6g09TgAA0DsE9em51tZWffDBB8b8yZMnVVNTo9jYWA0bNkyFhYVauXKlRo4cqZEjR2rlypUaOHCgcnNzJUk2m01z585VUVGRBg8erNjYWBUXFyslJcV4mm706NGaMWOGCgoKtGnTJknSvHnzlJ2draSkJElSRkaGxowZI7fbrVWrVuncuXMqLi5WQUEBo0cAAEBSkEPT4cOHNXnyZGN+yZIlkqS8vDxt2bJFS5cu1YULFzR//nw1NTUpLS1N5eXlioqKMj6zdu1a9evXT3PmzNGFCxc0depUbdmyRWFhYUbNjh07tHjxYuMpu1mzZgW8GyosLEy7d+/W/PnzNXHiREVERCg3N1dPP/30jT4FAACglwhqaJo0aZL8fv9V11ssFpWUlKikpOSqNQMGDND69eu1fv36q9bExsZq+/bt1+xl2LBhevnllz+3ZwAA0DeF7D1NAAAAoYTQBAAAYAKhCQAAwARCEwAAgAmEJgAAABMITQAAACYQmgAAAEwgNAEAAJhAaAIAADCB0AQAAGACoQkAAMAEQhMAAIAJhCYAAAATCE0AAAAmEJoAAABMIDQBAACYQGgCAAAwgdAEAABgAqEJAADABEITAACACYQmAAAAEwhNAAAAJhCaAAAATCA0AQAAmEBoAgAAMIHQBAAAYAKhCQAAwARCEwAAgAmEJgAAABMITQAAACYQmgAAAEwgNAEAAJhAaAIAADChX7Ab6KvuXl4S7BZ6rZoflAS7BQBAH8RIEwAAgAmEJgAAABMITQAAACYQmgAAAEwgNAEAAJhAaAIAADCB0AQAAGBCSIemkpISWSyWgMnhcBjr/X6/SkpK5HQ6FRERoUmTJum9994L2IbP59OiRYsUFxenyMhIzZo1S6dPnw6oaWpqktvtls1mk81mk9vtVnNz8804RAAA0EuEdGiSpLvuukv19fXGdOTIEWPdU089pTVr1mjDhg06dOiQHA6Hpk+frvPnzxs1hYWF2rVrl8rKylRZWanW1lZlZ2ers7PTqMnNzVVNTY08Ho88Ho9qamrkdrtv6nECAIDQFvJvBO/Xr1/A6NJn/H6/1q1bpyeeeEIPPvigJGnr1q2Kj4/X888/r0ceeURer1fPPvustm3bpmnTpkmStm/frsTERL322mvKzMzUsWPH5PF4VFVVpbS0NEnS5s2b5XK5dPz4cSUlJV21N5/PJ5/PZ8y3tLT05KEDAIAQEvIjTSdOnJDT6dSIESP0zW9+U3/6058kSSdPnlRDQ4MyMjKMWqvVqvvuu0/79u2TJFVXV6ujoyOgxul0Kjk52ajZv3+/bDabEZgkKT09XTabzai5mtLSUuOSns1mU2JiYo8dNwAACC0hHZrS0tL0y1/+Ur///e+1efNmNTQ0aMKECfroo4/U0NAgSYqPjw/4THx8vLGuoaFB4eHhiomJuWaN3W7vsm+73W7UXM2yZcvk9XqNqa6urtvHCgAAQltIX57Lysoy/k5JSZHL5dJXvvIVbd26Venp6ZIki8US8Bm/399l2eUur7lSvZntWK1WWa3Wzz0OAADQ+4X0SNPlIiMjlZKSohMnThj3OV0+GtTY2GiMPjkcDrW3t6upqemaNWfOnOmyr7Nnz3YZxQIAAH1XrwpNPp9Px44dU0JCgkaMGCGHw6E9e/YY69vb21VRUaEJEyZIklJTU9W/f/+Amvr6etXW1ho1LpdLXq9XBw8eNGoOHDggr9dr1AAAAIT05bni4mLl5ORo2LBhamxs1PLly9XS0qK8vDxZLBYVFhZq5cqVGjlypEaOHKmVK1dq4MCBys3NlSTZbDbNnTtXRUVFGjx4sGJjY1VcXKyUlBTjabrRo0drxowZKigo0KZNmyRJ8+bNU3Z29jWfnAMAAH1LSIem06dP61vf+pb+8pe/aMiQIUpPT1dVVZWGDx8uSVq6dKkuXLig+fPnq6mpSWlpaSovL1dUVJSxjbVr16pfv36aM2eOLly4oKlTp2rLli0KCwszanbs2KHFixcbT9nNmjVLGzZsuLkHCwAAQlpIh6aysrJrrrdYLCopKVFJSclVawYMGKD169dr/fr1V62JjY3V9u3bu9smAADoA3rVPU0AAADBQmgCAAAwgdAEAABgAqEJAADABEITAACACYQmAAAAEwhNAAAAJhCaAAAATCA0AQAAmEBoAgAAMIHQBAAAYAKhCQAAwARCEwAAgAmEJgAAABMITQAAACYQmgAAAEwgNAEAAJhAaAIAADCB0AQAAGACoQkAAMAEQhMAAIAJhCYAAAATCE0AAAAmEJoAAABMIDQBAACYQGgCAAAwgdAEAABgAqEJAADABEITAACACYQmAAAAEwhNAAAAJhCaAAAATCA0AQAAmEBoAgAAMIHQBAAAYAKhCQAAwARCEwAAgAmEJgAAABMITQAAACYQmgAAAEwgNF3mZz/7mUaMGKEBAwYoNTVVf/jDH4LdEgAACAGEpkv86le/UmFhoZ544gm98847+trXvqasrCydOnUq2K0BAIAgIzRdYs2aNZo7d66+973vafTo0Vq3bp0SExO1cePGYLcGAACCrF+wGwgV7e3tqq6u1j/90z8FLM/IyNC+ffuu+Bmfzyefz2fMe71eSVJLS8vn7q/zE9/n1uDKzJzfL4Lvovv4LkIH30Vo6cnvg+/i+pj5Lj6r8fv91y70w+/3+/3/93//55fkf/vttwOWr1ixwj9q1KgrfuZHP/qRXxITExMTExPTLTDV1dVdMysw0nQZi8USMO/3+7ss+8yyZcu0ZMkSY/7TTz/VuXPnNHjw4Kt+JtS1tLQoMTFRdXV1io6ODnY7fRrfRWjh+wgdfBeh41b5Lvx+v86fPy+n03nNOkLT/xMXF6ewsDA1NDQELG9sbFR8fPwVP2O1WmW1WgOWDRo06Ea1eFNFR0f36v8AbiV8F6GF7yN08F2Ejlvhu7DZbJ9bw43g/094eLhSU1O1Z8+egOV79uzRhAkTgtQVAAAIFYw0XWLJkiVyu90aP368XC6Xfv7zn+vUqVN69NFHg90aAAAIMkLTJR5++GF99NFH+pd/+RfV19crOTlZr7zyioYPHx7s1m4aq9WqH/3oR10uO+Lm47sILXwfoYPvInT0te/C4vd/3vN1AAAA4J4mAAAAEwhNAAAAJhCaAAAATCA0AQAAmEBogiTprbfeUk5OjpxOpywWi1544YVgt9RnlZaW6p577lFUVJTsdrtmz56t48ePB7utPmnjxo0aO3as8eI+l8ulV199NdhtQX/978RisaiwsDDYrfRJJSUlslgsAZPD4Qh2WzccoQmSpLa2No0bN04bNmwIdit9XkVFhRYsWKCqqirt2bNHFy9eVEZGhtra2oLdWp8zdOhQPfnkkzp8+LAOHz6sKVOm6P7779d7770X7Nb6tEOHDunnP/+5xo4dG+xW+rS77rpL9fX1xnTkyJFgt3TD8Z4mSJKysrKUlZUV7DYgyePxBMw/99xzstvtqq6u1r333hukrvqmnJycgPkVK1Zo48aNqqqq0l133RWkrvq21tZWffvb39bmzZu1fPnyYLfTp/Xr169PjC5dipEmIMR5vV5JUmxsbJA76ds6OztVVlamtrY2uVyuYLfTZy1YsEAzZ87UtGnTgt1Kn3fixAk5nU6NGDFC3/zmN/WnP/0p2C3dcIw0ASHM7/dryZIl+upXv6rk5ORgt9MnHTlyRC6XS5988oluv/127dq1S2PGjAl2W31SWVmZ/vu//1uHDh0Kdit9Xlpamn75y19q1KhROnPmjJYvX64JEybovffe0+DBg4Pd3g1DaAJC2MKFC/Xuu++qsrIy2K30WUlJSaqpqVFzc7N27typvLw8VVRUEJxusrq6Ov3DP/yDysvLNWDAgGC30+ddejtHSkqKXC6XvvKVr2jr1q1asmRJEDu7sQhNQIhatGiRXnzxRb311lsaOnRosNvps8LDw3XHHXdIksaPH69Dhw7ppz/9qTZt2hTkzvqW6upqNTY2KjU11VjW2dmpt956Sxs2bJDP51NYWFgQO+zbIiMjlZKSohMnTgS7lRuK0ASEGL/fr0WLFmnXrl3au3evRowYEeyWcAm/3y+fzxfsNvqcqVOndnk66zvf+Y7uvPNOPfbYYwSmIPP5fDp27Ji+9rWvBbuVG4rQBEl/fSLlgw8+MOZPnjypmpoaxcbGatiwYUHsrO9ZsGCBnn/+ef3ud79TVFSUGhoaJEk2m00RERFB7q5vefzxx5WVlaXExESdP39eZWVl2rt3b5cnHHHjRUVFdbmvLzIyUoMHD+Z+vyAoLi5WTk6Ohg0bpsbGRi1fvlwtLS3Ky8sLdms3FKEJkqTDhw9r8uTJxvxn16Tz8vK0ZcuWIHXVN23cuFGSNGnSpIDlzz33nPLz829+Q33YmTNn5Ha7VV9fL5vNprFjx8rj8Wj69OnBbg0IqtOnT+tb3/qW/vKXv2jIkCFKT09XVVWVhg8fHuzWbiiL3+/3B7sJAACAUMd7mgAAAEwgNAEAAJhAaAIAADCB0AQAAGACoQkAAMAEQhMAAIAJhCYAAAATCE0AAAAmEJoAwIQvfelLWrduXbDbABBEhCYAuMSWLVs0aNCgLssPHTqkefPm3fyGAIQMfnsOQJ/R3t6u8PDwbn12yJAhPdwNgN6GkSYAt6xJkyZp4cKFWrJkieLi4jR9+nStWbNGKSkpioyMVGJioubPn6/W1lZJ0t69e/Wd73xHXq9XFotFFotFJSUlkrpenrNYLPqP//gPPfDAAxo4cKBGjhypF198MWD/L774okaOHKmIiAhNnjxZW7dulcViUXNz8006AwB6EqEJwC1t69at6tevn95++21t2rRJt912m/7t3/5NtbW12rp1q9544w0tXbpUkjRhwgStW7dO0dHRqq+vV319vYqLi6+67R//+MeaM2eO3n33XX3961/Xt7/9bZ07d06S9OGHH+rv/u7vNHv2bNXU1OiRRx7RE088cVOOGcCNweU5ALe0O+64Q0899ZQxf+eddxp/jxgxQv/6r/+q73//+/rZz36m8PBw2Ww2WSwWORyOz912fn6+vvWtb0mSVq5cqfXr1+vgwYOaMWOGnnnmGSUlJWnVqlWSpKSkJNXW1mrFihU9fIQAbhZCE4Bb2vjx4wPm33zzTa1cuVJHjx5VS0uLLl68qE8++URtbW2KjIz8QtseO3as8XdkZKSioqLU2NgoSTp+/LjuueeegPq//du/7eZRAAgFXJ4DcEu7NAj97//+r77+9a8rOTlZO3fuVHV1tf793/9dktTR0fGFt92/f/+AeYvFok8//VSS5Pf7ZbFYAtb7/f4vvA8AoYORJgB9xuHDh3Xx4kWtXr1at9321//P+Otf/zqgJjw8XJ2dnde9rzvvvFOvvPJKl/0D6L0YaQLQZ3zlK1/RxYsXtX79ev3pT3/Stm3b9MwzzwTUfOlLX1Jra6tef/11/eUvf9HHH3/crX098sgjev/99/XYY4/pj3/8o379619ry5YtktRlBApA70BoAtBn3H333VqzZo1+8pOfKDk5WTt27FBpaWlAzYQJE/Too4/q4Ycf1pAhQwJuIv8iRowYod/85jf67W9/q7Fjx2rjxo3G03NWq/W6jwXAzWfxc5EdAG6KFStW6JlnnlFdXV2wWwHQDdzTBAA3yM9+9jPdc889Gjx4sN5++22tWrVKCxcuDHZbALqJ0AQAN8iJEye0fPlynTt3TsOGDVNRUZGWLVsW7LYAdBOX5wAAAEzgRnAAAAATCE0AAAAmEJoAAABMIDQBAACYQGgCAAAwgdAEAABgAqEJAADABEITAACACf8fURMYqgxhevQAAAAASUVORK5CYII=",
      "text/plain": [
       "<Figure size 640x480 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "sns.countplot(data=Mov, x='rating', palette='viridis',hue =1);"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "f27556f5-cf69-4485-890f-9af88019b775",
   "metadata": {},
   "source": [
    "Most users gave ratings between 3 and 4 stars, which is common in recommender systems. Lower ratings (1 or 2) are less frequent."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 26,
   "id": "9849f057-efee-420a-8f40-7a6bee5ac52b",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "image/png": "iVBORw0KGgoAAAANSUhEUgAAA2QAAAHqCAYAAABrzY1JAAAAOXRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjkuMiwgaHR0cHM6Ly9tYXRwbG90bGliLm9yZy8hTgPZAAAACXBIWXMAAA9hAAAPYQGoP6dpAABGSklEQVR4nO3deVhWdf7/8dfNKiLcAgpIoWIiimiZTghWauJSopXN2ESRjuaSpaGSZTUpLZp7iy3qjJmWkaVNi8VgZTYObkNRWupk4TaCuOCNCwLC+f3R1/PrFjRA8Bg8H9d1X1fnc973fd7nvrs8vvycxWYYhiEAAAAAwCXnYnUDAAAAAFBfEcgAAAAAwCIEMgAAAACwCIEMAAAAACxCIAMAAAAAixDIAAAAAMAiBDIAAAAAsAiBDAAAAAAsQiADAAAAAIsQyADgMrJkyRLZbDY1aNBAe/bsKbe+R48eioqKsqAz6csvv5TNZtN7771nyfaravfu3erfv7/8/f1ls9mUlJR03tqWLVvKZrOZL29vb1177bWaP3++DMOo1vYzMjI0depUHTt2rNy6Hj16qEePHtX63Lru3Xfflc1m00svvVTh+pEjR8rT01PffffdJe4MAGoHgQwALkNFRUV64oknrG7jd238+PHatGmTFi9erA0bNmj8+PEXrO/WrZs2bNigDRs2aNmyZWrYsKHGjh2r6dOnV2v7GRkZSklJqTCQvfLKK3rllVeq9bl13Z/+9CclJCTo0Ucf1a5du5zWpaena9GiRUpJSVHHjh0t6hAAahaBDAAuQ/369dPy5cv17bffWt3KJVdYWFjtWalf27Ztm6677jrddttt6tq1q1q0aHHB+saNG6tr167q2rWrBg0apE8++UR2u10LFiy46F7OFRkZqcjIyBr/3N+TkpISnTlzpsJ18+fPV+PGjTV06FCVlZVJkgoKCnTfffcpJiZGDz/88CXp8dSpU5dkOwDqNwIZAFyGJk2apICAAD3yyCMXrNu9e7dsNpuWLFlSbp3NZtPUqVPN5alTp8pms+m7777Tn/70J9ntdvn7+2vChAk6c+aMdu7cqX79+snHx0ctW7bUzJkzK9zm6dOnNWHCBAUHB8vLy0vdu3fXN998U67uP//5jwYOHCh/f381aNBAnTp10ooVK5xqzp6imZ6ermHDhqlp06Zq2LChioqKzrvPe/fu1T333KPAwEB5enqqXbt2mjNnjvkX97OnVu7atUuffvqpeRri7t27L/hdnsvX11dt2rTRwYMHncbXrFmjW2+9VVdeeaUaNGig1q1ba9SoUTp8+LBZM3XqVDM0hIWFmT18+eWXksqfsnj2d5w9e7bmzp2rsLAwNWrUSDExMdq4cWO53hYtWqQ2bdrI09NTkZGRWr58uYYOHaqWLVs61b366qu6+uqr1ahRI/n4+Kht27Z67LHHLrjfZ3uZOXOmnn32WTVv3lwNGjRQly5d9Pnnn5er//HHH5WQkOD0e7z88stONWd/k2XLlmnixIm64oor5OnpWW4G7Cw/Pz/9/e9/17///W/NmzdP0i8znkeOHNEbb7whV1dXFRQUKDk5WWFhYfLw8NAVV1yhpKQknTx50umzXn75Zd14440KDAyUt7e3OnTooJkzZ6qkpMSp7uzpwF999ZViY2PVsGFDDRs27ILfFQDUBDerGwAAlOfj46MnnnhCDz30kL744gvddNNNNfbZgwcP1j333KNRo0ZpzZo15l9OP/vsM40ZM0bJyclavny5HnnkEbVu3VqDBg1yev9jjz2ma6+9Vn/729/kcDg0depU9ejRQ998841atWolSVq7dq369eun6Ohovfbaa7Lb7UpNTdWdd96pU6dOaejQoU6fOWzYMPXv31/Lli3TyZMn5e7uXmHvhw4dUmxsrIqLi/X000+rZcuW+vjjj5WcnKyffvpJr7zyiq699lpt2LBBt99+u6666irNnj1bktSsWbMqfU9nzpzRvn371KZNG6fxn376STExMbrvvvtkt9u1e/duzZ07V9dff722bt0qd3d33XfffTp69KheeuklrVq1ytz2b82Kvfzyy2rbtq2ef/55SdJf//pX3XLLLcrOzpbdbpckLVy4UKNGjdIdd9yhefPmyeFwKCUlpVyITU1N1ZgxYzR27FjNnj1bLi4u2rVrl3744YdK7f/8+fPVokULPf/88yorK9PMmTN18803a926dYqJiZEk/fDDD4qNjVXz5s01Z84cBQcH65///KfGjRunw4cPa8qUKU6fOXnyZMXExOi1116Ti4uLAgMDz7v9fv36adSoUXriiSfk4uKixYsXa/78+QoPD9epU6fUvXt37d+/X4899pg6duyo77//Xk8++aS2bt2qzz77TDabzfy9EhISzOD27bff6tlnn9WOHTu0ePFip23m5OTonnvu0aRJkzRt2jS5uPDv1gAuAQMAcNl4/fXXDUnGli1bjKKiIqNVq1ZGly5djLKyMsMwDKN79+5G+/btzfrs7GxDkvH666+X+yxJxpQpU8zlKVOmGJKMOXPmONVdc801hiRj1apV5lhJSYnRtGlTY9CgQebY2rVrDUnGtddea/ZjGIaxe/duw93d3bjvvvvMsbZt2xqdOnUySkpKnLYVHx9vNGvWzCgtLXXa33vvvbdS38+jjz5qSDI2bdrkNH7//fcbNpvN2LlzpznWokULo3///pX63BYtWhi33HKLUVJSYpSUlBh79uwxRowYYbi7uxsff/zxed9XVlZm1ksyPvjgA3PdrFmzDElGdnZ2ufd1797d6N69u7l89nfs0KGDcebMGXN88+bNhiTj7bffNgzDMEpLS43g4GAjOjra6fP27NljuLu7Gy1atDDHHnzwQaNx48aV2v9fO9tLSEiIUVhYaI4XFBQY/v7+RlxcnDnWt29f48orrzQcDofTZzz44INGgwYNjKNHjxqG8f//37nxxhur1Mvx48eNVq1aGZKMuLg48/+76dOnGy4uLsaWLVuc6t977z1DkvHJJ59U+HmlpaVGSUmJsXTpUsPV1dXszzB++U0kGZ9//nmVegSAi8U//QDAZcrDw0PPPPOM/vOf/5Q71e9ixMfHOy23a9dONptNN998sznm5uam1q1bV3inx4SEBHP2QZJatGih2NhYrV27VpK0a9cu7dixQ3fffbekX2aazr5uueUW5eTkaOfOnU6feccdd1Sq9y+++EKRkZG67rrrnMaHDh0qwzD0xRdfVOpzKvLJJ5/I3d1d7u7uatGihRYtWqSXXnpJ/fv3d6rLy8vT6NGjFRoaKjc3N7NekrZv317t7UtS//795erqai6fvXHF2d9h586dys3N1eDBg53e17x5c3Xr1s1p7LrrrtOxY8d011136YMPPnA6pbIyBg0apAYNGpjLPj4+GjBggL766iuVlpbq9OnT+vzzz3X77berYcOG5X7n06dPlzvdsrK/81mNGjXSpEmTJEkpKSnm/3cff/yxoqKidM011zhtt2/fvk6nhkrSN998o4EDByogIECurq5yd3fXvffeq9LSUv33v/912p6fn1+NzkYDQGUQyADgMvbnP/9Z1157rR5//PFy17xUl7+/v9Oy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KXEsAKqHGTIAtebbb7/Vtddeq9LSUqtbAQBYhGMBcGHMJwOotg8//PCC63/++edL1AkAwCocC4CLwwwZgGpzcXGRzWbThf4Ysdls/KsoANRhHAuAi8M1ZACqrVmzZlq5cqXKysoqfH399ddWtwgAqGUcC4CLQyADUG2dO3e+4IH2t/7FFADw+8exALg4XEMGoNoefvhhnTx58rzrW7durbVr117CjgAAlxrHAuDicA0ZAAAAAFiEUxYBAAAAwCIEMgAAAACwCIEMAAAAACxCIAMAAAAAixDIAACogGEYiouLU9++fcute+WVV2S327V3714LOgMA1CUEMgAAKmCz2fT6669r06ZNWrBggTmenZ2tRx55RC+88IKaN29eo9ssKSmp0c8DAFz+CGQAAJxHaGioXnjhBSUnJys7O1uGYWj48OHq1auXrrvuOt1yyy1q1KiRgoKClJiYqMOHD5vvTUtL0/XXX6/GjRsrICBA8fHx+umnn8z1u3fvls1m04oVK9SjRw81aNBAb775phW7CQCwEM8hAwDgN9x22206duyY7rjjDj399NPasmWLunTpohEjRujee+9VYWGhHnnkEZ05c0ZffPGFJGnlypWy2Wzq0KGDTp48qSeffFK7d+9WVlaWXFxctHv3boWFhally5aaM2eOOnXqJE9PT4WEhFi8twCAS4lABgDAb8jLy1NUVJSOHDmi9957T9988402bdqkf/7zn2bN/v37FRoaqp07d6pNmzblPuPQoUMKDAzU1q1bFRUVZQay559/Xg899NCl3B0AwGWEUxYBAPgNgYGBGjlypNq1a6fbb79dmZmZWrt2rRo1amS+2rZtK0nmaYk//fSTEhIS1KpVK/n6+iosLEySyt0IpEuXLpd2ZwAAlxU3qxsAAOD3wM3NTW5uvxw2y8rKNGDAAM2YMaNcXbNmzSRJAwYMUGhoqBYtWqSQkBCVlZUpKipKxcXFTvXe3t613zwA4LJFIAMAoIquvfZarVy5Ui1btjRD2q8dOXJE27dv14IFC3TDDTdIktavX3+p2wQA/A5wyiIAAFX0wAMP6OjRo7rrrru0efNm/fzzz0pPT9ewYcNUWloqPz8/BQQEaOHChdq1a5e++OILTZgwweq2AQCXIQIZAABVFBISon//+98qLS1V3759FRUVpYceekh2u10uLi5ycXFRamqqMjMzFRUVpfHjx2vWrFlWtw0AuAxxl0UAAAAAsAgzZAAAAABgEQIZAAAAAFiEQAYAAAAAFiGQAQAAAIBFCGQAAAAAYBECGQAAAABYhEAGAAAAABYhkAEAAACARQhkAAAAAGARAhkAAAAAWIRABgAAAAAWIZABAAAAgEX+H/TaHT4VLNNxAAAAAElFTkSuQmCC",
      "text/plain": [
       "<Figure size 1000x500 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "Mov['timestamp'] = pd.to_datetime(Mov['timestamp'], unit='s')\n",
    "Mov['year'] = Mov['timestamp'].dt.year\n",
    "\n",
    "ratings_per_year = Mov['year'].value_counts().sort_index()\n",
    "ratings_per_year.plot(kind='bar', figsize=(10, 5), title='Number of Ratings per Year', xlabel='Year', ylabel='Ratings Count', color='green');"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "a76de3b5-0c35-4548-85f6-e867efb6d157",
   "metadata": {},
   "source": [
    "This shows how the activity changed over time. You might observe spikes or drops that reflect user engagement trends."
   ]
  },
  {
   "cell_type": "markdown",
   "id": "0d2ad5af-f448-4c55-8479-3f8deb874f7d",
   "metadata": {},
   "source": [
    "## Movie Recommendation Model"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "3bc2ef3a-615f-4fa9-b65e-f593c51fbcff",
   "metadata": {},
   "source": [
    "pip install scikit-surprise تم التحميل"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 37,
   "id": "57d8653c-a504-4325-bb98-981d607b1b2e",
   "metadata": {},
   "outputs": [],
   "source": [
    "#اعداد البيانات للنموذج\n",
    "from surprise import Dataset, Reader\n",
    "from surprise.model_selection import train_test_split\n",
    "from surprise import SVD\n",
    "from surprise import accuracy\n",
    "\n",
    "# Step 1: Load your Mov dataframe\n",
    "# Ensure 'user_id', 'item_id', and 'rating' are available\n",
    "\n",
    "# Step 2: Create Reader and Dataset\n",
    "reader = Reader(rating_scale=(1, 5))\n",
    "data = Dataset.load_from_df(Mov[['user_id', 'item_id', 'rating']], reader)\n",
    "\n",
    "# Step 3: Split the data\n",
    "trainset, testset = train_test_split(data, test_size=0.2, random_state=42)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 39,
   "id": "a576eaaf-1890-4a36-905d-36f8f68efd26",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "RMSE: 0.9315\n",
      "RMSE: 0.9315\n"
     ]
    }
   ],
   "source": [
    "#تدريب النموذج باستخدام خوارزمية SVD\n",
    "# Build and train the model\n",
    "model = SVD()\n",
    "model.fit(trainset)\n",
    "\n",
    "# Predict on the test set\n",
    "predictions = model.test(testset)\n",
    "\n",
    "# Evaluate the model\n",
    "rmse = accuracy.rmse(predictions)\n",
    "print(f'RMSE: {rmse:.4f}')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 63,
   "id": "f653f757-3c26-40d2-a040-ff8a34dceaee",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Top 10 movie recommendations for user 10\n",
      "Movie ID: 169, Predicted Rating: 4.85\n",
      "Movie ID: 318, Predicted Rating: 4.82\n",
      "Movie ID: 408, Predicted Rating: 4.79\n",
      "Movie ID: 190, Predicted Rating: 4.73\n",
      "Movie ID: 923, Predicted Rating: 4.70\n",
      "Movie ID: 251, Predicted Rating: 4.69\n",
      "Movie ID: 515, Predicted Rating: 4.68\n",
      "Movie ID: 1137, Predicted Rating: 4.68\n",
      "Movie ID: 963, Predicted Rating: 4.67\n",
      "Movie ID: 316, Predicted Rating: 4.65\n"
     ]
    }
   ],
   "source": [
    "# الحصول على توصيات لمستخدم معيّن\n",
    "# Choose a user ID\n",
    "user_id = 10\n",
    "\n",
    "# Get all movie IDs\n",
    "all_movie_ids = Mov['item_id'].unique()\n",
    "\n",
    "# Get movies the user has already rated\n",
    "user_movies = Mov[Mov['user_id'] == user_id]['item_id'].tolist()\n",
    "\n",
    "# Filter out already rated movies\n",
    "unwatched = [movie for movie in all_movie_ids if movie not in user_movies]\n",
    "\n",
    "# Predict scores for unwatched movies\n",
    "predicted_ratings = [ (movie, model.predict(user_id, movie).est) for movie in unwatched ]\n",
    "\n",
    "# Sort by highest predicted rating\n",
    "top_recommendations = sorted(predicted_ratings, key=lambda x: x[1], reverse=True)[:10]\n",
    "\n",
    "# Show top 10 recommendations\n",
    "print(\"Top 10 movie recommendations for user\", user_id)\n",
    "for movie_id, score in top_recommendations:\n",
    "    print(f\"Movie ID: {movie_id}, Predicted Rating: {score:.2f}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 81,
   "id": "fc7dbb56-9d6d-4e78-b770-73c2e1cb2138",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/html": [
       "<div>\n",
       "<style scoped>\n",
       "    .dataframe tbody tr th:only-of-type {\n",
       "        vertical-align: middle;\n",
       "    }\n",
       "\n",
       "    .dataframe tbody tr th {\n",
       "        vertical-align: top;\n",
       "    }\n",
       "\n",
       "    .dataframe thead th {\n",
       "        text-align: right;\n",
       "    }\n",
       "</style>\n",
       "<table border=\"1\" class=\"dataframe\">\n",
       "  <thead>\n",
       "    <tr style=\"text-align: right;\">\n",
       "      <th></th>\n",
       "      <th>item_id</th>\n",
       "      <th>title</th>\n",
       "    </tr>\n",
       "  </thead>\n",
       "  <tbody>\n",
       "    <tr>\n",
       "      <th>0</th>\n",
       "      <td>1</td>\n",
       "      <td>Toy Story (1995)</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>1</th>\n",
       "      <td>2</td>\n",
       "      <td>GoldenEye (1995)</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>2</th>\n",
       "      <td>3</td>\n",
       "      <td>Four Rooms (1995)</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>3</th>\n",
       "      <td>4</td>\n",
       "      <td>Get Shorty (1995)</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>4</th>\n",
       "      <td>5</td>\n",
       "      <td>Copycat (1995)</td>\n",
       "    </tr>\n",
       "  </tbody>\n",
       "</table>\n",
       "</div>"
      ],
      "text/plain": [
       "   item_id              title\n",
       "0        1   Toy Story (1995)\n",
       "1        2   GoldenEye (1995)\n",
       "2        3  Four Rooms (1995)\n",
       "3        4  Get Shorty (1995)\n",
       "4        5     Copycat (1995)"
      ]
     },
     "execution_count": 81,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "movie_titles = pd.read_csv('/Users/hayaalbuhaisi/Desktop/AIP/Recom Sys/Movie_Id_Titles.csv.xls') \n",
    "movie_titles.columns\n",
    "movie_titles.head()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 83,
   "id": "d0f58eb3-a9f6-4cf1-8442-6bb28de3d73a",
   "metadata": {},
   "outputs": [],
   "source": [
    "user_id = 10\n",
    "all_movie_ids = Mov['item_id'].unique()\n",
    "user_movies = Mov[Mov['user_id'] == user_id]['item_id'].tolist()\n",
    "unwatched = [movie for movie in all_movie_ids if movie not in user_movies]\n",
    "predicted_ratings = [(movie, model.predict(user_id, movie).est) for movie in unwatched]\n",
    "top_recommendations = sorted(predicted_ratings, key=lambda x: x[1], reverse=True)[:10]"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 87,
   "id": "14b3704a-e234-450b-8072-3a8ff421d151",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/html": [
       "<div>\n",
       "<style scoped>\n",
       "    .dataframe tbody tr th:only-of-type {\n",
       "        vertical-align: middle;\n",
       "    }\n",
       "\n",
       "    .dataframe tbody tr th {\n",
       "        vertical-align: top;\n",
       "    }\n",
       "\n",
       "    .dataframe thead th {\n",
       "        text-align: right;\n",
       "    }\n",
       "</style>\n",
       "<table border=\"1\" class=\"dataframe\">\n",
       "  <thead>\n",
       "    <tr style=\"text-align: right;\">\n",
       "      <th></th>\n",
       "      <th>title</th>\n",
       "      <th>predicted_rating</th>\n",
       "    </tr>\n",
       "  </thead>\n",
       "  <tbody>\n",
       "    <tr>\n",
       "      <th>0</th>\n",
       "      <td>Wrong Trousers, The (1993)</td>\n",
       "      <td>4.851561</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>1</th>\n",
       "      <td>Schindler's List (1993)</td>\n",
       "      <td>4.817842</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>2</th>\n",
       "      <td>Close Shave, A (1995)</td>\n",
       "      <td>4.790237</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>3</th>\n",
       "      <td>Henry V (1989)</td>\n",
       "      <td>4.727124</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>4</th>\n",
       "      <td>Raise the Red Lantern (1991)</td>\n",
       "      <td>4.695578</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>5</th>\n",
       "      <td>Shall We Dance? (1996)</td>\n",
       "      <td>4.692544</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>6</th>\n",
       "      <td>Boot, Das (1981)</td>\n",
       "      <td>4.680731</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>7</th>\n",
       "      <td>Beautiful Thing (1996)</td>\n",
       "      <td>4.680453</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>8</th>\n",
       "      <td>Some Folks Call It a Sling Blade (1993)</td>\n",
       "      <td>4.670147</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>9</th>\n",
       "      <td>As Good As It Gets (1997)</td>\n",
       "      <td>4.652191</td>\n",
       "    </tr>\n",
       "  </tbody>\n",
       "</table>\n",
       "</div>"
      ],
      "text/plain": [
       "                                     title  predicted_rating\n",
       "0               Wrong Trousers, The (1993)          4.851561\n",
       "1                  Schindler's List (1993)          4.817842\n",
       "2                    Close Shave, A (1995)          4.790237\n",
       "3                           Henry V (1989)          4.727124\n",
       "4             Raise the Red Lantern (1991)          4.695578\n",
       "5                   Shall We Dance? (1996)          4.692544\n",
       "6                         Boot, Das (1981)          4.680731\n",
       "7                   Beautiful Thing (1996)          4.680453\n",
       "8  Some Folks Call It a Sling Blade (1993)          4.670147\n",
       "9                As Good As It Gets (1997)          4.652191"
      ]
     },
     "execution_count": 87,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "recommendation_df = pd.DataFrame(top_recommendations, columns=['item_id', 'predicted_rating'])\n",
    "merged = recommendation_df.merge(movie_titles, on='item_id')\n",
    "merged[['title', 'predicted_rating']].head(10)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "fbf5ece5-5724-4131-b78e-e5016f328d86",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python [conda env:base] *",
   "language": "python",
   "name": "conda-base-py"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.12.7"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
