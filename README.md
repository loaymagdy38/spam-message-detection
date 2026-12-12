# spam-message-detection
An NLP-based spam message detection system using Machine Learning, Multinomial Naive Bayes, CountVectorizer, TF-IDF, and an interactive Streamlit application for real-time and batch message classification.
# 📩 Spam Message Detection using Machine Learning

## 📌 Project Overview

This project focuses on building a Machine Learning model to automatically detect whether a text message is **Spam** or **Ham (Not Spam)**.

The project applies Natural Language Processing (NLP) techniques to transform text messages into numerical features, then trains and evaluates Multinomial Naive Bayes classifiers using two different text vectorization techniques.

A Streamlit-based interface is also included in the project files to provide an interactive experience for checking individual messages and analyzing multiple messages in batches.

## 🎯 Project Objectives

- Build a Machine Learning model to classify text messages as Spam or Ham.
- Apply NLP text vectorization techniques.
- Compare CountVectorizer and TfidfVectorizer.
- Evaluate model performance using multiple classification metrics.
- Save the trained model and vectorizer using Pickle.
- Provide an interactive interface for spam detection.

## 📊 Dataset

The project uses a dataset named `spam.csv`, containing **5,572 text messages** and two main columns:

| Column | Description |
|---|---|
| Category | Message classification (spam or ham) |
| Message | Actual text message |

### Data Preparation
- Checked missing values.
- Identified and removed 415 duplicate records.
- Explored the distribution of Spam and Ham messages.
- Split the dataset into 80% training and 20% testing data.
- Used stratified sampling to preserve class distribution.

## ⚙️ Machine Learning Workflow

### 1. Exploratory Data Analysis (EDA)
- Dataset information and statistical analysis.
- Class distribution visualization.
- Missing values and duplicate detection.

### 2. Text Vectorization

Two different feature extraction techniques were implemented:

**CountVectorizer**
- Converts text into numerical word-count features.
- Represents how frequently words appear in each message.

**TfidfVectorizer**
- Converts text into TF-IDF features.
- Assigns weights based on word importance across messages.

### 3. Model Training

The project uses **Multinomial Naive Bayes**, a probabilistic classification algorithm commonly used for text classification.

Two models were trained:
- Multinomial Naive Bayes with CountVectorizer.
- Multinomial Naive Bayes with TfidfVectorizer.

### 4. Model Evaluation

The models were evaluated using:
- Accuracy Score
- Precision
- Recall
- F1-Score
- Confusion Matrix

## 📈 Model Performance

The following results were obtained on the test dataset:

| Model | Test Accuracy |
|---|---:|
| MultinomialNB + CountVectorizer | **98.45%** |
| MultinomialNB + TfidfVectorizer | **94.96%** |

### Classification Report

For the CountVectorizer-based model:

| Metric | Ham (0) | Spam (1) |
|---|---:|---:|
| Precision | 98% | 99% |
| Recall | 100% | 88% |
| F1-Score | 99% | 93% |

**Best Performing Model:** Multinomial Naive Bayes with CountVectorizer.

## 💻 Interactive Application

The project also includes a Streamlit interface with the following capabilities:

- **Single Message Detection:** Analyze an individual message and estimate its spam probability.
- **Batch Message Detection:** Analyze multiple messages by uploading CSV, TSV, or TXT files.
- **Custom Spam Threshold:** Adjust the classification threshold.
- **Prediction Visualization:** Display spam probability and classification results.
- **Word-Level Evidence:** Highlight words that influence the model's prediction.
- **Spam Pattern Detection:** Display common suspicious patterns in the message.
- **Model Insights:** Visualize words associated with Spam and Ham.
- **Results Export:** Download batch prediction results as a CSV file.
- **Performance Evaluation:** Calculate Accuracy, Precision, Recall, and F1-score when actual labels are provided.

## 🛠️ Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Natural Language Processing (NLP)
- Multinomial Naive Bayes
- CountVectorizer
- TfidfVectorizer
- Streamlit
- Plotly
- Pickle

## 📁 Project Structure

```text
Spam-Detection/
│
├── Spam Detection.ipynb
├── spam.csv
├── app.py
├── spamcheck/
│   ├── __init__.py
│   ├── core.py
│   ├── config.py
│   ├── charts.py
│   ├── styles.py
│   └── views.py
│
├── naive_bayes_model.pkl
├── Vectorizer.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: The `spamcheck/` files and the application model artifacts must be included if publishing the Streamlit application. The structure above is the intended organization, not a claim that every file was included in the uploaded attachments.*

## ⚠️ Limitations

- The model was trained on English text messages.
- Performance may decrease on other languages or different types of text.
- Spam detection is based on learned word patterns and probabilities.
- High accuracy does not guarantee that every spam message will be detected.

## 🚀 Future Improvements

- Experiment with additional Machine Learning algorithms.
- Improve spam detection for previously unseen messages.
- Explore advanced NLP techniques.
- Improve model recall for spam messages.
- Deploy the application online.

## 👨‍💻 Author

**Adam Fathalla**

Machine Learning | Python | Data Analysis | NLP

---

⭐ If you find this project interesting, feel free to explore the repository!
