import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from comment_preprocess import tokenize, build_model, sentence_to_vec


def train_model():

    df = pd.read_csv("documents/train_labeled.csv", encoding="utf-16")
    texts = df["Text"].astype(str)
    labels = df["Status"]

    sentences_tokens = [tokenize(t) for t in texts.tolist()]

    w2v_model = build_model(
        sentences_tokens=sentences_tokens,
        vector_size=100,
        min_count=2,
        sg=1,
        epochs=20,
        window=5
    )

    X = np.array([sentence_to_vec(tokens, w2v_model) for tokens in sentences_tokens])

    le = LabelEncoder()
    y = le.fit_transform(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.1, random_state=42
    )

    mlp1 = MLPClassifier(
        hidden_layer_sizes=(200, 150, 100,50),
        early_stopping=False,
        learning_rate_init=0.001,
        random_state=42
)

    mlp1.fit(X_train, y_train)
    y_pred1 = mlp1.predict(X_test)

    acc1 = accuracy_score(y_test, y_pred1)
    prec1, rec1, f1_1, _ = precision_recall_fscore_support(y_test, y_pred1, average="macro")

    print("\nMODEL 1")
    print("Accuracy:", round(acc1, 2))
    print("Precision:", round(prec1, 2))
    print("Recall:", round(rec1, 2))
    print("F1:", round(f1_1, 2))

    mlp2 = MLPClassifier(
        hidden_layer_sizes=(150,100),
        early_stopping=True,
        learning_rate_init=0.01,
        random_state=42
)

    mlp2.fit(X_train, y_train)
    y_pred2 = mlp2.predict(X_test)

    acc2 = accuracy_score(y_test, y_pred2)
    prec2, rec2, f1_2, _ = precision_recall_fscore_support(y_test, y_pred2, average="macro")

    print("\nMODEL 2")
    print("Accuracy:", round(acc2, 2))
    print("Precision:", round(prec2, 2))
    print("Recall:", round(rec2, 2))
    print("F1:", round(f1_2, 2))



    best_model = mlp2 if acc2 > acc1 else mlp1
    print(best_model)
    joblib.dump(best_model, "models/best_model.pkl")
    joblib.dump(w2v_model, "models/w2v_model.pkl")
    joblib.dump(le, "models/label_encoder.pkl")



def predict_model():
    best_model = joblib.load("models/best_model.pkl")
    w2v_model = joblib.load("models/w2v_model.pkl")
    le = joblib.load("models/label_encoder.pkl")


    comments_df = pd.read_csv("documents/comments.csv", encoding="utf-8")
    comments = comments_df["Comment Text"].astype(str).tolist()

    comment_vectors = np.array([
        sentence_to_vec(tokenize(c), w2v_model)
        for c in comments
    ])

    predict = best_model.predict(comment_vectors)
    sentiments = le.inverse_transform(predict)

    comments_df["Sentiment"] = sentiments

    comments_df.to_csv("documents/comments_with_sentiment.csv", index=False, encoding="utf-8")


train_model()