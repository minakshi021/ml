import streamlit as st
import pandas as pd
import pickle
import os

st.set_page_config(page_title="Trash Classifier", layout="centered")

st.title("♻️ Trash Classification App")

# ---------- LOAD OR TRAIN MODEL ----------
def load_or_train():
    if os.path.exists("model.pkl") and os.path.exists("label_encoder.pkl"):
        model = pickle.load(open("model.pkl", "rb"))
        le = pickle.load(open("label_encoder.pkl", "rb"))
        return model, le
    else:
        st.warning("Model not found. Training new model...")

        df = pd.read_csv("trash_classification_dataset.csv")

        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import LabelEncoder
        from sklearn.ensemble import RandomForestClassifier

        le = LabelEncoder()
        df["label"] = le.fit_transform(df["label"])

        X = df.drop("label", axis=1)
        y = df["label"]

        xtrain, xtest, ytrain, ytest = train_test_split(X, y, test_size=0.2, random_state=42)

        model = RandomForestClassifier()
        model.fit(xtrain, ytrain)

        pickle.dump(model, open("model.pkl", "wb"))
        pickle.dump(le, open("label_encoder.pkl", "wb"))

        return model, le


model, le = load_or_train()

# ---------- UI INPUT ----------
st.subheader("Enter Feature Values")

# Automatically read column names (except label)
df_sample = pd.read_csv("trash_classification_dataset.csv")
features = [col for col in df_sample.columns if col != "label"]

input_data = []

for feature in features:
    val = st.number_input(f"{feature}", value=0.0)
    input_data.append(val)

# ---------- PREDICTION ----------
if st.button("Predict"):
    prediction = model.predict([input_data])
    label = le.inverse_transform(prediction)
    st.success(f"Predicted Category: {label[0]}")
