import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle

df = pd.read_csv("trash_classification_dataset.csv")

le = LabelEncoder()
df["label"] = le.fit_transform(df["label"])

X = df.drop("label", axis=1)
y = df["label"]

xtrain, xtest, ytrain, ytest = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier()
model.fit(xtrain, ytrain)

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(le, open("label_encoder.pkl", "wb"))

print("Model trained & saved successfully!")
