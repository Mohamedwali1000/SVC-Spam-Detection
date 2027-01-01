import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix

# load dataset
df=pd.read_csv("spam.csv")
print(df.head())
print(df.info())
print(df.isnull().sum())
print(df["Category"].value_counts())
print(df["Category"].value_counts(normalize=True)*100)
# visualization
plt.figure(figsize=(10,8))
sns.countplot(data=df,x="Category")
plt.title("sms spam Distribution")
plt.xlabel("Message category")
plt.ylabel("Number of message")
plt.show()
df["Category"]=df["Category"].map({
    "ham":0,
    "spam":1
})
print(df["Category"].value_counts())
# separate x and y
x=df["Message"]
y=df["Category"]
print(x.shape)
print(y.shape)
# split x(feature) and y(target )
x_train,x_test,y_train,y_test=train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print(x.shape,x_train,x_test)
print(y.shape,y_train,y_test)

# create vector
tfidf=TfidfVectorizer(
    stop_words="english",
    max_features=5000
)
x_train_tfidf=tfidf.fit_transform(x_train)
x_test_tfidf=tfidf.transform(x_test)
print(x_train_tfidf.shape)


# create model
model=SVC(kernel="linear")
model.fit(x_train_tfidf,y_train)
# make predictions
y_pred=model.predict(x_test_tfidf)
print(y_pred)

# make Evaluation
accuracy=accuracy_score(y_test,y_pred)
print(accuracy)
print(classification_report(y_test,y_pred))
cm=confusion_matrix(y_test,y_pred)
print(cm)


# new prediction
new_messages = [
    "Congratulations! You won a free prize. Call now!",
    "Hey, are you coming to class tomorrow?",
    "URGENT! You have won a cash reward. Claim now."
]

new_tfidf = tfidf.transform(new_messages)

predictions = model.predict(new_tfidf)

for message, prediction in zip(new_messages, predictions):
    result = "SPAM" if prediction == 1 else "HAM"
    print(message, ":", result)