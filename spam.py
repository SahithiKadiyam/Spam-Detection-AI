import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

print("⏳ Downloading full professional spam dataset (5,500+ messages)...")

# Load a massive real-world dataset directly from an online research repository
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
df = pd.read_csv(url, sep='\t', header=None, names=['Category', 'Message'])

print(f"📊 Dataset loaded successfully! Total training rows: {len(df)}")

# Convert labels ('ham'/'spam') to match your previous setup
cv = CountVectorizer()
X = cv.fit_transform(df['Message'])
y = df['Category']

# Train the model on the full data
model = MultinomialNB()
model.fit(X, y)

print("\n=============================================")
print("🤖 UPGRADED Interactive Spam Detection AI 🤖")
print("=============================================\n")

while True:
    user_input = input("\nEnter a message to test (or type 'exit' to quit): ")
    if user_input.lower() == 'exit':
        print("Closing application. Goodbye!")
        break
        
    if not user_input.strip():
        continue

    # Predict using the newly trained smart model
    input_counted = cv.transform([user_input])
    prediction = model.predict(input_counted)
    
    print(f"Prediction: This message is -> **{prediction[0].upper()}**")