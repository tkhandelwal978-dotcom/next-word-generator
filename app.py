from flask import Flask, render_template, request
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json
import json
import pickle

app = Flask(__name__)

# ✅ Load tokenizer (JSON - safe)
with open("tokenizer.json") as f:
    tokenizer = tokenizer_from_json(f.read())

# Load maxlen
with open("maxlen.pkl", "rb") as f:
    maxlen = pickle.load(f)

# ⚠️ IMPORTANT: same as training
vocab_size = 10000
embed_units = 50
rnn_units = 128

# ✅ Rebuild model
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(vocab_size, embed_units, input_length=maxlen),
    tf.keras.layers.LSTM(rnn_units),
    tf.keras.layers.Dense(vocab_size, activation='softmax')
])

model.build(input_shape=(None, maxlen))
model.load_weights("lstm_model.h5")

# Reverse mapping
index_word = {v: k for k, v in tokenizer.word_index.items()}

# 🔥 Generate multiple words
def generate_text(seed_text, next_words=1):
    generated_words = []

    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list], maxlen=maxlen, padding='pre')

        prediction = model.predict(token_list, verbose=0)
        predicted_index = np.argmax(prediction)

        next_word = index_word.get(predicted_index, "")

        generated_words.append(next_word)
        seed_text += " " + next_word

    return " ".join(generated_words)


@app.route("/", methods=["GET", "POST"])
def home():
    result = ""

    if request.method == "POST":
        text = request.form.get("text", "")
        n_words = request.form.get("n_words", "1")

        # handle empty safely
        if n_words == "":
            n_words = 1
        else:
            n_words = int(n_words)

        if text.strip() == "":
            result = "⚠️ Please enter something"
        else:
            result = generate_text(text, n_words)

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)