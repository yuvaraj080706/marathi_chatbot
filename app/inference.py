import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from config import *

model = load_model(MODEL_PATH)

with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)

index_word = {v:k for k,v in tokenizer.word_index.items()}

def generate_reply(text):

    seq = tokenizer.texts_to_sequences([text])
    seq = pad_sequences(seq, maxlen=MAX_LEN_Q, padding="post")

    start_token = tokenizer.word_index.get("<start>")
    end_token = tokenizer.word_index.get("<end>")

    decoder_input = np.zeros((1, MAX_LEN_A - 1))
    decoder_input[0,0] = start_token

    result = []

    for i in range(1, MAX_LEN_A):

        prediction = model.predict([seq, decoder_input], verbose=0)

        next_word_id = np.argmax(prediction[0,i-1])

        if next_word_id == end_token:
            break

        word = index_word.get(next_word_id,"")

        result.append(word)

        decoder_input[0,i] = next_word_id

    return " ".join(result)