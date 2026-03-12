import pandas as pd
import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Embedding, Dense

from app.config import *

data = pd.read_csv("data/marathi_it_dataset_100000.csv")

questions = data["question"].astype(str).tolist()
answers = data["answer"].astype(str).tolist()

answers = ["<start> " + a + " <end>" for a in answers]

tokenizer = Tokenizer(oov_token="<OOV>", filters='')
tokenizer.fit_on_texts(questions + answers)

vocab_size = len(tokenizer.word_index) + 1

encoder_seq = tokenizer.texts_to_sequences(questions)
decoder_seq = tokenizer.texts_to_sequences(answers)

encoder_input = pad_sequences(encoder_seq, maxlen=MAX_LEN_Q, padding='post')
decoder_input = pad_sequences(decoder_seq, maxlen=MAX_LEN_A, padding='post')

decoder_target = decoder_input[:, 1:]

encoder_inputs = Input(shape=(MAX_LEN_Q,))
enc_emb = Embedding(vocab_size, EMBEDDING_DIM)(encoder_inputs)

encoder_lstm = LSTM(LATENT_DIM, return_state=True)
_, state_h, state_c = encoder_lstm(enc_emb)

encoder_states = [state_h, state_c]

decoder_inputs = Input(shape=(MAX_LEN_A,))
dec_emb = Embedding(vocab_size, EMBEDDING_DIM)(decoder_inputs)

decoder_lstm = LSTM(LATENT_DIM, return_sequences=True, return_state=True)
decoder_outputs, _, _ = decoder_lstm(dec_emb, initial_state=encoder_states)

decoder_dense = Dense(vocab_size, activation="softmax")
decoder_outputs = decoder_dense(decoder_outputs)

model = Model([encoder_inputs, decoder_inputs], decoder_outputs)

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")

model.fit(
    [encoder_input, decoder_input],
    decoder_target,
    batch_size=64,
    epochs=20
)

model.save("model/saved_model/chatbot_model.h5")

with open("model/saved_model/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)