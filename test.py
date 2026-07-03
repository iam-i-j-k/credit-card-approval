import pickle

with open("models/model.pkl","rb") as f:
    model = pickle.load(f)

print(type(model))