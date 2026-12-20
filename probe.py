import json, numpy as np, torch
from main import load_model

info = json.load(open("index/index_info.json"))
E = np.load("index/embeddings.npy"); meta = json.load(open("index/frames.json"))
model, _, tok, dev = load_model(info["model"], info["pretrained"])

def top(q, k=5):
    with torch.inference_mode():
        e = model.encode_text(tok([q]).to(dev)).float()
        e = (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()[0]
    s = E @ e
    return [(meta[i]["video_id"], meta[i]["time_s"], round(float(s[i]), 3)) for i in np.argsort(-s)[:k]]

for q in ["a pedestrian walking left across the foreground after the bus and bicycle are gone",
          "a pedestrian walking left across the foreground",
          "a person walking in a parking lot",
          "a bus", "a bicycle",
          "a person sitting on a pink bench near a window"]:
    print(q, "\n  ", top(q))