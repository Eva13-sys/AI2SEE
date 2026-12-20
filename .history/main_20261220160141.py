"""AI2SEE Stage 1: CLIP frame index + natural-language video search.

  python main.py index  --videos videos --out index
  python main.py search --index index --queries queries.json --out answers.json
  python main.py sheet  --index index --answers answers.json --out contact_sheet.jpg

Score = cosine similarity between L2-normalised CLIP text and image embeddings
(range -1..1; typical CLIP matches are ~0.2-0.35, higher = better).
Borrowed: OpenCLIP (https://github.com/mlfoundations/open_clip), OpenAI CLIP weights.
"""
import argparse, json, re, time, os, glob
import numpy as np

MODEL, PRETRAINED = "ViT-B-32", "openai"


def get_device():
    import torch
    if torch.cuda.is_available(): return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available(): return "mps"
    return "cpu"


def load_model(name, pretrained):
    import torch, open_clip
    dev = get_device()
    model, _, pre = open_clip.create_model_and_transforms(name, pretrained=pretrained)
    return model.to(dev).eval(), pre, open_clip.get_tokenizer(name), dev


def sample_frames(path, every_s):
    """Yield (timestamp_s, RGB PIL image). Timestamp = frame_idx / fps, relative to clip start."""
    import cv2
    from PIL import Image
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(fps * every_s))
    i = 0
    while cap.grab():                       # grab is cheap; only decode sampled frames
        if i % step == 0:
            ok, f = cap.retrieve()
            if ok:
                yield i / fps, Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()


def cmd_index(a):
    import torch
    t0 = time.time()
    model, pre, _, dev = load_model(a.model, a.pretrained)
    os.makedirs(os.path.join(a.out, "thumbs"), exist_ok=True)
    vids = sorted(glob.glob(os.path.join(a.videos, "*.mp4")))
    embs, meta, batch, bmeta = [], [], [], []

    def flush():
        if not batch: return
        with torch.inference_mode():
            x = torch.stack([pre(im) for im in batch]).to(dev)
            e = model.encode_image(x).float()
            embs.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
        batch.clear()

    for p in vids:
        vid = os.path.splitext(os.path.basename(p))[0]
        for t, im in sample_frames(p, a.every):
            th = im.copy(); th.thumbnail((320, 320))
            th.save(os.path.join(a.out, "thumbs", f"{vid}_{t:07.2f}.jpg"), quality=85)
            batch.append(im); bmeta.append({"video_id": vid, "time_s": round(t, 3)})
            if len(batch) >= 32:
                flush(); meta += bmeta; bmeta = []
    flush(); meta += bmeta
    E = np.concatenate(embs).astype(np.float32)
    np.save(os.path.join(a.out, "embeddings.npy"), E)
    json.dump(meta, open(os.path.join(a.out, "frames.json"), "w"))
    size = sum(os.path.getsize(os.path.join(a.out, f)) for f in ("embeddings.npy", "frames.json"))
    info = {"model": a.model, "pretrained": a.pretrained, "device": dev, "videos": len(vids),
            "sample_every_s": a.every, "frames_processed": len(meta),
            "index_bytes_embeddings_plus_meta": size,
            "indexing_time_s": round(time.time() - t0, 2)}
    json.dump(info, open(os.path.join(a.out, "index_info.json"), "w"), indent=2)
    print(json.dumps(info, indent=2))


def clean(q):
    """Strip imperative filler ('Find', 'Show') that CLIP's caption-trained text encoder never saw."""
    return re.sub(r"^(find|show|locate|search for)( me)?\s+", "", q.strip(), flags=re.I)


def cmd_search(a):
    import torch
    info = json.load(open(os.path.join(a.index, "index_info.json")))
    E = np.load(os.path.join(a.index, "embeddings.npy"))
    meta = json.load(open(os.path.join(a.index, "frames.json")))
    model, _, tok, dev = load_model(info["model"], info["pretrained"])
    queries = json.load(open(a.queries))

    def embed(texts):
        with torch.inference_mode():
            e = model.encode_text(tok(texts).to(dev)).float()
            return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()

    embed(["warmup"])                       # warm-up so latency below is warm
    out, lat = [], []
    for q in queries:
        t0 = time.perf_counter()
        s = E @ embed([clean(q["text"])])[0]
        i = int(np.argmax(s))
        lat.append((time.perf_counter() - t0) * 1000)
        out.append({"id": q["id"], "status": "FOUND", "video_id": meta[i]["video_id"],
                    "time_s": meta[i]["time_s"], "score": round(float(s[i]), 4)})
    json.dump(out, open(a.out, "w"), indent=2)
    stats = {"warm_query_latency_ms_mean": round(float(np.mean(lat)), 2),
             "warm_query_latency_ms_max": round(float(np.max(lat)), 2), "device": dev}
    json.dump(stats, open(os.path.splitext(a.out)[0] + "_stats.json", "w"), indent=2)
    print(json.dumps(stats))


def cmd_sheet(a):
    from PIL import Image, ImageDraw
    answers = json.load(open(a.answers))
    qs = {q["id"]: q["text"] for q in json.load(open(a.queries))} if a.queries else {}
    W, H, cols = 320, 240, 3
    rows = (len(answers) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * W, rows * (H + 40)), "white")
    d = ImageDraw.Draw(sheet)
    for n, r in enumerate(answers):
        x, y = (n % cols) * W, (n // cols) * (H + 40)
        if r["status"] == "FOUND":
            im = Image.open(os.path.join(a.index, "thumbs", f"{r['video_id']}_{r['time_s']:07.2f}.jpg"))
            im.thumbnail((W, H)); sheet.paste(im, (x, y + 40))
            label = f"{r['id']} {r['video_id']} @ {r['time_s']}s  s={r['score']}"
        else:
            label = f"{r['id']} NO_MATCH"
        d.text((x + 4, y + 4), label, fill="black")
        d.text((x + 4, y + 20), qs.get(r["id"], "")[:50], fill="gray")
    sheet.save(a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest="cmd", required=True)
    i = sp.add_parser("index"); i.add_argument("--videos", required=True); i.add_argument("--out", required=True)
    i.add_argument("--every", type=float, default=0.5); i.add_argument("--model", default=MODEL)
    i.add_argument("--pretrained", default=PRETRAINED)
    s = sp.add_parser("search"); s.add_argument("--index", required=True)
    s.add_argument("--queries", required=True); s.add_argument("--out", required=True)
    c = sp.add_parser("sheet"); c.add_argument("--index", required=True); c.add_argument("--answers", required=True)
    c.add_argument("--queries"); c.add_argument("--out", default="contact_sheet.jpg")
    a = p.parse_args()
    {"index": cmd_index, "search": cmd_search, "sheet": cmd_sheet}[a.cmd](a)