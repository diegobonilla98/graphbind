from pathlib import Path
import json
from graphbind.inference import GraphBindRetriever
from graphbind.training import select_device

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "runs" / "graphbind" / "best.pt"
IMAGE_PATHS = [ROOT / "data" / "example.jpg"]
CAPTIONS = ["A dog is chasing a cat.", "A cat is chasing a dog.", "A cat is being chased by a dog."]
DEVICE = "auto"

if __name__ == "__main__":
    retriever = GraphBindRetriever(CHECKPOINT, select_device(DEVICE))
    image_vectors, image_graphs = retriever.encode_images(IMAGE_PATHS)
    text_vectors, text_graphs = retriever.encode_texts(CAPTIONS)
    scores = image_vectors @ text_vectors.T
    print(json.dumps({"scores": scores.tolist(), "captions": CAPTIONS, "image_graphs": [g.model_dump() for g in image_graphs], "text_graphs": [g.model_dump() for g in text_graphs]}, indent=2))
