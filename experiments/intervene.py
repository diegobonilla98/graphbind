from pathlib import Path
import json
from graphbind.inference import GraphBindRetriever
from graphbind.schema import SceneGraph
from graphbind.training import select_device

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "runs" / "graphbind" / "best.pt"
GRAPH_PATH = ROOT / "examples" / "dog_chases_cat.json"
CAPTIONS = ["A dog is chasing a cat.", "A cat is chasing a dog."]
EDGE_INDEX = 0
DEVICE = "auto"

if __name__ == "__main__":
    retriever = GraphBindRetriever(CHECKPOINT, select_device(DEVICE))
    original = SceneGraph.model_validate_json(GRAPH_PATH.read_text(encoding="utf-8"))
    edited = original.model_copy(deep=True)
    edge = edited.edges[EDGE_INDEX]
    edge.source, edge.target = edge.target, edge.source
    graph_vectors = retriever.encode_graphs([original, edited])
    text_vectors, _ = retriever.encode_texts(CAPTIONS)
    print(json.dumps({"rows": ["original_graph", "intervened_graph"], "captions": CAPTIONS, "scores": (graph_vectors @ text_vectors.T).tolist()}, indent=2))
