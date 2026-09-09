"""
Colab (T4) encoder for the CHUNK-SIZE diagnostic -- Phase B.

Same validated workflow as the bge-large experiment, but with the PRODUCTION
embedding model (BAAI/bge-base-en-v1.5), not bge-large.

It ONLY encodes exported passage text. No retrieval, no scoring, no prefix.
Input row order is preserved 1:1 so row i of the .npy maps to chunks[i] of
the export (verified again on local import).

------------------------------------------------------------------------------
SETUP (Colab, Runtime -> Change runtime type -> T4 GPU)
------------------------------------------------------------------------------
    !pip -q install "sentence-transformers==3.*"
    # upload both files produced by:  bench_chunksize_diagnostic.py --export
    #   chunksize_c1_colab_export.json
    #   chunksize_c2_colab_export.json
    # (Files pane, or mount Drive)

Then paste this whole file into a cell and run, or:
    !python chunksize_colab_encode.py
------------------------------------------------------------------------------
"""
import hashlib
import json
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL = "BAAI/bge-base-en-v1.5"
DIM = 768
BATCH = 32   # matches app.ingestion.embedder.embed_texts

EXPORTS = {
    "C1": ("chunksize_c1_colab_export.json", "chunksize_c1_vectors.npy"),
    "C2": ("chunksize_c2_colab_export.json", "chunksize_c2_vectors.npy"),
}


def encode_one(model: SentenceTransformer, cfg: str, in_path: str, out_path: str) -> None:
    exp = json.load(open(in_path, encoding="utf-8"))
    assert exp["config"] == cfg, f"{in_path}: config {exp['config']} != {cfg}"
    assert exp["embedding_model"] == MODEL, exp["embedding_model"]
    assert exp["embedding_dim"] == DIM
    chunks = exp["chunks"]
    assert [c["row"] for c in chunks] == list(range(len(chunks))), "row order broken in export"
    texts = [c["text"] for c in chunks]           # raw passage text, NO prefix
    print(f"\n{cfg}: {len(texts)} passages from {in_path}")

    vecs = model.encode(
        texts,
        batch_size=BATCH,
        normalize_embeddings=True,     # production behaviour
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    assert vecs.shape == (len(texts), DIM), vecs.shape
    assert np.isfinite(vecs).all(), "non-finite vectors"
    norms = np.linalg.norm(vecs, axis=1)

    np.save(out_path, vecs)
    sha = hashlib.sha256(open(out_path, "rb").read()).hexdigest()

    print(f"{cfg} DONE")
    print(f"  out           : {out_path}")
    print(f"  shape         : {vecs.shape}")
    print(f"  dtype         : {vecs.dtype}")
    print(f"  finite        : {bool(np.isfinite(vecs).all())}")
    print(f"  n_vectors     : {vecs.shape[0]}")
    print(f"  L2 norm min/mean/max : {norms.min():.6f} / {norms.mean():.6f} / {norms.max():.6f}")
    print(f"  SHA-256       : {sha}")
    print(f"  -> set EXPECTED_VECTOR_SHA256[{cfg!r}] = {sha!r} in bench_chunksize_diagnostic.py")


def main() -> None:
    print(f"loading {MODEL} ...")
    model = SentenceTransformer(MODEL)   # T4 -> cuda automatically
    print(f"device: {model.device}")
    for cfg, (inp, outp) in EXPORTS.items():
        encode_one(model, cfg, inp, outp)
    print("\nALL DONE. Download both .npy files back to scripts/ and run:")
    print("  --import-vectors C1 scripts/chunksize_c1_vectors.npy")
    print("  --import-vectors C2 scripts/chunksize_c2_vectors.npy")
    print("  --score")


if __name__ == "__main__":
    sys.exit(main())
