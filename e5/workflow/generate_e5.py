"""Stream E5 embeddings into the vector format consumed by metrics_vector_app."""

import argparse
import json
import os
from pathlib import Path
import sys


DIM = 384
ROW_BYTES = DIM * 4
ROOT = Path(__file__).resolve().parents[2]
WORKDIR = Path(__file__).resolve().parent


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=Path, default=ROOT / "metrics/documents.jsonl")
    parser.add_argument("--valid", type=Path, default=ROOT / "metrics/valid.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "e5")
    parser.add_argument("--model", default="intfloat/e5-small-v2")
    parser.add_argument("--model-dir", type=Path, default=WORKDIR / "model",
                        help="Local copy of the pretrained model")
    parser.add_argument("--download-only", action="store_true",
                        help="Download and save the pretrained model; GPU is not required")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="Use cpu only when a CUDA GPU is unavailable")
    parser.add_argument("--kind", choices=("all", "documents", "queries"), default="all")
    parser.add_argument("--doc-fields", choices=("text", "title-section-text"), default="text")
    parser.add_argument("--limit", type=int, default=0, help="For a small smoke run; 0 means all rows")
    parser.add_argument("--resume", action="store_true", help="Continue matching .partial files")
    args = parser.parse_args()
    if args.batch_size < 1 or args.limit < 0:
        parser.error("--batch-size must be positive and --limit must be nonnegative")
    return args


def records(path, kind, fields, limit):
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if limit and line_number > limit:
                break
            row = json.loads(line)
            key = "id"
            value = row.get(key)
            if not isinstance(value, str) or not value or "\n" in value or "\r" in value:
                raise ValueError(f"{path}:{line_number}: invalid id")
            if kind == "documents":
                body = row.get("text")
                if not isinstance(body, str):
                    raise ValueError(f"{path}:{line_number}: invalid text")
                if fields == "title-section-text":
                    title, section = row.get("title"), row.get("section")
                    if not isinstance(title, str) or not isinstance(section, str):
                        raise ValueError(f"{path}:{line_number}: invalid title or section")
                    body = "\n".join(part for part in (title, section, body) if part)
                yield value, "passage: " + body
            else:
                question = row.get("question")
                if not isinstance(question, str):
                    raise ValueError(f"{path}:{line_number}: invalid question")
                yield value, "query: " + question


def partial_rows(ids_path, vectors_path):
    if not ids_path.exists() or not vectors_path.exists():
        raise ValueError("--resume requires both .partial files")
    with ids_path.open("rb") as stream:
        ids = stream.readlines()
    if any(not row.endswith(b"\n") for row in ids):
        raise ValueError("incomplete line in partial ids file")
    bytes_count = vectors_path.stat().st_size
    count = min(len(ids), bytes_count // ROW_BYTES)
    with ids_path.open("r+b") as stream:
        stream.truncate(sum(map(len, ids[:count])))
    with vectors_path.open("r+b") as stream:
        stream.truncate(count * ROW_BYTES)
    return (row[:-1].decode("utf-8") for row in ids[:count]), count


def generate(model, path, output, kind, fields, batch_size, limit, resume):
    output.mkdir(parents=True, exist_ok=True)
    ids_final, vectors_final = output / "ids.txt", output / "documents.f32"
    ids_partial = output / "ids.txt.partial"
    vectors_partial = output / "documents.f32.partial"
    if ids_final.exists() or vectors_final.exists():
        raise ValueError(f"output already exists in {output}; choose another directory")
    if resume:
        old_ids, completed = partial_rows(ids_partial, vectors_partial)
    else:
        if ids_partial.exists() or vectors_partial.exists():
            raise ValueError(f"partial output exists in {output}; use --resume or remove it")
        old_ids, completed = iter(()), 0

    source = records(path, kind, fields, limit)
    for previous in old_ids:
        try:
            current, _ = next(source)
        except StopIteration as exc:
            raise ValueError("partial output has more rows than input") from exc
        if previous != current:
            raise ValueError(f"partial output ID mismatch: {previous!r} != {current!r}")

    mode = "ab" if resume else "wb"
    count = completed
    with ids_partial.open(mode) as id_stream, vectors_partial.open(mode) as vector_stream:
        batch = []

        def write_chunk():
            nonlocal count
            if not batch:
                return
            vectors = model.encode(
                [text for _, text in batch],
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True,
            )
            if vectors.shape != (len(batch), DIM):
                raise ValueError(f"unexpected embedding shape: {vectors.shape}")
            vectors = vectors.astype("<f4", copy=False)
            vector_stream.write(vectors.tobytes(order="C"))
            id_stream.write("".join(identifier + "\n" for identifier, _ in batch).encode("utf-8"))
            count += len(batch)
            print(f"{kind}: {count} rows", file=sys.stderr, flush=True)
            batch.clear()

        for item in source:
            batch.append(item)
            if len(batch) == batch_size * 32:
                write_chunk()
        write_chunk()
        id_stream.flush()
        vector_stream.flush()
        os.fsync(id_stream.fileno())
        os.fsync(vector_stream.fileno())

    if not count:
        raise ValueError(f"no rows in {path}")
    os.replace(ids_partial, ids_final)
    os.replace(vectors_partial, vectors_final)
    print(f"{kind}: wrote {count} embeddings to {output}", file=sys.stderr)


def main():
    args = arguments()
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit("Install PyTorch and sentence-transformers first") from exc
    if args.download_only:
        model = SentenceTransformer(args.model, device="cpu")
        if model.get_embedding_dimension() != DIM:
            raise SystemExit(f"Expected {DIM} dimensions from {args.model}")
        args.model_dir.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(args.model_dir))
        print(f"Saved pretrained model to {args.model_dir}")
        return
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("Install PyTorch with CUDA support first") from exc
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for E5 embedding generation")
    if not (args.model_dir / "modules.json").exists():
        raise SystemExit(f"Model not found in {args.model_dir}; run --download-only first")
    model = SentenceTransformer(str(args.model_dir), device=args.device)
    model.max_seq_length = 256
    if model.get_embedding_dimension() != DIM:
        raise SystemExit(f"Expected {DIM} dimensions from {args.model}")
    if args.kind in ("all", "documents"):
        generate(model, args.documents, args.output / "documents", "documents", args.doc_fields,
                 args.batch_size, args.limit, args.resume)
    if args.kind in ("all", "queries"):
        generate(model, args.valid, args.output / "queries", "queries", args.doc_fields,
                 args.batch_size, args.limit, args.resume)


if __name__ == "__main__":
    main()
