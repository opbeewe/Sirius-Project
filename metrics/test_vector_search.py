"""Проверка CLI и метрик на синтетических векторах без модели fastText.

Запуск из корня: make test-vector
"""

import json
import math
from pathlib import Path
import random
import re
import struct
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "metrics/metrics_vector_app"


def run(*args, success=True):
    result = subprocess.run(
        [str(APP), *map(str, args)], cwd=ROOT, capture_output=True, text=True
    )
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    return result


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(
        sum(x * x for x in a) * sum(y * y for y in b)
    )


def main():
    rng = random.Random(42)
    # Больше ef-search: hnsw обязан использовать граф, а не точный обход.
    vectors = [
        list(struct.unpack("<32f", struct.pack("<32f", *[
            rng.uniform(-1, 1) for _ in range(32)
        ])))
        for _ in range(320)
    ]
    ids = [f"doc-{i}" for i in range(len(vectors))]
    query_vectors = {f"q{i}": vectors[i] for i in range(4)}
    exact = {
        qid: sorted(ids, key=lambda doc: -cosine(query, vectors[int(doc[4:])]))[:10]
        for qid, query in query_vectors.items()
    }
    # Ранги 1 и 3, 3, 8, отсутствие: проверяются разные Hit, MRR и Recall.
    positives = [
        [exact["q0"][0], exact["q0"][2]],
        [exact["q1"][2]],
        [exact["q2"][7]],
        ["missing-document"],
    ]
    expected = {
        "Hit@1": 0.25, "Hit@5": 0.5, "Hit@10": 0.75,
        "MRR@10": (1 + 1 / 3 + 1 / 8) / 4, "Recall@10": 0.75,
    }
    with tempfile.TemporaryDirectory(prefix="hnsw-metrics-") as temporary:
        directory = Path(temporary)
        docs = directory / "docs"
        docs.mkdir()
        (docs / "ids.txt").write_text("\n".join(ids) + "\n")
        with (docs / "documents.f32").open("wb") as stream:
            for vector in vectors:
                stream.write(struct.pack("<32f", *vector))
        queries = directory / "queries.json"
        queries.write_text(json.dumps(query_vectors))
        valid = directory / "valid.jsonl"
        valid.write_text("\n".join(json.dumps({
            "id": f"q{i}", "question": f"question {i}", "positive_ids": positive,
        }) for i, positive in enumerate(positives)) + "\n")
        dump = directory / "tops.tsv"
        args = ["--docs", docs, "--queries", queries, "--valid", valid]
        result = run(*args, "--ef-search", 100, "--dump", dump)
        tops = {}
        for line in dump.read_text().splitlines():
            method, qid, _, retrieved, _ = line.split("\t")
            top = retrieved.split(",")
            assert len(top) == len(set(top)) == 10
            tops[method, qid] = top
        for qid, top in exact.items():
            assert tops["brute-force", qid] == top, qid

        for block in result.stdout.split("Метод: ")[1:]:
            method = block.splitlines()[0]
            values = dict(re.findall(r"(Hit@\d+|MRR@10|Recall@10):\s+([0-9.]+)", block))
            for name, value in expected.items():
                assert abs(float(values[name]) - value) < 0.0001, (method, name, block)
        overlap = sum(len(set(tops["hnsw", qid]) & set(top)) for qid, top in exact.items()) / 40
        reported = re.search(r"Совпадение с brute_force@10: ([0-9.]+)", result.stdout)
        assert reported and abs(float(reported[1]) - overlap) < 0.0001
        assert overlap >= 0.9, overlap
        assert "правильных документов, которых нет среди векторов: 1" in result.stderr

        # Второй поддерживаемый формат векторов вопросов: ids.txt + documents.f32.
        query_dir = directory / "queries"
        query_dir.mkdir()
        (query_dir / "ids.txt").write_text("\n".join(query_vectors) + "\n")
        (query_dir / "documents.f32").write_bytes(b"".join(
            struct.pack("<32f", *vector) for vector in query_vectors.values()
        ))
        limited = run(*args, "--queries", query_dir, "--method", "hnsw", "--limit", 1)
        assert "Запросов: 1" in limited.stdout and "Метод: brute_force" not in limited.stdout
        reset = run(*args, "--method", "hnsw", "--method", "all")
        assert reset.stdout.count("Метод:") == 2
        assert "M must be >= 2" in run(*args, "--method", "hnsw", "--M", 1, success=False).stderr
        queries.write_text(json.dumps({"q0": [1, 2]}))
        assert "нет векторов для 3 вопросов" in run(*args, success=False).stderr
        queries.write_text(json.dumps({qid: [1, 2] for qid in query_vectors}))
        assert "размерность векторов документов" in run(*args, success=False).stderr
        (docs / "documents.f32").write_bytes(b"")
        assert "файл векторов пуст" in run(*args, success=False).stderr
        print(result.stdout, end="")
        print("Проверки метрик, поиска по графу и ошибок входных данных пройдены.")


if __name__ == "__main__":
    main()
