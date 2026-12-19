"""
Configurable, in-memory retrieval pipeline for offline evaluation.

Every baseline and ablation in the paper is a ``PipelineConfig``: which
sources are indexed (OCR / caption / LLM metadata), whether BM25 and/or
dense retrieval are on, how they are fused (RRF or QA-RRF) and whether the
cross-encoder reranks the top candidates.

Everything is kept in memory (NumPy, rank-bm25), so ablations do not
need a rebuilt ChromaDB. Ranking matches the app: all-MiniLM-L6-v2
outputs unit-length vectors, so ChromaDB's L2 order equals cosine order here.

Heavy resources are built once and shared between configs:
    * BM25 index        per field set
    * doc embeddings    per (model, field set), also cached on disk
    * reranker scores   per (query, field set, candidate list), with the
                        original elapsed time, so reported latency stays real
"""

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from backend.evaluation.corpus import HSR, fields_key, tokenize
from backend.retrieval.rank_fusion import QueryAdaptiveRRF, add_visual_rrf, weighted_rrf


DEFAULT_DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANKER = "BAAI/bge-reranker-base"
DEFAULT_CLIP = "openai/clip-vit-base-patch32"
CACHE_DIR = Path("data/eval_cache")


@dataclass(frozen=True)
class PipelineConfig:
    name: str
    fields: tuple = HSR                  # sources used for dense + reranker text
    bm25_fields: tuple | None = None     # override for BM25 (None = same as fields)
    bm25: bool = True
    dense: bool = True
    clip: bool = False                   # image-text baseline: query text vs screenshot pixels
    clip_weight: float = 0.0             # >0: add CLIP as a third, visual input to the fusion
    fusion: str = "rrf"                  # "rrf" | "qa-rrf" (only used if both retrievers on)
    rerank: bool = False
    rerank_depth: int = 20               # top-N fused candidates sent to the cross-encoder
    rerank_max_length: int = 512         # cross-encoder input tokens (query + document)
    rrf_k: int = 60
    qa_tau: float = 0.05                 # QA-RRF: max df/N for a term to count as "specific"
    qa_alpha_min: float = 0.2
    qa_alpha_max: float = 0.8
    dense_model: str = DEFAULT_DENSE_MODEL
    clip_model: str = DEFAULT_CLIP
    description: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass
class SearchOutput:
    ranking: list          # [(doc_id, score)] best first
    timings: dict          # stage -> seconds
    alpha: float | None = None


class _BM25Index:
    def __init__(self, records, fields):
        t0 = time.perf_counter()
        self.ids = [r.doc_id for r in records]
        corpus = [tokenize(r.compose(fields)) for r in records]
        # rank_bm25 cannot handle a completely empty document
        corpus = [toks if toks else ["<empty>"] for toks in corpus]
        self.bm25 = BM25Okapi(corpus)
        self.df = {}
        for toks in corpus:
            for t in set(toks):
                self.df[t] = self.df.get(t, 0) + 1
        self.n_docs = len(corpus)
        self.build_time = time.perf_counter() - t0

    def search(self, query_tokens, depth):
        scores = self.bm25.get_scores(query_tokens)
        order = np.argsort(-scores)[:depth]
        return [(self.ids[i], float(scores[i])) for i in order]


class _DenseIndex:
    def __init__(self, records, fields, model, model_name):
        self.ids = [r.doc_id for r in records]
        self.model = model
        texts = [r.compose(fields) for r in records]

        digest = hashlib.md5(
            ("\x1f".join(self.ids) + "\x1e" + "\x1f".join(texts)).encode("utf-8")
        ).hexdigest()[:12]
        safe_model = model_name.replace("/", "__")
        cache = CACHE_DIR / f"emb_{safe_model}_{fields_key(fields)}_{digest}.npz"

        if cache.exists():
            data = np.load(cache)
            self.emb = data["emb"]
            self.build_time = float(data["build_time"])
            self.from_cache = True
        else:
            t0 = time.perf_counter()
            self.emb = model.encode(
                texts,
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
            self.build_time = time.perf_counter() - t0
            self.from_cache = False
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.savez(cache, emb=self.emb, build_time=self.build_time)

    def search(self, query, depth):
        q = self.model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False,
            convert_to_numpy=True,
        )[0]
        sims = self.emb @ q
        order = np.argsort(-sims)[:depth]
        return [(self.ids[i], float(sims[i])) for i in order]


def _projected(output):
    """transformers < 5 returns a tensor; transformers 5 returns a model output
    whose pooler_output holds the projected embedding."""
    return output if hasattr(output, "norm") else output.pooler_output


class _ImageIndex:
    """
    CLIP image-text retrieval over the raw screenshots (no OCR, no LLM).

    CLIP's processor centre-crops to a square, which would throw away most of
    a tall screenshot or infographic, so each image is first padded to a
    white square to keep the whole screenshot visible to the model.
    """

    def __init__(self, records, model_name):
        import torch
        from PIL import Image
        from transformers import CLIPModel, CLIPProcessor

        self.ids = [r.doc_id for r in records]
        self.torch = torch
        self.model = CLIPModel.from_pretrained(model_name).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

        digest = hashlib.md5("\x1f".join(
            f"{r.doc_id}|{r.image_path}" for r in records).encode("utf-8")).hexdigest()[:12]
        cache = CACHE_DIR / f"img_{model_name.replace('/', '__')}_{digest}.npz"
        if cache.exists():
            data = np.load(cache)
            self.emb, self.build_time = data["emb"], float(data["build_time"])
            self.missing = int(data["missing"])
            return

        t0 = time.perf_counter()
        dim = self.model.config.projection_dim
        self.emb = np.zeros((len(records), dim), dtype=np.float32)
        self.missing = 0
        batch, rows = [], []

        def flush():
            if not batch:
                return
            with torch.no_grad():
                inputs = self.processor(images=batch, return_tensors="pt")
                feats = _projected(self.model.get_image_features(**inputs))
                feats = feats / feats.norm(dim=-1, keepdim=True)
            self.emb[rows] = feats.numpy()
            batch.clear()
            rows.clear()

        for i, r in enumerate(records):
            try:
                img = Image.open(r.image_path).convert("RGB")
            except (OSError, ValueError):
                self.missing += 1  # stays a zero vector -> ranked last
                continue
            side = max(img.size)
            square = Image.new("RGB", (side, side), (255, 255, 255))
            square.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
            batch.append(square)
            rows.append(i)
            if len(batch) == 16:
                flush()
        flush()
        self.build_time = time.perf_counter() - t0
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(cache, emb=self.emb, build_time=self.build_time, missing=self.missing)
        if self.missing:
            print(f"   CLIP: {self.missing} images could not be opened")

    def search(self, query, depth):
        with self.torch.no_grad():
            inputs = self.processor(text=[query], return_tensors="pt",
                                    padding=True, truncation=True)
            q = _projected(self.model.get_text_features(**inputs))
            q = (q / q.norm(dim=-1, keepdim=True))[0].numpy()
        sims = self.emb @ q
        order = np.argsort(-sims)[:depth]
        return [(self.ids[i], float(sims[i])) for i in order]


class EvalPipelineFactory:
    """Builds and shares the indexes and models used by many configs."""

    def __init__(self, records, reranker_name=DEFAULT_RERANKER):
        self.records = records
        self.by_id = {r.doc_id: r for r in records}
        self.reranker_name = reranker_name
        self._bm25 = {}
        self._dense = {}
        self._images = {}
        self._models = {}
        self._rerankers = {}
        self._rerank_cache = {}
        self.index_stats = {}

    # ---- shared resources ------------------------------------------------
    def bm25_index(self, fields):
        key = fields_key(fields)
        if key not in self._bm25:
            self._bm25[key] = _BM25Index(self.records, fields)
            self.index_stats[f"bm25[{key}]"] = self._bm25[key].build_time
        return self._bm25[key]

    def dense_model(self, name):
        if name not in self._models:
            from sentence_transformers import SentenceTransformer
            t0 = time.perf_counter()
            self._models[name] = SentenceTransformer(name, device="cpu")
            self.index_stats[f"load[{name}]"] = time.perf_counter() - t0
        return self._models[name]

    def dense_index(self, fields, model_name):
        key = (model_name, fields_key(fields))
        if key not in self._dense:
            idx = _DenseIndex(self.records, fields, self.dense_model(model_name), model_name)
            self._dense[key] = idx
            label = f"embed[{model_name.split('/')[-1]}|{fields_key(fields)}]"
            self.index_stats[label] = idx.build_time
        return self._dense[key]

    def image_index(self, model_name):
        if model_name not in self._images:
            t0 = time.perf_counter()
            idx = _ImageIndex(self.records, model_name)
            self._images[model_name] = idx
            self.index_stats[f"load[{model_name}]"] = time.perf_counter() - t0 - idx.build_time
            self.index_stats[f"embed_images[{model_name.split('/')[-1]}]"] = idx.build_time
        return self._images[model_name]

    def reranker(self, max_length=512):
        if max_length not in self._rerankers:
            from backend.retrieval.reranker import Reranker
            t0 = time.perf_counter()
            self._rerankers[max_length] = Reranker(self.reranker_name, max_length=max_length)
            self.index_stats[f"load[{self.reranker_name}|{max_length}]"] = time.perf_counter() - t0
        return self._rerankers[max_length]

    def _rerank_store(self):
        """Per-(query, doc) CrossEncoder scores, persisted so suites run in
        separate processes share them. Each entry keeps its measured share of
        the batch time, so reported latency is the cost of scoring every
        candidate even when the scores come from the cache."""
        if getattr(self, "_pair_cache", None) is None:
            import atexit
            self._pair_path = CACHE_DIR / f"rerank_{self.reranker_name.replace('/', '__')}.json"
            self._pair_cache = {}
            if self._pair_path.exists():
                self._pair_cache = json.loads(self._pair_path.read_text(encoding="utf-8"))
            self._pair_dirty = 0
            atexit.register(self._save_rerank_store)
        return self._pair_cache

    def _save_rerank_store(self):
        if getattr(self, "_pair_dirty", 0):
            import os
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            # merge with what other processes saved meanwhile; per-process temp file
            try:
                if self._pair_path.exists():
                    on_disk = json.loads(self._pair_path.read_text(encoding="utf-8"))
                    on_disk.update(self._pair_cache)
                    self._pair_cache = on_disk
                tmp = self._pair_path.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_text(json.dumps(self._pair_cache), encoding="utf-8")
                tmp.replace(self._pair_path)
                self._pair_dirty = 0
            except (OSError, ValueError):
                pass  # a cache write must never stop an experiment; retried next time

    def rerank(self, query, fields, candidate_ids, max_length=512):
        key = (query, fields_key(fields), tuple(candidate_ids), max_length)
        if key not in self._rerank_cache:
            store = self._rerank_store()
            prefix = f"{max_length}\x1f{fields_key(fields)}\x1f{query}\x1f"
            missing = [d for d in candidate_ids if prefix + d not in store]
            if missing:
                docs = [self.by_id[d].compose(fields) for d in missing]
                t0 = time.perf_counter()
                new_scores = self.reranker(max_length).score_batch(query, docs)
                per_pair = (time.perf_counter() - t0) / len(missing)
                for d, s in zip(missing, new_scores):
                    store[prefix + d] = [float(s), per_pair]
                self._pair_dirty += 1
                if self._pair_dirty >= 25:
                    self._save_rerank_store()
            entries = [store[prefix + d] for d in candidate_ids]
            scores = [e[0] for e in entries]
            self._rerank_cache[key] = (scores, sum(e[1] for e in entries))
        return self._rerank_cache[key]

    # ---- pipelines ----------------------------------------------------------
    def build(self, config: PipelineConfig):
        return EvalPipeline(config, self)


class EvalPipeline:
    def __init__(self, config: PipelineConfig, factory: EvalPipelineFactory):
        if config.clip and (config.bm25 or config.dense):
            raise ValueError(f"{config.name}: the CLIP baseline runs on its own (set bm25=dense=False)")
        if not (config.bm25 or config.dense or config.clip):
            raise ValueError(f"{config.name}: need at least one of bm25 / dense / clip")
        if config.clip_weight > 0 and not (config.bm25 and config.dense):
            raise ValueError(f"{config.name}: clip_weight needs both bm25 and dense")
        self.config = config
        self.image = factory.image_index(config.clip_model) if config.clip else None
        self.visual = factory.image_index(config.clip_model) if config.clip_weight > 0 else None
        self.factory = factory
        bm25_fields = config.bm25_fields or config.fields
        self.bm25 = factory.bm25_index(bm25_fields) if config.bm25 else None
        self.dense = (
            factory.dense_index(config.fields, config.dense_model) if config.dense else None
        )
        self.qa = None
        if config.bm25 and config.dense and config.fusion == "qa-rrf":
            self.qa = QueryAdaptiveRRF(
                df=self.bm25.df,
                n_docs=self.bm25.n_docs,
                tau=config.qa_tau,
                alpha_min=config.qa_alpha_min,
                alpha_max=config.qa_alpha_max,
                k=config.rrf_k,
            )

    def search(self, query: str, depth: int = 100) -> SearchOutput:
        c = self.config
        timings = {}
        alpha = None
        tokens = tokenize(query)

        bm25_hits = dense_hits = None
        if self.image is not None:
            t0 = time.perf_counter()
            dense_hits = self.image.search(query, depth)
            timings["clip"] = time.perf_counter() - t0
        if self.bm25 is not None:
            t0 = time.perf_counter()
            bm25_hits = self.bm25.search(tokens, depth)
            timings["bm25"] = time.perf_counter() - t0
        if self.dense is not None:
            t0 = time.perf_counter()
            dense_hits = self.dense.search(query, depth)
            timings["dense"] = time.perf_counter() - t0

        if bm25_hits is not None and dense_hits is not None:
            t0 = time.perf_counter()
            dense_ids = [d for d, _ in dense_hits]
            bm25_ids = [d for d, _ in bm25_hits]
            if self.qa is not None:
                ranking, alpha = self.qa.fuse(dense_ids, bm25_ids, tokens)
            else:
                ranking = weighted_rrf(dense_ids, bm25_ids, alpha=0.5, k=c.rrf_k)
            timings["fusion"] = time.perf_counter() - t0
            if self.visual is not None:
                t0 = time.perf_counter()
                image_ids = [d for d, _ in self.visual.search(query, depth)]
                timings["clip"] = time.perf_counter() - t0
                t0 = time.perf_counter()
                ranking = add_visual_rrf(ranking, image_ids, c.clip_weight, k=c.rrf_k)
                timings["fusion"] += time.perf_counter() - t0
        else:
            ranking = bm25_hits if bm25_hits is not None else dense_hits

        ranking = list(ranking[:depth])

        if c.rerank and ranking:
            head = ranking[: c.rerank_depth]
            tail = ranking[c.rerank_depth:]
            head_ids = [d for d, _ in head]
            scores, elapsed = self.factory.rerank(query, c.fields, head_ids, c.rerank_max_length)
            timings["rerank"] = elapsed
            reranked = sorted(zip(head_ids, scores), key=lambda x: x[1], reverse=True)
            # Reranked head always ranks above the un-reranked tail.
            floor = min(scores) if scores else 0.0
            tail = [(d, floor - 1.0 - i) for i, (d, _) in enumerate(tail)]
            ranking = reranked + tail

        timings["total"] = sum(timings.values())
        return SearchOutput(ranking=ranking, timings=timings, alpha=alpha)
