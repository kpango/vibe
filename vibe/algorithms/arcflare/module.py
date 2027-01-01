import gc

import arcflare
import numpy as np

from ..base.module import BaseANN


class ArcFlare(BaseANN):
    """VIBE adapter for unified arcflare.Index (SQ4U / PerDim-SQ8 + native HNSW)."""

    def __init__(
        self,
        metric: str,
        dimension: int,
        count: int,
        mode: str = "sq4u",
        hnsw_m: int = 24,
        ef_construction: int = 200,
        alpha: float = 1.0,
        pca_dim: int = -1,
        emeans_clusters: int = 0,
        keep_pruned: bool = False,
        quantized_build: bool = False,
        shuffle_order: bool = False,
        refine_passes: int = 0,
        refine_alpha: float = 1.15,
        sq4u_layout: str = "uniform4b",
        coloc_ram_cap_bytes: int = 0,
        rabitq_fs_bits: int = 0,
        rabitq_fs_dim: int = 0,
        fp32_rerank: bool = False,
    ):
        if metric not in ("euclidean", "cosine", "normalized", "ip"):
            raise NotImplementedError(f"ArcFlare does not support metric {metric}")
        if isinstance(mode, dict):
            d = mode
            mode = d.get("mode", "sq4u")
            hnsw_m = d.get("hnsw_m", hnsw_m)
            ef_construction = d.get("ef_construction", ef_construction)
            alpha = d.get("alpha", alpha)
            pca_dim = d.get("pca_dim", pca_dim)
            emeans_clusters = d.get("emeans_clusters", emeans_clusters)
            keep_pruned = d.get("keep_pruned", keep_pruned)
            quantized_build = d.get("quantized_build", quantized_build)
            shuffle_order = d.get("shuffle_order", shuffle_order)
            refine_passes = d.get("refine_passes", refine_passes)
            refine_alpha = d.get("refine_alpha", refine_alpha)
            sq4u_layout = d.get("sq4u_layout", sq4u_layout)
            coloc_ram_cap_bytes = d.get("coloc_ram_cap_bytes", coloc_ram_cap_bytes)
            rabitq_fs_bits = d.get("rabitq_fs_bits", rabitq_fs_bits)
            rabitq_fs_dim = d.get("rabitq_fs_dim", rabitq_fs_dim)
            fp32_rerank = d.get("fp32_rerank", fp32_rerank)
        elif isinstance(mode, (list, tuple)):
            args = mode
            mode = args[0]
            hnsw_m = args[1] if len(args) > 1 else hnsw_m
            ef_construction = args[2] if len(args) > 2 else ef_construction
            alpha = args[3] if len(args) > 3 else alpha
            pca_dim = args[4] if len(args) > 4 else pca_dim
            emeans_clusters = args[5] if len(args) > 5 else emeans_clusters
            keep_pruned = args[6] if len(args) > 6 else keep_pruned
            quantized_build = args[7] if len(args) > 7 else quantized_build
            shuffle_order = args[8] if len(args) > 8 else shuffle_order
            refine_passes = args[9] if len(args) > 9 else refine_passes
            refine_alpha = args[10] if len(args) > 10 else refine_alpha
            sq4u_layout = args[11] if len(args) > 11 else sq4u_layout
            coloc_ram_cap_bytes = args[12] if len(args) > 12 else coloc_ram_cap_bytes
            rabitq_fs_bits = args[13] if len(args) > 13 else rabitq_fs_bits
            rabitq_fs_dim = args[14] if len(args) > 14 else rabitq_fs_dim
            fp32_rerank = args[15] if len(args) > 15 else fp32_rerank
        self.metric = metric
        self.dimension = int(dimension)
        self.count = int(count)
        self.mode = str(mode)
        self.hnsw_m = int(hnsw_m)
        self.ef_construction = int(ef_construction)
        self.alpha = float(alpha)
        self.pca_dim_arg = int(pca_dim)
        self.emeans_clusters = int(emeans_clusters)
        self.keep_pruned = bool(keep_pruned)
        self.quantized_build = bool(quantized_build)
        self.shuffle_order = bool(shuffle_order)
        self.refine_passes = int(refine_passes)
        self.refine_alpha = float(refine_alpha)
        self.sq4u_layout = str(sq4u_layout)
        self.coloc_ram_cap_bytes = int(coloc_ram_cap_bytes)
        self.rabitq_fs_bits = int(rabitq_fs_bits)
        self.rabitq_fs_dim = int(rabitq_fs_dim)
        self.fp32_rerank = bool(fp32_rerank)

        self.ef = max(100, self.count)
        self.rerank_n = self.ef
        self.term_eps = -1.0
        self.adaptive_stop = 0.0
        self.index = None
        self._prepare_cpp = None
        self.run_prepared_query = None
        self._out = np.empty(self.count, dtype=np.int64)
        self._prep_k = self.count
        self._batch_out = None
        self._batch_k = self.count

    def done(self) -> None:
        self.index = None
        self._prepare_cpp = None
        self.run_prepared_query = None
        self._batch_out = None
        gc.collect()

    def _create_index(self) -> arcflare.Index:
        return arcflare.Index(
            dimension=self.dimension,
            metric=self.metric,
            m=self.hnsw_m,
            ef_construction=self.ef_construction,
            quantization=self.mode,
            advanced=arcflare.AdvancedConfig(
                alpha=self.alpha,
                pca_dim=self.pca_dim_arg,
                keep_pruned=self.keep_pruned,
                emeans_clusters=self.emeans_clusters,
                quantized_build=self.quantized_build,
                shuffle_order=self.shuffle_order,
                refine_passes=self.refine_passes,
                refine_alpha=self.refine_alpha,
                sq4u_layout=self.sq4u_layout,
                coloc_ram_cap_bytes=self.coloc_ram_cap_bytes,
                rabitq_fs_bits=self.rabitq_fs_bits,
                rabitq_fs_dim=self.rabitq_fs_dim,
                fp32_rerank=self.fp32_rerank,
                n_threads=1,
            ),
        )

    def fit(self, X: np.ndarray) -> None:
        if self.index is not None:
            self.done()
        self.index = self._create_index()
        self.index.build(X)
        self._prepare_cpp = self.index.prepare_query
        self.run_prepared_query = self.index.run_prepared_query

    def fit_ood(
        self, X_train: np.ndarray, X_learn: np.ndarray, X_learn_neighbors: np.ndarray
    ) -> None:
        if self.index is not None:
            self.done()
        self.index = self._create_index()
        self.index.build_ood(X_train, X_learn, X_learn_neighbors)
        self._prepare_cpp = self.index.prepare_query
        self.run_prepared_query = self.index.run_prepared_query

    def _apply_query_params(self, k: int) -> None:
        sc = arcflare.SearchConfig(
            k=int(k),
            ef=self.ef,
            advanced=arcflare.AdvancedSearchConfig(
                rerank_n=self.rerank_n,
                term_eps=self.term_eps,
                adaptive_stop=self.adaptive_stop,
            ),
        )
        self.index.set_search_config(sc)

    def set_query_arguments(
        self, ef, rerank_n: int = 0, term_eps: float = -1.0, adaptive_stop: float = 0.0
    ) -> None:
        if isinstance(ef, dict):
            d = ef
            ef = int(d.get("ef", 64))
            rerank_n = int(d.get("rerank_n", rerank_n))
            term_eps = float(d.get("term_eps", term_eps))
            adaptive_stop = float(d.get("adaptive_stop", adaptive_stop))
        elif isinstance(ef, (list, tuple)):
            args = ef
            ef = int(args[0])
            rerank_n = int(args[1]) if len(args) > 1 else 0
            term_eps = float(args[2]) if len(args) > 2 else -1.0
            adaptive_stop = float(args[3]) if len(args) > 3 else 0.0
        self.ef = int(ef)
        rr = int(rerank_n)
        self.rerank_n = rr if rr != 0 else self.ef
        self.term_eps = float(term_eps)
        self.adaptive_stop = float(adaptive_stop)
        self._prep_k = self.count
        self._apply_query_params(self.count)

    def prepare_query(self, v: np.ndarray, n: int) -> None:
        if n != self._prep_k:
            self._prep_k = int(n)
            self._out = np.empty(self._prep_k, dtype=np.int64)
            self._apply_query_params(self._prep_k)
        q = v if (isinstance(v, np.ndarray) and v.dtype == np.float32 and v.flags.c_contiguous) else np.ascontiguousarray(v, dtype=np.float32)
        self._prepare_cpp(q, self._out)

    def get_prepared_query_results(self) -> np.ndarray:
        out = self._out
        if len(out) > 0 and out[-1] >= 0:
            return out
        return out[out >= 0]

    def query(self, v: np.ndarray, n: int) -> np.ndarray:
        self.prepare_query(v, n)
        self.run_prepared_query()
        return self.get_prepared_query_results()

    def prepare_batch_query(self, X: np.ndarray, n: int) -> None:
        n_int = int(n)
        if n_int != self._batch_k:
            self._batch_k = n_int
            self._apply_query_params(n_int)
        X_f32 = np.ascontiguousarray(X, dtype=np.float32)
        nq = int(X_f32.shape[0])
        if self._batch_out is None or self._batch_out.shape != (nq, n_int):
            self._batch_out = np.empty((nq, n_int), dtype=np.int64)
        self.index.prepare_batch_query(X_f32, self._batch_out)

    def run_batch_query(self) -> None:
        self.index.run_batch_query()

    def get_batch_results(self) -> np.ndarray:
        return self._batch_out

    def batch_query(self, X: np.ndarray, n: int) -> np.ndarray:
        self.prepare_batch_query(X, n)
        self.run_batch_query()
        return self.get_batch_results()

    def __str__(self) -> str:
        em = f", em={self.emeans_clusters}" if self.emeans_clusters > 0 else ""
        kp = ", kp=1" if self.keep_pruned else ""
        qb = ", qb=1" if self.quantized_build else ""
        sh = ", shuf=1" if self.shuffle_order else ""
        rp = f", ref={self.refine_passes}" if self.refine_passes > 0 else ""
        lay = f", lay={self.sq4u_layout}" if self.sq4u_layout != "uniform4b" else ""
        coloc = f", coloc={self.coloc_ram_cap_bytes}" if self.coloc_ram_cap_bytes > 0 else ""
        fsb = f", fsb={self.rabitq_fs_bits}" if self.rabitq_fs_bits > 0 else ""
        fsd = f", fsd={self.rabitq_fs_dim}" if self.rabitq_fs_dim > 0 else ""
        fp32 = ", fp32=1" if self.fp32_rerank else ""
        ast = f", astop={self.adaptive_stop}" if self.adaptive_stop > 0.0 else ""
        return (
            f"ArcFlare(mode={self.mode}, M={self.hnsw_m}, efc={self.ef_construction}, "
            f"alpha={self.alpha}, pca={self.pca_dim_arg}{em}{kp}{qb}{sh}{rp}{lay}{coloc}{fsb}{fsd}{fp32}, "
            f"ef={self.ef}, rr={self.rerank_n}, term_eps={self.term_eps}{ast})"
        )


class ArcFlareBinary(BaseANN):
    """VIBE adapter for unified arcflare.Index under Hamming distance."""

    def __init__(
        self,
        metric: str,
        dimension: int,
        count: int,
        hnsw_m: int = 24,
        ef_construction: int = 200,
        alpha: float = 1.0,
    ):
        if metric != "hamming":
            raise NotImplementedError(f"ArcFlareBinary only supports hamming, got {metric}")
        if isinstance(hnsw_m, dict):
            d = hnsw_m
            hnsw_m = d.get("hnsw_m", 24)
            ef_construction = d.get("ef_construction", ef_construction)
            alpha = d.get("alpha", alpha)
        elif isinstance(hnsw_m, (list, tuple)):
            args = hnsw_m
            hnsw_m = args[0]
            ef_construction = args[1] if len(args) > 1 else ef_construction
            alpha = args[2] if len(args) > 2 else alpha
        self.metric = metric
        self.dimension = int(dimension)
        self.count = int(count)
        self.hnsw_m = int(hnsw_m)
        self.ef_construction = int(ef_construction)
        self.alpha = float(alpha)

        self.ef = max(100, self.count)
        self.term_eps = -1.0
        self.index = None
        self._prepare_cpp = None
        self.run_prepared_query = None
        self._out = np.empty(self.count, dtype=np.int64)
        self._prep_k = self.count
        self._batch_out = None
        self._batch_k = self.count

    def done(self) -> None:
        self.index = None
        self._prepare_cpp = None
        self.run_prepared_query = None
        self._batch_out = None
        gc.collect()

    def fit(self, X: np.ndarray) -> None:
        if self.index is not None:
            self.done()
        X_u8 = np.ascontiguousarray(X, dtype=np.uint8)
        self.index = arcflare.Index(
            dimension=int(X_u8.shape[1]) * 8,
            metric="hamming",
            m=self.hnsw_m,
            ef_construction=self.ef_construction,
            advanced=arcflare.AdvancedConfig(alpha=self.alpha, n_threads=1),
        )
        self.index.build(X_u8)
        self._prepare_cpp = self.index.prepare_query
        self.run_prepared_query = self.index.run_prepared_query

    def _apply_query_params(self, k: int) -> None:
        self.index.set_search_config(
            arcflare.SearchConfig(
                k=int(k),
                ef=self.ef,
                advanced=arcflare.AdvancedSearchConfig(term_eps=self.term_eps),
            )
        )

    def set_query_arguments(self, ef, term_eps: float = -1.0) -> None:
        if isinstance(ef, dict):
            d = ef
            ef = int(d.get("ef", 100))
            term_eps = float(d.get("term_eps", term_eps))
        elif isinstance(ef, (list, tuple)):
            args = ef
            ef = int(args[0])
            term_eps = float(args[1]) if len(args) > 1 else -1.0
        self.ef = int(ef)
        self.term_eps = float(term_eps)
        self._prep_k = self.count
        self._apply_query_params(self.count)

    def prepare_query(self, v: np.ndarray, n: int) -> None:
        if n != self._prep_k:
            self._prep_k = int(n)
            self._out = np.empty(self._prep_k, dtype=np.int64)
            self._apply_query_params(self._prep_k)
        q = v if (isinstance(v, np.ndarray) and v.dtype == np.uint8 and v.flags.c_contiguous) else np.ascontiguousarray(v, dtype=np.uint8)
        self._prepare_cpp(q, self._out)

    def get_prepared_query_results(self) -> np.ndarray:
        out = self._out
        if len(out) > 0 and out[-1] >= 0:
            return out
        return out[out >= 0]

    def query(self, v: np.ndarray, n: int) -> np.ndarray:
        self.prepare_query(v, n)
        self.run_prepared_query()
        return self.get_prepared_query_results()

    def prepare_batch_query(self, X: np.ndarray, n: int) -> None:
        n_int = int(n)
        if n_int != self._batch_k:
            self._batch_k = n_int
            self._apply_query_params(n_int)
        X_u8 = np.ascontiguousarray(X, dtype=np.uint8)
        nq = int(X_u8.shape[0])
        if self._batch_out is None or self._batch_out.shape != (nq, n_int):
            self._batch_out = np.empty((nq, n_int), dtype=np.int64)
        self.index.prepare_batch_query(X_u8, self._batch_out)

    def run_batch_query(self) -> None:
        self.index.run_batch_query()

    def get_batch_results(self) -> np.ndarray:
        return self._batch_out

    def batch_query(self, X: np.ndarray, n: int) -> np.ndarray:
        self.prepare_batch_query(X, n)
        self.run_batch_query()
        return self.get_batch_results()

    def __str__(self) -> str:
        return (
            f"ArcFlareBinary(M={self.hnsw_m}, efc={self.ef_construction}, "
            f"alpha={self.alpha}, ef={self.ef})"
        )
