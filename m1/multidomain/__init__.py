"""Four-domain MMed-RAG: one shared encoder, one retriever per domain, one generator.

This package extends the existing project, it does not replace any of it. It reuses the
dataset adapters (:mod:`m1.dataset`), the RN50 encoder (:mod:`m1.embedding.rn50`), the
adaptive context selection (:mod:`m1.retrieval.context_selection`), the domain router and
its evaluation (:mod:`m1.routing`), the metrics (:mod:`m1.eval`) and the llama.cpp server
wrapper (:mod:`m1.inference.medgemma`).

``schema`` and ``splits`` need the standard library only. NumPy, Pillow, FAISS and the
encoders' own libraries are imported where they are used.
"""
