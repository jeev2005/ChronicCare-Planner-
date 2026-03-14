"""
Vector Store — Medical knowledge retrieval (RAG).

Uses sentence-transformers when available (local dev with GPU),
falls back to scikit-learn TF-IDF similarity (lightweight, HF Spaces).
"""

import numpy as np
from typing import List, Dict


# ─── Medical Knowledge Base ──────────────────────────────────────────────────

MEDICAL_KNOWLEDGE = [
    # Diabetes guidelines
    "ADA Guidelines: Target HbA1c below 7% for most adults with diabetes. Fasting glucose target 80-130 mg/dL.",
    "Post-meal glucose should be below 180 mg/dL two hours after eating for diabetic patients.",
    "Hypoglycemia is defined as blood glucose below 70 mg/dL. Severe hypoglycemia is below 54 mg/dL. Treat with 15g fast-acting carbohydrates.",
    "For Type 2 Diabetes, Metformin is first-line therapy. Lifestyle modifications including diet and exercise are foundational.",
    "Regular physical activity improves insulin sensitivity. 150 minutes per week of moderate exercise is recommended.",
    "Dawn phenomenon causes glucose to rise between 4-8 AM due to hormonal changes. Adjust insulin or medication timing accordingly.",
    "Carbohydrate counting is essential for insulin-dependent diabetics. 1 unit of rapid insulin typically covers 15g of carbs.",
    "Stress and illness significantly raise blood glucose due to cortisol and adrenaline release. Increase monitoring during these periods.",
    "Low glycemic index foods (oats, legumes, non-starchy vegetables) cause slower glucose rise than high GI foods.",
    "Alcohol can cause delayed hypoglycemia hours after consumption. Always eat when drinking alcohol.",

    # Hypertension guidelines
    "JNC Guidelines: Stage 1 hypertension is 130-139/80-89 mmHg. Stage 2 is 140+/90+ mmHg.",
    "Hypertensive crisis is systolic above 180 or diastolic above 120 mmHg. Requires immediate medical attention.",
    "DASH diet reduces BP by 8-14 mmHg. Focus on fruits, vegetables, low-fat dairy, and reduced sodium.",
    "Sodium restriction below 2300mg per day is recommended for hypertension management.",
    "Regular aerobic exercise can reduce systolic BP by 4-9 mmHg. Start with 30 minutes of brisk walking.",
    "White coat hypertension: BP elevated only in clinical settings. Home monitoring important for accurate assessment.",
    "ACE inhibitors and ARBs are preferred for diabetic patients with hypertension due to kidney protection.",
    "Potassium-rich foods (bananas, sweet potatoes, spinach) help counter the effects of sodium on blood pressure.",
    "Stress management techniques (deep breathing, meditation) can reduce BP by 5-10 mmHg.",
    "Sleep apnea is associated with treatment-resistant hypertension. Consider sleep study if BP is difficult to control.",

    # Combined management
    "Patients with both diabetes and hypertension have significantly higher cardiovascular risk. Aggressive management of both is essential.",
    "ACE inhibitors protect kidneys in diabetic hypertensive patients. Monitor creatinine and potassium.",
    "Obesity management through caloric restriction and exercise addresses both diabetes and hypertension simultaneously.",
    "Annual eye exams, kidney function tests, and foot exams are critical for diabetic patients.",
    "Statin therapy is recommended for most diabetic patients over 40 to reduce cardiovascular risk.",
]


# ─── Lightweight TF-IDF Retriever (no PyTorch needed) ────────────────────────

class _TfidfRetriever:
    """Scikit-learn TF-IDF cosine similarity — tiny footprint."""

    def __init__(self, documents: List[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        self._cos = cosine_similarity
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self._vectorizer.fit_transform(documents)

    def query(self, text: str, top_k: int = 4):
        vec = self._vectorizer.transform([text])
        scores = self._cos(vec, self._matrix).flatten()
        top_idx = scores.argsort()[-top_k:][::-1]
        return top_idx, scores[top_idx]


# ─── Milvus Memory Store ─────────────────────────────────────────────────────

class MilvusMemoryStore:
    """
    Vector store for semantic retrieval of medical knowledge.
    Uses sentence-transformers if installed, otherwise TF-IDF fallback.
    Falls back to in-memory search if Milvus is not available.
    """

    COLLECTION_NAME = "medical_knowledge"
    EMBEDDING_DIM = 384  # all-MiniLM-L6-v2

    def __init__(self):
        self.use_milvus = False
        self.local_docs = []
        self.local_embeddings = None
        self.model = None
        self._tfidf = None

        # Try sentence-transformers first (rich embeddings)
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
            print("[Memory] Using sentence-transformers for embeddings")
        except ImportError:
            print("[Memory] sentence-transformers not installed — using TF-IDF fallback")

        # Try Milvus
        try:
            from pymilvus import connections, Collection, CollectionSchema, FieldSchema, DataType, utility
            connections.connect("default", host="localhost", port="19530")
            self._setup_collection()
            self.use_milvus = True
            print("[Milvus] Connected successfully")
        except Exception as e:
            print(f"[Milvus] Not available ({e}). Using in-memory fallback.")
            self._setup_local_fallback()

    def _setup_collection(self):
        from pymilvus import Collection, CollectionSchema, FieldSchema, DataType, utility
        if utility.has_collection(self.COLLECTION_NAME):
            self.collection = Collection(self.COLLECTION_NAME)
            self.collection.load()
            return

        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=2000),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.EMBEDDING_DIM),
        ]
        schema = CollectionSchema(fields, description="Medical knowledge base")
        self.collection = Collection(self.COLLECTION_NAME, schema)
        index_params = {"metric_type": "COSINE", "index_type": "IVF_FLAT", "params": {"nlist": 64}}
        self.collection.create_index("embedding", index_params)
        self._populate(MEDICAL_KNOWLEDGE)
        self.collection.load()

    def _setup_local_fallback(self):
        self.local_docs = MEDICAL_KNOWLEDGE.copy()
        if self.model:
            self.local_embeddings = self.model.encode(MEDICAL_KNOWLEDGE, normalize_embeddings=True)
        else:
            self._tfidf = _TfidfRetriever(MEDICAL_KNOWLEDGE)
        print("[Memory] In-memory knowledge base ready with", len(self.local_docs), "documents")

    def _populate(self, texts: List[str]):
        if not self.model:
            return
        embeddings = self.model.encode(texts, normalize_embeddings=True).tolist()
        self.collection.insert([texts, embeddings])
        self.collection.flush()

    def retrieve(self, query: str, top_k: int = 4) -> List[str]:
        """Semantic search: returns the most relevant medical guidelines."""
        if self.use_milvus and self.model:
            query_embedding = self.model.encode([query], normalize_embeddings=True)
            results = self.collection.search(
                data=query_embedding.tolist(),
                anns_field="embedding",
                param={"metric_type": "COSINE", "params": {"nprobe": 10}},
                limit=top_k,
                output_fields=["text"],
            )
            return [hit.entity.get("text") for hit in results[0]]

        # In-memory path
        if self.model and self.local_embeddings is not None:
            query_embedding = self.model.encode([query], normalize_embeddings=True)
            similarities = np.dot(self.local_embeddings, query_embedding.T).flatten()
            top_indices = similarities.argsort()[-top_k:][::-1]
            return [self.local_docs[i] for i in top_indices]

        # TF-IDF path (lightweight)
        if self._tfidf:
            top_indices, _ = self._tfidf.query(query, top_k)
            return [self.local_docs[i] for i in top_indices]

        return MEDICAL_KNOWLEDGE[:top_k]

    def add_patient_note(self, note: str):
        if self.use_milvus and self.model:
            embedding = self.model.encode([note], normalize_embeddings=True).tolist()
            self.collection.insert([[note], embedding])
            self.collection.flush()
        else:
            self.local_docs.append(note)
            if self.model and self.local_embeddings is not None:
                new_embedding = self.model.encode([note], normalize_embeddings=True)
                self.local_embeddings = np.vstack([self.local_embeddings, new_embedding])
            elif self._tfidf:
                # Rebuild TF-IDF with the new document
                self._tfidf = _TfidfRetriever(self.local_docs)


# ─── Singleton ────────────────────────────────────────────────────────────────
_store = None

def get_memory_store() -> MilvusMemoryStore:
    global _store
    if _store is None:
        _store = MilvusMemoryStore()
    return _store
