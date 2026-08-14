"""
rag_store.py
============
The retrieval half of the system: a small searchable library of opening
theory and historical game notes.

HOW IT WORKS
------------
1. Read knowledge/openings.jsonl. Each line is one document.
2. Cut every document into overlapping chunks of text.
3. Turn every chunk into a TF-IDF vector with scikit-learn.
4. To answer a query, turn the query into a vector too and return the chunks
   with the highest cosine similarity.

WHY TF-IDF AND NOT SENTENCE EMBEDDINGS
--------------------------------------
TF-IDF needs no model download, no GPU, and starts in milliseconds. That
matters a lot when the app has to cold-start inside a free hosting tier.
Chess text is also full of exact tokens ("Sicilian", "Nf3", "d4") which
keyword matching handles very well. If you later want embeddings, this class
is the only file you have to change - everything else calls search() and does
not care how it works inside.

Every setting used here lives in parameters.py.
"""

import json
import os
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import parameters


class TextChunker:
    """Cuts long text into overlapping pieces. One job, done simply."""

    def __init__(self):
        self.chunk_size = parameters.RAG_CHUNK_SIZE
        self.overlap = parameters.RAG_CHUNK_OVERLAP

    def split(self, text):
        """Returns a list of strings."""
        cleaned = text.strip()
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        pieces = []
        start_at = 0
        step = self.chunk_size - self.overlap
        if step < 1:
            step = self.chunk_size

        while start_at < len(cleaned):
            end_at = start_at + self.chunk_size
            piece = cleaned[start_at:end_at].strip()
            if len(piece) > 0:
                pieces.append(piece)
            if end_at >= len(cleaned):
                break
            start_at = start_at + step

        return pieces


class RagStore:
    """
    The searchable library.

    Typical use:
        store = RagStore()
        store.load()
        results = store.search("Sicilian Defence main ideas")
    """

    def __init__(self):
        self.chunker = TextChunker()
        self.vectoriser = None
        self.chunk_matrix = None      # the TF-IDF vectors, one row per chunk
        self.chunk_records = []       # the text and metadata for each chunk
        self.is_ready = False
        self.last_error_message = ""

    # -- building the index ----------------------------------------------

    def load(self):
        """
        Get the index ready. Uses the cached file if one exists and caching is
        switched on in parameters.py, otherwise builds from scratch.
        Returns True on success.
        """
        if parameters.RAG_USE_CACHED_INDEX and self.try_to_load_cache():
            self.is_ready = True
            return True

        built_ok = self.build_from_knowledge_file()
        if built_ok and parameters.RAG_USE_CACHED_INDEX:
            self.save_cache()
        self.is_ready = built_ok
        return built_ok

    def build_from_knowledge_file(self):
        """Read the JSONL file, chunk it, and fit the TF-IDF vectoriser."""
        documents = self.read_knowledge_file()
        if documents is None:
            return False

        self.chunk_records = []
        for document in documents:
            body_text = document.get("text", "")
            pieces = self.chunker.split(body_text)
            for piece_number in range(len(pieces)):
                self.chunk_records.append(
                    {
                        "title": document.get("title", "Untitled"),
                        "source": document.get("source", "unknown"),
                        "eco": document.get("eco", ""),
                        "tags": document.get("tags", []),
                        "chunk_number": piece_number,
                        "text": pieces[piece_number],
                    }
                )

        if len(self.chunk_records) == 0:
            self.last_error_message = "The knowledge file produced no chunks."
            return False

        all_chunk_texts = []
        for record in self.chunk_records:
            # Put the title into the searchable text so a query naming an
            # opening finds it even if the body never repeats the name.
            searchable = record["title"] + " " + " ".join(record["tags"]) + " " + record["text"]
            all_chunk_texts.append(searchable)

        self.vectoriser = TfidfVectorizer(
            lowercase=parameters.RAG_LOWERCASE,
            ngram_range=(parameters.RAG_NGRAM_MIN, parameters.RAG_NGRAM_MAX),
            max_features=parameters.RAG_MAX_FEATURES,
            stop_words="english",
        )
        self.chunk_matrix = self.vectoriser.fit_transform(all_chunk_texts)
        return True

    def read_knowledge_file(self):
        """Read openings.jsonl. Returns a list of dictionaries, or None."""
        if not os.path.isfile(parameters.KNOWLEDGE_FILE):
            self.last_error_message = (
                "Knowledge file not found: " + parameters.KNOWLEDGE_FILE
            )
            return None

        documents = []
        handle = open(parameters.KNOWLEDGE_FILE, "r", encoding="utf-8")
        line_number = 0
        for line in handle:
            line_number = line_number + 1
            stripped = line.strip()
            if stripped == "":
                continue
            try:
                documents.append(json.loads(stripped))
            except json.JSONDecodeError as problem:
                handle.close()
                self.last_error_message = (
                    "Bad JSON on line " + str(line_number) + ": " + str(problem)
                )
                return None
        handle.close()
        return documents

    # -- searching --------------------------------------------------------

    def search(self, query_text, how_many=None):
        """
        Find the chunks that best match the query.

        Returns a list of dictionaries, best match first:
            {"title": ..., "source": ..., "eco": ..., "text": ..., "score": 0.31}
        """
        if not self.is_ready:
            return []

        if how_many is None:
            how_many = parameters.RAG_TOP_K

        cleaned_query = query_text.strip()
        if cleaned_query == "":
            return []

        query_vector = self.vectoriser.transform([cleaned_query])
        similarity_scores = cosine_similarity(query_vector, self.chunk_matrix)[0]

        # Pair each score with its chunk number, then sort.
        scored_pairs = []
        for chunk_number in range(len(similarity_scores)):
            scored_pairs.append((float(similarity_scores[chunk_number]), chunk_number))
        scored_pairs.sort(reverse=True)

        results = []
        for score, chunk_number in scored_pairs[:how_many]:
            if score < parameters.RAG_MIN_SCORE:
                continue
            record = self.chunk_records[chunk_number]
            results.append(
                {
                    "title": record["title"],
                    "source": record["source"],
                    "eco": record["eco"],
                    "text": record["text"],
                    "score": round(score, 4),
                }
            )

        return results

    def search_for_position(self, moves_as_text, extra_words=""):
        """
        A convenience wrapper: search using the moves played so far plus any
        extra words. Used when the agent asks 'what opening is this'.
        """
        query = moves_as_text + " " + extra_words
        return self.search(query)

    # -- caching ----------------------------------------------------------

    def save_cache(self):
        """Write the built index to disk so the next start-up is instant."""
        parameters.make_sure_folders_exist()
        bundle = {
            "vectoriser": self.vectoriser,
            "chunk_matrix": self.chunk_matrix,
            "chunk_records": self.chunk_records,
            "source_file_time": self.get_knowledge_file_time(),
        }
        handle = open(parameters.RAG_INDEX_FILE, "wb")
        pickle.dump(bundle, handle)
        handle.close()

    def try_to_load_cache(self):
        """
        Load the cached index, but only if the knowledge file has not changed
        since the cache was written. Returns True if the cache was usable.
        """
        if not os.path.isfile(parameters.RAG_INDEX_FILE):
            return False

        try:
            handle = open(parameters.RAG_INDEX_FILE, "rb")
            bundle = pickle.load(handle)
            handle.close()
        except Exception:
            return False

        if bundle.get("source_file_time") != self.get_knowledge_file_time():
            return False

        self.vectoriser = bundle["vectoriser"]
        self.chunk_matrix = bundle["chunk_matrix"]
        self.chunk_records = bundle["chunk_records"]
        return True

    def get_knowledge_file_time(self):
        """When the knowledge file was last modified. Used to spot stale caches."""
        if not os.path.isfile(parameters.KNOWLEDGE_FILE):
            return 0
        return os.path.getmtime(parameters.KNOWLEDGE_FILE)

    # -- information ------------------------------------------------------

    def describe(self):
        if not self.is_ready:
            return "RAG store not loaded. " + self.last_error_message
        return (
            str(len(self.chunk_records)) + " chunks indexed, TF-IDF with "
            + str(self.chunk_matrix.shape[1]) + " features, top-k = "
            + str(parameters.RAG_TOP_K)
        )


if __name__ == "__main__":
    # Running this file directly is a quick check that retrieval works.
    store = RagStore()
    if not store.load():
        print("Failed to load: " + store.last_error_message)
    else:
        print(store.describe())
        print("")
        for hit in store.search("Sicilian Defence main ideas for Black"):
            print("[" + str(hit["score"]) + "] " + hit["title"])
            print("   " + hit["text"][:140] + "...")
