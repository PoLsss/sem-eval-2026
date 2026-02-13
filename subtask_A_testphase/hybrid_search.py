"""
Hybrid Search Implementation using LangChain 1.2.4
Combines BM25 (lexical) and FAISS Vector embeddings (semantic) search
Works with pre-embedded collection-isolated data
Uses native LangChain retrievers and vectorstores
"""

import logging
import json
import sys
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
import shutil

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings

from data_loader import DataLoader, Query, Document as CorpusDocument
from embedding_generator import EmbeddingGenerator


class EmbeddingGeneratorAdapter(Embeddings):
    """
    Adapter to make EmbeddingGenerator compatible with LangChain 1.2.4 Embeddings interface.
    """
    
    def __init__(self, embedding_generator: EmbeddingGenerator):
        """
        Initialize adapter.
        
        Args:
            embedding_generator: EmbeddingGenerator instance
        """
        self.embedding_generator = embedding_generator
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of documents.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            List of embeddings
        """
        embeddings = self.embedding_generator.encode_documents(texts)
        return embeddings.tolist() if isinstance(embeddings, np.ndarray) else embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """
        Embed a single query.
        
        Args:
            text: Query text to embed
            
        Returns:
            Embedding as list of floats
        """
        embedding = self.embedding_generator.encode_queries([text])
        result = embedding[0] if len(embedding.shape) > 1 else embedding
        return result.tolist() if isinstance(result, np.ndarray) else result


class HybridSearchRetriever:
    """
    Hybrid retriever combining BM25 and FAISS vector search.
    Loads pre-computed FAISS indices instead of re-embedding.
    Isolates searches to a single collection.
    """
    
    def __init__(
        self,
        collection: str,
        corpus: Dict[str, CorpusDocument],
        embedding_generator: EmbeddingGenerator,
        faiss_index_path: Path = None,
        weight_bm25: float = 0.3,
        weight_vector: float = 0.7,
        logger: logging.Logger = None
    ):
        """
        Initialize Hybrid Retriever.
        
        Args:
            collection: Collection name
            corpus: Dictionary mapping doc_id to Document objects
            embedding_generator: EmbeddingGenerator instance
            faiss_index_path: Path to pre-computed FAISS index
            weight_bm25: Weight for BM25 (0-1)
            weight_vector: Weight for vector search (0-1)
            logger: Logger instance
        """
        self.collection = collection
        self.corpus = corpus
        self.embedding_generator = embedding_generator
        self.faiss_index_path = faiss_index_path
        self.logger = logger or logging.getLogger(__name__)
        
        # Normalize weights
        total_weight = weight_bm25 + weight_vector
        self.weight_bm25 = weight_bm25 / total_weight
        self.weight_vector = weight_vector / total_weight
        
        # Build retrievers
        self._build_retrievers()
        
        self.logger.info(
            f"HybridSearchRetriever initialized for collection '{collection}' "
            f"with weights: BM25={self.weight_bm25:.2f}, Vector={self.weight_vector:.2f}"
        )
    
    def _build_retrievers(self):
        """Build BM25 and load pre-computed FAISS index."""
        # Prepare documents for BM25
        doc_ids = list(self.corpus.keys())
        doc_texts = [self.corpus[doc_id].text for doc_id in doc_ids]
        
        # Create LangChain Document objects
        langchain_docs = []
        for doc_id, text in zip(doc_ids, doc_texts):
            doc = Document(
                page_content=text,
                metadata={"doc_id": doc_id, "collection": self.collection}
            )
            langchain_docs.append(doc)
        
        # Build BM25 Retriever
        self.bm25_retriever = BM25Retriever.from_documents(langchain_docs)
        self.logger.info(f"BM25 index built for {len(langchain_docs)} documents")
        
        # Load pre-computed FAISS index
        embedding_adapter = EmbeddingGeneratorAdapter(self.embedding_generator)
        
        if self.faiss_index_path:
            index_path = Path(self.faiss_index_path)
            faiss_index_file = index_path / 'faiss.index'
            
            self.logger.info(f"Checking FAISS index at: {index_path}")
            self.logger.info(f"Looking for index file: {faiss_index_file}")
            
            # Check if faiss.index file exists
            if faiss_index_file.exists():
                try:
                    self.logger.info(f"Found faiss.index, preparing to load...")
                    
                    # Create a temporary folder for LangChain format
                    temp_index_dir = index_path / '.temp_lc_index'
                    temp_index_dir.mkdir(parents=True, exist_ok=True)
                    
                    # Copy faiss.index to index.faiss (LangChain's expected format)
                    temp_faiss_file = temp_index_dir / 'index.faiss'
                    shutil.copy(str(faiss_index_file), str(temp_faiss_file))
                    
                    self.logger.info(f"Loading FAISS index from folder: {temp_index_dir}")
                    self.faiss_store = FAISS.load_local(
                        str(temp_index_dir),
                        embedding_adapter,
                        allow_dangerous_deserialization=True
                    )
                    self.logger.info(f"✓ FAISS index loaded successfully from {faiss_index_file}")
                    
                except Exception as e:
                    self.logger.error(f"Failed to load FAISS index: {e}")
                    self.logger.info("Creating FAISS index from documents...")
                    self.faiss_store = FAISS.from_documents(langchain_docs, embedding_adapter)
            else:
                self.logger.info(f"No FAISS index found at {faiss_index_file}. Creating from documents...")
                self.faiss_store = FAISS.from_documents(langchain_docs, embedding_adapter)
        else:
            self.logger.info("No FAISS index path provided. Creating from documents...")
            self.faiss_store = FAISS.from_documents(langchain_docs, embedding_adapter)
        
        self.logger.info(f"FAISS vector store ready with {len(langchain_docs)} documents")
    
    def retrieve(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Retrieve documents using hybrid search.
        
        Args:
            query: Query text
            top_k: Number of top documents to retrieve
            
        Returns:
            List of dictionaries with doc_id, text, score
        """
        # Retrieve from both methods
        bm25_docs = self.bm25_retriever.get_relevant_documents(query)
        vector_docs = self.faiss_store.similarity_search(query, k=top_k)
        
        # Combine results with weighted scores
        doc_scores = {}
        
        # Add BM25 results (use position as proxy for score)
        for idx, doc in enumerate(bm25_docs[:top_k]):
            doc_id = doc.metadata["doc_id"]
            bm25_score = 1.0 - (idx / max(len(bm25_docs), 1))
            doc_scores[doc_id] = {"bm25": bm25_score, "vector": 0.0, "text": doc.page_content}
        
        # Add Vector results (get similarity scores)
        for idx, doc in enumerate(vector_docs[:top_k]):
            doc_id = doc.metadata["doc_id"]
            vector_score = 1.0 - (idx / max(len(vector_docs), 1))
            if doc_id in doc_scores:
                doc_scores[doc_id]["vector"] = vector_score
            else:
                doc_scores[doc_id] = {"bm25": 0.0, "vector": vector_score, "text": doc.page_content}
        
        # Calculate hybrid scores
        hybrid_scores = []
        for doc_id, scores in doc_scores.items():
            hybrid_score = (self.weight_bm25 * scores["bm25"] + 
                           self.weight_vector * scores["vector"])
            hybrid_scores.append((doc_id, hybrid_score, scores["text"]))
        
        # Sort by hybrid score and return top-k
        hybrid_scores.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for doc_id, score, text in hybrid_scores[:top_k]:
            results.append({
                "doc_id": doc_id,
                "text": text,
                "score": float(score),
                "collection": self.collection
            })
        
        return results


class HybridSearchPipeline:
    """
    Collection-aware Hybrid Search Pipeline.
    Manages multiple HybridSearchRetrievers for different collections.
    """
    
    def __init__(
        self,
        embedding_generator: EmbeddingGenerator,
        data_loader: DataLoader,
        logger: logging.Logger = None
    ):
        """
        Initialize Hybrid Search Pipeline.
        
        Args:
            embedding_generator: EmbeddingGenerator instance
            data_loader: DataLoader instance
            logger: Logger instance
        """
        self.embedding_generator = embedding_generator
        self.data_loader = data_loader
        self.logger = logger or logging.getLogger(__name__)
        
        # Cache retrievers per collection
        self.retrievers: Dict[str, HybridSearchRetriever] = {}
        self.corpora: Dict[str, Dict[str, CorpusDocument]] = {}
    
    def get_retriever(
        self,
        collection: str,
        corpus_file: Path,
        faiss_index_path: Path = None,
        weight_bm25: float = 0.3,
        weight_vector: float = 0.7
    ) -> HybridSearchRetriever:
        """
        Get or create a HybridSearchRetriever for a collection.
        
        Args:
            collection: Collection name
            corpus_file: Path to corpus JSONL file
            faiss_index_path: Path to pre-computed FAISS index
            weight_bm25: Weight for BM25 scores
            weight_vector: Weight for vector scores
            
        Returns:
            HybridSearchRetriever instance for the collection
        """
        # Return cached retriever if available
        if collection in self.retrievers:
            self.logger.info(f"Using cached retriever for collection '{collection}'")
            return self.retrievers[collection]
        
        self.logger.info(f"Creating new retriever for collection '{collection}'")
        
        # Load corpus
        corpus = self.data_loader.load_corpus(corpus_file)
        self.logger.info(f"Loaded corpus for '{collection}': {len(corpus)} documents")
        
        # Create Hybrid retriever
        retriever = HybridSearchRetriever(
            collection=collection,
            corpus=corpus,
            embedding_generator=self.embedding_generator,
            faiss_index_path=faiss_index_path,
            weight_bm25=weight_bm25,
            weight_vector=weight_vector,
            logger=self.logger
        )
        
        # Cache retriever and corpus
        self.retrievers[collection] = retriever
        self.corpora[collection] = corpus
        
        return retriever
    
    def retrieve(
        self,
        query: str,
        collection: str,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Retrieve documents using hybrid search for a specific collection.
        
        Args:
            query: Query text
            collection: Collection name
            top_k: Number of top documents to retrieve
            
        Returns:
            List of dictionaries with doc_id, text, score, and metadata
        """
        if collection not in self.retrievers:
            raise ValueError(f"Collection '{collection}' not initialized")
        
        retriever = self.retrievers[collection]
        return retriever.retrieve(query, top_k)
    
    def batch_retrieve(
        self,
        queries: Dict[str, str],
        collection: str,
        top_k: int = 10
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Batch retrieve for multiple queries in a collection.
        
        Args:
            queries: Dictionary mapping query_id -> query_text
            collection: Collection name
            top_k: Number of top documents per query
            
        Returns:
            Dictionary mapping query_id -> list of results
        """
        batch_results = {}
        total = len(queries)
        
        for idx, (query_id, query_text) in enumerate(queries.items(), 1):
            results = self.retrieve(query_text, collection, top_k)
            batch_results[query_id] = results
            
            if idx % 50 == 0 or idx == total:
                self.logger.info(f"Batch progress: {idx}/{total} queries")
        
        return batch_results
    
    def get_collection_info(self, collection: str) -> Dict[str, Any]:
        """
        Get information about a collection's retriever.
        
        Args:
            collection: Collection name
            
        Returns:
            Dictionary with collection information
        """
        if collection not in self.retrievers:
            raise ValueError(f"Collection '{collection}' not initialized")
        
        retriever = self.retrievers[collection]
        corpus = self.corpora[collection]
        
        return {
            "collection": collection,
            "total_documents": len(corpus),
            "isolation_verified": retriever.collection == collection,
            "weight_bm25": retriever.weight_bm25,
            "weight_vector": retriever.weight_vector
        }

# ============================================================================
# MAIN PIPELINE WITH FILE I/O
# ============================================================================

def setup_logger(log_level: str = "INFO") -> logging.Logger:
    """Setup logger for hybrid search pipeline."""
    log_path = Path(__file__).parent / 'hybrid_search_pipeline.log'
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path)
        ]
    )
    
    return logging.getLogger(__name__)


def initialize_components(config, logger: logging.Logger) -> dict:
    """Initialize all pipeline components."""
    logger.info("Initializing pipeline components...")
    
    # Data loader
    data_loader = DataLoader(logger=logger)
    
    # Embedding generator
    embedding_generator = EmbeddingGenerator(
        model_name=config.embedding_model,
        device=config.device,
        max_seq_length=config.max_seq_length,
        batch_size=config.batch_size,
        logger=logger
    )
    
    logger.info("Components initialized")
    
    return {
        'data_loader': data_loader,
        'embedding_generator': embedding_generator
    }


def load_and_group_queries(input_file: Path, logger: logging.Logger) -> Tuple[Dict[str, List[Dict]], Dict[str, Query]]:
    """
    Load queries from input file and group by collection.
    
    Args:
        input_file: Path to input JSONL file
        logger: Logger instance
        
    Returns:
        Tuple of (grouped_data, all_queries)
    """
    logger.info(f"Loading queries from {input_file}")
    
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")
    
    grouped_data = defaultdict(list)
    all_queries = {}
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                task_id = data.get('task_id', '')
                collection = data.get('Collection', '')
                input_list = data.get('input', [])
                
                # Extract query text from user utterances
                user_texts = []
                for turn in input_list:
                    if turn.get('speaker') == 'user':
                        user_texts.append(turn.get('text', ''))
                
                query_text = '\n'.join(user_texts)
                
                # Create Query object
                query = Query(
                    query_id=task_id,
                    text=query_text
                )
                all_queries[task_id] = query
                
                # Group by collection
                grouped_data[collection].append(data)
                
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse line {line_num}: {e}")
                continue
    
    logger.info(f"Loaded {len(all_queries)} queries from {len(grouped_data)} collections")
    for collection, tasks in grouped_data.items():
        logger.info(f"  - {collection}: {len(tasks)} queries")
    
    return dict(grouped_data), all_queries


def process_collection_hybrid(
    config,
    pipeline: HybridSearchPipeline,
    collection: str,
    task_ids: List[str],
    all_queries: Dict[str, Query],
    weight_bm25: float,
    weight_vector: float,
    logger: logging.Logger,
    retrieval_k: int = 100
) -> Dict[str, List[Tuple[str, float]]]:
    """
    Process queries for a single collection using hybrid search.
    
    Args:
        config: Configuration object
        pipeline: HybridSearchPipeline instance
        collection: Collection name
        task_ids: List of task IDs for this collection
        all_queries: All Query objects
        weight_bm25: Weight for BM25
        weight_vector: Weight for vector search
        logger: Logger instance
        retrieval_k: Number of top documents to retrieve
        
    Returns:
        Dictionary mapping task_id -> list of (doc_id, score)
    """
    logger.info("=" * 70)
    logger.info(f"Processing Collection: {collection}")
    logger.info(f"Number of queries: {len(task_ids)}")
    logger.info(f"Weights - BM25: {weight_bm25}, Vector: {weight_vector}")
    logger.info("=" * 70)
    
    # Get file paths
    corpus_file = config.get_corpus_file(collection)
    faiss_index_path = config.get_index_path(collection)
    
    # Initialize retriever for this collection
    pipeline.get_retriever(
        collection=collection,
        corpus_file=corpus_file,
        faiss_index_path=faiss_index_path,
        weight_bm25=weight_bm25,
        weight_vector=weight_vector
    )
    
    # Get queries for this collection
    collection_queries = {tid: all_queries[tid] for tid in task_ids}
    
    # Retrieve documents using hybrid search
    logger.info(f"Retrieving top-{retrieval_k} documents using hybrid search...")
    
    hybrid_results = {}
    total = len(collection_queries)
    
    for idx, (task_id, query_obj) in enumerate(collection_queries.items(), 1):
        results = pipeline.retrieve(
            query=query_obj.text,
            collection=collection,
            top_k=retrieval_k
        )
        
        # Convert to (doc_id, score) tuples
        hybrid_results[task_id] = [(r['doc_id'], r['score']) for r in results]
        
        if idx % 50 == 0 or idx == total:
            logger.info(f"   Progress: {idx}/{total} queries retrieved")
    
    logger.info(f"Hybrid retrieval complete for {collection}")
    logger.info("=" * 70 + "\n")
    
    return hybrid_results


def save_results(
    all_results: Dict[str, List[Tuple[str, float]]],
    all_corpora: Dict[str, Dict[str, Any]],
    grouped_data: Dict[str, List[Dict]],
    output_file: Path,
    logger: logging.Logger
):
    """
    Save all results to a single JSONL file.
    
    Args:
        all_results: Dictionary mapping task_id -> list of (doc_id, score)
        all_corpora: Dictionary mapping collection -> corpus
        grouped_data: Grouped input data by collection
        output_file: Path to output JSONL file
        logger: Logger instance
    """
    logger.info(f"Saving results to {output_file}")
    
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Create lookup dict from task_id to input data
    input_data_lookup = {}
    for collection, tasks in grouped_data.items():
        for task in tasks:
            task_id = task.get('task_id', '')
            input_data_lookup[task_id] = task
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for task_id, doc_scores in all_results.items():
            # Get input data
            task_data = input_data_lookup.get(task_id, {})
            collection = task_data.get('Collection', '')
            
            # Get corpus for this collection
            corpus = all_corpora.get(collection, {})
            
            # Build contexts list
            contexts = []
            for doc_id, score in doc_scores:
                context = {
                    "document_id": doc_id,
                    "score": float(score)
                }
                
                # Add document text if available
                if doc_id in corpus:
                    doc = corpus[doc_id]
                    context["text"] = doc.text
                
                contexts.append(context)
            
            # Create output object
            output_obj = {
                "conversation_id": task_data.get("conversation_id", ""),
                "task_id": task_id,
                "Collection": collection,
                "input": task_data.get("input", []),
                "contexts": contexts
            }
            
            f.write(json.dumps(output_obj, ensure_ascii=False) + '\n')
    
    logger.info(f"✓ Results saved: {len(all_results)} queries")
    logger.info(f"✓ Output file: {output_file}")


def main():
    """Main entry point for hybrid search pipeline."""
    import sys
    from config import Config
    
    # Load configuration
    config = Config()
    logger = setup_logger(config.log_level)
    
    logger.info("=" * 70)
    logger.info("HYBRID SEARCH RETRIEVAL PIPELINE - TEST PHASE")
    logger.info("=" * 70)
    logger.info(f"Configuration:")
    logger.info(f"  Embedding Model: {config.embedding_model}")
    logger.info(f"  Device: {config.device}")
    logger.info(f"  Similarity Metric: {config.similarity_metric}")
    logger.info(f"  Input File: {config.get_input_file()}")
    logger.info(f"  Output File: {config.get_output_file()}")
    logger.info("=" * 70 + "\n")
    
    # Initialize components
    components = initialize_components(config, logger)
    
    # Load and group queries by collection
    input_file = config.get_input_file()
    grouped_data, all_queries = load_and_group_queries(input_file, logger)
    
    # Create hybrid search pipeline
    pipeline = HybridSearchPipeline(
        embedding_generator=components['embedding_generator'],
        data_loader=components['data_loader'],
        logger=logger
    )
    
    # Configuration for hybrid search
    weight_bm25 = 0.3
    weight_vector = 0.7
    retrieval_k = 10
    
    # Process each collection
    all_results = {}
    all_corpora = {}
    
    for collection, tasks in grouped_data.items():
        task_ids = [task['task_id'] for task in tasks]
        
        try:
            results = process_collection_hybrid(
                config=config,
                pipeline=pipeline,
                collection=collection,
                task_ids=task_ids,
                all_queries=all_queries,
                weight_bm25=weight_bm25,
                weight_vector=weight_vector,
                logger=logger,
                retrieval_k=retrieval_k
            )
            
            all_results.update(results)
            all_corpora[collection] = pipeline.corpora[collection]
            
        except Exception as e:
            logger.error(f"Error processing collection {collection}: {e}")
            import traceback
            traceback.print_exc()
    
    # Save all results
    output_file = config.get_output_file()
    save_results(all_results, all_corpora, grouped_data, output_file, logger)
    
    # Final summary
    logger.info("\n" + "=" * 70)
    logger.info("HYBRID SEARCH PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info("=" * 70)
    logger.info(f"Total queries processed: {len(all_results)}")
    logger.info(f"Collections processed: {len(grouped_data)}")
    logger.info(f"Hybrid weights - BM25: {weight_bm25}, Vector: {weight_vector}")
    logger.info(f"Output file: {output_file}")
    logger.info("=" * 70)


if __name__ == '__main__':
    main()
