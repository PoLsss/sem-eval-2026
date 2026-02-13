"""
Retrieval Pipeline for Subtask A - TEST PHASE

Enhanced pipeline combining lastturn and rewritten queries:
1. Load TWO input files: lastturn and fullconversation_rewritten
2. Group queries by collection
3. For each collection:
   - Load corpus and index
   - Retrieve top-10 from lastturn queries
   - Retrieve top-10 from rewritten queries
   - Merge and deduplicate chunks (max 20 docs)
   - Rerank merged chunks → top-10
4. Save results with lastturn input text
"""

import logging
import json
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent))
from config import Config
from data_loader import DataLoader, Query, Document
from embedding_generator import EmbeddingGenerator
from index_builder import IndexBuilder
from retrieval_engine import RetrievalEngine
from reranker import LLMReranker, RETRIEVAL_K, FINAL_K


def setup_logger(log_level: str = "INFO") -> logging.Logger:
    """Setup logger for the pipeline."""
    log_path = Path(__file__).parent / '16-1_rewrite_lastturn_gpt5-mini.log'
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path)
        ]
    )
    
    return logging.getLogger(__name__)


def initialize_components(config: Config, logger: logging.Logger) -> dict:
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
    
    # Index builder
    index_builder = IndexBuilder(
        embedding_dim=embedding_generator.get_embedding_dim(),
        similarity_metric=config.similarity_metric,
        logger=logger
    )
    
    # Retrieval engine
    retrieval_engine = RetrievalEngine(
        embedding_generator=embedding_generator,
        index_builder=index_builder,
        data_loader=data_loader,
        logger=logger
    )
    
    # LLM Reranker
    reranker = LLMReranker(
        retrieval_k=RETRIEVAL_K,
        final_k=FINAL_K,
        logger=logger
    )
    
    logger.info("Components initialized")
    
    return {
        'data_loader': data_loader,
        'embedding_generator': embedding_generator,
        'index_builder': index_builder,
        'retrieval_engine': retrieval_engine,
        'reranker': reranker
    }


def load_and_group_queries(input_file: Path, logger: logging.Logger) -> Tuple[Dict[str, List[Dict]], Dict[str, Query]]:
    """
    Load queries from input file and group by collection.
    
    Args:
        input_file: Path to input JSONL file
        logger: Logger instance
        
    Returns:
        Tuple of (grouped_data, all_queries)
        - grouped_data: Dict mapping collection -> list of task data
        - all_queries: Dict mapping task_id -> Query object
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


def merge_chunks(
    lastturn_results: Dict[str, List[Tuple[str, float]]],
    rewrite_results: Dict[str, List[Tuple[str, float]]],
    logger: logging.Logger
) -> Dict[str, List[Tuple[str, float]]]:
    """
    Merge chunks from lastturn and rewritten retrieval, remove duplicates.
    
    Args:
        lastturn_results: Results from lastturn queries {task_id: [(doc_id, score), ...]}
        rewrite_results: Results from rewritten queries {task_id: [(doc_id, score), ...]}
        logger: Logger instance
        
    Returns:
        Merged results {task_id: [(doc_id, score), ...]}
    """
    merged = {}
    
    for task_id in lastturn_results.keys():
        # Get both result lists
        lastturn_docs = lastturn_results.get(task_id, [])
        rewrite_docs = rewrite_results.get(task_id, [])
        
        # Use dict to track unique doc_ids with their best scores
        doc_score_map = {}
        
        # Add lastturn results
        for doc_id, score in lastturn_docs:
            if doc_id not in doc_score_map:
                doc_score_map[doc_id] = score
            else:
                # Keep higher score if duplicate
                doc_score_map[doc_id] = max(doc_score_map[doc_id], score)
        
        # Add rewrite results
        for doc_id, score in rewrite_docs:
            if doc_id not in doc_score_map:
                doc_score_map[doc_id] = score
            else:
                # Keep higher score if duplicate
                doc_score_map[doc_id] = max(doc_score_map[doc_id], score)
        
        # Convert back to list of tuples, sorted by score
        merged_list = sorted(doc_score_map.items(), key=lambda x: x[1], reverse=True)
        merged[task_id] = merged_list
    
    logger.info(f"Merged results for {len(merged)} queries")
    avg_merged = sum(len(docs) for docs in merged.values()) / len(merged) if merged else 0
    logger.info(f"Average docs per query after merge: {avg_merged:.1f}")
    
    return merged


def process_collection(
    config: Config,
    components: dict,
    collection: str,
    task_ids: List[str],
    lastturn_queries: Dict[str, Query],
    rewrite_queries: Dict[str, Query],
    lastturn_data: Dict[str, List[Dict]],
    rebuild_index: bool,
    logger: logging.Logger
) -> Tuple[Dict[str, List[Tuple[str, float]]], Dict[str, Document]]:
    """
    Process queries for a single collection using merged retrieval approach.
    
    Args:
        config: Configuration object
        components: Dictionary of initialized components
        collection: Collection name
        task_ids: List of task IDs for this collection
        lastturn_queries: Query objects from lastturn file
        rewrite_queries: Query objects from rewrite file
        lastturn_data: Original data from lastturn file (for output)
        rebuild_index: Whether to rebuild the index
        logger: Logger instance
        
    Returns:
        Tuple of (results, corpus)
    """
    logger.info("=" * 70)
    logger.info(f"Processing Collection: {collection}")
    logger.info(f"Number of queries: {len(task_ids)}")
    logger.info("=" * 70)
    
    # Get components
    data_loader = components['data_loader']
    retrieval_engine = components['retrieval_engine']
    reranker = components['reranker']
    
    # Get file paths
    corpus_file = config.get_corpus_file(collection)
    index_path = config.get_index_path(collection)
    
    # Load corpus
    logger.info(f"Loading corpus from {corpus_file}")
    corpus = data_loader.load_corpus(corpus_file)
    stats = data_loader.get_corpus_stats(corpus)
    logger.info(f"Corpus stats: {stats}")
    
    # Build/Load index
    if rebuild_index or not index_path.exists():
        logger.info("Building new FAISS index...")
        retrieval_engine.build_index_from_corpus(corpus, index_path)
    else:
        logger.info(f"Loading existing index from {index_path}")
        retrieval_engine.load_index(index_path, corpus)
    
    # Get queries for this collection
    lastturn_collection_queries = {tid: lastturn_queries[tid] for tid in task_ids if tid in lastturn_queries}
    rewrite_collection_queries = {tid: rewrite_queries[tid] for tid in task_ids if tid in rewrite_queries}
    
    # Step 1: Retrieve top-10 from lastturn queries
    logger.info(f"[1/4] Retrieving top-10 from LASTTURN queries...")
    lastturn_results = retrieval_engine.retrieve(lastturn_collection_queries, top_k=10)
    logger.info(f"  Retrieved documents for {len(lastturn_results)} lastturn queries")
    
    # Step 2: Retrieve top-10 from rewritten queries
    logger.info(f"[2/4] Retrieving top-10 from REWRITTEN queries...")
    rewrite_results = retrieval_engine.retrieve(rewrite_collection_queries, top_k=10)
    logger.info(f"  Retrieved documents for {len(rewrite_results)} rewritten queries")
    
    # Step 3: Merge and deduplicate
    logger.info(f"[3/4] Merging and deduplicating chunks...")
    merged_results = merge_chunks(lastturn_results, rewrite_results, logger)
    
    # Step 4: Rerank merged chunks → top-10
    logger.info(f"[4/4] Reranking merged chunks to top-10...")
    reranked_results = {}
    total = len(lastturn_collection_queries)
    
    for idx, (task_id, lastturn_query_obj) in enumerate(lastturn_collection_queries.items(), 1):
        if task_id in merged_results:
            # Use rewrite query for reranking
            rewrite_query_obj = rewrite_collection_queries.get(task_id)
            rerank_query_text = rewrite_query_obj.text if rewrite_query_obj else lastturn_query_obj.text
            
            reranked = reranker.rerank_results(
                query=rerank_query_text,  # Use rewrite query for reranking
                retrieval_results=merged_results[task_id],
                corpus=corpus
            )
            reranked_results[task_id] = reranked[:10]  # top-10
            
            if idx % 50 == 0 or idx == total:
                logger.info(f"   Progress: {idx}/{total} queries reranked")
    
    logger.info(f"Reranking complete for {collection}")
    logger.info("=" * 70 + "\n")
    
    return reranked_results, corpus


def save_results(
    all_results: Dict[str, List[Tuple[str, float]]],
    all_corpora: Dict[str, Dict[str, Document]],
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
    
    logger.info(f"Results saved: {len(all_results)} queries")
    logger.info(f"Output file: {output_file}")


def main():
    """Main entry point for test phase pipeline."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Multi-turn RAG Retrieval Pipeline')
    parser.add_argument('--test', action='store_true', help='Test mode: process only first 3 queries per collection')
    args = parser.parse_args()
    
    # Load configuration
    config = Config()
    logger = setup_logger(config.log_level)
    
    logger.info("=" * 70)
    logger.info("MULTI-TURN RAG RETRIEVAL PIPELINE - MERGED APPROACH")
    if args.test:
        logger.info("TEST MODE: Processing first 3 queries only")
    logger.info("=" * 70)
    logger.info(f"Configuration:")
    logger.info(f"  Embedding Model: {config.embedding_model}")
    logger.info(f"  Device: {config.device}")
    logger.info(f"  Strategy: Merge lastturn + rewrite → Rerank → Top-10")
    logger.info("=" * 70 + "\n")
    
    # Initialize components
    components = initialize_components(config, logger)
    
    # Define input files
    project_root = Path(__file__).parent.parent
    lastturn_file = project_root / 'subtask_A_testphase' / 'data_test_phase' / 'rag_taskAC_lastturn.jsonl'
    rewrite_file = project_root / 'subtask_A_testphase' / 'data_test_phase' / 'rag_rewritten.jsonl'
    
    logger.info(f"Input files:")
    logger.info(f"Lastturn: {lastturn_file}")
    logger.info(f"Rewrite:  {rewrite_file}")
    
    # Load queries from both files
    logger.info("\n" + "=" * 70)
    logger.info("LOADING QUERIES FROM BOTH FILES")
    logger.info("=" * 70)
    
    lastturn_grouped, lastturn_queries = load_and_group_queries(lastturn_file, logger)
    logger.info(f"Loaded lastturn: {len(lastturn_queries)} queries\n")
    
    rewrite_grouped, rewrite_queries = load_and_group_queries(rewrite_file, logger)
    logger.info(f"Loaded rewrite: {len(rewrite_queries)} queries\n")
    
    # Apply test mode filter
    if args.test:
        logger.info("=" * 70)
        logger.info("Applying TEST MODE: limiting to first 3 queries per collection")
        logger.info("=" * 70)
        for collection in lastturn_grouped.keys():
            original_count = len(lastturn_grouped[collection])
            lastturn_grouped[collection] = lastturn_grouped[collection][:3]
            logger.info(f"{collection}: {original_count} → {len(lastturn_grouped[collection])} queries")
    
    # Process each collection
    all_results = {}
    all_corpora = {}
    rebuild_index = False  # Set to True to rebuild indexes
    
    for collection in lastturn_grouped.keys():
        lastturn_tasks = lastturn_grouped[collection]
        task_ids = [task['task_id'] for task in lastturn_tasks]
        
        try:
            results, corpus = process_collection(
                config=config,
                components=components,
                collection=collection,
                task_ids=task_ids,
                lastturn_queries=lastturn_queries,
                rewrite_queries=rewrite_queries,
                lastturn_data=lastturn_grouped,
                rebuild_index=rebuild_index,
                logger=logger
            )
            
            all_results.update(results)
            all_corpora[collection] = corpus
            
        except Exception as e:
            logger.error(f"Error processing collection {collection}: {e}")
            import traceback
            traceback.print_exc()
    
    # Save all results (using lastturn data for input field)
    output_file = config.get_output_file()
    save_results(all_results, all_corpora, lastturn_grouped, output_file, logger)
    
    # Final summary
    logger.info("\n" + "=" * 70)
    logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info("=" * 70)
    logger.info(f"Total queries processed: {len(all_results)}")
    logger.info(f"Collections processed: {len(lastturn_grouped)}")
    if args.test:
        logger.info(f"Test mode: Yes (limited to 3 queries per collection)")
    logger.info(f"Output file: {output_file}")
    logger.info("=" * 70)


if __name__ == '__main__':
    main()

