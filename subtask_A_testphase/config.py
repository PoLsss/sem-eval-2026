import os
from pathlib import Path
from dotenv import load_dotenv
from device_utils import get_device


class Config:
    def __init__(self, env_path: str = None):
        """
        Initialize configuration for TEST PHASE.
        Simplified for single-file processing without dataset/query type separation.
        
        Args:
            env_path: Path to .env file. If None, searches in project root.
        """
        if env_path is None:
            project_root = Path(__file__).parent.parent
            env_path = project_root / '.env'
        
        load_dotenv(env_path)
        
        # Model Configuration
        self.embedding_model = os.getenv('EMBEDDING_MODEL', 'BAAI/bge-m3')
        self.embedding_dim = int(os.getenv('EMBEDDING_DIMENSION', '1024'))
        self.max_seq_length = int(os.getenv('MAX_SEQ_LENGTH', '8192'))
        self.batch_size = int(os.getenv('BATCH_SIZE', '32'))
        
        # Index Configuration
        self.index_path = 'subtask_A_testphase/indexes'
        self.similarity_metric = os.getenv('SIMILARITY_METRIC', 'cosine')
        
        # Retrieval Configuration
        self.top_k = int(os.getenv('RETRIEVAL_K', '100'))
        self.chunk_size = int(os.getenv('CHUNK_SIZE', '512'))
        self.chunk_overlap = int(os.getenv('CHUNK_OVERLAP', '100'))
        
        # Data Paths - TEST PHASE
        self.corpus_path = os.getenv('CORPUS_PATH', 'corpora/passage_level')
        # self.input_file = 'subtask_A_testphase/data_test_phase/rag_taskAC_fullconversation_rewritten.json'
        self.input_file = 'subtask_A_testphase/data_test_phase/rag_rewritten.jsonl'

        self.output_path ='subtask_A_testphase/results'
        
        # Processing Configuration
        self.num_workers = int(os.getenv('NUM_WORKERS', '4'))
        self.device = get_device()
        
        # Logging
        self.log_level = os.getenv('LOG_LEVEL', 'INFO')
        
    def get_corpus_file(self, collection: str) -> Path:
        """
        Get the path to corpus file for a collection.
        
        Args:
            collection: Collection name (e.g., 'clapnq', 'fiqa', 'govt', 'ibmcloud')
            
        Returns:
            Path to corpus JSONL file
        """
        project_root = Path(__file__).parent.parent
        # Map collection names to corpus file names
        # Handles both short names (from data) and long names (legacy)
        corpus_mapping = {
            # Short names (actual data format)
            'clapnq': 'clapnq',
            'fiqa': 'fiqa',
            'govt': 'govt',
            'ibmcloud': 'cloud',
            # Long names (legacy format)
            'mt-rag-clapnq-elser-512-100-20240503': 'clapnq',
            'mt-rag-fiqa-beir-elser-512-100-20240501': 'fiqa',
            'mt-rag-govt-elser-512-100-20240611': 'govt',
            'mt-rag-ibmcloud-elser-512-100-20240502': 'cloud'
        }
        
        corpus_name = corpus_mapping.get(collection, collection)
        return project_root / self.corpus_path / f"{corpus_name}.jsonl"
    
    def get_index_path(self, collection: str) -> Path:
        """
        Get the path to index directory for a collection.
        
        Args:
            collection: Collection name
            
        Returns:
            Path to index directory
        """
        project_root = Path(__file__).parent.parent
        # Map collection names to simple names for index paths
        # Handles both short names (from data) and long names (legacy)
        index_mapping = {
            # Short names (actual data format)
            'clapnq': 'clapnq',
            'fiqa': 'fiqa',
            'govt': 'govt',
            'ibmcloud': 'cloud',
            # Long names (legacy format)
            'mt-rag-clapnq-elser-512-100-20240503': 'clapnq',
            'mt-rag-fiqa-beir-elser-512-100-20240501': 'fiqa',
            'mt-rag-govt-elser-512-100-20240611': 'govt',
            'mt-rag-ibmcloud-elser-512-100-20240502': 'cloud'
        }
        
        index_name = index_mapping.get(collection, collection)
        return project_root / self.index_path / index_name
    
    def get_input_file(self) -> Path:
        """
        Get the path to input file.
        
        Returns:
            Path to input JSONL file
        """
        project_root = Path(__file__).parent.parent
        return project_root / self.input_file
    
    def get_output_file(self) -> Path:
        """
        Get the path to output file for retrieval results.
        
        Returns:
            Path to output JSONL file
        """
        project_root = Path(__file__).parent.parent
        output_dir = project_root / self.output_path
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir / "16_1_rewritre_lastturn_5_mini.jsonl"
    
    def __repr__(self) -> str:
        """String representation of configuration."""
        return (
            f"Config(\n"
            f"  model={self.embedding_model},\n"
            f"  device={self.device},\n"
            f"  input_file={self.input_file},\n"
            f"  top_k={self.top_k}\n"
            f")"
        )

