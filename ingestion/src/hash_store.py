# hash_store.py
import hashlib
import json
from pathlib import Path
from typing import Dict

from .config import CHROMA_PERSIST_DIR


class HashStore:
    def __init__(self, store_path: Path):
        self.store_path = store_path / ".processed_hashes.json"
        self.hashes: Dict[str, str] = {}
        self._load()
    
    def _load(self):
        if self.store_path.exists():
            self.hashes = json.loads(self.store_path.read_text())
    
    def _save(self):
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.store_path.write_text(json.dumps(self.hashes, indent=2))
    
    def file_hash(self, file_path: Path) -> str:
        """SHA256 of entire file."""
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(4096):
                h.update(chunk)
        return h.hexdigest()
    
    def is_processed(self, file_path: Path) -> bool:
        """Check if file changed/needs reprocessing."""
        h = self.file_hash(file_path)
        return h in self.hashes
    
    def mark_processed(self, file_path: Path):
        """Mark file as processed with current hash."""
        h = self.file_hash(file_path)
        self.hashes[h] = str(file_path)
        self._save()
    
    def needs_processing(self, file_path: Path) -> bool:
        return not self.is_processed(file_path)