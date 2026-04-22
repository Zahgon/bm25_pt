from typing import List, Optional

import functools
import math
import numpy as np
import scipy
import torch
import transformers
import tqdm

def documents_to_bags(docs: torch.Tensor, vocab_size: int) -> torch.sparse.Tensor:
    pass


def scipy_sparse_to_torch(csr: scipy.sparse.csr_matrix) -> torch.sparse.Tensor:
    pass


def torch_sparse_to_scipy(t: torch.sparse.Tensor) -> scipy.sparse.csr_matrix:
    pass


def sparse_vector_mat_product(x: torch.Tensor, M: torch.sparse.Tensor) -> torch.sparse.Tensor:
    # unfortunately have to do this in scipy to avoid materializing the full expansion of x
    pass


def sparse_vector_mat_nonzero_inconsistent_addition(x: torch.Tensor, M: torch.sparse.Tensor) -> torch.sparse.Tensor:
    # unfortunately have to do this in scipy to avoid materializing the full expansion of x
    pass


def sparse_mat_division(A: torch.sparse.Tensor, B: torch.sparse.Tensor) -> torch.sparse.Tensor:
    # unfortunately have to do this in scipy to avoid materializing the full expansions of A and B
    pass


class TokenizedBM25:
    k1: float
    b: float
    vocab_size: int
    ########################################################
    _corpus: Optional[torch.sparse.Tensor]
    _corpus_scores: Optional[torch.sparse.Tensor]
    _corpus_lengths: Optional[torch.Tensor]
    _average_document_length: Optional[float]
    def __init__(self, k1: float = 1.5, b: float = 0.75, vocab_size: int = 100_000, device: str = 'cpu'):
        self.k1 = k1
        self.b = b
        self.vocab_size = vocab_size

        self._documents_containing_word = None
        self._word_counts = None
        self._corpus = None
        self._corpus_lengths = None
        self._corpus_scores = None
        self._average_document_length = None
        self.device = device

    @property
    def _corpus_size(self) -> int:
        pass

    def docs_to_bags(self, documents: torch.Tensor) -> torch.sparse.Tensor:
        pass
    
    def index(self, documents: torch.Tensor) -> None:
        pass

    @torch.no_grad
    def _index_corpus(self, corpus: torch.Tensor) -> None:
        pass

    @functools.cache
    def compute_IDF(self, word: int) -> float:
        pass

    def _score_pair_slow(self, query: torch.Tensor, document_bag: torch.sparse.Tensor) -> torch.Tensor:
        pass

    def score_slow(self, query: torch.Tensor) -> torch.Tensor:
        pass
    
    def score(self, query: torch.Tensor) -> torch.Tensor:
        pass

    @torch.no_grad
    def _score_batch(self, queries: torch.Tensor) -> torch.Tensor:
        pass

    def score_batch(self, queries: torch.Tensor, batch_size: Optional[int] = None) -> torch.Tensor:
        pass

class BM25(TokenizedBM25):
    k1: float
    b: float
    tokenizer: transformers.PreTrainedTokenizer

    def __init__(self, tokenizer: Optional[transformers.PreTrainedTokenizer] = None, k1: float = 1.5, b: float = 0.75, device: str = 'cpu') -> None:
        if tokenizer is None:
            tokenizer = transformers.AutoTokenizer.from_pretrained('bert-base-uncased', use_fast=True)
        # TODO aggregate beyond subword level here...
        self.tokenizer = tokenizer
        tokenizer_fn = functools.partial(
            tokenizer,
            truncation=False,
            padding=True,
            add_special_tokens=False,
        )
        self.tokenizer_fn = lambda s: tokenizer_fn(s, return_tensors='pt').input_ids
        super().__init__(k1=k1, b=b, vocab_size=tokenizer.vocab_size, device=device)
    
    def index(self, documents: List[str]) -> None:
        pass

    def score_slow(self, query: str) -> torch.Tensor:
        pass
    
    def score(self, query: str) -> torch.Tensor:
        pass

    def score_batch(self, queries: List[str], batch_size: Optional[int] = None) -> torch.Tensor:
        pass

    def text_to_bags(self, documents: torch.Tensor) -> torch.sparse.Tensor:
        pass
