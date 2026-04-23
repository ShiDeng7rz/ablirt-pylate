from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..utils.tensor import convert_to_tensor


def colbert_scores(
    queries_embeddings: list | np.ndarray | torch.Tensor,
    documents_embeddings: list | np.ndarray | torch.Tensor,
    queries_mask: torch.Tensor | None = None,
    documents_mask: torch.Tensor | None = None,
    query_projector=None,
    document_projector=None,
) -> torch.Tensor:
    """Computes the ColBERT scores between queries and documents embeddings. The score is computed as the sum of maximum similarities
    between the query and the document.

    Parameters
    ----------
    queries_embeddings
        The first tensor. The queries embeddings. Shape: (batch_size, num tokens queries, embedding_size)
    documents_embeddings
        The second tensor. The documents embeddings. Shape: (batch_size, num tokens documents, embedding_size)
    queries_mask
        The mask for the queries embeddings. Shape: (batch_size, num tokens queries)
    documents_mask
        The mask for the documents embeddings. Shape: (batch_size, num tokens documents)

    Examples
    --------
    >>> import torch

    >>> queries_embeddings = torch.tensor([
    ...     [[1.], [0.], [0.], [0.]],
    ...     [[0.], [2.], [0.], [0.]],
    ...     [[0.], [0.], [3.], [0.]],
    ... ])

    >>> documents_embeddings = torch.tensor([
    ...     [[10.], [0.], [1.]],
    ...     [[0.], [100.], [10.]],
    ...     [[1.], [0.], [1000.]],
    ... ])

    >>> documents_mask = torch.tensor([
    ...     [1., 1., 1.],
    ...     [1., 0., 1.],
    ...     [1., 1., 1.],
    ... ])
    >>> query_mask = torch.tensor([
    ...     [1., 1., 1., 1.], [1., 1., 1., 1.], [1., 1., 0., 1.]
    ... ])

    >>> scores = colbert_scores(
    ...     queries_embeddings=queries_embeddings,
    ...     documents_embeddings=documents_embeddings,
    ...     queries_mask=query_mask,
    ...     documents_mask=documents_mask,
    ... )

    >>> scores
    tensor([[  10.,  10., 1000.],
            [  20.,  20., 2000.],
            [  0.,  0., 0.]])

    """
    queries_embeddings = convert_to_tensor(queries_embeddings)
    documents_embeddings = convert_to_tensor(documents_embeddings)

    scores = colbert_similarity_maps(
        queries_embeddings=queries_embeddings,
        documents_embeddings=documents_embeddings,
        query_projector=query_projector,
        document_projector=document_projector,
    )

    if queries_mask is not None:
        queries_mask = convert_to_tensor(queries_mask)
        scores = scores * queries_mask.unsqueeze(1).unsqueeze(3)

    if documents_mask is not None:
        documents_mask = convert_to_tensor(documents_mask)
        scores = scores * documents_mask.unsqueeze(0).unsqueeze(2)
    scores = scores.max(axis=-1).values.sum(axis=-1)
    return scores


def _project_embeddings(
    embeddings: torch.Tensor,
    projector,
) -> torch.Tensor:
    if projector is None:
        return embeddings
    return projector(embeddings)


def colbert_similarity_maps(
    queries_embeddings: list | np.ndarray | torch.Tensor,
    documents_embeddings: list | np.ndarray | torch.Tensor,
    query_projector=None,
    document_projector=None,
) -> torch.Tensor:
    """Return token-token interaction maps for all query/document pairs."""
    queries_embeddings = convert_to_tensor(queries_embeddings)
    documents_embeddings = convert_to_tensor(documents_embeddings)
    queries_embeddings = _project_embeddings(queries_embeddings, query_projector)
    documents_embeddings = _project_embeddings(
        documents_embeddings,
        document_projector,
    )
    return torch.einsum(
        "ash,bth->abst",
        queries_embeddings,
        documents_embeddings,
    )


def colbert_similarity_maps_pairwise(
    queries_embeddings: list | np.ndarray | torch.Tensor,
    documents_embeddings: list | np.ndarray | torch.Tensor,
    query_projector=None,
    document_projector=None,
) -> torch.Tensor:
    """Return token-token interaction maps for aligned query/document pairs."""
    queries_embeddings = convert_to_tensor(queries_embeddings)
    documents_embeddings = convert_to_tensor(documents_embeddings)
    queries_embeddings = _project_embeddings(queries_embeddings, query_projector)
    documents_embeddings = _project_embeddings(
        documents_embeddings,
        document_projector,
    )
    return torch.einsum(
        "ash,ath->ast",
        queries_embeddings,
        documents_embeddings,
    )


def _mean_pool_embeddings(
    embeddings: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if embeddings.ndim == 2:
        return F.normalize(embeddings, p=2, dim=-1)
    if embeddings.ndim != 3:
        raise ValueError(
            "Pooled scores expect embeddings with shape (batch, tokens, dim) "
            f"or (batch, dim), got {tuple(embeddings.shape)}."
        )
    if mask is None:
        mask = torch.ones(
            embeddings.shape[:2],
            dtype=torch.bool,
            device=embeddings.device,
        )
    else:
        mask = convert_to_tensor(mask).to(device=embeddings.device).bool()
    weights = mask.to(dtype=embeddings.dtype).unsqueeze(-1)
    pooled = (embeddings * weights).sum(dim=1)
    counts = weights.sum(dim=1).clamp(min=1.0)
    return F.normalize(pooled / counts, p=2, dim=-1)


def pooled_scores(
    queries_embeddings: list | np.ndarray | torch.Tensor,
    documents_embeddings: list | np.ndarray | torch.Tensor,
    queries_mask: torch.Tensor | None = None,
    documents_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Computes dense bi-encoder scores by mean pooling token embeddings and taking dot products."""
    queries_embeddings = convert_to_tensor(queries_embeddings)
    documents_embeddings = convert_to_tensor(documents_embeddings)
    queries_pooled = _mean_pool_embeddings(
        embeddings=queries_embeddings,
        mask=queries_mask,
    )
    documents_pooled = _mean_pool_embeddings(
        embeddings=documents_embeddings,
        mask=documents_mask,
    )
    return queries_pooled @ documents_pooled.T


def _resolve_slot_mask(
    embeddings: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    inferred_mask = embeddings.abs().sum(dim=-1) > 0
    if mask is None:
        return inferred_mask
    provided_mask = convert_to_tensor(mask).to(device=embeddings.device).bool()
    return torch.logical_and(provided_mask, inferred_mask)


def slot_retrieval_scores(
    queries_embeddings: list | np.ndarray | torch.Tensor,
    documents_embeddings: list | np.ndarray | torch.Tensor,
    queries_mask: torch.Tensor | None = None,
    documents_mask: torch.Tensor | None = None,
    query_slot_residue_mask: torch.Tensor | None = None,
    document_slot_residue_mask: torch.Tensor | None = None,
    query_slot_projector=None,
    document_slot_projector=None,
    query_projector=None,
    document_projector=None,
    normalize_projected_slots: bool = True,
) -> torch.Tensor:
    """Computes slot-based late-interaction scores for all query/document pairs."""
    queries_embeddings = convert_to_tensor(queries_embeddings)
    documents_embeddings = convert_to_tensor(documents_embeddings)
    if query_slot_projector is None or document_slot_projector is None:
        raise ValueError(
            "slot_retrieval_scores requires query_slot_projector and "
            "document_slot_projector."
        )

    query_mask = _resolve_slot_mask(queries_embeddings, queries_mask)
    document_mask = _resolve_slot_mask(documents_embeddings, documents_mask)
    query_slots, _ = query_slot_projector(
        queries_embeddings,
        query_mask,
        slot_residue_mask=query_slot_residue_mask,
    )
    document_slots, _ = document_slot_projector(
        documents_embeddings,
        document_mask,
        slot_residue_mask=document_slot_residue_mask,
    )
    query_slots = _project_embeddings(query_slots, query_projector)
    document_slots = _project_embeddings(document_slots, document_projector)
    if normalize_projected_slots:
        query_slots = F.normalize(query_slots, p=2, dim=-1)
        document_slots = F.normalize(document_slots, p=2, dim=-1)
    slot_maps = torch.einsum("amd,bnd->abmn", query_slots, document_slots)
    return slot_maps.max(dim=-1).values.sum(dim=-1)


def colbert_scores_pairwise(
    queries_embeddings: torch.Tensor,
    documents_embeddings: torch.Tensor,
    queries_mask: torch.Tensor | None = None,
    documents_mask: torch.Tensor | None = None,
    query_projector=None,
    document_projector=None,
) -> torch.Tensor:
    """Computes the ColBERT score for each query-document pair. The score is computed as the sum of maximum similarities
    between the query and the document for corresponding pairs.

    Parameters
    ----------
    queries_embeddings
        The first tensor. The queries embeddings. Shape: (batch_size, num tokens queries, embedding_size)
    documents_embeddings
        The second tensor. The documents embeddings. Shape: (batch_size, num tokens documents, embedding_size)

    Examples
    --------
    >>> import torch

    >>> queries_embeddings = torch.tensor([
    ...     [[1.], [0.], [0.], [0.]],
    ...     [[0.], [2.], [0.], [0.]],
    ...     [[0.], [0.], [3.], [0.]],
    ... ])

    >>> documents_embeddings = torch.tensor([
    ...     [[10.], [0.], [1.]],
    ...     [[0.], [100.], [1.]],
    ...     [[1.], [0.], [1000.]],
    ... ])

    >>> scores = colbert_scores_pairwise(
    ...     queries_embeddings=queries_embeddings,
    ...     documents_embeddings=documents_embeddings
    ... )

    >>> scores
    tensor([  10.,  200., 3000.])

    """
    scores = colbert_similarity_maps_pairwise(
        queries_embeddings=queries_embeddings,
        documents_embeddings=documents_embeddings,
        query_projector=query_projector,
        document_projector=document_projector,
    )
    if queries_mask is not None:
        queries_mask = convert_to_tensor(queries_mask)
        scores = scores * queries_mask.unsqueeze(2)
    if documents_mask is not None:
        documents_mask = convert_to_tensor(documents_mask)
        scores = scores * documents_mask.unsqueeze(1)
    return scores.max(axis=-1).values.sum(axis=-1)


def colbert_kd_scores(
    queries_embeddings: list | np.ndarray | torch.Tensor,
    documents_embeddings: list | np.ndarray | torch.Tensor,
    queries_mask: torch.Tensor = None,
    documents_mask: torch.Tensor = None,
) -> torch.Tensor:
    """Computes the ColBERT scores between queries and documents embeddings. This scoring function is dedicated to the knowledge distillation pipeline.

    Examples
    --------
    >>> import torch

    >>> queries_embeddings = torch.tensor([
    ...     [[1.], [0.], [0.], [0.]],
    ...     [[0.], [2.], [0.], [0.]],
    ...     [[0.], [0.], [3.], [0.]],
    ... ])

    >>> documents_embeddings = torch.tensor([
    ...     [[[10.], [0.], [1.]], [[20.], [0.], [1.]], [[30.], [0.], [1.]]],
    ...     [[[0.], [100.], [1.]], [[0.], [200.], [1.]], [[0.], [300.], [1.]]],
    ...     [[[1.], [0.], [1000.]], [[1.], [0.], [2000.]], [[10.], [0.], [3000.]]],
    ... ])
    >>> documents_mask = torch.tensor([
    ...     [[0., 1., 1.], [1., 1., 1.], [1., 1., 1.]],
    ...     [[1., 1., 1.], [1., 1., 1.], [1., 1., 1.]],
    ...     [[1., 1., 1.], [1., 1., 1.], [1., 1., 1.]],
    ... ])
    >>> query_mask = torch.tensor([
    ...     [1., 1., 1., 1.], [1., 1., 1., 1.], [1., 1., 0., 1.]
    ... ])
    >>> colbert_kd_scores(
    ...     queries_embeddings=queries_embeddings,
    ...     documents_embeddings=documents_embeddings,
    ...     queries_mask=query_mask,
    ...     documents_mask=documents_mask,
    ... )
    tensor([[ 1.,  20.,  30.],
            [200., 400., 600.],
            [  0.,   0.,   0.]])

    """
    queries_embeddings = convert_to_tensor(queries_embeddings)
    documents_embeddings = convert_to_tensor(documents_embeddings)

    scores = torch.einsum(
        "ash,abth->abst",
        queries_embeddings,
        documents_embeddings,
    )

    if queries_mask is not None:
        queries_mask = convert_to_tensor(queries_mask)
        scores = scores * queries_mask.unsqueeze(1).unsqueeze(3)

    if documents_mask is not None:
        mask = convert_to_tensor(documents_mask)
        scores = scores * mask.unsqueeze(2)

    scores = scores.max(axis=-1).values.sum(axis=-1)
    return scores
