from __future__ import annotations

import os

import pytest
import torch
from torch_geometric.data import Batch, HeteroData

from waterflow_native.common import upstream_path

upstream_path()
from src.constants import EDGE_PW, EDGE_WP
from src.flow import ProteinWaterUpdate, build_dynamic_edges


@pytest.fixture
def device():
    value = os.environ.get("WATERFLOW_TEST_DEVICE", "cpu")
    if value.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(value)


@pytest.mark.parametrize("query_ids", [[0], [1], [0, 2], [0, 0, 2], [0, 1, 2]])
def test_knn_subset_keeps_original_batch_boundaries(device, query_ids):
    # All proteins overlap geometrically, so cross-protein edges cannot pass by accident.
    src = torch.tensor([[0., 0., 0.], [1., 0., 0.]] * 3, device=device)
    dst = torch.tensor([[0.1, 0., 0.]] * len(query_ids), device=device)
    batch_src = torch.tensor([0, 0, 1, 1, 2, 2], device=device)
    batch_dst = torch.tensor(query_ids, device=device)
    edges = build_dynamic_edges(src, dst, policy="knn", k=1, r=8.,
                                batch_src=batch_src, batch_dst=batch_dst)
    assert edges.shape == (2, len(query_ids))
    assert edges[0].tolist() == [2 * graph for graph in query_ids]
    assert edges[1].tolist() == list(range(len(query_ids)))
    assert torch.equal(batch_src[edges[0]], batch_dst[edges[1]])


@pytest.mark.parametrize("relation", [EDGE_PW, EDGE_WP])
def test_isolated_water_in_first_graph_matches_individual_graphs(device, relation):
    graphs = []
    for x in (30., 0.2, 0.4):
        graph = HeteroData()
        graph["protein"].pos = torch.tensor([[0., 0., 0.], [1., 0., 0.]], device=device)
        graph["water"].pos = torch.tensor([[x, 0., 0.]], device=device)
        graphs.append(graph)
    batch = Batch.from_data_list(graphs)
    updater = ProteinWaterUpdate(hidden_dims=(8, 2), layers=1, etypes=[relation],
                                  cutoff=2., dynamic_edge_policy="knn_if_isolated", knn_fallback_k=1).to(device)
    actual = updater.build_edges(batch)[relation]
    individual = []
    for index, graph in enumerate(graphs):
        edges = updater.build_edges(graph)[relation]
        offsets = [[index * 2], [index]] if relation == EDGE_PW else [[index], [index * 2]]
        individual.append(edges + torch.tensor(offsets, device=device))
    expected = torch.cat(individual, dim=1).unique(dim=1)
    assert torch.equal(actual, expected)
    src, _, dst = relation
    assert torch.equal(batch[src].batch[actual[0]], batch[dst].batch[actual[1]])
    water_row = 1 if relation == EDGE_PW else 0
    assert (actual[water_row] == 0).any()


def test_unbatched_knn_and_empty_queries_remain_supported(device):
    src = torch.tensor([[0., 0., 0.], [10., 0., 0.]], device=device)
    dst = torch.tensor([[9.5, 0., 0.]], device=device)
    assert build_dynamic_edges(src, dst, policy="knn", k=1, r=8.).tolist() == [[1], [0]]
    empty = build_dynamic_edges(src, dst[:0], policy="knn", k=1, r=8.)
    assert empty.shape == (2, 0) and empty.dtype == torch.long
