import atexit
import os, sys
import gc
import warnings
from argparse import ArgumentParser
from datetime import timedelta
from time import perf_counter

from dataset_utils import validation_partition

from feature_loading import (
    SCADA_ACCESS_MODES,
    FEATURE_STORAGE_LOCATIONS,
    get_feature_tensor_metadata,
    get_wholememory_location,
    load_feature_tensor,
)
from performance_timing import CudaEventAccumulator, TimingAccumulator

import json
from torch import Tensor

import re

import shutil
import torch
import torch.nn.functional as F

import torch.nn as nn

from cugraph_pyg.loader import NeighborLoader, LinkNeighborLoader
from tqdm import tqdm

from torch_geometric import EdgeIndex
from torch_geometric.datasets import MovieLens

from torch_geometric.nn import SAGEConv,  to_hetero, GraphConv, GATConv, Linear, GATv2Conv, TransformerConv
from torch.nn import  Dropout, LayerNorm, LazyLinear
from torch_geometric.nn.models import SGFormer 
from torch_geometric.nn.norm import GraphNorm
from torch.nn.parallel import DistributedDataParallel as DDP

from cugraph_pyg.data import GraphStore, FeatureStore
from cugraph_pyg.tensor import DistMatrix
from pylibwholegraph.torch.initialize import (
    finalize as wm_finalize,
    is_rmm_enabled as wm_is_rmm_enabled,
    set_rmm_enabled as wm_set_rmm_enabled,
)


import gc
import math
import random

from typing import Tuple
import copy
import pynvml
import glob

from rmm.allocators.torch import rmm_torch_allocator

import cudf

from pylibcugraph import betweenness_centrality


class _TimedZipPairs:
    """Pair aligned views from independent iterators, timing both next calls."""

    def __init__(self, iterator1, iterator2, wall_timing, component):
        self._zip = zip(iterator1, iterator2)
        self._wall_timing = wall_timing
        self._component = component

    def __iter__(self):
        return self

    def __next__(self):
        with self._wall_timing.measure_wall(self._component):
            return next(self._zip)


def clear_memory():
    torch.cuda.empty_cache()
    gc.collect()

def init_pytorch_worker(global_rank, local_rank, world_size, cugraph_id):
    global _cugraph_comms_initialized, _wholegraph_initialized
    global _rmm_memory_resource
    import rmm
    import cupy
    cupy.cuda.Device(local_rank).use()
    torch.cuda.set_device(local_rank)

    rmm.reinitialize(devices=[local_rank])
    # GB200 systems have coherent CPU/GPU memory. Make RMM managed memory the
    # backing resource for cuDF, CuPy, and PyTorch allocations so long-lived
    # graph data can migrate instead of being fixed in host or device memory.
    _rmm_memory_resource = rmm.mr.ManagedMemoryResource()
    rmm.mr.set_current_device_resource(_rmm_memory_resource)

    from rmm.allocators.cupy import rmm_cupy_allocator
    cupy.cuda.set_allocator(rmm_cupy_allocator)
    from pylibcugraph.comms import cugraph_comms_init
    print(
        f"[rank={global_rank}] entering cugraph_comms_init("
        f"world_size={world_size}, local_rank={local_rank})",
        flush=True,
    )
    cugraph_comms_init(
        rank=global_rank, world_size=world_size, uid=cugraph_id, device=local_rank
    )
    print(f"[rank={global_rank}] completed cugraph_comms_init", flush=True)
    _cugraph_comms_initialized = True
    from pylibwholegraph.torch.initialize import init as wm_init
    print(
        f"[rank={global_rank}] entering wm_init("
        f"world_size={world_size}, local_rank={local_rank}, "
        f"device_count={torch.cuda.device_count()})",
        flush=True,
    )
    wm_init(global_rank, world_size, local_rank, torch.cuda.device_count())
    print(f"[rank={global_rank}] completed wm_init", flush=True)

    wm_set_rmm_enabled(True)
    if not wm_is_rmm_enabled():
        raise RuntimeError("WholeMemory failed to enable RMM allocation")

    _wholegraph_initialized = True


_distributed_cleanup_complete = False
_cugraph_comms_initialized = False
_wholegraph_initialized = False
_rmm_memory_resource = None


def cleanup_distributed():
    """Shut down cuGraph, WholeGraph, and PyTorch distributed state."""
    global _distributed_cleanup_complete
    global _cugraph_comms_initialized, _wholegraph_initialized
    if _distributed_cleanup_complete:
        return

    cleanup_errors = []
    if _cugraph_comms_initialized:
        try:
            from pylibcugraph.comms import cugraph_comms_shutdown
            cugraph_comms_shutdown()
        except Exception as exc:
            cleanup_errors.append(f"cuGraph communications: {exc}")
        finally:
            _cugraph_comms_initialized = False

    if _wholegraph_initialized:
        try:
            # WholeGraph may destroy the process group as part of finalize.
            wm_finalize()
        except Exception as exc:
            cleanup_errors.append(f"WholeGraph communications: {exc}")
        finally:
            _wholegraph_initialized = False

    try:
        if (torch.distributed.is_available()
                and torch.distributed.is_initialized()):
            torch.distributed.destroy_process_group()
    except Exception as exc:
        cleanup_errors.append(f"PyTorch process group: {exc}")

    _distributed_cleanup_complete = True
    if cleanup_errors:
        warnings.warn("Distributed cleanup encountered errors: "
                      + "; ".join(cleanup_errors))

def _get_rank_parquet_shards(directory, rank, world_size):
    if world_size < 1:
        raise ValueError("world_size must be at least 1")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")

    all_files = sorted(glob.glob(os.path.join(directory, "*.parquet")))
    if not all_files:
        raise FileNotFoundError(f"No Parquet shards found in {directory}")
    shards_per_rank, remainder = divmod(len(all_files), world_size)
    start = rank * shards_per_rank + min(rank, remainder)
    stop = start + shards_per_rank + (rank < remainder)
    return all_files[start:stop], all_files


def _load_parquet_shards(files, all_files, columns):
    # A rank can receive no shards when world_size exceeds the shard count. Read
    # one schema-bearing file and slice it to zero rows in that case.
    read_files = files if files else [all_files[0]]

    # cuDF and CuPy use the RMM managed-memory resource configured at startup.
    # DLPack preserves that allocation without staging through host memory.
    frame = cudf.read_parquet(read_files, columns=columns)
    if not files:
        frame = frame.head(0)

    tensor = torch.utils.dlpack.from_dlpack(frame.to_dlpack())
    current_device = torch.device("cuda", torch.cuda.current_device())
    assert tensor.device == current_device

    return tensor


def load_edge_index_from_directory(directory, rank, world_size):
    files, all_files = _get_rank_parquet_shards(directory, rank, world_size)
    return _load_parquet_shards(
        files, all_files, columns=["src", "dst"]
    ).T.contiguous()


def _start_round_robin_load(rank):
    if args.round_robin_load and rank > 0:
        torch.distributed.recv(torch.zeros(1, device="cuda"), src=rank - 1)


def _finish_round_robin_load(rank, world_size):
    if args.round_robin_load and rank < world_size - 1:
        gc.collect()
        torch.distributed.send(torch.zeros(1, device="cuda"), dst=rank + 1)


def _random_edge_subset(edge_index, max_edges):
    # Sample from the GLOBAL training matrix, so workers with no input shards
    # can still participate in every sampler, feature gather, and DDP step.
    if edge_index.shape[1] == 0:
        raise ValueError("The training split must contain at least one edge")
    if max_edges <= 0:
        raise ValueError("The training edge limit must be positive")
    indices = torch.randint(
        edge_index.shape[1],
        (max_edges,),
        device="cuda",
    )
    return edge_index[indices]


def _make_cpu_dist_edge_indices(local_edge_index, split_name):
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    local_num_edges = local_edge_index.shape[1]

    local_size = torch.tensor(
        local_num_edges, device="cuda", dtype=torch.int64
    )
    sizes = torch.empty(world_size, device="cuda", dtype=torch.int64)
    torch.distributed.all_gather_into_tensor(sizes, local_size)
    global_num_edges = int(sizes.sum())
    if global_num_edges == 0:
        raise ValueError(f"The {split_name} split must contain at least one edge")
    offset = int(sizes[:rank].sum()) if rank > 0 else 0

    # DistMatrix represents COO columns and rows as equal-length distributed
    # tensors, so both dimensions are the global edge count.
    matrix_shape = (global_num_edges, global_num_edges)
    edge_index = DistMatrix(
        shape=matrix_shape,
        dtype=local_edge_index.dtype,
        device="cpu",
        format="coo",
    )

    indices = torch.arange(
        offset, offset + local_num_edges, device=local_edge_index.device
    )
    edge_index[indices] = local_edge_index

    reverse_edge_index = edge_index.transpose(view=True)

    return edge_index, reverse_edge_index


def _validation_edges(edge_index, max_edges_per_rank):
    start, count, evaluated_count = validation_partition(
        edge_index.shape[1],
        torch.distributed.get_rank(),
        torch.distributed.get_world_size(),
        max_edges_per_rank,
    )
    indices = torch.arange(start, start + count, device="cuda")
    weights = (indices < evaluated_count).to(torch.float32)
    # Repeat the last valid edge only to keep collective call counts equal.
    # Padding receives zero weight in the final distributed validation metric.
    return edge_index[indices.clamp(max=evaluated_count - 1)], weights


def load_graph_data(dataset_path, feature_storage_location, scada_access_mode):
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()

    stage_start_event = torch.cuda.Event(enable_timing=True)
    stage_end_event = torch.cuda.Event(enable_timing=True)

    #----------------------------------------------------------
    # Step 1: Metadata processing

    stage_start_event.record()
    
    print("Loading metadata")
    with open(os.path.join(dataset_path, "metadata.json"), "r") as f:
        meta = json.load(f)

    num_nodes = meta["num_nodes"]
    node_types = ["customer", "product"]
    edge_types = [
        ("customer", "purchased", "product"),
        ("product", "rev_purchased", "customer"),
    ]
    metadata = (node_types, edge_types)
    del meta

    stage_end_event.record()
    torch.cuda.synchronize()
    
    elapsed_time_ms = stage_start_event.elapsed_time(stage_end_event)
    print(f"load_graph_data():1 Metadata loading time: {elapsed_time_ms:.3f} ms")
    #----------------------------------------------------------

    #----------------------------------------------------------
    # Step 2: Round-robin loading

    stage_start_event.record()

    _start_round_robin_load(rank)
    print(f"RANK {rank}: Loading edge index")
    train_edge_index = load_edge_index_from_directory(
        directory=os.path.join(dataset_path, "train_edges"),
        rank=rank,
        world_size=world_size,
    )
    test_edge_index = load_edge_index_from_directory(
        directory=os.path.join(dataset_path, "test_edges"),
        rank=rank,
        world_size=world_size,
    )
    _finish_round_robin_load(rank, world_size)
    torch.distributed.barrier()

    stage_end_event.record()
    torch.cuda.synchronize()
    
    elapsed_time_ms = stage_start_event.elapsed_time(stage_end_event)
    print(f"load_graph_data():2 Round-robin loading time: {elapsed_time_ms:.3f} ms")
    #----------------------------------------------------------
    
    #----------------------------------------------------------
    # Step 4: Compute edge weights

    stage_start_event.record()
    
    edge_weight = torch.empty(
        train_edge_index.shape[1],
        dtype=torch.float32,
        device=device,
    )
    edge_weight[:train_edge_index.shape[1]] = random.random()

    edge_index, reverse_edge_index = _make_cpu_dist_edge_indices(
        train_edge_index, "training"
    )
    del train_edge_index
    eli_train = _random_edge_subset(edge_index, args.max_train_iter * batch_size)
    test_matrix, test_reverse = _make_cpu_dist_edge_indices(test_edge_index, "test")
    del test_edge_index
    eli_test = _validation_edges(test_matrix, args.max_test_iter * batch_size)
    torch.cuda.current_stream().synchronize()
    del test_reverse
    del test_matrix
    print(
        f"Rank {rank}: sampled train/test edge shapes: "
        f"{eli_train.shape[1]}, {eli_test[0].shape[1]}"
    )

    stage_end_event.record()
    torch.cuda.synchronize()
    
    elapsed_time_ms = stage_start_event.elapsed_time(stage_end_event)
    print(f"load_graph_data():4 Edge Compute Time: {elapsed_time_ms:.3f} ms")
    #----------------------------------------------------------
    
    #----------------------------------------------------------
    # Step 5: Create Graph Store
    
    print(f"RANK {rank}: Creating graph store")

    stage_start_event.record()
    
    graph_store = GraphStore()
    graph_store[
        edge_types[0],
        "coo",
        False,
        (num_nodes["customer"], num_nodes["product"]),
    ] = edge_index
    del edge_index
    graph_store[
        edge_types[1],
        "coo",
        False,
        (num_nodes["product"], num_nodes["customer"]),
    ] = reverse_edge_index
    del reverse_edge_index

    stage_end_event.record()
    torch.cuda.synchronize()
    
    elapsed_time_ms = stage_start_event.elapsed_time(stage_end_event)
    print(f"load_graph_data():5 Graph Store Create time: {elapsed_time_ms:.3f} ms")
    #----------------------------------------------------------

    #----------------------------------------------------------
    # Step 6: Create Feature Store

    print(f"RANK {rank}: Creating feature store")

    stage_start_event.record()
    
    wholememory_location = get_wholememory_location(feature_storage_location)
    feature_store_kwargs = {"location": wholememory_location}
    if feature_storage_location == "nvme":
        feature_store_kwargs["gpu_process_id"] = torch.cuda.current_device()
    feature_store = FeatureStore(**feature_store_kwargs)

    # Load edge weights first - after they're saved in the feature store
    # we can safely finalize the graph store.
    feature_store[edge_types[0], "edge_weight", None] = edge_weight
    feature_store[edge_types[1], "edge_weight", None] = edge_weight
    del edge_weight
    graph_store.finalize(
        weight_attr=(feature_store, 'edge_weight'),
        time_attr=None,
    )
    gc.collect()

    stage_end_event.record()
    torch.cuda.synchronize()
    
    elapsed_time_ms = stage_start_event.elapsed_time(stage_end_event)
    print(f"load_graph_data():6 Feature Store create time: {elapsed_time_ms:.3f} ms")
    #----------------------------------------------------------

    #----------------------------------------------------------
    # Step 7: Populating feature stores with tensors

    stage_start_event.record()
    population_timing = TimingAccumulator()

    with population_timing.measure_wall("metadata"):
        customer_feature_metadata = get_feature_tensor_metadata(
            os.path.join(dataset_path, "customer_features")
        )
        product_feature_metadata = get_feature_tensor_metadata(
            os.path.join(dataset_path, "product_features")
        )
    customer_feature_dim = customer_feature_metadata.shape[1]
    product_feature_dim = product_feature_metadata.shape[1]

    with population_timing.measure_wall("customer_load"):
        load_feature_tensor(
            feature_store=feature_store,
            group_name="customer",
            metadata=customer_feature_metadata,
            rank=rank,
            world_size=world_size,
            feature_storage_location=feature_storage_location,
            scada_access_mode=scada_access_mode,
            prefetch=not args.serial_feature_loading,
        )
    with population_timing.measure_wall("customer_barrier"):
        torch.distributed.barrier()

    with population_timing.measure_wall("product_load"):
        load_feature_tensor(
            feature_store=feature_store,
            group_name="product",
            metadata=product_feature_metadata,
            rank=rank,
            world_size=world_size,
            feature_storage_location=feature_storage_location,
            scada_access_mode=scada_access_mode,
            prefetch=not args.serial_feature_loading,
        )
    with population_timing.measure_wall("product_barrier"):
        torch.distributed.barrier()

    print(f"Finished loading graph data on rank {rank}")
    
    stage_end_event.record()
    torch.cuda.synchronize()
    
    elapsed_time_ms = stage_start_event.elapsed_time(stage_end_event)
    print(f"load_graph_data():7 FeatureStore Tensor Population time: {elapsed_time_ms:.3f} ms")
    population_timing.emit(
        rank=rank,
        scope="feature_population",
        backend=feature_storage_location,
        metric="host_wall",
    )
    #----------------------------------------------------------

    feature_dims = {
        "customer": customer_feature_dim,
        "product": product_feature_dim,
    }
    return (
        eli_train,
        eli_test,
        feature_store,
        graph_store,
        metadata,
        feature_dims,
    )


def get_node_list(edge_index, sampling_factor=0.4):
    # We do not want to select disconnected nodes, so we pull from the edgelist.
    nodes = torch.unique(edge_index[1])

    sampled_nodes = nodes[
        torch.randperm(len(nodes), device=nodes.device)[
            :int(len(nodes) * sampling_factor)
        ]
    ]
    nodes = torch.concat([nodes, sampled_nodes])
    
    # Synchronize node list size across ranks
    local_size = torch.tensor([len(nodes)], device=torch.device(torch.cuda.current_device()))
    
    # Get minimum size across all ranks
    min_size = local_size.detach().clone()
    torch.distributed.all_reduce(min_size, op=torch.distributed.ReduceOp.MIN)
    
    # Truncate to minimum size so all ranks have same number of nodes
    nodes = nodes[:min_size.item()]
    
    if global_rank == 0:
        print(f"Synchronized node list size: {min_size.item()} nodes per rank")
    nodes = torch.cat([
        nodes[torch.randperm(len(nodes), device=nodes.device)]
        for _ in range(10)
    ])
    return nodes

def create_graph_loaders(eli_train, eli_test, feature_store, graph_store,
                         num_neighbors, sampling_factor):
    node1= "customer"
    node2= "product"
    verb= "purchased"

    print("++++++++++++++Train Test Shapes+++++++++++++++")
    print(f"Rank:{global_rank}: eli_train: ", eli_train.shape)
    print(f"Rank:{global_rank}: eli_test: ", eli_test[0].shape)
    print("+++++++++++++++++++++++++++++")
    train_nodes = get_node_list(
        eli_train, sampling_factor=sampling_factor
    )

    train_loader = NeighborLoader(
        data=(feature_store, graph_store),
        num_neighbors={
            (node1, verb, node2): num_neighbors,
            (node2, f"rev_{verb}", node1): num_neighbors,
        },
        batch_size=batch_size,
        local_seeds_per_call=max(4096, batch_size),
        shuffle=False,
        drop_last=False,
        input_nodes=(node2, train_nodes),  # Sample from customer nodes
        weight_attr='edge_weight',
    )

    test_edges, test_weights = eli_test
    val_loader = LinkNeighborLoader(
        data=(feature_store, graph_store),
        num_neighbors={
            (node1, verb, node2): num_neighbors,
            (node2, f"rev_{verb}", node1): num_neighbors,
        },
        batch_size=batch_size,
        local_seeds_per_call=max(4096, batch_size),
        shuffle=False,
        drop_last=False,
        edge_label_index=((node1, verb, node2), test_edges),
        # No loader-generated negatives: these labels carry padding weights.
        # validate() generates negatives and scores only edge_label_index.
        edge_label=test_weights,
        weight_attr='edge_weight',
    )
    return train_loader, val_loader


class HeteroGNN(nn.Module):
    def __init__(self, hidden_channels, out_channels, num_layers, metadata,
                 product_feature_dim, customer_feature_dim, layer_aggregation="last"):
        super().__init__()
        if layer_aggregation not in ("last", "jk-concat"):
            raise ValueError(f"Unsupported layer aggregation: {layer_aggregation!r}")
        self.num_layers = num_layers
        self.hidden_channels = hidden_channels
        self.layer_aggregation = layer_aggregation

        # Project the existing node features instead of learning an embedding
        # vector for every node ID.
        self.cat_norm = LayerNorm(2)
        self.emb_norm = LayerNorm(product_feature_dim - 2)
        self.product_feature_projection = Linear(
            product_feature_dim, hidden_channels
        )
        self.customer_feature_projection = Linear(
            customer_feature_dim, hidden_channels
        )
    
        # GNN layers - separate convs for each edge type
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        for i in range(num_layers):
            if i == 0:
                # First layer: SAGEConv with mean aggregation for both edge types
                conv_dict = nn.ModuleDict({
                    'customer_purchased_product': SAGEConv(hidden_channels, hidden_channels, aggr='mean'),
                    'product_rev_purchased_customer': SAGEConv(hidden_channels, hidden_channels, aggr='mean'),
                })
            else:
                # Subsequent layers: TransformerConv for both edge types
                num_heads = min(2**(i-1), 4)*4
                conv_dict = nn.ModuleDict({
                    'customer_purchased_product': TransformerConv(
                        hidden_channels,
                        hidden_channels,
                        heads=num_heads,
                        concat=False,
                        dropout=0.1
                    ),
                    'product_rev_purchased_customer': TransformerConv(
                        hidden_channels,
                        hidden_channels,
                        heads=num_heads,
                        concat=False,
                        dropout=0.1
                    ),
                })
            self.convs.append(conv_dict)
            
            # Create separate norms for each node type
            norm_dict = nn.ModuleDict({
                node_type: GraphNorm(hidden_channels) for node_type in metadata[0]
            })
            self.norms.append(norm_dict)
        
        encoder_width = hidden_channels
        if self.layer_aggregation == "jk-concat":
            encoder_width *= num_layers
        self.projection = nn.Sequential(
            Linear(encoder_width, hidden_channels),
            nn.ReLU(),
            Linear(hidden_channels, out_channels),
        )
    
    def forward(
        self,
        x_dict1,
        edge_index_dict1,
        x_dict2,
        edge_index_dict2,
        cuda_timing=None,
        timing_prefix="model",
    ):
        # Both views must pass through DDP's forward in a single call so its
        # reducer tracks all parameters used by the combined objective.
        z1, out1 = self.get_embeddings(
            x_dict1,
            edge_index_dict1,
            cuda_timing=cuda_timing,
            timing_prefix=timing_prefix,
        )
        z2, out2 = self.get_embeddings(
            x_dict2,
            edge_index_dict2,
            cuda_timing=cuda_timing,
            timing_prefix=timing_prefix,
        )
        return z1, out1, z2, out2

    def _encode(self, x_dict, edge_index_dict):
        product_features = x_dict['product']
        cat_feats = self.cat_norm(product_features[:, :2])
        remaining_feats = self.emb_norm(product_features[:, 2:])
        x_dict = {
            'product': self.product_feature_projection(
                torch.cat([cat_feats, remaining_feats], dim=-1)
            ),
            'customer': self.customer_feature_projection(x_dict['customer']),
        }
        
        
        layer_outputs = [] if self.layer_aggregation == "jk-concat" else None
        for i, (conv_dict, norm_dict) in enumerate(zip(self.convs, self.norms)):
            # Store updated embeddings
            updated_x = {}
            
            # Apply convolution for customer -> product edges
            updated_x['product'] = conv_dict['customer_purchased_product'](
                (x_dict['customer'], x_dict['product']), 
                edge_index_dict[('customer', 'purchased', 'product')]
            )
            
            # Apply convolution for product -> customer edges
            updated_x['customer'] = conv_dict['product_rev_purchased_customer'](
                (x_dict['product'], x_dict['customer']), 
                edge_index_dict[('product', 'rev_purchased', 'customer')]
            )
            
            # Residual connection: preserve node identity + neighborhood info
            x_dict = {key: x_dict[key] + updated_x[key] for key in x_dict}
            
            # Apply normalization to each node type separately
            x_dict = {key: norm_dict[key](x) for key, x in x_dict.items()}
            
            if layer_outputs is not None:
                layer_outputs.append(x_dict)
            
            if i < self.num_layers - 1:
                x_dict = {key: F.gelu(x) for key, x in x_dict.items()}  # GELU instead of ReLU
                dropout_rate = 0.3 if i < 2 else 0.1
                x_dict = {key: F.dropout(x, p=dropout_rate, training=self.training) 
                        for key, x in x_dict.items()}
        
        if layer_outputs is None:
            return x_dict
        return {
            key: torch.cat([layer[key] for layer in layer_outputs], dim=-1)
            for key in x_dict
        }
    
    def get_embeddings(
        self,
        x_dict,
        edge_index_dict,
        target_node_type='product',
        cuda_timing=None,
        timing_prefix="model",
    ):
        """Get embeddings for target nodes"""
        if cuda_timing is None:
            x_dict = self._encode(x_dict, edge_index_dict)
        else:
            with cuda_timing.measure(f"{timing_prefix}_gnn_layers"):
                x_dict = self._encode(x_dict, edge_index_dict)
        # Project embeddings for contrastive learning
        if cuda_timing is None:
            projected = self.projection(x_dict[target_node_type])
            normalized = F.normalize(projected, dim=-1)
        else:
            with cuda_timing.measure(f"{timing_prefix}_projection"):
                projected = self.projection(x_dict[target_node_type])
                normalized = F.normalize(projected, dim=-1)
        # L2 normalize for cosine similarity
        return normalized, x_dict
    

def link_prediction_loss(
    z_src, z_dst, edge_index, num_negative_samples=1, reduction="mean"
):
    """
    Binary cross-entropy loss for link prediction with negative sampling.
    
    Args:
        z_src: Source node embeddings (e.g., customer)
        z_dst: Destination node embeddings (e.g., product)
        edge_index: Positive edges (2, num_edges)
        num_negative_samples: Number of negative samples per positive edge
        reduction: "mean" or "none" (one loss per positive edge)
    
    Returns:
        Link prediction loss
    """
    # Positive edges
    src_indices = edge_index[0]
    dst_indices = edge_index[1]
    
    # Get embeddings for positive pairs
    z_src_pos = z_src[src_indices]
    z_dst_pos = z_dst[dst_indices]
    
    # Positive scores (dot product)
    pos_scores = (z_src_pos * z_dst_pos).sum(dim=-1)
    
    # Negative sampling: randomly sample destination nodes
    num_dst_nodes = z_dst.shape[0]
    num_edges = edge_index.shape[1]
    
    # Generate negative destination indices
    neg_dst_indices = torch.randint(
        0, num_dst_nodes, 
        (num_edges * num_negative_samples,), 
        device=edge_index.device
    )
    
    # Repeat source indices for negatives
    neg_src_indices = src_indices.repeat(num_negative_samples)
    
    # Get embeddings for negative pairs
    z_src_neg = z_src[neg_src_indices]
    z_dst_neg = z_dst[neg_dst_indices]
    
    # Negative scores
    neg_scores = (z_src_neg * z_dst_neg).sum(dim=-1)
    
    # Binary cross-entropy loss
    pos_loss = F.binary_cross_entropy_with_logits(
        pos_scores, 
        torch.ones_like(pos_scores),
        reduction="none",
    )
    neg_loss = F.binary_cross_entropy_with_logits(
        neg_scores, 
        torch.zeros_like(neg_scores),
        reduction="none",
    )
    neg_loss = neg_loss.view(num_negative_samples, num_edges).mean(dim=0)
    per_edge_loss = (pos_loss + neg_loss) / 2
    if reduction == "none":
        return per_edge_loss
    if reduction != "mean":
        raise ValueError(f"Unsupported loss reduction {reduction!r}")
    return per_edge_loss.mean()


def num_seed_nodes(node_store):
    """Number of seed rows at the front of a sampled node store.

    The sampler deduplicates repeated seed IDs, so the seeds occupy the first
    num_sampled_nodes[0] rows of n_id/z, which can be fewer than batch_size
    (the number of requested seeds). Rows past that are sampled neighbors.
    """
    if "num_sampled_nodes" in node_store:
        return int(node_store.num_sampled_nodes[0])
    return node_store.batch_size


def symmetric_contrastive_loss(z1, z2, seed_ids1, seed_ids2, temperature):
    """Match seed products across views, excluding duplicate IDs as negatives."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not torch.equal(seed_ids1, seed_ids2):
        raise ValueError("Both views must have identical seed IDs in the same order")

    unique_ids, inverse, counts = torch.unique(
        seed_ids1, return_inverse=True, return_counts=True
    )
    if unique_ids.numel() != seed_ids1.numel():
        # Use the same groups for both views, then normalize the averages.
        def average_duplicates(z):
            sums = z.new_zeros((unique_ids.numel(), z.shape[1]))
            sums.index_add_(0, inverse, z)
            return sums / counts.to(z.dtype).unsqueeze(1)

        z1 = average_duplicates(z1)
        z2 = average_duplicates(z2)

    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    logits = (z1 @ z2.T) / temperature
    targets = torch.arange(z1.shape[0], device=z1.device)
    return 0.5 * (
        F.cross_entropy(logits, targets)
        + F.cross_entropy(logits.T, targets)
    )


def gather_paired_features(feature_store, batch1, batch2):
    """Fetch each sampled node once per type and restore both views' local order."""
    # Every rank must gather both types in the same order, including empty sets.
    for node_type in ("customer", "product"):
        ids1 = batch1[node_type].n_id
        ids2 = batch2[node_type].n_id
        ids, inverse = torch.unique(torch.cat((ids1, ids2)), return_inverse=True)
        features = feature_store[node_type, "x", ids]
        split = ids1.numel()
        batch1[node_type].x = features.index_select(0, inverse[:split])
        batch2[node_type].x = features.index_select(0, inverse[split:])


def train(model, train_loader, val_loader, optimizer, feature_store, temperature=0.1,
          num_epochs=1, min_prev_losses=0, contrastive_weight=0.1):
    """
    Train with averaged two-view link loss and seed-product contrastive loss
    """
    device = torch.device(torch.cuda.current_device())
    avg_last_100, avg_loss, link_avg_loss, val_losses = [], [], [], []

    for epoch in range(start_epoch, start_epoch + num_epochs):
        epoch_start = perf_counter()
        training_wall_timing = TimingAccumulator()
        training_cuda_timing = CudaEventAccumulator(enabled=args.cuda_timing)
        validation_wall_timing = TimingAccumulator()
        validation_cuda_timing = CudaEventAccumulator(enabled=args.cuda_timing)
        model.train()
        totals = torch.zeros(3, dtype=torch.float64, device=device)
        window_loss = torch.zeros_like(totals[0])
        window_averages = []
        num_batches = 0

        with training_wall_timing.measure_wall("loader_iterator_init"):
            # shuffle=False preserves the seed order; each iterator samples
            # an independent neighborhood view for the same seed products.
            make_iterator = (
                train_loader.__iter__ if args.separate_view_features
                else train_loader.iter_without_features
            )
            train_loader_iter = make_iterator()
            train_loader_iter2 = make_iterator()
        pbar = tqdm(desc=f"Epoch {epoch+1}/{start_epoch+num_epochs}", disable=(global_rank != 0))

        for batch1, batch2 in _TimedZipPairs(
            train_loader_iter,
            train_loader_iter2,
            training_wall_timing,
            "PY_train_step_loader_next",
        ):
            pbar.update(1)
            with training_wall_timing.measure_wall("batch_prepare"):
                batch1 = batch1.to(device)
                batch2 = batch2.to(device)
            if not args.separate_view_features:
                with training_wall_timing.measure_wall("paired_feature_gather"):
                    gather_paired_features(feature_store, batch1, batch2)

            # Stage 1 - Training Preprocessing

            # Zero gradients
            with training_cuda_timing.measure("stage1_zero_grad"):
                optimizer.zero_grad(set_to_none=True)

            with training_wall_timing.measure_wall("stage1_tensor_dict_extract"):
                x_dict1 = {
                    'customer': batch1['customer'].x,
                    'product': batch1['product'].x,
                }
                x_dict2 = {
                    'customer': batch2['customer'].x,
                    'product': batch2['product'].x,
                }

                # Get edge indices
                edge_index_dict1 = {
                    ('customer', 'purchased', 'product'): batch1['customer', 'purchased', 'product'].edge_index,
                    ('product', 'rev_purchased', 'customer'): batch1['product', 'rev_purchased', 'customer'].edge_index,
                }
                edge_index_dict2 = {
                    ('customer', 'purchased', 'product'): batch2['customer', 'purchased', 'product'].edge_index,
                    ('product', 'rev_purchased', 'customer'): batch2['product', 'rev_purchased', 'customer'].edge_index,
                }

            # Stage 2 - Forward Pass

            # Forward pass for both views
            with training_cuda_timing.measure("stage2_model_forward"):
                z1, x_dict1_out, z2, x_dict2_out = model(
                    x_dict1,
                    edge_index_dict1,
                    x_dict2,
                    edge_index_dict2,
                    cuda_timing=training_cuda_timing,
                    timing_prefix="stage2",
                )

            # # Get embeddings for seed nodes only
            with training_cuda_timing.measure("stage2_seed_slice"):
                batch_size1 = num_seed_nodes(batch1['product'])
                batch_size2 = num_seed_nodes(batch2['product'])

                z1_seed = z1[:batch_size1]
                z2_seed = z2[:batch_size2]

                # Get seed node IDs and embeddings
                seed_ids_1 = batch1['product'].n_id[:batch_size1]
                seed_ids_2 = batch2['product'].n_id[:batch_size2]

            # Stage 3: Link-prediction Loss Calculations

            with training_cuda_timing.measure("stage3_contrastive_loss"):
                contrastive_loss = symmetric_contrastive_loss(
                    z1_seed, z2_seed, seed_ids_1, seed_ids_2, temperature
                )

            with training_cuda_timing.measure("stage3_link_pred_loss"):
                link_pred_loss1 = link_prediction_loss(
                    z_src=F.normalize(x_dict1_out['customer'], dim=-1),
                    z_dst=F.normalize(x_dict1_out['product'], dim=-1),
                    edge_index=edge_index_dict1[('customer', 'purchased', 'product')],
                    num_negative_samples=3
                )
                link_pred_loss2 = link_prediction_loss(
                    z_src=F.normalize(x_dict2_out['customer'], dim=-1),
                    z_dst=F.normalize(x_dict2_out['product'], dim=-1),
                    edge_index=edge_index_dict2[('customer', 'purchased', 'product')],
                    num_negative_samples=3
                )
                link_pred_loss = 0.5 * (link_pred_loss1 + link_pred_loss2)
            link_pred_weight = 0.3
            with training_cuda_timing.measure("stage3_loss_combine"):
                loss = (
                    link_pred_weight * link_pred_loss
                    + contrastive_weight * contrastive_loss
                )

            # Stage 4: Backward Pass

            # Backward pass
            with training_cuda_timing.measure("stage4_backward"):
                loss.backward()

            # Clip gradients
            with training_cuda_timing.measure("stage4_grad_clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # Update parameters
            with training_cuda_timing.measure("stage4_optimizer"):
                optimizer.step()

            with torch.no_grad():
                totals += torch.stack((loss.detach(), link_pred_loss.detach(),
                                       contrastive_loss.detach()))
                window_loss += loss.detach()
            num_batches += 1
            if num_batches % 100 == 0:
                window_averages.append(window_loss / 100)
                window_loss.zero_()

            if num_batches >= args.max_train_iter:
                break

        pbar.close()
        if num_batches == 0:
            raise ValueError("Training produced no batches")
        # One transfer waits for the training stream and materializes all metrics.
        metrics = totals / num_batches
        if window_averages:
            metrics = torch.cat((metrics, torch.stack(window_averages)))
        loss_mean, link_mean, contrastive_mean, *complete_windows = metrics.tolist()
        training_seconds = perf_counter() - epoch_start
        training_cuda_timing.collect_after_sync()
        avg_loss.append(loss_mean)
        link_avg_loss.append(link_mean)
        avg_last_100.extend(complete_windows)
        if global_rank == 0:
            print(f"Epoch {epoch+1} - Average Loss: {avg_loss[-1]:.4f}")
            print(f"Epoch {epoch+1} - Average Link Loss: {link_avg_loss[-1]:.4f}")
            print(
                f"Epoch {epoch+1} - Average Contrastive Loss: "
                f"{contrastive_mean:.4f}"
            )
            print(f"Training steps/s: {num_batches / training_seconds:.2f}")
            print("Running validation...")

        # Stage 5: Validation
        validation_start = perf_counter()

        val_loss = validate(
            model,
            val_loader,
            wall_timing=validation_wall_timing,
            cuda_timing=validation_cuda_timing,
        )
        val_losses.append(val_loss)

        validation_cuda_timing.collect_after_sync()
        validation_wall_timing.add_ms("validation", (perf_counter() - validation_start) * 1000)

        print(
            "train():Train Loader Wall Time: "
            f"{training_wall_timing.total_ms('PY_train_step_loader_next'):.3f} ms"
        )
        print(
            "train():Batch Preparation Wall Time: "
            f"{training_wall_timing.total_ms('batch_prepare'):.3f} ms"
        )
        print(
            "validate():Loader Wall Time: "
            f"{validation_wall_timing.total_ms('PY_eval_step_loader_next'):.3f} ms"
        )
        print(
            "validate():Batch Preparation Wall Time: "
            f"{validation_wall_timing.total_ms('batch_prepare'):.3f} ms"
        )
        training_wall_timing.emit(
            rank=global_rank,
            scope=f"training_epoch_{epoch + 1}",
            backend=args.feature_storage_location,
            metric="host_wall",
        )
        training_cuda_timing.emit(
            rank=global_rank,
            scope=f"training_epoch_{epoch + 1}",
            backend=args.feature_storage_location,
        )
        validation_wall_timing.emit(
            rank=global_rank,
            scope=f"validation_epoch_{epoch + 1}",
            backend=args.feature_storage_location,
            metric="host_wall",
        )
        validation_cuda_timing.emit(
            rank=global_rank,
            scope=f"validation_epoch_{epoch + 1}",
            backend=args.feature_storage_location,
        )

        torch.distributed.barrier()

    return avg_loss, avg_last_100, val_losses, link_avg_loss

def validate(model, val_loader, wall_timing=None, cuda_timing=None):
    """Score held-out links using neighborhoods from the training graph only.

    Report the global mean link BCE, excluding padding. This is deliberately
    separate from the combined link/contrastive training objective.
    """
    device = torch.device(torch.cuda.current_device())
    model.eval()
    encoder = model.module if isinstance(model, DDP) else model
    wall_timing = wall_timing or TimingAccumulator()
    cuda_timing = cuda_timing or CudaEventAccumulator(enabled=False)
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    edge_type = ('customer', 'purchased', 'product')

    with torch.no_grad():
        with wall_timing.measure_wall("loader_iterator_init"):
            iterator = iter(val_loader)
        pbar = tqdm(desc="Held-out link validation", disable=(global_rank != 0))
        while True:
            with wall_timing.measure_wall("PY_eval_step_loader_next"):
                try:
                    batch = next(iterator)
                except StopIteration:
                    break
            pbar.update(1)
            with wall_timing.measure_wall("batch_prepare"):
                batch = batch.to(device)
            with wall_timing.measure_wall("preprocess"):
                x_dict = {
                    'customer': batch['customer'].x,
                    'product': batch['product'].x,
                }
                edge_index_dict = {
                    edge_type: batch[edge_type].edge_index,
                    ('product', 'rev_purchased', 'customer'):
                        batch['product', 'rev_purchased', 'customer'].edge_index,
                }
            with cuda_timing.measure("model_forward"):
                # No backward pass or DDP reducer is needed during evaluation.
                embeddings = encoder._encode(x_dict, edge_index_dict)
            with cuda_timing.measure("loss_compute"):
                per_edge_loss = link_prediction_loss(
                    z_src=F.normalize(embeddings['customer'], dim=-1),
                    z_dst=F.normalize(embeddings['product'], dim=-1),
                    edge_index=batch[edge_type].edge_label_index,
                    num_negative_samples=3,
                    reduction="none",
                )
                weights = batch[edge_type].edge_label.to(torch.float64)
                totals[0] += (per_edge_loss.to(torch.float64) * weights).sum()
                totals[1] += weights.sum()
        pbar.close()

    with wall_timing.measure_wall("loss_all_reduce"):
        torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
    loss_sum, edge_count = totals.tolist()
    if edge_count == 0:
        raise ValueError("Validation evaluated no held-out edges")
    avg_val_loss = loss_sum / edge_count
    if global_rank == 0:
        print(f"Held-out link BCE: {avg_val_loss:.6f} ({int(edge_count)} edges)")
    return avg_val_loss

if __name__ == "__main__":
    if "LOCAL_RANK" not in os.environ:
        warnings.warn("This script should be run with 'torchrun`.  Exiting.")
        exit()

    parser = ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batchsize", type=int, default=1024)
    parser.add_argument("--dataset", type=str)
    parser.add_argument(
        "--cuda-timing", action="store_true",
        help="Record detailed CUDA event timings and report them at epoch boundaries",
    )
    parser.add_argument(
        "--separate-view-features", action="store_true",
        help="Fetch features independently for each training view",
    )
    parser.add_argument(
        "--serial-feature-loading", action="store_true",
        help="Disable Parquet shard prefetching during feature population",
    )
    parser.add_argument(
        "--max-train-iter",
        "--max_train_iter",
        dest="max_train_iter",
        type=int,
        default=100,
        help=(
            "Maximum training iterations per epoch; each rank draws this many "
            "times batch size seed edges from the global training split (default: 100)"
        ),
    )
    parser.add_argument(
        "--max-test-iter",
        "--max_test_iter",
        dest="max_test_iter",
        type=int,
        default=50,
        help=(
            "Maximum validation batches per rank; evaluate up to world size "
            "times batch size times this limit held-out edges (default: 50)"
        ),
    )
    parser.add_argument("--sf", type=float, default=0.4)
    parser.add_argument("--temp", type=float, default=0.1)
    parser.add_argument(
        "--contrastive-weight",
        type=float,
        default=0.1,
        help="Weight of the symmetric seed-product contrastive loss (default: 0.1)",
    )
    parser.add_argument("--nchannels", type=int, default=128)
    parser.add_argument(
        "--round-robin-load",
        dest="round_robin_load",
        action="store_true",
        default=True,
        help="Use round-robin loading of graph shards (default)",
    )
    parser.add_argument(
        "--no-round-robin-load",
        dest="round_robin_load",
        action="store_false",
        help="Load graph shards concurrently",
    )
    parser.add_argument(
        "--feature-storage-location",
        choices=tuple(FEATURE_STORAGE_LOCATIONS),
        default="nvme",
        help=(
            "Feature tensor storage: nvme uses SCADA-backed NVMe; unified uses "
            "WholeMemory CUDA storage backed by RMM managed memory; pinned uses "
            "WholeMemory CPU pinned memory (default: nvme)"
        ),
    )
    parser.add_argument(
        "--scada-access-mode",
        choices=SCADA_ACCESS_MODES,
        default="span",
        help=(
            "SCADA access mode for NVMe feature tensors: span uses scalar span "
            "access; group uses cooperative portal put_group/get_group access "
            "(default: span)"
        ),
    )
    parser.add_argument(
        "--layer-aggregation",
        choices=("last", "jk-concat"),
        default="last",
        help="Use the final GNN layer or concatenate all layer outputs (default: last)",
    )
    parser.add_argument(
        "--num-neighbors",
        dest="num_neighbors",
        type=int,
        nargs="+",
        default=[16, 16],
        metavar="N",
        help="Neighbors sampled at each GNN hop (default: 16 16)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Seed Python and PyTorch RNGs (offset by rank) for reproducible "
            "data selection, model init, dropout and sampler seeding "
            "(default: unseeded)"
        ),
    )

    args = parser.parse_args()
    if args.temp <= 0:
        parser.error("--temp must be positive")
    if args.contrastive_weight <= 0:
        parser.error("--contrastive-weight must be positive")
    for name in ("epochs", "batchsize", "max_train_iter", "max_test_iter"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    print(
        f"[local_rank={local_rank}] entering init_process_group",
        flush=True,
    )
    torch.distributed.init_process_group(
        backend="nccl",
        timeout=timedelta(seconds=3600),
    )
    print(
        f"[local_rank={local_rank}] completed init_process_group",
        flush=True,
    )
    atexit.register(cleanup_distributed)
    world_size = torch.distributed.get_world_size()
    global_rank = torch.distributed.get_rank()
    print(f"Get Torch Dist Cluster inf world_size {world_size}, global_rank {global_rank}, local_rank {local_rank}")

    if args.seed is not None:
        # Per-rank streams; rank 0's torch RNG also drives the cuGraph
        # sampler seed (cugraph_pyg generate_seed broadcasts it).
        random.seed(args.seed + global_rank)
        torch.manual_seed(args.seed + global_rank)
        print(f"[rank={global_rank}] RNG seed {args.seed + global_rank}")

    # Create the uid needed for cuGraph comms
    if global_rank == 0:
        from pylibcugraph.comms import (
            cugraph_comms_create_unique_id,
        )

        print(
            f"[rank={global_rank}] entering cugraph_comms_create_unique_id",
            flush=True,
        )
        cugraph_id = [cugraph_comms_create_unique_id()]
        print(
            f"[rank={global_rank}] completed cugraph_comms_create_unique_id",
            flush=True,
        )
    else:
        cugraph_id = [None]
    print(
        f"[rank={global_rank}] entering broadcast_object_list for cugraph UID",
        flush=True,
    )
    torch.distributed.broadcast_object_list(cugraph_id, src=0, device=device)
    print(
        f"[rank={global_rank}] completed broadcast_object_list for cugraph UID",
        flush=True,
    )
    cugraph_id = cugraph_id[0]

    init_pytorch_worker(
        global_rank,
        local_rank,
        world_size,
        cugraph_id,
    )

    dataset_path = os.path.join(args.dataset, 'dataset')
    num_neighbors = args.num_neighbors
    batch_size = args.batchsize
    num_epochs = args.epochs
    n_channels = args.nchannels
    lr = 0.0015
    dataset_root = os.path.join(args.dataset, 'partition_dataset')
    break_path = os.path.join(dataset_root, 'break')
    
    # Collect important variables
    experiment_vars = {
        'world_size': world_size,
        'global_rank': global_rank,
        'local_rank': local_rank,
        'num_neighbors': num_neighbors,
        'batch_size': batch_size,
        'num_epochs': num_epochs,
        'n_channels': n_channels,
        'lr': lr,
        'dataset_path': dataset_path,
        'dataset_root': dataset_root,
        'sampling_factor': args.sf,
        'temperature': args.temp,
        'contrastive_weight': args.contrastive_weight,
        'max_train_iter': args.max_train_iter,
        'max_test_iter': args.max_test_iter,
        'feature_storage_location': args.feature_storage_location,
        'scada_access_mode': args.scada_access_mode,
    }


    total_start_event = torch.cuda.Event(enable_timing=True)
    total_end_event = torch.cuda.Event(enable_timing=True)

    total_start_event.record()
    
    
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
 
    # Keep model, graph, sampled batches, and temporary CUDA tensors in the
    # RMM managed-memory-backed PyTorch pool for the full workload lifetime.

    managed_torch_pool = torch.cuda.MemPool(rmm_torch_allocator.allocator())
    with torch.cuda.use_mem_pool(managed_torch_pool):

        #----------------------------------------------------------
        # Phase 1
        start_event.record()
        load_pool = torch.cuda.MemPool(rmm_torch_allocator.allocator())
        with torch.cuda.use_mem_pool(load_pool):
            (
                eli_train,
                eli_test,
                feature_store,
                graph_store,
                metadata,
                feature_dims,
            ) = load_graph_data(
                dataset_path,
                args.feature_storage_location,
                args.scada_access_mode,
            )
            torch.cuda.synchronize()
        del load_pool
        end_event.record()
        torch.cuda.synchronize()

        elapsed_time_ms = start_event.elapsed_time(end_event)
        print(f"Phase 1: Input data loading time: {elapsed_time_ms:.3f} ms")
        #----------------------------------------------------------

        #----------------------------------------------------------
        # Phase 2
        start_event.record()
        train_loader, val_loader = create_graph_loaders(
            eli_train,
            eli_test,
            feature_store,
            graph_store,
            num_neighbors,
            args.sf,
        )
        del eli_train
        del eli_test
        torch.distributed.barrier()

        end_event.record()
        torch.cuda.synchronize()

        elapsed_time_ms = start_event.elapsed_time(end_event)
        print(f"Phase 2: Stores Init via Graph_loader time: {elapsed_time_ms:.3f} ms")
        #----------------------------------------------------------

        #----------------------------------------------------------
        #Phase 3
        start_event.record()
        model = HeteroGNN(
            hidden_channels=n_channels,
            out_channels=n_channels,
            num_layers=len(num_neighbors),
            layer_aggregation=args.layer_aggregation,
            metadata=metadata,
            product_feature_dim=feature_dims["product"],
            customer_feature_dim=feature_dims["customer"],
        )
        model = model.to(device)
        # if torch.__version__ >= "2.0":
        #     model = torch.compile(model, mode='max-autotune')  
        optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=lr, 
            weight_decay=1e-4  # Increase regularization for long training
        )
        if global_rank == 0:
            print(f"Layer aggregation: {args.layer_aggregation}")
            print(model)

        start_epoch = 0
        prev_losses = []
        prev_val_losses = []
        prev_link_losses = []

        min_loss = 1_000_000_000

        model = DDP(model, device_ids=[local_rank])

        end_event.record()
        torch.cuda.synchronize()

        elapsed_time_ms = start_event.elapsed_time(end_event)
        print(f"Phase 3: Training initialization  time: {elapsed_time_ms:.3f} ms")
        #----------------------------------------------------------

        #----------------------------------------------------------
        #Phase 4
        start_event.record()
        avg_loss, avg_last_100, val_losses, link_avg_loss = train(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            feature_store=feature_store,
            temperature=args.temp,
            num_epochs=num_epochs,
            min_prev_losses = min_loss,
            contrastive_weight=args.contrastive_weight,
        )
        end_event.record()
        torch.cuda.synchronize()

        elapsed_time_ms = start_event.elapsed_time(end_event)
        print(f"Phase 4: Training execution time: {elapsed_time_ms:.3f} ms")
        #----------------------------------------------------------

        # Combine with previous losses
        all_losses = prev_losses + avg_loss
        all_val_losses = prev_val_losses + val_losses
        all_link_losses = prev_link_losses + link_avg_loss
        
    # Destroy objects that retain CUDA, cuGraph, or WholeMemory allocations
    # before shutting down their communicators. In multi-rank runs, allowing
    # these destructors to run after WholeMemory finalization can segfault.
    del train_loader
    del val_loader
    del feature_store
    del graph_store
    del optimizer
    del model
    gc.collect()
    torch.cuda.synchronize()
    del managed_torch_pool
    gc.collect()

    total_end_event.record()
    torch.cuda.synchronize()
    
    total_elapsed_time_ms = total_start_event.elapsed_time(total_end_event)
    print(f"Total Application Elapsed time: {total_elapsed_time_ms:.3f} ms")
    #----------------------------------------------------------

    
    print(f"Process {global_rank} completed, cleaning up.")
    cleanup_distributed()
    atexit.unregister(cleanup_distributed)
