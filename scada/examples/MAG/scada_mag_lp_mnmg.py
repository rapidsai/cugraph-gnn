# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Same as mag_lp_mnmg.py but loads from the scaled MAG dataset produced by
# scale_up_mag.py (parquet files) instead of downloading ogbn-mag via OGB.

import os
import warnings

import torch
from torch.nn import Linear, Dropout, LayerNorm
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.nn.functional as F

from torch_geometric.nn import TransformerConv, SAGEConv, to_hetero, Sequential

import pylibwholegraph.torch as wgth

from torch_geometric.data.storage import GlobalStorage
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr

torch.serialization.add_safe_globals([GlobalStorage, DataEdgeAttr, DataTensorAttr])


class Encoder(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, edge_attr_dim, heads=1):
        super().__init__()

        self.conv1 = TransformerConv(
            in_channels,
            hidden_channels,
            edge_dim=edge_attr_dim,
            concat=False,
            heads=heads,
        )
        self.conv2 = TransformerConv(
            hidden_channels,
            hidden_channels,
            edge_dim=edge_attr_dim,
            concat=False,
            heads=heads,
        )

        self.norm1 = LayerNorm(hidden_channels)
        self.lin1 = Linear(hidden_channels, hidden_channels)

        self.lin2 = Linear(hidden_channels, hidden_channels)
        self.norm2 = LayerNorm(hidden_channels)

        self.dropout = Dropout(p=0.5)

    def forward(self, x, edge_index, edge_attr):
        x = self.conv1(x, edge_index, edge_attr) + self.lin1(x)
        x = self.norm1(x)
        x = self.dropout(x)
        x = x.relu()

        x = self.conv2(x, edge_index, edge_attr)
        x = self.norm2(x)
        x = self.dropout(x)
        x = x.relu()

        x = self.lin2(x).relu()

        return F.normalize(x, p=2, dim=-1)


class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        return (x1 * x2).sum(dim=-1)


class Classifier(torch.nn.Module):
    def __init__(
        self,
        hidden_channels,
        num_features,
        num_nodes,
        edge_attr_dim,
        metadata,
        learn_embeddings=False,
    ):
        super().__init__()

        self.learn_embeddings = learn_embeddings
        self.hidden_channels = hidden_channels

        self.paper_lin = Linear(num_features["paper"], hidden_channels)
        self.paper_norm = LayerNorm(hidden_channels)

        self.embeddings = {}
        if self.learn_embeddings:
            global_comm = wgth.get_global_communicator()
            for node_type in sorted(num_nodes.keys()):
                wg_node_emb = wgth.create_embedding(
                    global_comm,
                    "distributed",
                    "cpu",
                    torch.float32,
                    [num_nodes[node_type], hidden_channels],
                    cache_policy=None,
                    random_init=True,
                )
                self.embeddings[node_type] = wgth.embedding.WholeMemoryEmbeddingModule(
                    wg_node_emb
                )
        else:
            self.mp = Sequential(
                "x, edge_index",
                [
                    (
                        SAGEConv((hidden_channels, hidden_channels), hidden_channels),
                        "x, edge_index -> x",
                    ),
                    LayerNorm(hidden_channels),
                    Dropout(p=0.5),
                    torch.nn.ReLU(inplace=True),
                ],
            )
            self.mp = to_hetero(self.mp, metadata=metadata, aggr="sum")

        self.encoder = Encoder(
            in_channels=hidden_channels,
            hidden_channels=hidden_channels,
            edge_attr_dim=edge_attr_dim,
        )
        self.encoder = to_hetero(self.encoder, metadata=metadata, aggr="sum")

        self.decoder = Decoder()

    def forward(self, batch, edge_attr):
        x_paper = self.paper_lin(batch["paper"].x)
        x_paper = self.paper_norm(x_paper)

        if self.learn_embeddings:
            x_dict = {
                "paper": x_paper + self.embeddings["paper"](batch["paper"].n_id),
                "author": self.embeddings["author"](batch["author"].n_id),
                "institution": self.embeddings["institution"](
                    batch["institution"].n_id
                ),
                "field_of_study": self.embeddings["field_of_study"](
                    batch["field_of_study"].n_id
                ),
            }
        else:
            # have to obtain embeddings through message passing
            x_dict = {
                "paper": x_paper,
                "author": torch.zeros(
                    batch["author"].n_id.numel(), self.hidden_channels, device="cuda"
                ),
                "institution": torch.zeros(
                    batch["institution"].n_id.numel(),
                    self.hidden_channels,
                    device="cuda",
                ),
                "field_of_study": torch.zeros(
                    batch["field_of_study"].n_id.numel(),
                    self.hidden_channels,
                    device="cuda",
                ),
            }
            x_dict = self.mp(x_dict, batch.edge_index_dict)

        x_dict = self.encoder(x_dict, batch.edge_index_dict, edge_attr)
        x_dict["paper"] += x_paper
        eli = batch["paper", "cites", "paper"].edge_label_index
        return self.decoder(x_dict["paper"][eli[0]], x_dict["paper"][eli[1]])


def init_pytorch_worker(global_rank, local_rank, world_size, cugraph_id):
    import rmm

    rmm.reinitialize(
        devices=local_rank,
        managed_memory=True,
        pool_allocator=False,
    )

    from pylibwholegraph.torch.initialize import init as wm_init

    wm_init(global_rank, world_size, local_rank, torch.cuda.device_count())

    import cupy

    cupy.cuda.Device(local_rank).use()
    from rmm.allocators.cupy import rmm_cupy_allocator

    cupy.cuda.set_allocator(rmm_cupy_allocator)

    from pylibcugraph.comms import cugraph_comms_init

    cugraph_comms_init(
        rank=global_rank, world_size=world_size, uid=cugraph_id, device=local_rank
    )

    torch.cuda.set_device(local_rank)


@torch.no_grad()
def test(feature_store, test_loader, model, eval_iter=100):
    model.eval()
    pred_true_pos = pred_false_pos = pred_true_neg = pred_false_neg = 0.0
    for i, batch in enumerate(test_loader):
        batch = batch.cuda()
        if i >= eval_iter:
            break

        y_pred = model(
            batch,
            {
                etype: feature_store[etype, "x", None][eid]
                for etype, eid in batch.e_id_dict.items()
            },
        )

        y_true = batch["paper", "cites", "paper"].edge_label.cuda()

        pred_true_pos += (((y_pred > 0.5) == 1.0) & (y_true == 1.0)).sum()
        pred_false_pos += (((y_pred > 0.5) == 1.0) & (y_true == 0.0)).sum()
        pred_true_neg += (((y_pred <= 0.5) == 1.0) & (y_true == 0.0)).sum()
        pred_false_neg += (((y_pred <= 0.5) == 1.0) & (y_true == 1.0)).sum()

    return pred_true_pos, pred_false_pos, pred_true_neg, pred_false_neg


@torch.enable_grad()
def train(
    feature_store,
    train_loader,
    model,
    optimizer,
    wm_optimizer,
    lr=0.001,
    train_iter=100,
):
    model.train()
    total_loss = total_examples = 0
    global_rank = torch.distributed.get_rank()

    for i, batch in enumerate(train_loader):
        batch = batch.cuda()
        if i >= train_iter:
            break

        optimizer.zero_grad()
        out = model(
            batch,
            {
                etype: feature_store[etype, "x", None][eid]
                for etype, eid in batch.e_id_dict.items()
            },
        )

        loss = F.binary_cross_entropy_with_logits(
            out, batch["paper", "cites", "paper"].edge_label.cuda()
        )
        loss.backward()
        optimizer.step()
        if wm_optimizer:
            wm_optimizer.step(lr)
        total_loss += loss.item() * out.numel()
        total_examples += out.numel()

        if i % 10 == 0 and global_rank == 0:
            print(f"iter {i}, loss {loss.item():.4f}")

    return total_loss / total_examples


def print_graph_stats(num_nodes, graph_store):
    print("Graph statistics:")
    for ntype, count in num_nodes.items():
        print(f"  {ntype}: {count} nodes")
    print(f"  Total nodes: {sum(num_nodes.values()):.2e}")
    total_edges = 0
    for etype in graph_store.get_all_edge_attrs():
        src, _ = graph_store[etype]
        count = src.shape[0]
        print(f"  {etype.edge_type}: {count} edges")
        total_edges += count
    print(f"  Total edges: {total_edges:.2e}")


FORWARD_EDGE_TYPES = [
    ("paper", "cites", "paper"),
    ("author", "writes", "paper"),
    ("author", "affiliated_with", "institution"),
    ("paper", "has_topic", "field_of_study"),
]


def _shard_size(shard_idx, total, num_partitions):
    """Return the number of elements in shard `shard_idx` from tensor_split."""
    q, r = divmod(total, num_partitions)
    return q + (1 if shard_idx < r else 0)


def load_partitioned_data(rank, partition_dir, feature_store, graph_store):
    """Load per-rank .pt shards produced by partition_mag.py into the stores.

    Supports loading multiple shards per rank when num_partitions > world_size,
    including when num_partitions is not divisible by world_size (ranks near the
    front get one extra shard).  Shards are pre-allocated and copied one at a
    time to keep peak host RAM at 1× the final tensor size.

    Returns (num_nodes, local_edge_counts) where local_edge_counts maps each
    edge type tuple to the number of edges assigned to this rank.
    """
    import json

    world_size = torch.distributed.get_world_size()

    with open(os.path.join(partition_dir, "meta.json")) as f:
        meta = json.load(f)
    num_nodes = {k: int(v) for k, v in meta["num_nodes"].items()}
    num_partitions = meta["num_partitions"]

    assert num_partitions >= world_size, (
        f"num_partitions={num_partitions} must be >= world_size={world_size}"
    )
    q, r = divmod(num_partitions, world_size)
    start_shard = rank * q + min(rank, r)
    shards_per_rank = q + (1 if rank < r else 0)

    local_edge_counts = {}

    print(f"  [rank {rank}] loading edge shards ({shards_per_rank} per rank)...", flush=True)
    for src_type, rel, dst_type in FORWARD_EDGE_TYPES:
        edge_type_str = f"{src_type}__{rel}__{dst_type}"
        E_total = meta["edge_counts"][edge_type_str]

        n_local = sum(
            _shard_size(start_shard + i, E_total, num_partitions)
            for i in range(shards_per_rank)
        )
        local_edge_counts[(src_type, rel, dst_type)] = n_local
        local_edge_counts[(dst_type, "rev_" + rel, src_type)] = n_local

        eix = torch.empty(2, n_local, dtype=torch.int64)
        offset = 0
        for i in range(shards_per_rank):
            shard = torch.load(
                os.path.join(partition_dir, "edges", edge_type_str,
                             f"rank={start_shard + i}.pt"),
                weights_only=True,
            )
            n = shard.shape[1]
            eix[:, offset : offset + n] = shard
            offset += n
            del shard

        graph_store[
            (src_type, rel, dst_type),
            "coo",
            False,
            (num_nodes[src_type], num_nodes[dst_type]),
        ] = eix
        graph_store[
            (dst_type, "rev_" + rel, src_type),
            "coo",
            False,
            (num_nodes[dst_type], num_nodes[src_type]),
        ] = eix.flip(0)
        del eix

    print(f"  [rank {rank}] loading paper feature shard...", flush=True)
    N_paper = num_nodes["paper"]
    feature_dim = meta.get("paper_feature_size", 128)
    n_local_x = sum(
        _shard_size(start_shard + i, N_paper, num_partitions)
        for i in range(shards_per_rank)
    )
    x_paper = torch.empty(n_local_x, feature_dim, dtype=torch.float32)
    offset = 0
    for i in range(shards_per_rank):
        shard = torch.load(
            os.path.join(partition_dir, "paper_x", f"rank={start_shard + i}.pt"),
            weights_only=True,
        )
        n = shard.shape[0]
        x_paper[offset : offset + n] = shard
        offset += n
        del shard

    feature_store["paper", "x", None] = x_paper
    del x_paper

    return num_nodes, local_edge_counts


def load_scaled_dataset(dataset_dir):
    """Load the scaled MAG dataset from parquet files.

    Returns (ei, num_nodes, x_paper, y_paper) matching the shapes expected by
    the rest of the script.
    """
    import json
    import numpy as np
    import pandas as pd

    with open(os.path.join(dataset_dir, "metadata.json")) as f:
        meta = json.load(f)
    num_nodes = meta["num_nodes"]

    edge_types = [
        ("paper", "cites", "paper"),
        ("author", "writes", "paper"),
        ("author", "affiliated_with", "institution"),
        ("paper", "has_topic", "field_of_study"),
    ]
    edges_dir = os.path.join(dataset_dir, "edges")
    ei = {}
    for src_type, rel, dst_type in edge_types:
        fname = f"{src_type}__{rel}__{dst_type}.parquet"
        df = pd.read_parquet(os.path.join(edges_dir, fname))
        ei[(src_type, rel, dst_type)] = torch.from_numpy(
            np.stack([df["src"].values, df["dst"].values])
        ).to(torch.int64)

    feat_df = pd.read_parquet(
        os.path.join(dataset_dir, "node_features", "paper.parquet")
    )
    x_paper = torch.tensor(feat_df.values, dtype=torch.float32)

    label_df = pd.read_parquet(
        os.path.join(dataset_dir, "node_labels", "paper.parquet")
    )
    y_paper = torch.tensor(label_df["y"].values, dtype=torch.int64).reshape(-1, 1)

    return ei, num_nodes, x_paper, y_paper


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train_iter", type=int, default=4096)
    parser.add_argument("--eval_iter", type=int, default=1024)
    parser.add_argument("--learn_embeddings", action="store_true")
    parser.add_argument("--hidden_channels", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--neg_ratio", type=int, default=1)
    parser.add_argument("--location", type=str)
    parser.add_argument(
        "--partition_dir",
        type=str,
        required=True,
        help="Path to the per-rank shards produced by partition_mag.py",
    )
    parser.add_argument("--output_dir", type=str, default="embeddings")
    args = parser.parse_args()

    torch.distributed.init_process_group(backend="nccl")

    if "LOCAL_RANK" not in os.environ:
        warnings.warn("This script should be run with 'torchrun'.  Exiting.")
        exit()

    global_rank = torch.distributed.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(local_rank)
    world_size = torch.distributed.get_world_size()

    if global_rank == 0:
        from pylibcugraph.comms import (
            cugraph_comms_create_unique_id,
        )

        cugraph_id = [cugraph_comms_create_unique_id()]
    else:
        cugraph_id = [None]
    torch.distributed.broadcast_object_list(cugraph_id, src=0, device=device)
    cugraph_id = cugraph_id[0]
    init_pytorch_worker(global_rank, local_rank, world_size, cugraph_id)

    from rmm.allocators.torch import rmm_torch_allocator
    from cugraph_pyg.data import FeatureStore, GraphStore

    with torch.cuda.use_mem_pool(
        torch.cuda.MemPool(rmm_torch_allocator.allocator())
    ):

        if (args.location == "nvme"):
            feature_store = FeatureStore(location="nvme")
        else:
            feature_store = FeatureStore()

        graph_store = GraphStore()

        print(f"[rank {global_rank}] loading partitioned data...")
        num_nodes, local_edge_counts = load_partitioned_data(
            global_rank, args.partition_dir, feature_store, graph_store
        )
        torch.distributed.barrier()
    
        vtypes = sorted(graph_store._vertex_offsets.keys())
    
        print("creating random edge features...")
        for etype in graph_store.get_all_edge_attrs():
            n_local = local_edge_counts[etype.edge_type]
            feature_store[etype.edge_type, "x", None] = torch.rand(
                n_local, 1
            )
    
        print("training model...")
    
        model = Classifier(
            hidden_channels=args.hidden_channels,
            num_features={
                "paper": feature_store["paper", "x", None].shape[1],
                "author": 0,
                "institution": 0,
                "field_of_study": 0,
            },
            num_nodes=num_nodes,
            edge_attr_dim=1,
            metadata=(
                vtypes,
                [etype.edge_type for etype in graph_store.get_all_edge_attrs()],
            ),
            learn_embeddings=args.learn_embeddings,
        ).to(device)
    
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        if args.learn_embeddings:
            wm_optimizer = wgth.create_wholememory_optimizer(
                [
                    model.embeddings[node_type].wm_embedding
                    for node_type in sorted(num_nodes.keys())
                ],
                "adam",
                {},
            )
        else:
            wm_optimizer = None
    
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
    
        assigned_edges = graph_store[("paper", "cites", "paper"), "coo", None]
        mask = (torch.rand(assigned_edges.shape[1]) < 0.8).to(torch.bool).to(device)
        train_edges = assigned_edges[:, mask]
        test_edges = assigned_edges[:, ~mask]
    
        train_sz = torch.tensor([train_edges.shape[1]], device="cuda", dtype=torch.int64)
        test_sz = torch.tensor([test_edges.shape[1]], device="cuda", dtype=torch.int64)
        torch.distributed.all_reduce(train_sz, op=torch.distributed.ReduceOp.MIN)
        torch.distributed.all_reduce(test_sz, op=torch.distributed.ReduceOp.MIN)
        train_edges = train_edges[:, :train_sz]
        test_edges = test_edges[:, :test_sz]
    
        from cugraph_pyg.loader import LinkNeighborLoader
    
        train_loader = LinkNeighborLoader(
            data=(feature_store, graph_store),
            num_neighbors={
                etype.edge_type: [5] * 2 for etype in graph_store.get_all_edge_attrs()
            },
            edge_label_index=(("paper", "cites", "paper"), train_edges),
            neg_sampling=dict(mode="binary", amount=args.neg_ratio),
            batch_size=256,
            shuffle=True,
            drop_last=True,
            local_seeds_per_call=16384,
        )
    
        test_loader = LinkNeighborLoader(
            data=(feature_store, graph_store),
            num_neighbors={
                etype.edge_type: [5] * 2 for etype in graph_store.get_all_edge_attrs()
            },
            edge_label_index=(("paper", "cites", "paper"), test_edges),
            neg_sampling=dict(mode="binary", amount=1),
            batch_size=256,
            shuffle=True,
            drop_last=True,
            local_seeds_per_call=16384,
        )
    
        for epoch in range(1, args.epochs + 1):
            train(
                feature_store,
                train_loader,
                model,
                optimizer,
                wm_optimizer,
                lr=args.lr,
                train_iter=args.train_iter,
            )
            pred_true_pos, pred_false_pos, pred_true_neg, pred_false_neg = test(
                feature_store, test_loader, model, eval_iter=args.eval_iter
            )
    
            torch.distributed.all_reduce(pred_true_pos, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(pred_false_pos, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(pred_true_neg, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(pred_false_neg, op=torch.distributed.ReduceOp.SUM)
    
            total_examples = (
                pred_true_pos.item()
                + pred_false_pos.item()
                + pred_true_neg.item()
                + pred_false_neg.item()
            )
            pred_true_pos = int(pred_true_pos.item())
            pred_false_pos = int(pred_false_pos.item())
            pred_true_neg = int(pred_true_neg.item())
            pred_false_neg = int(pred_false_neg.item())
    
            if global_rank == 0:
                print(
                    f"epoch {epoch}, acc (link pred): {(pred_true_pos + pred_true_neg) / total_examples:.4f}"
                )
                print(
                    f"confusion (link pred):\nTP: {pred_true_pos}\tFN: {pred_false_neg}\nFP: {pred_false_pos}\tTN: {pred_true_neg}"
                )
    
        from pylibcugraph.comms import cugraph_comms_shutdown
    
        cugraph_comms_shutdown()
    
        torch.distributed.barrier()
        from pylibwholegraph.torch.initialize import finalize as wm_finalize
    
        wm_finalize()  # will also destroy the process group
