# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings
from typing import Union, Tuple, Callable, Optional

import cugraph_pyg
from cugraph_pyg.utils.imports import import_optional

from .utils import generate_seed

torch_geometric = import_optional("torch_geometric")
torch = import_optional("torch")


class NodeLoader:
    """
    Duck-typed version of torch_geometric.loader.NodeLoader.
    Loads samples from batches of input nodes using a
    `~cugraph_pyg.sampler.BaseSampler.sample_from_nodes`
    function.
    """

    def __init__(
        self,
        data: Union[
            "torch_geometric.data.Data",
            "torch_geometric.data.HeteroData",
            Tuple[
                "torch_geometric.data.FeatureStore", "torch_geometric.data.GraphStore"
            ],
        ],
        node_sampler: "cugraph_pyg.sampler.BaseSampler",
        input_nodes: "torch_geometric.typing.InputNodes" = None,
        input_time: "torch_geometric.typing.OptTensor" = None,
        transform: Optional[Callable] = None,
        transform_sampler_output: Optional[Callable] = None,
        filter_per_worker: Optional[bool] = None,
        custom_cls: Optional["torch_geometric.data.HeteroData"] = None,
        input_id: "torch_geometric.typing.OptTensor" = None,
        batch_size: int = 1,
        shuffle: bool = False,
        drop_last: bool = False,
        input_start_time: "torch_geometric.typing.OptTensor" = None,
        input_end_time: "torch_geometric.typing.OptTensor" = None,
        **kwargs,
    ):
        """
        Parameters
        ----------
            data: Data, HeteroData, or Tuple[FeatureStore, GraphStore]
                See torch_geometric.loader.NodeLoader.
            node_sampler: BaseSampler
                See torch_geometric.loader.NodeLoader.
            input_nodes: InputNodes
                See torch_geometric.loader.NodeLoader.
            input_time: OptTensor
                See torch_geometric.loader.NodeLoader.
            input_start_time: OptTensor
                Lower time-window bounds for the input nodes.
            input_end_time: OptTensor
                Upper time-window bounds for the input nodes.
            transform: Callable (optional, default=None)
                This argument currently has no effect.
            transform_sampler_output: Callable (optional, default=None)
                This argument currently has no effect.
            filter_per_worker: bool (optional, default=False)
                This argument currently has no effect.
            custom_cls: HeteroData
                This argument currently has no effect.  This loader will
                always return a Data or HeteroData object.
            input_id: OptTensor
                See torch_geometric.loader.NodeLoader.

        """
        if not isinstance(data, (list, tuple)) or not isinstance(
            data[1],
            (cugraph_pyg.data.graph_store.GraphStore,),
        ):
            # Will eventually automatically convert these objects to cuGraph objects.
            raise NotImplementedError("Currently can't accept non-cugraph graphs")

        if not isinstance(node_sampler, cugraph_pyg.sampler.BaseSampler):
            raise NotImplementedError("Must provide a cuGraph sampler")

        if filter_per_worker:
            warnings.warn("filter_per_worker is currently ignored")

        if custom_cls is not None:
            warnings.warn("custom_cls is currently ignored")

        if transform is not None:
            warnings.warn("transform is currently ignored.")

        if transform_sampler_output is not None:
            warnings.warn("transform_sampler_output is currently ignored.")

        self.__has_explicit_input_nodes = not (
            input_nodes is None or isinstance(input_nodes, str)
        )
        if (
            isinstance(input_nodes, (list, tuple))
            and len(input_nodes) == 2
            and isinstance(input_nodes[0], str)
        ):
            self.__has_explicit_input_nodes = input_nodes[1] is not None

        (
            input_type,
            input_nodes,
            input_id,
        ) = torch_geometric.loader.utils.get_input_nodes(
            data,
            input_nodes,
            input_id,
        )
        input_nodes = input_nodes.detach().clone()

        if input_time is not None and (
            input_start_time is not None or input_end_time is not None
        ):
            raise ValueError(
                "input_time cannot be combined with input_start_time or input_end_time"
            )
        if (input_start_time is None) != (input_end_time is None):
            raise ValueError(
                "input_start_time and input_end_time must be provided together"
            )
        if input_start_time is not None:
            if len(input_start_time) != len(input_nodes) or len(input_end_time) != len(
                input_nodes
            ):
                raise ValueError(
                    "input_start_time and input_end_time must match input_nodes"
                )

        if input_nodes.numel() < batch_size and drop_last:
            raise ValueError(
                "The number of input nodes is less than the batch size"
                " and drop_last is True. This will result in all batches"
                " being dropped. Either set drop_last to False or increase"
                " the number of nodes in input_nodes."
            )

        if input_type is not None:
            input_nodes += data[1]._vertex_offsets[input_type]

        self.__input_data = torch_geometric.sampler.NodeSamplerInput(
            input_id=torch.arange(len(input_nodes), dtype=torch.int64, device="cuda")
            if input_id is None
            else input_id,
            node=input_nodes,
            time=input_time,
            input_type=input_type,
        )
        self.__input_start_time = input_start_time
        self.__input_end_time = input_end_time

        self.__data = data

        self.__node_sampler = node_sampler

        self.__batch_size = batch_size
        self.__shuffle = shuffle
        self.__drop_last = drop_last

    def __iter__(self):
        return self._iter_batches(load_features=True)

    def iter_without_features(self):
        """Iterate over sampled batches without fetching node or edge features.

        Return the same kind of PyG batch as regular iteration: ``Data`` for
        homogeneous graphs or ``HeteroData`` for heterogeneous graphs. Batches
        include local edge indices, global node and edge IDs, and sampler
        metadata. Use ``n_id`` to fetch features in the batch's node order.

        Each call starts a fresh sampler iteration. In distributed runs all
        ranks must create and advance their iterators in the same order.
        """
        return self._iter_batches(load_features=False)

    def _iter_batches(self, load_features):
        if self.__shuffle:
            perm = torch.randperm(self.__input_data.node.numel())
        else:
            perm = torch.arange(self.__input_data.node.numel())

        if self.__drop_last:
            d = perm.numel() % self.__batch_size
            if d > 0:
                perm = perm[:-d]

        input_data = torch_geometric.sampler.NodeSamplerInput(
            input_id=self.__input_data.input_id[perm],
            node=self.__input_data.node[perm],
            time=None
            if self.__input_data.time is None
            else self.__input_data.time[perm],
            input_type=self.__input_data.input_type,
        )

        return cugraph_pyg.sampler.SampleIterator(
            self.__data,
            self.__node_sampler.sample_from_nodes(
                input_data,
                input_start_time=None
                if self.__input_start_time is None
                else self.__input_start_time[perm],
                input_end_time=None
                if self.__input_end_time is None
                else self.__input_end_time[perm],
                random_state=generate_seed(),
            ),
            load_features=load_features,
        )

    def __len__(self):
        if not self.__has_explicit_input_nodes:
            raise ValueError(
                "len(loader) is only supported when the loader was constructed "
                "with an explicit number of seeds via input_nodes for now."
            )

        num_seeds = self.__input_data.node.numel()
        if self.__drop_last:
            return num_seeds // self.__batch_size
        return (num_seeds + self.__batch_size - 1) // self.__batch_size
