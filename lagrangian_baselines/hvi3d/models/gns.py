"""GNS baseline using native MeshGraphNet with bounded inference edge workspace."""

import os
from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelSpec:
    processor_width: int = 128
    encoder_width: int = 256
    decoder_width: int = 256
    processor_steps: int = 10

    @classmethod
    def from_config(cls, config):
        return cls(**{name: getattr(config, name) for name in cls.__dataclass_fields__})


def build_model(spec=ModelSpec(), checkpoint_segments=0):
    previous = os.environ.get("PHYSICSNEMO_FORCE_TE")
    os.environ["PHYSICSNEMO_FORCE_TE"] = "false"
    try:
        # Some transitive imports construct scalar constants. Import on CPU even
        # when callers request meta parameters for allocation-free sizing.
        with torch.device("cpu"):
            from physicsnemo.models.meshgraphnet import MeshGraphNet

        return MeshGraphNet(
            input_dim_nodes=18,
            input_dim_edges=4,
            output_dim=16,
            processor_size=spec.processor_steps,
            num_layers_node_processor=2,
            num_layers_edge_processor=2,
            hidden_dim_processor=spec.processor_width,
            hidden_dim_node_encoder=spec.encoder_width,
            num_layers_node_encoder=2,
            hidden_dim_edge_encoder=spec.encoder_width,
            num_layers_edge_encoder=2,
            hidden_dim_node_decoder=spec.decoder_width,
            num_layers_node_decoder=2,
            mlp_activation_fn="relu",
            aggregation="sum",
            do_concat_trick=True,
            num_processor_checkpoint_segments=checkpoint_segments,
            checkpoint_offloading=False,
            recompute_activation=False,
            norm_type="LayerNorm",
        )
    finally:
        if previous is None:
            os.environ.pop("PHYSICSNEMO_FORCE_TE", None)
        else:
            os.environ["PHYSICSNEMO_FORCE_TE"] = previous


def predict_full_graph(model, nodes, edges, graph, edge_batch_size):
    """Bound edge workspace while keeping native layers and full aggregation.

    MeshGraphNet has no edge-batch API. Calling MeshEdgeBlock per batch repeats
    both full-node projections; cache them once per layer instead. All learned
    modules and the edge-node sum come from the native model.
    """
    if model.training or torch.is_grad_enabled():
        raise RuntimeError("Batched edge workspace is inference-only")
    from physicsnemo.nn.module.gnn_layers.mesh_edge_block import MeshEdgeBlock
    from physicsnemo.nn.module.gnn_layers.utils import sum_edge_node_feat

    encoded = None
    for start in range(0, len(edges), edge_batch_size):
        part = model.edge_encoder(edges[start : start + edge_batch_size])
        if encoded is None:
            encoded = part.new_empty((len(edges), part.shape[-1]))
        encoded[start : start + len(part)] = part
    if encoded is None:
        encoded = model.edge_encoder(edges)
    nodes = model.node_encoder(nodes)
    for layer in model.processor.processor_layers:
        if not isinstance(layer, MeshEdgeBlock):
            encoded, nodes = layer(encoded, nodes, graph)
            continue
        mlp = layer.edge_mlp
        src = F.linear(nodes, mlp.lin_src, None)
        dst = F.linear(nodes, mlp.lin_dst, mlp.bias)
        for start in range(0, len(encoded), edge_batch_size):
            stop = start + edge_batch_size
            old = encoded[start:stop]
            index = graph.edge_index[:, start:stop].long()
            projected = F.linear(old, mlp.lin_efeat, None)
            summed = sum_edge_node_feat(projected, src, dst, *index)
            update = mlp.model(summed)
            # Each edge reads only its own previous feature and frozen nodes.
            # In-place storage is safe because autograd is explicitly forbidden.
            old.add_(update)
        del src, dst
    return model.node_decoder(nodes)
