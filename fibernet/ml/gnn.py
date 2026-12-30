"""
Graph Neural Networks for FiberNet Structure-Property Prediction.

Implements GCN, GAT, GraphSAGE in pure PyTorch with optional PyG support.
Operates directly on StructureGraph objects.

Models
------
- GraphConvLayer: Basic graph convolution (GCN-style)
- GraphAttentionLayer: Graph attention (GAT-style)
- GraphSAGELayer: GraphSAGE aggregation
- FiberGNN: Configurable GNN for graph-level property prediction
- FiberGAT: Multi-head attention GNN

Features
--------
- Direct StructureGraph → GNN input (no manual conversion)
- Global pooling (mean, max, attention)
- Optional edge features
- Batch processing with sparse adjacency

Examples
--------
>>> from fibernet.ml.gnn import FiberGNN, graph_from_structure
>>> from fibernet import pattern_2d
>>> g = pattern_2d("honeycomb", box=(10,10), grid=(4,4))
>>> graph_data = graph_from_structure(g)
>>> model = FiberGNN(
...     node_dim=graph_data["node_features"].shape[1],
...     hidden=64, n_outputs=1, n_layers=3,
... )
>>> pred = model([graph_data])  # list for batch
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    HAS_TORCH = False
else:
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True


def _require_torch():
    if not HAS_TORCH:
        raise ImportError("PyTorch required: pip install torch")


# ======================================================================
# Graph Conversion
# ======================================================================

def graph_from_structure(
    g,
    node_features: Optional[List[str]] = None,
    edge_features: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Convert StructureGraph to GNN-ready dictionary.

    Parameters
    ----------
    g : StructureGraph
        Input structure graph.
    node_features : list of str, optional
        Node feature types: "position", "degree", "boundary", "coord_count".
        Default: all available.
    edge_features : list of str, optional
        Edge feature types: "length", "angle", "radius".
        Default: all available.

    Returns
    -------
    dict
        Legacy keys include two directed message columns per physical rod:
        edge_index (2, 2E), edge_features (2E, F_e), node_features
        (N, F_n), adjacency, n_nodes, n_edges. Never use edge_index as
        mechanical connectivity: it duplicates each physical member.
        physical_edge_index (2, E) is a strided view of forward members;
        physical_edge_ids and node_ids are exact, ordered identity tuples.
        Treat this shared topology as read-only. Legacy node features
        are planar ML features, not general physical coordinates. Use
        graph_batch for a full-dimensional authoritative geometry snapshot.
    """
    _require_torch()

    node_ids = sorted(g.nodes.keys())
    node_map = {nid: i for i, nid in enumerate(node_ids)}
    n_nodes = len(node_ids)

    # Node features
    nf = []
    for nid in node_ids:
        node = g.nodes[nid]
        feats = []
        feats.extend(node.position[:2].tolist())  # x, y
        feats.append(float(g.degree(nid)))

        # Boundary flag
        try:
            boundary_nodes = set(g.get_boundary_nodes())
            feats.append(1.0 if nid in boundary_nodes else 0.0)
        except Exception:
            feats.append(0.0)

        # Coordination number (connected edges)
        feats.append(float(g.degree(nid)))
        nf.append(feats)

    node_features_tensor = torch.tensor(nf, dtype=torch.float32)

    # Edge index and features
    src_list, dst_list = [], []
    ef_list = []
    physical_edge_ids = []
    for edge_id, edge in g.edges.items():
        src = node_map.get(edge.node_i)
        dst = node_map.get(edge.node_j)
        if src is not None and dst is not None:
            physical_edge_ids.append(edge_id)
            src_list.extend([src, dst])
            dst_list.extend([dst, src])

            # Edge features
            ef = []
            pos_a = g.nodes[edge.node_i].position[:2]
            pos_b = g.nodes[edge.node_j].position[:2]
            length = float(np.linalg.norm(pos_b - pos_a))
            ef.append(length)
            ef.append(float(getattr(edge, "radius", 0.1)))
            ef_list.append(ef)
            ef_list.append(ef)  # symmetric

    if src_list:
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_features_tensor = torch.tensor(ef_list, dtype=torch.float32)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_features_tensor = torch.zeros((0, 2), dtype=torch.float32)

    # Normalized adjacency (for GCN)
    adjacency = _build_normalized_adjacency(n_nodes, edge_index)

    return {
        "node_features": node_features_tensor,
        "edge_index": edge_index,
        "edge_features": edge_features_tensor,
        "adjacency": adjacency,
        "n_nodes": n_nodes,
        "n_edges": len(g.edges),
        "physical_edge_index": edge_index[:, ::2],
        "physical_edge_ids": tuple(physical_edge_ids),
        "node_ids": tuple(node_ids),
    }


def _build_normalized_adjacency(n_nodes: int, edge_index: torch.Tensor):
    """Build symmetric normalized adjacency D^{-1/2} A D^{-1/2} as sparse tensor."""
    if edge_index.shape[1] == 0:
        return torch.sparse_coo_tensor(
            torch.zeros((2, 0), dtype=torch.long),
            torch.zeros(0),
            (n_nodes, n_nodes),
        )

    row, col = edge_index[0], edge_index[1]

    # Add self-loops
    all_row = torch.cat([row, torch.arange(n_nodes)])
    all_col = torch.cat([col, torch.arange(n_nodes)])

    # Degree
    deg = torch.zeros(n_nodes)
    deg.scatter_add_(0, all_row, torch.ones(all_row.shape[0], dtype=torch.float32))
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0.0

    # Normalized weights
    values = deg_inv_sqrt[all_row] * deg_inv_sqrt[all_col]

    indices = torch.stack([all_row, all_col])
    return torch.sparse_coo_tensor(indices, values, (n_nodes, n_nodes))


# ======================================================================
# GNN Layers (pure PyTorch)
# ======================================================================

if HAS_TORCH:

    class GraphConvLayer(nn.Module):
        """Graph convolution layer (GCN-style).

        h' = σ(D^{-1/2} A D^{-1/2} h W)

        Parameters
        ----------
        in_dim : int
            Input feature dimension.
        out_dim : int
            Output feature dimension.
        bias : bool
            Whether to add bias.
        """

        def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(in_dim, out_dim))
            self.bias = nn.Parameter(torch.zeros(out_dim)) if bias else None
            nn.init.xavier_uniform_(self.weight)

        def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
            """
            Parameters
            ----------
            x : (N, in_dim) node features
            adj : (N, N) sparse normalized adjacency

            Returns
            -------
            (N, out_dim) updated features
            """
            support = x @ self.weight
            output = torch.sparse.mm(adj, support)
            if self.bias is not None:
                output = output + self.bias
            return output


    class GraphAttentionLayer(nn.Module):
        """Graph attention layer (GAT-style).

        Computes attention-weighted message passing.

        Parameters
        ----------
        in_dim : int
            Input feature dimension.
        out_dim : int
            Output feature dimension.
        n_heads : int
            Number of attention heads.
        dropout : float
            Dropout on attention weights.
        """

        def __init__(
            self,
            in_dim: int,
            out_dim: int,
            n_heads: int = 4,
            dropout: float = 0.1,
            concat: bool = True,
        ):
            super().__init__()
            self.n_heads = n_heads
            self.out_dim = out_dim
            self.concat = concat

            self.W = nn.Parameter(torch.empty(n_heads, in_dim, out_dim))
            self.a_src = nn.Parameter(torch.empty(n_heads, out_dim, 1))
            self.a_dst = nn.Parameter(torch.empty(n_heads, out_dim, 1))

            nn.init.xavier_uniform_(self.W)
            nn.init.xavier_uniform_(self.a_src)
            nn.init.xavier_uniform_(self.a_dst)

            self.leaky_relu = nn.LeakyReLU(0.2)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            """
            Parameters
            ----------
            x : (N, in_dim)
            edge_index : (2, E)

            Returns
            -------
            (N, out_dim * n_heads) if concat, else (N, out_dim)
            """
            N = x.shape[0]
            src, dst = edge_index[0], edge_index[1]

            # Project: (N, in_dim) → (n_heads, N, out_dim)
            h = torch.einsum("ni,hio->hno", x, self.W)

            # Attention scores
            attn_src = (h * self.a_src.squeeze(-1).unsqueeze(1)).sum(dim=-1)  # (H, N)
            attn_dst = (h * self.a_dst.squeeze(-1).unsqueeze(1)).sum(dim=-1)  # (H, N)

            # Edge attention: a_ij = leaky_relu(a_src_i + a_dst_j)
            edge_attn = self.leaky_relu(attn_src[:, src] + attn_dst[:, dst])  # (H, E)

            # Softmax per destination node
            attn_weights = self._sparse_softmax(edge_attn, dst, N)
            attn_weights = self.dropout(attn_weights)

            # Message passing
            msg = h[:, src, :]  # (H, E, out_dim)
            weighted_msg = msg * attn_weights.unsqueeze(-1)  # (H, E, out_dim)

            # Aggregate to destination
            out = h.new_zeros((self.n_heads, N, self.out_dim))
            out.scatter_add_(1, dst.unsqueeze(0).unsqueeze(-1).expand(self.n_heads, -1, self.out_dim),
                            weighted_msg)

            if self.concat:
                return out.permute(1, 0, 2).reshape(N, -1)
            else:
                return out.mean(dim=0)

        def _sparse_softmax(self, scores, index, n_nodes):
            """Sparse softmax: softmax grouped by destination node."""
            H, E = scores.shape

            # Max per node
            max_vals = scores.new_full((H, n_nodes), float("-inf"))
            max_vals.scatter_reduce_(1, index.unsqueeze(0).expand(H, -1), scores,
                                     reduce="amax", include_self=False)
            max_per_edge = max_vals.gather(1, index.unsqueeze(0).expand(H, -1))

            exp_scores = torch.exp(scores - max_per_edge)

            # Sum per node
            sum_exp = scores.new_zeros((H, n_nodes)).scatter_add_(
                1, index.unsqueeze(0).expand(H, -1), exp_scores,
            )
            sum_per_edge = sum_exp.gather(1, index.unsqueeze(0).expand(H, -1))

            return exp_scores / (sum_per_edge + 1e-12)


    class GraphSAGELayer(nn.Module):
        """GraphSAGE layer with mean aggregation.

        Parameters
        ----------
        in_dim : int
            Input dimension.
        out_dim : int
            Output dimension.
        aggregator : str
            "mean", "max", "sum"
        """

        def __init__(self, in_dim: int, out_dim: int, aggregator: str = "mean"):
            super().__init__()
            self.aggregator = aggregator
            self.self_weight = nn.Linear(in_dim, out_dim, bias=False)
            self.neigh_weight = nn.Linear(in_dim, out_dim, bias=False)
            self.bias = nn.Parameter(torch.zeros(out_dim))

        def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            N = x.shape[0]
            src, dst = edge_index[0], edge_index[1]

            # Aggregate neighbor features
            neigh_feat = x.new_zeros((N, x.shape[1]))
            if self.aggregator == "mean":
                neigh_feat.scatter_add_(0, dst.unsqueeze(-1).expand(-1, x.shape[1]), x[src])
                # Count neighbors
                count = x.new_zeros((N,)).scatter_add_(0, dst, x.new_ones((src.shape[0],)))
                count = count.clamp(min=1).unsqueeze(-1)
                neigh_feat = neigh_feat / count
            elif self.aggregator == "sum":
                neigh_feat.scatter_add_(0, dst.unsqueeze(-1).expand(-1, x.shape[1]), x[src])
            elif self.aggregator == "max":
                neigh_feat.fill_(float("-inf"))
                neigh_feat.scatter_reduce_(0, dst.unsqueeze(-1).expand(-1, x.shape[1]),
                                          x[src], reduce="amax", include_self=False)
                neigh_feat = torch.where(neigh_feat == float("-inf"), torch.zeros_like(neigh_feat), neigh_feat)

            out = self.self_weight(x) + self.neigh_weight(neigh_feat) + self.bias
            # L2 normalize
            out = F.normalize(out, p=2, dim=-1)
            return out


    # ======================================================================
    # GNN Models
    # ======================================================================

    class FiberGNN(nn.Module):
        """Configurable GNN for graph-level property prediction.

        Parameters
        ----------
        node_dim : int
            Input node feature dimension.
        hidden : int
            Hidden dimension.
        n_outputs : int
            Number of output predictions.
        n_layers : int
            Number of GNN layers.
        layer_type : str
            "gcn", "gat", "sage"
        pooling : str
            "mean", "max", "attention"
        dropout : float
            Dropout rate.

        Examples
        --------
        >>> model = FiberGNN(node_dim=5, hidden=64, n_outputs=3, n_layers=3)
        >>> graph_data = graph_from_structure(structure_graph)
        >>> pred = model([graph_data])
        """

        def __init__(
            self,
            node_dim: int,
            hidden: int = 64,
            n_outputs: int = 1,
            n_layers: int = 3,
            layer_type: str = "gcn",
            pooling: str = "mean",
            dropout: float = 0.1,
            n_heads: int = 4,
        ):
            _require_torch()
            super().__init__()

            self.layer_type = layer_type
            self.pooling = pooling
            self.n_layers = n_layers

            # Input projection
            self.input_proj = nn.Linear(node_dim, hidden)

            # GNN layers
            self.layers = nn.ModuleList()
            self.norms = nn.ModuleList()

            for i in range(n_layers):
                in_d = hidden
                if layer_type == "gcn":
                    self.layers.append(GraphConvLayer(in_d, hidden))
                elif layer_type == "gat":
                    out_d = hidden // n_heads if i < n_layers - 1 else hidden
                    self.layers.append(GraphAttentionLayer(
                        in_d, out_d, n_heads=n_heads,
                        concat=(i < n_layers - 1),
                    ))
                    hidden_actual = out_d * n_heads if i < n_layers - 1 else hidden
                elif layer_type == "sage":
                    self.layers.append(GraphSAGELayer(in_d, hidden))
                else:
                    raise ValueError(f"Unknown layer_type: {layer_type}")

                self.norms.append(nn.LayerNorm(hidden))

            # Attention pooling
            if pooling == "attention":
                self.attn_pool = nn.Sequential(
                    nn.Linear(hidden, hidden),
                    nn.Tanh(),
                    nn.Linear(hidden, 1),
                )

            # Output head
            self.head = nn.Sequential(
                nn.Linear(hidden, hidden // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden // 2, n_outputs),
            )

            self.dropout = nn.Dropout(dropout)

        def forward(self, graphs: List[Dict[str, Any]]) -> torch.Tensor:
            """Forward pass over a batch of graph data dicts.

            Parameters
            ----------
            graphs : list of dict
                Each from graph_from_structure().

            Returns
            -------
            (batch_size, n_outputs) predictions
            """
            graph_embeds = []
            for gd in graphs:
                x = gd["node_features"]
                adj = gd["adjacency"]
                edge_index = gd["edge_index"]

                x = F.relu(self.input_proj(x))
                x = self.dropout(x)

                for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
                    if self.layer_type == "gcn":
                        h = F.relu(layer(x, adj))
                    elif self.layer_type == "gat":
                        h = F.elu(layer(x, edge_index))
                    elif self.layer_type == "sage":
                        h = F.relu(layer(x, edge_index))
                    else:
                        h = layer(x, adj)

                    h = norm(h)
                    h = self.dropout(h)

                    # Residual
                    if h.shape == x.shape:
                        x = x + h
                    else:
                        x = h

                # Pool
                embed = self._pool(x)
                graph_embeds.append(embed)

            batch = torch.stack(graph_embeds)
            return self.head(batch)

        def _pool(self, x: torch.Tensor) -> torch.Tensor:
            """Global pooling over nodes."""
            if self.pooling == "mean":
                return x.mean(dim=0)
            elif self.pooling == "max":
                return x.max(dim=0)[0]
            elif self.pooling == "attention":
                attn = self.attn_pool(x)
                attn = F.softmax(attn, dim=0)
                return (x * attn).sum(dim=0)
            else:
                return x.mean(dim=0)


    def train_gnn(
        model: FiberGNN,
        graphs: List[Dict[str, Any]],
        labels: np.ndarray,
        *,
        epochs: int = 100,
        lr: float = 1e-3,
        batch_size: int = 32,
        val_split: float = 0.2,
        early_stopping: int = 15,
        verbose: bool = True,
        split=None,
        groups=None,
        restore_best: bool = False,
    ) -> Dict[str, Any]:
        """Train a GNN model on graph data.

        Parameters
        ----------
        model : FiberGNN
            GNN model.
        graphs : list of dict
            Graph data from graph_from_structure().
        labels : array-like
            Target values (n_samples,).
        epochs : int
            Max training epochs.
        lr : float
            Learning rate.
        batch_size : int
            Batch size (number of graphs per batch).
        val_split : float
            Validation fraction.
        early_stopping : int
            Patience for early stopping.
        verbose : bool
            Print progress.
        split : {None, "group"}, optional
            None preserves unmarked legacy row splitting. Schema-tagged inputs
            require explicit group mode, which preflights CPU scalar inputs.
        groups : list or tuple of str, optional
            Caller-supplied source labels required for group mode. Validation
            groups guide early stopping; they are not a final test set.
        restore_best : bool, optional
            Restore an independent copy of the model state at the first minimum
            finite, nonnegative validation MSE from this call. Default False
            preserves the existing final-epoch model and return shape. True adds
            model_selection metadata; no usable validation means no restoration.
            Optimizer, scheduler, RNG and training/evaluation mode are not restored.

        Returns
        -------
        dict
            Training history and legacy best_val_loss; group mode also includes
            training_data. With restore_best=True, model_selection describes the
            actual state selection/restoration. Legacy loss bookkeeping and early
            stopping are unchanged, including synthetic zero loss without validation.
        """
        from fibernet.ml.training import TrainingHistory

        if type(restore_best) is not bool:
            raise ValueError("restore_best must be a bool")

        tagged = any(isinstance(g, dict) and 'input_schema' in g for g in graphs)
        training_data = None
        if split == 'group':
            labels, train_idx, val_idx, training_data = _gnn_group_preflight(
                model, graphs, labels, groups, epochs, lr, batch_size,
                val_split, early_stopping)
        else:
            if split is not None or groups is not None or tagged:
                raise ValueError("Schema-tagged inputs require explicit split='group' and groups")
            n = len(graphs)
            labels = np.asarray(labels, dtype=np.float32)
            rng = np.random.RandomState(42)
            idx = rng.permutation(n)
            n_val = int(n * val_split)
            val_idx = idx[:n_val]
            train_idx = idx[n_val:]

        train_graphs = [graphs[i] for i in train_idx]
        train_labels = labels[train_idx]
        val_graphs = [graphs[i] for i in val_idx]
        val_labels = labels[val_idx]

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        history = TrainingHistory()
        patience_counter = 0
        best_val_loss = float("inf")
        best_state = None
        if restore_best:
            selection = {
                'schema': 'fibernet.gnn_model_selection.v1',
                'criterion': 'minimum_finite_nonnegative_validation_mse',
                'validation_role': 'validation', 'epoch_index_base': 0,
                'tie_break': 'first', 'best_epoch': None, 'best_val_loss': None,
                'restore_best_requested': True, 'best_state_restored': False,
                'eligible_validation_epochs': 0, 'invalid_validation_epochs': 0,
                'optimizer_state_restored': False, 'scheduler_state_restored': False,
            }

        for epoch in range(epochs):
            # Train
            model.train()
            train_loss = 0.0
            n_batches = 0
            for start in range(0, len(train_graphs), batch_size):
                end = min(start + batch_size, len(train_graphs))
                batch_graphs = train_graphs[start:end]
                batch_labels = torch.tensor(train_labels[start:end], dtype=torch.float32)

                optimizer.zero_grad()
                pred = model(batch_graphs).squeeze(-1)
                loss = F.mse_loss(pred, batch_labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item()
                n_batches += 1

            train_loss /= max(n_batches, 1)

            # Validate
            val_loss = 0.0
            if val_graphs:
                model.eval()
                with torch.no_grad():
                    pred = model(val_graphs).squeeze(-1)
                    val_loss = F.mse_loss(pred, torch.tensor(val_labels)).item()

            history.update(epoch, train_loss, val_loss,
                          lr=optimizer.param_groups[0]["lr"])

            # This opt-in selection is independent of legacy loss bookkeeping:
            # an absent validation set or an invalid MSE cannot select a state.
            if restore_best and val_graphs:
                if math.isfinite(val_loss) and val_loss >= 0:
                    selection['eligible_validation_epochs'] += 1
                    if (selection['best_val_loss'] is None
                            or val_loss < selection['best_val_loss']):
                        selection['best_val_loss'] = val_loss
                        selection['best_epoch'] = epoch
                        # Same snapshot mechanism as the existing train_model.
                        # Includes buffers, non-tensor extra state and metadata.
                        best_state = copy.deepcopy(model.state_dict())
                else:
                    selection['invalid_validation_epochs'] += 1

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1

            if early_stopping > 0 and patience_counter >= early_stopping:
                if verbose:
                    print(f"Early stopping at epoch {epoch}")
                break

            if verbose and (epoch % max(epochs // 10, 1) == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch:3d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if restore_best:
            epochs_run = len(history.train_losses)
            selection['epochs_run'] = epochs_run
            selection['model_state_epoch'] = epochs_run - 1 if epochs_run else None
            if best_state is not None:
                model.load_state_dict(best_state)
                selection['best_state_restored'] = True
                selection['model_state_epoch'] = selection['best_epoch']
                selection['no_restore_reason'] = None
            else:
                selection['no_restore_reason'] = (
                    'no_epochs' if not epochs_run else
                    'no_validation' if not val_graphs else
                    'no_finite_nonnegative_validation_loss'
                )

        result = {"history": history, "best_val_loss": best_val_loss}
        if restore_best:
            result['model_selection'] = selection
        if training_data is not None:
            training_data['training']['epochs_run'] = len(history.train_losses)
            if restore_best:
                training_data['training']['best_state_restored'] = selection['best_state_restored']
                training_data['model_selection'] = copy.deepcopy(selection)
            result['training_data'] = training_data
        return result


else:
    class FiberGNN:
        def __init__(self, *a, **kw):
            _require_torch()

    class GraphConvLayer:
        def __init__(self, *a, **kw):
            _require_torch()

    class GraphAttentionLayer:
        def __init__(self, *a, **kw):
            _require_torch()

    class GraphSAGELayer:
        def __init__(self, *a, **kw):
            _require_torch()

    def graph_from_structure(*a, **kw):
        _require_torch()
        return {}

    def train_gnn(*a, **kw):
        _require_torch()


def graphs_from_batch(batch, *, source_groups):
    """Adapt GraphBatch v1 to CPU FiberGNN dictionaries with explicit provenance.

    The new four-column schema is XYZ plus dimension, not the legacy five-column
    schema. GCN consumes node features and adjacency only. Message-aligned edge
    features/masks and physical identity are retained, not used by that model.
    ``snapshot`` references the original detached float64 view; all tensors copy.
    No splitting, fitted preprocessing, unit conversion or target inference occurs.
    """
    _require_torch()
    from collections.abc import Mapping
    from fibernet.ml.graph_data import GraphBatch

    if not isinstance(batch, GraphBatch) or batch.schema_version != 'fibernet.graph_batch.v1':
        raise ValueError('batch must be GraphBatch v1')

    def array(name, kind, shape=None):
        value = getattr(batch, name)
        if np.ma.isMaskedArray(value) or not isinstance(value, np.ndarray):
            raise ValueError(name + ' must be an unmasked NumPy array')
        if value.dtype.kind not in kind or (shape is not None and value.shape != shape):
            raise ValueError(name + ' has invalid dtype or shape')
        if not np.isfinite(value).all():
            raise ValueError(name + ' must be finite')
        if value.dtype.kind in 'iu' and value.size and int(value.max()) > np.iinfo(np.int64).max:
            raise ValueError(name + ' exceeds int64 range')
        return value

    def labels(value, count, name, unique=False):
        if not isinstance(value, (tuple, list)) or len(value) != count:
            raise ValueError(name + ' must have one string per graph')
        if any(type(x) is not str or not x.strip() for x in value):
            raise ValueError(name + ' must contain nonempty strings')
        if unique and len(set(value)) != count:
            raise ValueError(name + ' must be unique')

    if not isinstance(batch.graph_ids, tuple) or not batch.graph_ids:
        raise ValueError('batch must contain at least one graph')
    b = len(batch.graph_ids)
    labels(batch.graph_ids, b, 'graph_ids', unique=True)
    labels(source_groups, b, 'source_groups')
    for name in ('length_unit', 'coordinate_frame'):
        if type(getattr(batch, name)) is not str or not getattr(batch, name).strip():
            raise ValueError(name + ' must be explicit')
    dims = array('dimensions', 'iu', (b,))
    if not np.isin(dims, [2, 3]).all():
        raise ValueError('dimension must be 2 or 3')
    nids, eids = array('node_ids', 'iu'), array('edge_ids', 'iu')
    if nids.ndim != 1 or eids.ndim != 1 or np.any(nids < 0) or np.any(eids < 0):
        raise ValueError('IDs must be nonnegative one-dimensional integers')
    n, e = len(nids), len(eids)
    pos = array('positions', 'iuf', (n, 3))
    points = array('internal_points', 'iuf')
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('internal_points must have shape (M, 3)')

    def pointer(name, count, end):
        p = array(name, 'iu', (count + 1,))
        if p[0] != 0 or p[-1] != end or np.any(p[1:] < p[:-1]):
            raise ValueError(name + ' must be monotonic and span its rows')
        return p

    nptr, eptr = pointer('node_ptr', b, n), pointer('edge_ptr', b, e)
    iptr = pointer('internal_ptr', e, len(points))
    interior_available = array('internal_available', 'b', (e,))
    if np.any((~interior_available) & (iptr[1:] != iptr[:-1])):
        raise ValueError('unavailable internal geometry must have no points')
    physical = array('edge_index', 'iu', (2, e))
    messages = array('message_index', 'iu', (2, 2 * e))
    parents = array('message_parent_rows', 'iu', (2 * e,))
    parent_ids = array('message_parent_ids', 'iu', (2 * e,))
    orientation = array('message_orientation', 'i', (2 * e,))
    if (not np.array_equal(parents, np.repeat(np.arange(e), 2))
            or not np.array_equal(parent_ids, np.repeat(eids, 2))
            or not np.array_equal(orientation, np.tile([1, -1], e))
            or not np.array_equal(messages[:, ::2], physical)
            or not np.array_equal(messages[:, 1::2], physical[::-1])):
        raise ValueError('messages must preserve physical parent and direction')
    names = batch.edge_feature_names
    if (not isinstance(names, tuple) or any(type(x) is not str or x not in
            ('radius', 'chord_length', 'polyline_length') for x in names)
            or len(set(names)) != len(names)):
        raise ValueError('invalid edge feature names')
    ef = array('edge_features', 'iuf', (e, len(names)))
    masks = array('edge_feature_available', 'b', ef.shape)
    if np.any(ef[~masks] != 0):
        raise ValueError('unavailable edge features must use zero placeholders')
    for name, count in (('graph_metadata', b), ('node_metadata', n), ('edge_metadata', e)):
        records = getattr(batch, name)
        if not isinstance(records, tuple) or len(records) != count or any(
                not isinstance(record, Mapping) for record in records):
            raise ValueError(name + ' must align with snapshot rows')
    for i in range(b):
        lo, hi, elo, ehi = map(int, (nptr[i], nptr[i+1], eptr[i], eptr[i+1]))
        if lo == hi:
            raise ValueError('FiberGNN cannot pool a zero-node graph')
        if np.any(nids[lo+1:hi] <= nids[lo:hi-1]) or len(set(eids[elo:ehi])) != ehi-elo:
            raise ValueError('node IDs must be sorted unique and edge IDs graph-local unique')
        if np.any(physical[:, elo:ehi] < lo) or np.any(physical[:, elo:ehi] >= hi):
            raise ValueError('physical endpoints must stay within their graph')

    def float_tensor(value):
        with np.errstate(over='ignore', under='ignore'):
            converted = np.array(value, dtype=np.float32, copy=True)
        if not np.isfinite(converted).all() or np.any((value != 0) & (converted == 0)):
            raise ValueError('float32 range exceeded; explicitly rescale inputs before adapting')
        return torch.tensor(converted, dtype=torch.float32)

    # Check conversions before returning any graph; original float64 remains in snapshot.
    positions = float_tensor(pos)
    edge_values = float_tensor(ef)
    result = []
    for i in range(b):
        lo, hi, elo, ehi = map(int, (nptr[i], nptr[i+1], eptr[i], eptr[i+1]))
        mi = slice(2 * elo, 2 * ehi)
        edge_index = torch.tensor(messages[:, mi].astype(np.int64) - lo, dtype=torch.long)
        local_parents = torch.tensor(parents[mi].astype(np.int64) - elo, dtype=torch.long)
        result.append({
            'node_features': torch.cat((positions[lo:hi].clone(),
                torch.full((hi-lo, 1), float(dims[i]), dtype=torch.float32)), dim=1),
            'edge_index': edge_index,
            'edge_features': edge_values[elo:ehi][local_parents].clone(),
            'edge_feature_available': torch.tensor(masks[elo:ehi], dtype=torch.bool)[local_parents],
            'adjacency': _build_normalized_adjacency(hi-lo, edge_index),
            'n_nodes': hi-lo, 'n_edges': ehi-elo,
            'input_schema': 'fibernet.fibergnn.xyz_dimension.v1',
            'node_feature_names': ('x', 'y', 'z', 'dimension'),
            'edge_feature_names': names, 'graph_id': batch.graph_ids[i],
            'source_group': source_groups[i],
            'node_ids': torch.tensor(nids[lo:hi].astype(np.int64), dtype=torch.long),
            'physical_edge_ids': torch.tensor(eids[elo:ehi].astype(np.int64), dtype=torch.long),
            'physical_edge_index': torch.tensor(physical[:, elo:ehi].astype(np.int64)-lo, dtype=torch.long),
            'message_parent_rows': local_parents,
            'message_parent_ids': torch.tensor(parent_ids[mi].astype(np.int64), dtype=torch.long),
            'message_orientation': torch.tensor(orientation[mi], dtype=torch.int8),
            'dimension': int(dims[i]), 'length_unit': batch.length_unit,
            'coordinate_frame': batch.coordinate_frame,
            'snapshot': batch, 'snapshot_graph_row': i,
        })
    return result


def _gnn_model_description(model):
    """Existing CPU/scalar admission and recorded settings, not architecture proof."""
    if type(model) is not FiberGNN:
        raise ValueError('requires the supported FiberGNN class')
    if any(p.device.type != 'cpu' or p.dtype != torch.float32 or not torch.isfinite(p).all()
           for p in model.parameters()):
        raise ValueError('requires finite CPU float32 model parameters')
    width = model.input_proj.in_features
    hidden = model.input_proj.out_features
    if model.head[-1].out_features != 1:
        raise ValueError('requires scalar model output width=1')
    if (model.layer_type not in ('gcn', 'gat', 'sage') or model.pooling not in ('mean', 'max', 'attention')
            or len(model.layers) != model.n_layers or len(model.norms) != model.n_layers or model.n_layers < 1):
        raise ValueError('unsupported FiberGNN layer configuration')
    layer_configs = []
    expected = {'gcn': GraphConvLayer, 'gat': GraphAttentionLayer, 'sage': GraphSAGELayer}[model.layer_type]
    for i, (layer, norm) in enumerate(zip(model.layers, model.norms)):
        if type(layer) is not expected or tuple(norm.normalized_shape) != (hidden,):
            raise ValueError('unsupported FiberGNN layer configuration')
        conf = {'class': type(layer).__name__}
        if model.layer_type == 'gat':
            if layer.n_heads < 1 or (model.n_layers > 1 and hidden % layer.n_heads):
                raise ValueError('multi-layer GAT hidden width must be divisible by n_heads')
            actual_width = layer.out_dim * layer.n_heads if layer.concat else layer.out_dim
            if actual_width != hidden:
                raise ValueError('GAT layer output width must equal hidden width')
            conf.update(n_heads=int(layer.n_heads), attention_dropout=float(layer.dropout.p),
                        concat=bool(layer.concat), out_dim=int(layer.out_dim))
        elif model.layer_type == 'sage':
            if layer.aggregator not in ('mean', 'sum', 'max'):
                raise ValueError('unsupported SAGE aggregator')
            conf['aggregator'] = layer.aggregator
        layer_configs.append(conf)
    return {'class': 'FiberGNN', 'node_dim': int(width), 'hidden': int(hidden),
                  'n_outputs': 1, 'n_layers': int(model.n_layers), 'layer_type': model.layer_type,
                  'pooling': model.pooling, 'dropout': float(model.dropout.p),
                  'head_dropout': float(model.head[2].p), 'layers': layer_configs}


def _gnn_input_description(model, graphs, groups):
    """Shared declarations/tensor checks; no fitting, splitting or sklearn import."""
    n = len(graphs)
    width = model.input_proj.in_features
    schema = 'fibernet.fibergnn.xyz_dimension.v1'
    marked = ['input_schema' in g for g in graphs]
    tagged = any(marked)
    if tagged and (not all(marked) or any(g['input_schema'] != schema for g in graphs)):
        raise ValueError('group mode requires homogeneous supported input schemas')
    graph_ids = None
    names = None
    unit = frame = None
    if tagged:
        if width != 4:
            raise ValueError('XYZ+dimension schema requires node_dim=4')
        graph_ids = [g.get('graph_id') for g in graphs]
        if (any(type(x) is not str or not x.strip() for x in graph_ids)
                or len(set(graph_ids)) != n):
            raise ValueError('graph IDs must be nonempty and unique within this training collection')
        names = ['x', 'y', 'z', 'dimension']
        for g, group in zip(graphs, groups):
            if g.get('source_group') != group or g.get('node_feature_names') != tuple(names):
                raise ValueError('groups and feature names must match adapted inputs')
        unit, frame = graphs[0].get('length_unit'), graphs[0].get('coordinate_frame')
        for name, value in (('length_unit', unit), ('coordinate_frame', frame)):
            if type(value) is not str or not value.strip() or any(g.get(name) != value for g in graphs):
                raise ValueError(name + ' must be consistent and explicit')
    for g in graphs:
        x, ei, adj = g.get('node_features'), g.get('edge_index'), g.get('adjacency')
        if (not isinstance(x, torch.Tensor) or x.layout != torch.strided or x.device.type != 'cpu'
                or x.dtype != torch.float32 or x.ndim != 2 or x.shape[1] != width
                or x.shape[0] == 0 or not torch.isfinite(x).all()):
            raise ValueError('node_features must be finite nonempty CPU float32 tensors of model width')
        if (not isinstance(ei, torch.Tensor) or ei.layout != torch.strided or ei.device.type != 'cpu'
                or ei.dtype != torch.int64 or ei.ndim != 2 or ei.shape[0] != 2
                or torch.any(ei < 0) or torch.any(ei >= x.shape[0])):
            raise ValueError('edge_index must contain CPU int64 graph-local rows')
        if model.layer_type == 'gcn':
            if (not isinstance(adj, torch.Tensor) or adj.layout != torch.sparse_coo
                    or adj.device.type != 'cpu' or adj.dtype != torch.float32
                    or tuple(adj.shape) != (x.shape[0], x.shape[0])
                    or not torch.isfinite(adj._values()).all()
                    or torch.any(adj._indices() < 0) or torch.any(adj._indices() >= x.shape[0])):
                raise ValueError('GCN adjacency must be finite CPU float32 sparse COO with local indices')
        elif 'adjacency' not in g:
            raise ValueError('graph dictionary must include adjacency key')
    return {'input_schema': schema if tagged else 'caller-legacy',
            'feature_names': names, 'graph_ids': graph_ids,
            'length_unit': unit, 'coordinate_frame': frame}


def _gnn_group_preflight(model, graphs, labels, groups, epochs, lr, batch_size,
                         val_split, early_stopping):
    """Validate explicit CPU scalar group mode before creating an optimizer."""
    from numbers import Integral, Real
    if type(model) is not FiberGNN:
        raise ValueError('requires the supported FiberGNN class')
    for name, value, minimum in (('epochs', epochs, 1), ('batch_size', batch_size, 1),
                                 ('early_stopping', early_stopping, 0)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(name + ' must be a nonbool integer in the supported range')
    for name, value in (('lr', lr), ('val_split', val_split)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
            raise ValueError(name + ' must be a finite positive real')
    if val_split >= 1:
        raise ValueError('group val_split must be between zero and one')
    if not isinstance(graphs, (list, tuple)) or not graphs or any(type(g) is not dict for g in graphs):
        raise ValueError('group mode requires a nonempty list/tuple of graph dictionaries')
    n = len(graphs)
    if (not isinstance(groups, (list, tuple)) or len(groups) != n
            or any(type(g) is not str or not g.strip() for g in groups)
            or len(set(groups)) < 2):
        raise ValueError('groups must name every graph and include at least two source groups')
    model_description = _gnn_model_description(model)
    input_description = _gnn_input_description(model, graphs, groups)
    if np.ma.isMaskedArray(labels):
        raise ValueError('labels must not be a MaskedArray')
    raw = np.asarray(labels)
    if raw.shape != (n,) or raw.dtype.kind not in 'iuf' or not np.isfinite(raw).all():
        raise ValueError('labels must be finite scalar targets with shape (n_graphs,)')
    with np.errstate(over='ignore', under='ignore'):
        targets = np.array(raw, dtype=np.float32, copy=True)
    if not np.isfinite(targets).all() or np.any((raw != 0) & (targets == 0)):
        raise ValueError('labels must remain finite and nonzero values must not underflow in float32')
    try:
        from sklearn.model_selection import GroupShuffleSplit
    except ImportError as exc:
        raise ImportError('scikit-learn is required for train_gnn group splitting') from exc
    try:
        train, val = next(GroupShuffleSplit(n_splits=1, test_size=float(val_split), random_state=42)
                          .split(np.arange(n), groups=groups))
    except ValueError as exc:
        raise ValueError('group split cannot produce usable train and validation sets') from exc
    train_groups = sorted({groups[i] for i in train})
    val_groups = sorted({groups[i] for i in val})
    if len(train) == 0 or len(val) == 0 or set(train_groups) & set(val_groups):
        raise ValueError('group split requires nonempty disjoint train and validation groups')
    record = {
        'schema': 'fibernet.gnn_group_training.v1',
        **input_description,
        'split': {'method': 'group', 'random_state': 42, 'validation_role': 'validation',
                  'requested_group_fraction': float(val_split), 'groups': list(groups),
                  'train_indices': train.tolist(), 'validation_indices': val.tolist(),
                  'train_groups': train_groups, 'validation_groups': val_groups,
                  'train_count': len(train), 'validation_count': len(val)},
        'training': {'epochs_requested': int(epochs), 'batch_size': int(batch_size),
                     'lr': float(lr), 'early_stopping': int(early_stopping),
                     'optimizer': 'AdamW', 'weight_decay': 1e-4, 'gradient_clip': 1.0,
                     'best_state_restored': False},
        'model': model_description,
    }
    return targets, train, val, record



def _same_recorded_setting(declared, current):
    """Compare the existing JSON-native configuration without bool/int aliases."""
    if type(current) is dict:
        return (type(declared) is dict and set(declared) == set(current)
                and all(_same_recorded_setting(declared[k], v) for k, v in current.items()))
    if type(current) is list:
        return (type(declared) is list and len(declared) == len(current)
                and all(_same_recorded_setting(a, b) for a, b in zip(declared, current)))
    if type(current) is float:
        try:
            return (type(declared) in (int, float) and math.isfinite(declared)
                    and declared == current)
        except (OverflowError, TypeError, ValueError):
            return False
    return type(declared) is type(current) and declared == current


def predict_gnn(model, batch, *, source_groups, input_contract, target_name):
    """Predict from GraphBatch v1 against a caller-declared raw-input contract.

    Accept the compatibility fields of an existing ``training_data`` record, or
    a fresh declaration with input_schema, feature_names, length_unit,
    coordinate_frame and model. No training history is required. Only the raw
    ordered XYZ+dimension schema is supported; no fitted preprocessing, unit
    conversion or target transformation is inferred. The model's recorded
    configuration fields are compared, not its full architecture or provenance.

    Returns JSON-ready graph-aligned scalar predictions in model-output space.
    target_name is caller-declared; target unit/transform remain unknown. This
    does not authenticate historical training tensors, model/record pairing,
    independent source groups, or scientific validity. Only use a record whose
    declared raw-input meaning is appropriate for this model.

    Existing low-level forward remains unchanged. This helper uses CPU float32
    eval/no_grad with CPU autocast disabled, then restores every module's prior
    training flag even on failure. It does not guarantee purity of caller hooks.
    """
    _require_torch()
    required = {'input_schema', 'feature_names', 'length_unit', 'coordinate_frame', 'model'}
    bookkeeping = {'schema', 'graph_ids', 'split', 'training', 'model_selection'}
    if (type(input_contract) is not dict or not required <= set(input_contract)
            or set(input_contract) - required - bookkeeping):
        raise ValueError('input_contract requires known compatibility fields only')
    if ('schema' in input_contract
            and (type(input_contract['schema']) is not str
                 or input_contract['schema'] != 'fibernet.gnn_group_training.v1')):
        raise ValueError('unsupported input_contract record schema')
    if (type(input_contract['input_schema']) is not str
            or input_contract['input_schema'] != 'fibernet.fibergnn.xyz_dimension.v1'
            or not _same_recorded_setting(input_contract['feature_names'],
                                          ['x', 'y', 'z', 'dimension'])):
        raise ValueError('only the ordered raw XYZ+dimension input schema is supported')
    for name in ('length_unit', 'coordinate_frame'):
        value = input_contract[name]
        if type(value) is not str or not value.strip():
            raise ValueError(name + ' must be explicit in input_contract')
    if type(target_name) is not str or not target_name.strip():
        raise ValueError('target_name must be a nonempty caller-declared string')
    current_model = _gnn_model_description(model)
    if not _same_recorded_setting(input_contract['model'], current_model):
        raise ValueError('recorded model configuration fields do not match')
    graphs = graphs_from_batch(batch, source_groups=source_groups)
    actual = _gnn_input_description(model, graphs, source_groups)
    for name in ('input_schema', 'feature_names', 'length_unit', 'coordinate_frame'):
        if actual[name] != input_contract[name]:
            raise ValueError(name + ' differs from the declared input contract')
    # Copy only compatibility declarations, never caller training bookkeeping.
    checked = {name: copy.deepcopy(input_contract[name]) for name in sorted(required)}
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad(), torch.autocast(device_type='cpu', enabled=False):
            output = model(graphs)
        if (not isinstance(output, torch.Tensor) or output.layout != torch.strided
                or output.device.type != 'cpu' or output.dtype != torch.float32
                or tuple(output.shape) != (len(graphs), 1)
                or not torch.isfinite(output).all()):
            raise ValueError('prediction must be finite CPU float32 with shape (n_graphs, 1)')
        predictions = output.detach().reshape(-1).tolist()
    finally:
        for module, training in modes:
            module.training = training
    return {'predictions': predictions, 'graph_ids': list(batch.graph_ids),
            'source_groups': list(source_groups), 'target_name': target_name,
            'target_name_source': 'caller_declared', 'prediction_space': 'model_output',
            'target_unit': None, 'target_transform': None,
            'target_unit_status': 'unknown', 'target_transform_status': 'unknown',
            'validation': 'declared_input_contract_only', 'input_contract': checked}
