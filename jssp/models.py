"""GNN actor-critic for job-shop dispatching.

Encoders (dense batched implementation - graphs here have <= a few hundred
nodes, so dense ``adj @ h`` on CPU is faster than sparse message passing):

* ``gin`` - Graph Isomorphism Network (Xu et al., 2019), sum aggregation.
* ``gat`` - single-head graph attention (Velickovic et al., 2018), masked to edges.
* ``mlp`` - no message passing (ablation / "RL without a GNN encoder").

The policy scores each job's candidate operation from ``[h_op, h_graph]`` and
applies the action mask before the softmax, so infeasible actions get zero
probability. The critic reads the pooled graph embedding.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class GINLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.net = mlp(dim, dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # adj includes self loops; (1 + eps) re-weights the node's own message
        agg = adj @ h + self.eps * h
        return self.norm(h + self.net(agg))


class GATLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.lin = nn.Linear(dim, dim, bias=False)
        self.a_src = nn.Linear(dim, 1, bias=False)
        self.a_dst = nn.Linear(dim, 1, bias=False)
        self.out = mlp(dim, dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        z = self.lin(h)
        e = F.leaky_relu(self.a_dst(z) + self.a_src(z).transpose(1, 2), 0.2)
        e = e.masked_fill(adj <= 0, float("-inf"))
        att = torch.softmax(e, dim=-1)
        return self.norm(h + self.out(att @ z))


class MLPLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = mlp(dim, dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        return self.norm(h + self.net(h))


LAYERS = {"gin": GINLayer, "gat": GATLayer, "mlp": MLPLayer}


class ActorCritic(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, n_layers: int = 3,
                 encoder: str = "gin"):
        super().__init__()
        self.config = dict(in_dim=in_dim, hidden=hidden, n_layers=n_layers, encoder=encoder)
        self.embed = nn.Linear(in_dim, hidden)
        self.layers = nn.ModuleList(LAYERS[encoder](hidden) for _ in range(n_layers))
        self.actor = mlp(2 * hidden, hidden, 1)
        self.critic = mlp(hidden, hidden, 1)

    def encode(self, x: torch.Tensor, adj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h, adj)
        return h, h.mean(dim=1)

    def forward(self, x, adj, cand, mask) -> tuple[torch.Tensor, torch.Tensor]:
        """x (B,N,F), adj (B,N,N), cand (B,n) long, mask (B,n) bool -> logits (B,n), value (B,)."""
        h, g = self.encode(x, adj.float())
        h_cand = torch.gather(h, 1, cand.unsqueeze(-1).expand(-1, -1, h.size(-1)))
        g_rep = g.unsqueeze(1).expand_as(h_cand)
        logits = self.actor(torch.cat([h_cand, g_rep], dim=-1)).squeeze(-1)
        logits = logits.masked_fill(~mask, float("-inf"))
        return logits, self.critic(g).squeeze(-1)


def build_model(cfg: dict, in_dim: int) -> ActorCritic:
    return ActorCritic(in_dim, cfg.get("hidden", 64), cfg.get("n_layers", 3),
                       cfg.get("encoder", "gin"))


def save_model(model: ActorCritic, path) -> None:
    torch.save({"config": model.config, "state_dict": model.state_dict()}, path)


def load_model(path) -> ActorCritic:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = ActorCritic(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
