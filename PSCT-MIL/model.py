from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def cox_ph_loss(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    risk, time, event = risk.reshape(-1), time.reshape(-1), event.float().reshape(-1)
    if risk.numel() < 2 or event.sum() == 0:
        return risk.sum() * 0.0
    order = torch.argsort(time, descending=True)
    risk, event = risk[order], event[order]
    return -((risk - torch.logcumsumexp(risk, 0)) * event).sum() / event.sum().clamp_min(1.0)


def pairwise_rank_loss(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    comparable = (event[:, None] > 0) & (time[:, None] < time[None, :])
    if not comparable.any():
        return risk.sum() * 0.0
    difference = risk[:, None] - risk[None, :]
    return F.softplus(-difference[comparable]).mean()


def sparsemax(values: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Euclidean projection onto the simplex, yielding exact zeros."""
    shifted = values - values.max(dim=dim, keepdim=True).values
    sorted_values, _ = torch.sort(shifted, dim=dim, descending=True)
    cssv = sorted_values.cumsum(dim) - 1.0
    size = values.size(dim)
    shape = [1] * values.dim()
    shape[dim] = size
    ranks = torch.arange(1, size + 1, device=values.device, dtype=values.dtype).view(shape)
    support = sorted_values - cssv / ranks > 0
    support_size = support.sum(dim=dim, keepdim=True).clamp_min(1)
    tau = cssv.gather(dim, support_size.long() - 1) / support_size.to(values.dtype)
    return torch.clamp(shifted - tau, min=0.0)


class PSCTMILSurvival(nn.Module):
    """One sparse transport object drives representation, graph, selection, and explanation."""

    def __init__(
        self,
        input_dim: int = 1024,
        pathway_dim: int = 186,
        hidden_dim: int = 256,
        pathway_hidden_dim: int = 128,
        num_prototypes: int = 16,
        transport_temperature: float = 0.15,
        transport_iters: int = 6,
        marginal_step: float = 0.25,
        direction_temperature: float = 0.15,
        direction_init: float = -2.0,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_prototypes = num_prototypes
        self.transport_temperature = transport_temperature
        self.transport_iters = transport_iters
        self.marginal_step = marginal_step
        self.direction_temperature = direction_temperature
        # Learnable deformation strength; the undirected graph is a nested special case.
        self.graph_direction_logit = nn.Parameter(torch.tensor(float(direction_init)))

        self.instance_encoder = nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.LayerNorm(hidden_dim),
        )
        self.pathway_encoder = nn.Sequential(
            nn.LayerNorm(pathway_dim), nn.Linear(pathway_dim, pathway_hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(pathway_hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim),
        )

        self.base_anchors = nn.Parameter(torch.empty(num_prototypes, hidden_dim))
        nn.init.xavier_uniform_(self.base_anchors)
        self.anchor_shift = nn.Linear(hidden_dim, num_prototypes * hidden_dim)
        self.pathway_mass = nn.Linear(hidden_dim, num_prototypes)
        nn.init.zeros_(self.anchor_shift.weight)
        nn.init.zeros_(self.anchor_shift.bias)
        nn.init.zeros_(self.pathway_mass.weight)
        nn.init.zeros_(self.pathway_mass.bias)
        self.anchor_norm = nn.LayerNorm(hidden_dim)
        self.state_norm = nn.LayerNorm(hidden_dim)
        self.graph_norm = nn.LayerNorm(hidden_dim)
        self.register_buffer("offdiag", 1.0 - torch.eye(num_prototypes))

        self.risk_attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.Tanh(),
            nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1),
        )
        self.risk_head = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1),
        )

    def _anchors_and_prior(self, pathway: torch.Tensor):
        if pathway.dim() == 1:
            pathway = pathway.unsqueeze(0)
        z = self.pathway_encoder(pathway.float())[0]
        shift = self.anchor_shift(z).view(self.num_prototypes, self.hidden_dim)
        anchors = self.anchor_norm(self.base_anchors + 0.25 * torch.tanh(shift))
        prior = sparsemax(self.pathway_mass(z), dim=0)
        return z, anchors, prior

    def _sparse_transport(self, cost: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        """Sparse relaxed transport with pathway-marginal dual correction."""
        n = cost.size(0)
        base_logits = -cost / max(self.transport_temperature, 1e-4) + torch.log(prior.clamp_min(1e-8))
        dual = torch.zeros_like(prior)
        plan = None
        for _ in range(self.transport_iters):
            row_assignment = sparsemax(base_logits + dual.unsqueeze(0), dim=1)
            plan = row_assignment / float(n)
            column_mass = plan.sum(dim=0).clamp_min(1e-8)
            correction = torch.log(prior.clamp_min(1e-8)) - torch.log(column_mass)
            dual = dual + self.marginal_step * correction
        return plan

    def _transport_induced_graph(self, plan: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
        profile = plan / plan.norm(dim=0, keepdim=True).clamp_min(1e-8)
        coactivation = profile.t() @ profile
        # Scale-preserving antisymmetric deformation of the undirected graph.
        # Reciprocal multipliers sum to two, avoiding accidental edge attenuation.
        orientation = torch.tanh(
            (mass.unsqueeze(0) - mass.unsqueeze(1)) /
            max(self.direction_temperature, 1e-4)
        )
        direction_gate = torch.sigmoid(self.graph_direction_logit)
        direction = 1.0 + direction_gate * orientation
        return coactivation * direction * self.offdiag

    @staticmethod
    def dag_constraint(adj: torch.Tensor) -> torch.Tensor:
        k = adj.size(0)
        return torch.trace(torch.matrix_exp(adj * adj)) - k

    def _risk_from_states(self, states: torch.Tensor, mass: torch.Tensor):
        active = mass > 1e-8
        logits = self.risk_attention(states).squeeze(-1) + torch.log(mass.clamp_min(1e-8))
        logits = logits.masked_fill(~active, -1e4)
        weights = F.softmax(logits, dim=0)
        representation = (weights.unsqueeze(-1) * states).sum(dim=0)
        return self.risk_head(representation).view(1), weights, representation

    def forward(self, x: torch.Tensor, pathway: torch.Tensor, return_aux: bool = True):
        if x.dim() != 2:
            raise ValueError("PSCT-MIL expects a single bag [N,D]")
        h = self.instance_encoder(x.float())
        _, anchors, prior = self._anchors_and_prior(pathway)
        cost = 1.0 - F.normalize(h, dim=-1) @ F.normalize(anchors, dim=-1).t()
        plan = self._sparse_transport(cost, prior)
        mass = plan.sum(dim=0)

        transported = plan.t() @ h / mass.unsqueeze(-1).clamp_min(1e-8)
        active = (mass > 1e-8).float().unsqueeze(-1)
        states = self.state_norm(anchors + active * (transported - anchors))
        adj = self._transport_induced_graph(plan, mass)
        message = torch.einsum("jk,jh->kh", adj, states)
        graph_states = self.graph_norm(states + message)
        risk, weights, representation = self._risk_from_states(graph_states, mass)

        # Transport intervention: remove one prototype column and recompute risk.
        intervention_risks = []
        for k in range(self.num_prototypes):
            keep_mass = mass.clone()
            keep_mass[k] = 0.0
            if keep_mass.sum() <= 1e-8:
                intervention_risks.append(risk.detach())
            else:
                keep_mass = keep_mass / keep_mass.sum()
                risk_without_k, _, _ = self._risk_from_states(graph_states, keep_mass)
                intervention_risks.append(risk_without_k)
        intervention_risks = torch.cat(intervention_risks)
        causal_effect = risk - intervention_risks

        if not return_aux:
            return risk
        normalized_anchor = F.normalize(anchors, dim=-1)
        similarity = normalized_anchor @ normalized_anchor.t()
        diversity = ((similarity * self.offdiag) ** 2).sum() / self.offdiag.sum().clamp_min(1.0)
        mass_kl = (mass.clamp_min(1e-8) * (
            torch.log(mass.clamp_min(1e-8)) - torch.log(prior.clamp_min(1e-8))
        )).sum()
        aux: Dict[str, torch.Tensor] = {
            "transport_cost": (plan * cost).sum(),
            "mass_kl": mass_kl,
            "mass_entropy": -(mass * torch.log(mass.clamp_min(1e-8))).sum(),
            "sparsity": (plan > 0).float().mean(),
            "diversity_loss": diversity,
            "dag_loss": self.dag_constraint(adj) ** 2,
            "graph_sparse_loss": adj.abs().mean(),
            "transport_plan": plan,
            "prototype_mass": mass,
            "pathway_prior": prior,
            "adj": adj,
            "graph_direction_gate": torch.sigmoid(self.graph_direction_logit),
            "prototype_states": graph_states,
            "prototype_weight": weights,
            "patient_repr": representation,
            "causal_effect": causal_effect,
            "risk_without_prototype": intervention_risks,
        }
        return risk, aux


def psct_mil_loss(
    risk: torch.Tensor,
    time: torch.Tensor,
    event: torch.Tensor,
    aux_list: List[Dict[str, torch.Tensor]],
    lambda_rank: float = 0.5,
    lambda_transport: float = 0.05,
    lambda_mass: float = 0.05,
    lambda_entropy: float = 0.01,
    lambda_diversity: float = 0.01,
    lambda_dag: float = 1e-3,
    lambda_graph_sparse: float = 1e-4,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    def avg(key):
        return torch.stack([x[key] for x in aux_list]).mean()

    losses = {
        "cox": cox_ph_loss(risk, time, event),
        "rank": pairwise_rank_loss(risk, time, event),
        "transport": avg("transport_cost"),
        "mass": avg("mass_kl"),
        "entropy": avg("mass_entropy"),
        "diversity": avg("diversity_loss"),
        "dag": avg("dag_loss"),
        "graph_sparse": avg("graph_sparse_loss"),
    }
    total = (losses["cox"] + lambda_rank * losses["rank"]
             + lambda_transport * losses["transport"]
             + lambda_mass * losses["mass"]
             + lambda_entropy * losses["entropy"]
             + lambda_diversity * losses["diversity"]
             + lambda_dag * losses["dag"]
             + lambda_graph_sparse * losses["graph_sparse"])
    stats = {k: float(v.detach()) for k, v in losses.items()}
    stats["total"] = float(total.detach())
    stats["active_fraction"] = float(avg("sparsity").detach())
    return total, stats
