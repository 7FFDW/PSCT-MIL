from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def cox_ph_loss(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Exact Breslow negative partial log-likelihood with deterministic tie handling."""
    risk, time, event = risk.reshape(-1), time.reshape(-1), event.float().reshape(-1)
    if risk.numel() < 2 or event.sum() == 0:
        return risk.sum() * 0.0
    order = torch.argsort(time, descending=True, stable=True)
    t_sorted, r_sorted, e_sorted = time[order], risk[order], event[order]
    lce = torch.logcumsumexp(r_sorted, dim=0)
    _, inverse, counts = torch.unique_consecutive(t_sorted, return_inverse=True, return_counts=True)
    last_idx = torch.cumsum(counts, dim=0) - 1
    log_risk_set = lce[last_idx[inverse]]
    return -((r_sorted - log_risk_set) * e_sorted).sum() / e_sorted.sum().clamp_min(1.0)


def pairwise_rank_loss(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    risk, time, event = risk.reshape(-1), time.reshape(-1), event.float().reshape(-1)
    comparable = (event[:, None] > 0) & (
        (time[:, None] < time[None, :])
        | ((time[:, None] == time[None, :]) & (event[None, :] <= 0))
    )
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
    """Pathway-Conditioned Sparse Causal Transport MIL (PSCT-MIL).

    Faithfully implements the 4-stage framework:
      1. Signed KEGG-masked Pathway Context Encoding (Eq. 1-2)
      2. Compact Low-Rank Bounded Pathway-Conditioned Prototype Adaptation (PPA, Eq. 3-4)
         & Sparse Pathway Prior Generation (SPPG, Eq. 5)
      3. Proximal Dual Unbalanced Sparse Relaxed Transport Alignment with calibrated
         relative dustbin and anchor-preserving prototype states (SRTA, Eq. 6-13)
      4. Degree-Normalized Transport-Induced Adaptive Directed Prototype Graph with
         directed net-flow survival attention (TIADPG, Eq. 14-21)

    Supports both fast vectorized 3D batched forward (`forward_batched`) for training
    and exact single-bag forward (`forward`) with graph-mediated transport intervention
    for evaluation and spatial/graph interpretability.
    """

    def __init__(
        self,
        input_dim: int = 1536,
        pathway_dim: int = 186,
        pathway_mask: Optional[torch.Tensor] = None,
        hidden_dim: int = 128,
        pathway_hidden_dim: int = 128,
        num_prototypes: int = 16,
        adapter_rank: int = 32,
        ppa_scale: float = 0.50,
        use_dustbin: bool = True,
        dustbin_offset_init: float = -1.5,
        transport_temperature: float = 0.35,
        transport_iters: int = 6,
        marginal_step: float = 0.50,
        marginal_relax: float = 0.20,
        direction_temperature: float = 0.15,
        direction_init: float = 0.0,
        dropout: float = 0.40,
        gene_dropout: float = 0.30,
        patch_dropout: float = 0.40,
        morph_init: float = -0.5,
        # Component switches for exact Table 3 & Table 6 ablations
        use_ppa: bool = True,
        use_sppg: bool = True,
        use_srta: bool = True,
        use_tiadpg: bool = True,
        undirected_graph: bool = False,
        base_late_fusion: bool = False,
        unsigned_pathway_mean: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.pathway_hidden_dim = pathway_hidden_dim
        self.num_prototypes = num_prototypes
        self.adapter_rank = adapter_rank
        self.ppa_scale = ppa_scale
        self.use_dustbin = use_dustbin
        self.transport_temperature = transport_temperature
        self.transport_iters = transport_iters
        self.marginal_step = marginal_step
        self.marginal_relax = marginal_relax
        self.direction_temperature = direction_temperature
        self.use_ppa = use_ppa
        self.use_sppg = use_sppg
        self.use_srta = use_srta
        self.use_tiadpg = use_tiadpg
        self.undirected_graph = undirected_graph
        self.base_late_fusion = base_late_fusion
        self.unsigned_pathway_mean = unsigned_pathway_mean

        # 1. Pathway Context Encoding (signed KEGG-masked gene aggregation)
        self.use_masked_genes = (pathway_mask is not None) and (not unsigned_pathway_mean)
        if pathway_mask is not None:
            mask_t = torch.as_tensor(pathway_mask, dtype=torch.float32)
            p_dim, q_dim = mask_t.shape
            deg = mask_t.sum(dim=1).clamp_min(1.0)
            self.register_buffer("pathway_mask", mask_t)
            self.register_buffer("pathway_mean_w", mask_t / deg.unsqueeze(1))
            self.register_buffer("pathway_scale", 1.0 / torch.sqrt(deg))
            self.gene_drop = nn.Dropout(gene_dropout)
            if self.use_masked_genes:
                self.pathway_gene_weight = nn.Parameter(torch.randn(p_dim, q_dim) * 0.02)
                self.pathway_gene_bias = nn.Parameter(torch.zeros(p_dim))
            pw_in_dim = p_dim
        else:
            pw_in_dim = pathway_dim
        self.pathway_dim = pw_in_dim

        self.pathway_encoder = nn.Sequential(
            nn.LayerNorm(pw_in_dim),
            nn.Dropout(dropout),
            nn.Linear(pw_in_dim, pathway_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pathway_hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # 2. Patch Feature Encoding
        self.instance_encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Dropout(patch_dropout),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )

        # 3. PPA: Compact low-rank bounded residual adaptation LN(b_k + rho * tanh(Delta_ik))
        self.base_anchors = nn.Parameter(torch.empty(num_prototypes, hidden_dim))
        if num_prototypes <= hidden_dim:
            nn.init.orthogonal_(self.base_anchors)
        else:
            nn.init.xavier_uniform_(self.base_anchors)
        self.ppa_z = nn.Linear(hidden_dim, adapter_rank)
        self.ppa_b = nn.Linear(hidden_dim, adapter_rank)
        self.ppa_out = nn.Linear(adapter_rank, hidden_dim)
        nn.init.normal_(self.ppa_out.weight, std=0.02)
        nn.init.zeros_(self.ppa_out.bias)
        self.anchor_norm = nn.LayerNorm(hidden_dim)

        # 4. SPPG: Sparse prototype prior head
        self.pathway_mass = nn.Linear(hidden_dim, num_prototypes)
        nn.init.normal_(self.pathway_mass.weight, std=0.02)
        nn.init.zeros_(self.pathway_mass.bias)

        # 5. SRTA: Calibrated relative dustbin + anchor-preserving morphological fusion
        if use_dustbin:
            self.dustbin_offset = nn.Parameter(torch.tensor(float(dustbin_offset_init)))
        self.morph_mix_logit = nn.Parameter(torch.tensor(float(morph_init)))
        self.state_norm = nn.LayerNorm(hidden_dim)

        # 6. TIADPG: Expressive degree-normalized directed prototype graph + net-flow attention
        self.graph_direction_logit = nn.Parameter(torch.tensor(float(direction_init)))
        self.graph_msg = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.graph_res_scale = nn.Parameter(torch.tensor(0.25))
        self.flow_attn_weight = nn.Parameter(torch.tensor(0.10))
        self.graph_norm = nn.LayerNorm(hidden_dim)
        self.register_buffer("offdiag", 1.0 - torch.eye(num_prototypes))

        # 7. Survival Attention & Risk Head
        self.risk_attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        if base_late_fusion:
            self.late_fuse = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.LayerNorm(hidden_dim),
            )
        self.risk_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def encode_pathway(self, molecular: torch.Tensor) -> torch.Tensor:
        if molecular.dim() == 1:
            molecular = molecular.unsqueeze(0)
        if hasattr(self, "pathway_mask"):
            g = self.gene_drop(molecular.float())
            if self.use_masked_genes:
                wm = self.pathway_gene_weight * self.pathway_mask
                p = F.linear(g, wm) * self.pathway_scale.unsqueeze(0) + self.pathway_gene_bias.unsqueeze(0)
            else:
                p = F.linear(g, self.pathway_mean_w)
        else:
            p = molecular.float()
        return self.pathway_encoder(p)

    def _anchors_and_prior_batched(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = z.size(0)
        if not self.use_ppa:
            anchors = self.anchor_norm(self.base_anchors).unsqueeze(0).expand(bsz, -1, -1)
        else:
            hz = self.ppa_z(z).unsqueeze(1)
            hb = self.ppa_b(self.base_anchors).unsqueeze(0)
            shift = self.ppa_out(F.gelu(hb + hz + hb * hz))
            anchors = self.anchor_norm(self.base_anchors.unsqueeze(0) + self.ppa_scale * torch.tanh(shift))

        if not self.use_sppg:
            prior = torch.full(
                (bsz, self.num_prototypes), 1.0 / self.num_prototypes, dtype=z.dtype, device=z.device
            )
        else:
            prior = sparsemax(self.pathway_mass(z), dim=-1)
        return anchors, prior

    def _sparse_transport_batched(self, cost: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        bsz, n_inst, k_proto = cost.shape
        n_f = float(n_inst)
        if not self.use_srta:
            logits = -cost / max(self.transport_temperature, 1e-4) + torch.log(prior.clamp_min(1e-8)).unsqueeze(1)
            return F.softmax(logits, dim=-1) / n_f

        logits0 = -cost / max(self.transport_temperature, 1e-4) + torch.log(prior.clamp_min(1e-8)).unsqueeze(1)
        dual = torch.zeros_like(prior)
        plan = None
        active_prior = (prior > 1e-8).to(prior.dtype)
        for _ in range(self.transport_iters):
            adj_logits = logits0 + dual.unsqueeze(1)
            if self.use_dustbin:
                active_mask = active_prior.unsqueeze(1) > 0.5
                valid_max = adj_logits.masked_fill(~active_mask, -1e4).max(dim=-1, keepdim=True).values
                slide_ref = valid_max.mean(dim=1, keepdim=True)
                dust = (slide_ref + self.dustbin_offset).expand(bsz, n_inst, 1)
                row_assignment = sparsemax(torch.cat([adj_logits, dust], dim=-1), dim=-1)[..., :k_proto]
                total_matched = row_assignment.sum(dim=(1, 2), keepdim=True).clamp_min(1e-6)
                plan = row_assignment / total_matched
            else:
                row_assignment = sparsemax(adj_logits, dim=-1)
                plan = row_assignment / n_f
            column_mass = plan.sum(dim=1)
            dual = (1.0 - self.marginal_step * self.marginal_relax) * dual + self.marginal_step * (prior - column_mass)
            dual = torch.where(active_prior > 0.5, dual, dual.clamp_max(0.0))
        return plan

    @staticmethod
    def _coactivation(plan: torch.Tensor) -> torch.Tensor:
        profile = plan / plan.norm(dim=0, keepdim=True).clamp_min(1e-8)
        return profile.t() @ profile

    def _graph_from_coactivation(self, coactivation: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
        if not self.use_tiadpg:
            return coactivation.new_zeros((self.num_prototypes, self.num_prototypes))
        if self.undirected_graph:
            return coactivation * self.offdiag
        orientation = torch.tanh(
            (mass.unsqueeze(0) - mass.unsqueeze(1)) / max(self.direction_temperature, 1e-4)
        )
        direction_gate = torch.sigmoid(self.graph_direction_logit)
        direction = 1.0 + direction_gate * orientation
        return coactivation * direction * self.offdiag

    @staticmethod
    def dag_constraint(adj: torch.Tensor) -> torch.Tensor:
        k = adj.size(-1)
        adj_sq = (adj * adj).to(torch.float64)
        if adj.dim() == 2:
            value = torch.trace(torch.matrix_exp(adj_sq)) - float(k)
        else:
            value = torch.diagonal(torch.matrix_exp(adj_sq), dim1=-2, dim2=-1).sum(dim=-1) - float(k)
        return value.to(adj.dtype)

    def _risk_from_states_single(
        self,
        graph_states: torch.Tensor,
        mass: torch.Tensor,
        net_flow: torch.Tensor,
        z_single: Optional[torch.Tensor] = None,
    ):
        active = mass > 1e-8
        logits = self.risk_attention(graph_states).squeeze(-1) + torch.log(mass.clamp_min(1e-8))
        if self.use_tiadpg:
            logits = logits + self.flow_attn_weight * net_flow
        logits = logits.masked_fill(~active, -1e4)
        weights = F.softmax(logits, dim=0)
        representation = (weights.unsqueeze(-1) * graph_states).sum(dim=0)
        if self.base_late_fusion and z_single is not None:
            representation = self.late_fuse(torch.cat([representation, z_single], dim=-1))
        return self.risk_head(representation).view(1), weights, representation

    @torch.no_grad()
    def _transport_intervention(
        self,
        risk: torch.Tensor,
        coactivation: torch.Tensor,
        mass: torch.Tensor,
        anchors: torch.Tensor,
        states: torch.Tensor,
        z_single: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact column-k transport intervention do(T_{:, k} = 0)."""
        base_risk = risk.detach()
        m_w = torch.sigmoid(self.morph_mix_logit)
        anchor_only_states = self.state_norm((1.0 - m_w) * anchors)
        intervention_risks = []
        for k in range(self.num_prototypes):
            if mass[k] <= 1e-8:
                intervention_risks.append(base_risk)
                continue
            keep_mass = mass.clone()
            keep_mass[k] = 0.0
            mass_sum = keep_mass.sum()
            if mass_sum <= 1e-8:
                intervention_risks.append(base_risk)
                continue
            keep_mass = keep_mass / mass_sum
            coact_k = coactivation.clone()
            coact_k[k, :] = 0.0
            coact_k[:, k] = 0.0
            states_k = states.clone()
            states_k[k] = anchor_only_states[k]
            if self.use_tiadpg:
                adj_k = self._graph_from_coactivation(coact_k, keep_mass)
                in_deg_k = adj_k.sum(dim=0, keepdim=True) + 1.0
                adj_norm_k = adj_k / in_deg_k
                message_k = adj_norm_k.t() @ self.graph_msg(states_k)
                graph_states_k = self.graph_norm(states_k + self.graph_res_scale * message_k)
                net_flow_k = (adj_k.sum(dim=0) - adj_k.sum(dim=1)) / float(self.num_prototypes)
            else:
                graph_states_k = states_k
                net_flow_k = states_k.new_zeros((self.num_prototypes,))
            risk_without_k, _, _ = self._risk_from_states_single(
                graph_states_k, keep_mass, net_flow_k, z_single=z_single
            )
            intervention_risks.append(risk_without_k)
        intervention_risks_t = torch.cat(intervention_risks)
        causal_effect = base_risk - intervention_risks_t
        return intervention_risks_t, causal_effect

    def forward_batched(
        self,
        x: torch.Tensor,
        molecular: torch.Tensor,
        return_aux: bool = True,
    ):
        """Fast 3D batched forward for x: [B, N, D], molecular: [B, Q_or_P]."""
        bsz = x.size(0)
        h = self.instance_encoder(x.float())
        z = self.encode_pathway(molecular)
        anchors, prior = self._anchors_and_prior_batched(z)

        cost = 1.0 - torch.bmm(F.normalize(h, dim=-1), F.normalize(anchors, dim=-1).transpose(1, 2))
        plan = self._sparse_transport_batched(cost, prior)
        mass = plan.sum(dim=1)

        transported = torch.bmm(plan.transpose(1, 2), h) / mass.unsqueeze(-1).clamp_min(1e-8)
        active = (mass > 1e-8).float().unsqueeze(-1)
        m_w = torch.sigmoid(self.morph_mix_logit)
        states = self.state_norm((1.0 - m_w) * anchors + active * m_w * transported)

        if not self.use_tiadpg:
            adj = plan.new_zeros((bsz, self.num_prototypes, self.num_prototypes))
            graph_states = states
            net_flow = plan.new_zeros((bsz, self.num_prototypes))
        else:
            profile = plan / plan.norm(dim=1, keepdim=True).clamp_min(1e-8)
            coactivation = torch.bmm(profile.transpose(1, 2), profile)
            if self.undirected_graph:
                adj = coactivation * self.offdiag.unsqueeze(0)
            else:
                orientation = torch.tanh(
                    (mass.unsqueeze(1) - mass.unsqueeze(2)) / max(self.direction_temperature, 1e-4)
                )
                direction = 1.0 + torch.sigmoid(self.graph_direction_logit) * orientation
                adj = coactivation * direction * self.offdiag.unsqueeze(0)
            in_deg = adj.sum(dim=1, keepdim=True) + 1.0
            adj_norm = adj / in_deg
            message = torch.bmm(adj_norm.transpose(1, 2), self.graph_msg(states))
            graph_states = self.graph_norm(states + self.graph_res_scale * message)
            net_flow = (adj.sum(dim=1) - adj.sum(dim=2)) / float(self.num_prototypes)

        active_bool = mass > 1e-8
        logits = self.risk_attention(graph_states).squeeze(-1) + torch.log(mass.clamp_min(1e-8))
        if self.use_tiadpg:
            logits = logits + self.flow_attn_weight * net_flow
        logits = logits.masked_fill(~active_bool, -1e4)
        weights = F.softmax(logits, dim=-1)
        representation = (weights.unsqueeze(-1) * graph_states).sum(dim=1)
        if self.base_late_fusion:
            representation = self.late_fuse(torch.cat([representation, z], dim=-1))
        risk = self.risk_head(representation).squeeze(-1)

        if not return_aux:
            return risk

        norm_a = F.normalize(anchors, dim=-1)
        sim = torch.bmm(norm_a, norm_a.transpose(1, 2))
        diversity = ((sim * self.offdiag.unsqueeze(0)) ** 2).sum(dim=(1, 2)).mean() / self.offdiag.sum().clamp_min(1.0)
        mass_kl = torch.where(
            mass > 1e-12,
            mass * (torch.log(mass.clamp_min(1e-12)) - torch.log(prior.clamp_min(1e-8))),
            torch.zeros_like(mass),
        ).sum(dim=-1).mean()
        transport_cost = (plan * cost).sum(dim=(1, 2)).mean()
        mass_entropy = -(mass * torch.log(mass.clamp_min(1e-8))).sum(dim=-1).mean()
        dag_loss = (self.dag_constraint(adj) ** 2).mean()
        graph_sparse = adj.abs().mean()
        aux = {
            "transport_cost": transport_cost,
            "mass_kl": mass_kl,
            "mass_entropy": mass_entropy,
            "sparsity": (mass > 1e-8).float().mean(),
            "diversity_loss": diversity,
            "dag_loss": dag_loss,
            "graph_sparse_loss": graph_sparse,
            "graph_direction_gate": torch.sigmoid(self.graph_direction_logit),
            "prototype_mass": mass,
            "pathway_prior": prior,
        }
        return risk, aux

    def forward(
        self,
        x: torch.Tensor,
        pathway: torch.Tensor,
        return_aux: bool = True,
        compute_intervention: Optional[bool] = None,
    ):
        if x.dim() == 3:
            return self.forward_batched(x, pathway, return_aux=return_aux)
        if x.dim() != 2:
            raise ValueError("PSCT-MIL expects a single bag [N, D] or batched bags [B, N, D]")

        h = self.instance_encoder(x.float())
        z = self.encode_pathway(pathway)
        anchors_b, prior_b = self._anchors_and_prior_batched(z)
        anchors, prior = anchors_b[0], prior_b[0]

        cost = 1.0 - F.normalize(h, dim=-1) @ F.normalize(anchors, dim=-1).t()
        plan = self._sparse_transport_batched(cost.unsqueeze(0), prior.unsqueeze(0))[0]
        mass = plan.sum(dim=0)

        transported = plan.t() @ h / mass.unsqueeze(-1).clamp_min(1e-8)
        active = (mass > 1e-8).float().unsqueeze(-1)
        m_w = torch.sigmoid(self.morph_mix_logit)
        states = self.state_norm((1.0 - m_w) * anchors + active * m_w * transported)

        coactivation = self._coactivation(plan)
        if self.use_tiadpg:
            adj = self._graph_from_coactivation(coactivation, mass)
            in_deg = adj.sum(dim=0, keepdim=True) + 1.0
            adj_norm = adj / in_deg
            message = adj_norm.t() @ self.graph_msg(states)
            graph_states = self.graph_norm(states + self.graph_res_scale * message)
            net_flow = (adj.sum(dim=0) - adj.sum(dim=1)) / float(self.num_prototypes)
        else:
            adj = plan.new_zeros((self.num_prototypes, self.num_prototypes))
            graph_states = states
            net_flow = plan.new_zeros((self.num_prototypes,))

        risk, weights, representation = self._risk_from_states_single(
            graph_states, mass, net_flow, z_single=z[0]
        )

        if not return_aux:
            return risk

        if compute_intervention is None:
            compute_intervention = not self.training
        if compute_intervention:
            intervention_risks, causal_effect = self._transport_intervention(
                risk, coactivation, mass, anchors, states, z_single=z[0]
            )
        else:
            intervention_risks = risk.detach().expand(self.num_prototypes)
            causal_effect = torch.zeros(self.num_prototypes, device=risk.device, dtype=risk.dtype)

        normalized_anchor = F.normalize(anchors, dim=-1)
        similarity = normalized_anchor @ normalized_anchor.t()
        diversity = ((similarity * self.offdiag) ** 2).sum() / self.offdiag.sum().clamp_min(1.0)
        mass_kl = torch.where(
            mass > 1e-12,
            mass * (torch.log(mass.clamp_min(1e-12)) - torch.log(prior.clamp_min(1e-8))),
            torch.zeros_like(mass),
        ).sum()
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
    aux_list,
    lambda_rank: float = 0.5,
    lambda_transport: float = 0.05,
    lambda_mass: float = 0.05,
    lambda_entropy: float = 0.0,
    lambda_diversity: float = 0.01,
    lambda_dag: float = 1e-3,
    lambda_graph_sparse: float = 1e-4,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute full PSCT-MIL loss from either a list of per-bag aux dicts or one batched aux dict."""
    if isinstance(aux_list, dict):
        def avg(key):
            return aux_list[key]
    else:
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
    total = (
        losses["cox"]
        + lambda_rank * losses["rank"]
        + lambda_transport * losses["transport"]
        + lambda_mass * losses["mass"]
        + lambda_entropy * losses["entropy"]
        + lambda_diversity * losses["diversity"]
        + lambda_dag * losses["dag"]
        + lambda_graph_sparse * losses["graph_sparse"]
    )
    stats = {k: float(v.detach()) for k, v in losses.items()}
    stats["total"] = float(total.detach())
    stats["active_fraction"] = float(avg("sparsity").detach())
    return total, stats
