"""UnfoldCRF: Structured Mask Refinement with Image-Conditioned Latent Regions.

Mask refinement as unrolled damped mean-field inference in a conditional random
field over pixel labels and latent region labels. Equation numbers refer to the
paper. All inference runs on the stride-4 grid G.
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

# The 8 neighbors of a 3x3 window in row-major order (center excluded), and for
# each of them the index of the opposite neighbor.
_POS = [0, 1, 2, 3, 5, 6, 7, 8]
_REV = [7, 6, 5, 4, 3, 2, 1, 0]


# ---------------------------------------------------------------- encoders
def conv_gn(cin, cout, k=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride, k // 2, bias=False),
        nn.GroupNorm(8, cout),
        nn.GELU(),
    )


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(
            conv_gn(ch, ch),
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False),
            nn.GroupNorm(8, ch),
        )

    def forward(self, x):
        return F.gelu(x + self.body(x))


class EncoderS(nn.Module):
    """Lightweight convolutional encoder of UnfoldCRF-S.

    Reads [I; P_init] and returns the stride-4 feature map h with C channels.
    """

    def __init__(self, in_ch, C=96, widths=(32, 64, 128, 192)):
        super().__init__()
        w1, w2, w3, w4 = widths
        self.stage1 = conv_gn(in_ch, w1, stride=2)                                           # stride 2
        self.stage2 = nn.Sequential(conv_gn(w1, w2, stride=2), ResBlock(w2), ResBlock(w2))   # stride 4
        self.stage3 = nn.Sequential(conv_gn(w2, w3, stride=2), ResBlock(w3), ResBlock(w3))   # stride 8
        self.stage4 = nn.Sequential(conv_gn(w3, w4, stride=2), ResBlock(w4), ResBlock(w4))   # stride 16
        self.lat2, self.lat3, self.lat4 = nn.Conv2d(w2, C, 1), nn.Conv2d(w3, C, 1), nn.Conv2d(w4, C, 1)
        self.out = conv_gn(C, C)

    def forward(self, image, p_init):
        f2 = self.stage2(self.stage1(torch.cat([image, p_init], 1)))
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        p = self.lat4(f4)
        p = self.lat3(f3) + F.interpolate(p, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        p = self.lat2(f2) + F.interpolate(p, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return self.out(p)


class EncoderL(nn.Module):
    """Encoder of UnfoldCRF-L.

    Multi-level features of a frozen DINOv2-B/14 are fused with a local
    high-resolution branch on [I; P_init] into the stride-4 feature map h.
    Only the non-backbone layers are trained.
    """

    def __init__(self, in_ch, C=96, dino_repo="facebookresearch/dinov2", dino_weights=None,
                 layers=(2, 5, 8, 11)):
        super().__init__()
        source = "local" if os.path.isdir(dino_repo) else "github"
        self.backbone = torch.hub.load(dino_repo, "dinov2_vitb14", source=source,
                                       pretrained=dino_weights is None)
        if dino_weights is not None:
            self.backbone.load_state_dict(torch.load(dino_weights, map_location="cpu"))
        self.backbone.requires_grad_(False).eval()
        self.layers = list(layers)
        D = self.backbone.embed_dim
        self.reduce = nn.ModuleList([nn.Conv2d(D, 160, 1) for _ in self.layers])
        self.global_fuse = nn.Sequential(conv_gn(160 * len(self.layers), 256), ResBlock(256))
        self.local = nn.Sequential(conv_gn(in_ch, 48, stride=2), conv_gn(48, 96, stride=2),
                                   ResBlock(96), ResBlock(96))
        self.fuse = nn.Sequential(conv_gn(256 + 96, 192), ResBlock(192), ResBlock(192), conv_gn(192, C))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()                      # the backbone stays frozen
        return self

    def forward(self, image, p_init):
        H, W = image.shape[-2:]
        size14 = (H // 14 * 14, W // 14 * 14)
        with torch.no_grad():
            x = image if size14 == (H, W) else F.interpolate(image, size=size14, mode="bilinear",
                                                               align_corners=False)
            feats = self.backbone.get_intermediate_layers(x, n=self.layers, reshape=True, norm=True)
        g = self.global_fuse(torch.cat([r(f) for r, f in zip(self.reduce, feats)], 1))
        loc = self.local(torch.cat([image, p_init], 1))
        g = F.interpolate(g, size=loc.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([loc, g], 1))


# --------------------------------------------------- region-cell bookkeeping
def to_cells(x, c):
    """[B, C, Gh*c, Gw*c] -> [B, Gh*Gw, c*c, C]: the sites of each c x c grid cell."""
    B, C, H, W = x.shape
    x = x.view(B, C, H // c, c, W // c, c).permute(0, 2, 4, 3, 5, 1)
    return x.reshape(B, (H // c) * (W // c), c * c, C)


def from_cells(x, c, Gh, Gw):
    """Inverse of to_cells: [B, Gh*Gw, c*c, C] -> [B, C, Gh*c, Gw*c]."""
    B, _, _, C = x.shape
    x = x.view(B, Gh, Gw, c, c, C).permute(0, 5, 1, 3, 2, 4)
    return x.reshape(B, C, Gh * c, Gw * c)


def inv_softplus(x):
    return x + math.log(-math.expm1(-x))


# ------------------------------------------------------------------ model
class UnfoldCRF(nn.Module):
    """Image-conditioned latent-region CRF, unrolled for T damped mean-field stages.

    Args:
        num_classes:  L (2 for binary masks).
        variant:      "S" (convolutional encoder) or "L" (frozen DINOv2-B/14).
        stages:       T.
        feat_dim:     C, width of the stride-4 features h and of the incidence embeddings.
        region_sizes: region-center spacing of each level, in grid sites.
        dilations:    dilations of the 3x3 pairwise windows, so |Omega| = 8 * len(dilations).
        m_min:        regions with mass below m_min are inactive.
        eps0:         clipping of the initial distribution in Eq. (2).
    """

    def __init__(self, num_classes=2, variant="S", stages=5, feat_dim=96, region_sizes=None,
                 dilations=(1, 2, 4), m_min=1.0, eps0=1e-4,
                 dino_repo="facebookresearch/dinov2", dino_weights=None):
        super().__init__()
        assert variant in ("S", "L")
        L, C = num_classes, feat_dim
        if region_sizes is None:
            region_sizes = (4, 8, 16) if variant == "S" else (5, 10, 20)
        self.num_classes, self.stages = L, stages
        self.region_sizes, self.dilations = tuple(region_sizes), tuple(dilations)
        self.m_min, self.eps0 = m_min, eps0

        if variant == "S":
            self.encoder = EncoderS(3 + L, C)
        else:
            self.encoder = EncoderL(3 + L, C, dino_repo, dino_weights)

        # Heads on h: unary residual (Eq. 2), pairwise weights (Eq. 3), incidence embeddings (Eq. 5).
        # The unary and pairwise heads start at zero, so refinement starts from the upstream mask.
        self.unary_head = nn.Conv2d(C, L, 1)
        self.pair_head = nn.Conv2d(C, 8 * len(self.dilations), 1)
        self.embed_body = conv_gn(C, C)
        self.embed_heads = nn.ModuleList([nn.Conv2d(C, C, 1) for _ in self.region_sizes])
        for head in (self.unary_head, self.pair_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        # Global energy parameters, shared across stages.
        R = len(self.region_sizes)
        self.mu_hat = nn.Parameter(1.0 - torch.eye(L))       # label compatibility, Potts at start
        # beta_r = softplus(b_r). Under mass normalization a site receives beta_r * a_ik / m_k from
        # region k and m_k is about c_r^2 sites, so beta_r starts at c_r^2 and the message of each
        # level is of order one.
        self.b = nn.Parameter(torch.tensor([inv_softplus(float(c * c)) for c in self.region_sizes]))
        # kappa_r = sigmoid(gamma_r), 0.3 at start: a region keeps a semantic state when one label
        # holds more than 1 - kappa_r of its mass (with two labels, kappa_r >= 0.5 never selects null).
        self.gamma = nn.Parameter(torch.full((R,), math.log(0.3 / 0.7)))
        self.log_tau = nn.Parameter(torch.zeros(R))          # tau_r = exp(log_tau_r)
        # Inference parameters: per-stage damping alpha_t = sigmoid(eta_t).
        self.eta = nn.Parameter(torch.zeros(stages))

    # ------------------------------------------------------------ pairwise
    def pairwise_weights(self, k_hat):
        """Eq. (3): K_ij = (K^_ij + K^_ji) / 2 for j in Omega(i).

        k_hat: [B, 8 * D, Hg, Wg], one signed weight per offset.
        Returns one [B, 8, N] tensor per dilation.
        """
        B, _, Hg, Wg = k_hat.shape
        K = []
        for n, d in enumerate(self.dilations):
            kd = k_hat[:, 8 * n: 8 * n + 8]
            # K^_ji is the weight predicted at the neighbor j for the opposite offset.
            kji = F.unfold(kd, 3, dilation=d, padding=d).view(B, 8, 9, Hg * Wg)[:, _REV, _POS]
            K.append(0.5 * (kd.flatten(2) + kji))
        return K

    def pairwise_message(self, q, K, mu):
        """Eq. (4): E^P_i(l) = sum_l' mu(l, l') sum_{j != i} K_ij Q_j(l')."""
        B, L, Hg, Wg = q.shape
        s = 0
        for Kd, d in zip(K, self.dilations):
            qj = F.unfold(q, 3, dilation=d, padding=d).view(B, L, 9, Hg * Wg)[:, :, _POS]
            s = s + (Kd.unsqueeze(1) * qj).sum(2)
        return torch.einsum("ml,bln->bmn", mu, s).view(B, L, Hg, Wg)

    # ------------------------------------------------------------- regions
    def incidence(self, e, c, tau):
        """Eq. (5): soft assignment of each site to the 9 region centers around its cell.

        e: [B, C, Hg, Wg] embeddings of one level, c: region-center spacing.
        Returns a [B, G, c*c, 9] (sites grouped by cell, one column per candidate
        center), the inverse mass of active regions [B, 1, Gh, Gw], c and (Gh, Gw).
        """
        B, C, Hg, Wg = e.shape
        Gh, Gw = math.ceil(Hg / c), math.ceil(Wg / c)
        pad = (0, Gw * c - Wg, 0, Gh * c - Hg)
        site = F.pad(e.new_ones(1, 1, Hg, Wg), pad)                 # 1 on grid sites, 0 on padding
        e = F.pad(e, pad)
        u = F.avg_pool2d(e, c) / F.avg_pool2d(site, c)              # center = mean embedding of its cell
        e_c = to_cells(e, c)                                        # [B, G, c*c, C]
        u_c = F.unfold(u, 3, padding=1).view(B, C, 9, Gh * Gw).permute(0, 3, 2, 1)   # [B, G, 9, C]
        # Distances do not change when a cell is shifted by its own center; this keeps the terms small.
        e_c, u_c = e_c - u_c[:, :, 4:5], u_c - u_c[:, :, 4:5]
        d2 = (e_c.pow(2).sum(-1, keepdim=True) - 2 * e_c @ u_c.transpose(2, 3)
              + u_c.pow(2).sum(-1).unsqueeze(2))                    # squared distances, [B, G, c*c, 9]
        exists = F.unfold(e.new_ones(1, 1, Gh, Gw), 3, padding=1).transpose(1, 2).unsqueeze(2) > 0.5
        a = torch.softmax((-d2 / tau).masked_fill(~exists, float("-inf")), dim=-1)
        a = a * to_cells(site, c)                                   # padded sites carry no mass
        m = F.fold(a.sum(2).transpose(1, 2), (Gh, Gw), 3, padding=1)   # region mass m_k
        active = m >= self.m_min                                    # active regions, no gradient
        inv_m = active / m.clamp_min(self.m_min)
        return a, inv_m, c, (Gh, Gw)

    def region_posterior(self, q, level, beta, kappa):
        """Eq. (7): R_k(l) ~ exp(beta v_k(l)) and R_k(null) ~ exp(beta (1 - kappa)).

        Returns [B, L + 1, Gh, Gw] with the null state in the last channel.
        """
        a, inv_m, c, (Gh, Gw) = level
        B, L, Hg, Wg = q.shape
        q_c = to_cells(F.pad(q, (0, Gw * c - Wg, 0, Gh * c - Hg)), c)                 # [B, G, c*c, L]
        # Mass-normalized vote v_k(l) = (1 / m_k) sum_i a_ik Q_i(l).
        s = (a.transpose(2, 3) @ q_c).permute(0, 3, 2, 1).reshape(B, L * 9, Gh * Gw)
        v = F.fold(s, (Gh, Gw), 3, padding=1) * inv_m                                # [B, L, Gh, Gw]
        null = (beta * (1 - kappa)).expand(B, 1, Gh, Gw)
        return torch.softmax(torch.cat([beta * v, null], 1), dim=1)

    def region_message(self, R, level, beta, grid):
        """Eq. (8): E^R_i(l) = -sum_k beta a_ik / m_k R_k(l) over the active regions of one level.

        Only the semantic states carry a message. grid = (Hg, Wg).
        """
        a, inv_m, c, (Gh, Gw) = level
        B, L = R.shape[0], R.shape[1] - 1
        w = F.unfold(R[:, :L] * inv_m, 3, padding=1).view(B, L, 9, Gh * Gw).permute(0, 3, 2, 1)
        return -beta * from_cells(a @ w, c, Gh, Gw)[..., :grid[0], :grid[1]]

    # ------------------------------------------------------------- forward
    @staticmethod
    def upsample(q, size):
        """U: bilinear upsampling from the grid followed by renormalization."""
        q = F.interpolate(q, size=size, mode="bilinear", align_corners=False)
        return q / q.sum(1, keepdim=True)

    def forward(self, image, p_init, out_size=None, all_stages=False):
        """
        image:  [B, 3, H, W] normalized RGB.
        p_init: [B, L, H, W] initial label distribution of the upstream model.
        Returns U(Q^T) as [B, L, *out_size], where out_size defaults to (H, W).
        With all_stages=True returns the list [U(Q^1), ..., U(Q^T)].
        """
        out_size = out_size or image.shape[-2:]
        h = self.encoder(image, p_init)                             # stride-4 features, define the grid
        Hg, Wg = h.shape[-2:]

        # Energy construction and inference run in full precision, also under autocast.
        dtype = self.mu_hat.dtype
        with torch.autocast(device_type=image.device.type, enabled=False):
            h = h.to(dtype)

            # ---- conditional energy, computed once and shared by all stages
            p = F.interpolate(p_init.to(dtype), size=(Hg, Wg), mode="bilinear", align_corners=False)
            p = p.clamp(self.eps0, 1 - self.eps0)
            p = p / p.sum(1, keepdim=True)
            psi = -torch.log(p) + self.unary_head(h)                # corrected unary, Eq. (2)
            K = self.pairwise_weights(self.pair_head(h))            # symmetric local weights, Eq. (3)
            mu = 0.5 * (self.mu_hat + self.mu_hat.t())
            e = self.embed_body(h)
            tau = self.log_tau.exp()
            levels = [self.incidence(head(e), c, tau[r])            # soft incidences, Eq. (5)
                      for r, (head, c) in enumerate(zip(self.embed_heads, self.region_sizes))]
            beta, kappa = F.softplus(self.b), torch.sigmoid(self.gamma)
            alpha = torch.sigmoid(self.eta)

            # ---- unrolled damped mean-field inference
            log_q = F.log_softmax(-psi, dim=1)                      # Q^0 = softmax(-psi^U)
            outs = []
            for t in range(self.stages):
                q = log_q.exp()
                msg = self.pairwise_message(q, K, mu)               # E^P, Eq. (4)
                for r, level in enumerate(levels):
                    R = self.region_posterior(q, level, beta[r], kappa[r])           # Eqs. (7), (10)
                    msg = msg + self.region_message(R, level, beta[r], (Hg, Wg))     # E^R, Eq. (8)
                log_target = F.log_softmax(-(psi + msg), dim=1)     # mean-field target, Eq. (11)
                log_q = F.log_softmax((1 - alpha[t]) * log_q + alpha[t] * log_target, dim=1)   # Eq. (12)
                if all_stages or t == self.stages - 1:
                    outs.append(self.upsample(log_q.exp(), out_size))
        return outs if all_stages else outs[-1]

    def trainable_state_dict(self):
        """State dict without the frozen backbone of the L variant."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.backbone.")}

    def load_trainable_state_dict(self, state):
        """Load such a state dict and check that only the frozen backbone is absent from it."""
        missing, unexpected = self.load_state_dict(state, strict=False)
        assert not unexpected and all(k.startswith("encoder.backbone.") for k in missing), \
            f"checkpoint does not match the model: missing {missing[:3]}, unexpected {unexpected[:3]}"


# ------------------------------------------------------------------- loss
def ce_dice(prob, onehot, valid):
    """CE + Dice of probabilities [B, L, H, W].

    onehot: one-hot labels [B, L, H, W], zero on ignored pixels. valid: [B, 1, H, W], False on ignored pixels.
    """
    ce = -(onehot * torch.log(prob.clamp_min(1e-8))).sum() / valid.sum().clamp_min(1)
    inter = (prob * onehot).sum((2, 3))
    dice = 1 - (2 * inter + 1) / ((prob * valid).sum((2, 3)) + onehot.sum((2, 3)) + 1)      # [B, L]
    labeled = valid.flatten(1).any(1)                    # images with at least one labeled pixel
    return ce + (dice.mean(1) * labeled).sum() / labeled.sum().clamp_min(1)


def refinement_loss(outs, target, ignore_index=255):
    """Eq. (13): l(Q^T, Y) + 1 / (2 (T - 1)) * sum_{t=1}^{T-1} l(Q^t, Y).

    outs is the list [U(Q^1), ..., U(Q^T)] returned by the model with all_stages=True.
    target holds the labels 0..L-1 [B, H, W], with ignore_index on the pixels left out of the loss.
    """
    L = outs[0].shape[1]
    valid = (target != ignore_index).unsqueeze(1)
    onehot = F.one_hot(target * valid[:, 0], L).permute(0, 3, 1, 2).to(outs[0].dtype) * valid
    losses = [ce_dice(o, onehot, valid) for o in outs]
    loss = losses[-1]
    if len(losses) > 1:
        loss = loss + sum(losses[:-1]) / (2 * (len(losses) - 1))
    return loss


if __name__ == "__main__":
    # Quick check: parameter count and one forward pass of UnfoldCRF-S.
    model = UnfoldCRF(num_classes=2, variant="S").eval()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    image = torch.randn(1, 3, 352, 352)
    fg = torch.rand(1, 1, 352, 352)
    with torch.no_grad():
        out = model(image, torch.cat([1 - fg, fg], 1))
    print(f"UnfoldCRF-S: {n / 1e6:.2f}M parameters, output {tuple(out.shape)}")
