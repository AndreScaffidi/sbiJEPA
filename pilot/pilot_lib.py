"""Pilot study: JEPA in place of the power spectrum as the fixed summary in
hybrid summary statistics (Makinen, Sui et al. 2024, arXiv:2410.07548).

Contents
--------
1. Toy 21cm simulator (2D excursion set, 21cmFAST-like, fast on GPU)
2. Power-spectrum summary
3. LeJEPA (official SIGReg) with a small ViT, pretrained label-free
4. Step 1: hybrid residual summary trained with the EPE loss (MDN), as in Makinen et al.
5. Step 2: NPE (MAF, zuko) on fixed summaries; MI lower bound on a held-out test set
"""
import math
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------
# 1. Toy 21cm simulator
# ----------------------------------------------------------------------------
# Prior matches the hybridStats 21cm notebooks: log10 zeta in [1, 2.4], log10 Tvir in [4, 6]
PRIOR_LOW = np.array([1.0, 4.0])
PRIOR_HIGH = np.array([2.4, 6.0])
PARAM_NAMES = [r"$\log_{10}\zeta$", r"$\log_{10}T_{\rm vir}$"]


class Toy21cm:
    """2D excursion-set reionization toy model, loosely following 21cmFAST.

    * Gaussian linear density slice on a 64^2 grid, 2 Mpc pixels (128 Mpc box, as
      in the 21cm coeval slices of Makinen et al.), fixed cosmology, random seed varies.
    * A pixel is ionized if zeta * f_coll(delta_R, R) >= 1 for any top-hat
      filter scale R (largest to smallest), with the extended-Press-Schechter form
      f_coll = erfc[(delta_c - delta_R) / sqrt(2 (sigma_min^2 - sigma_R^2))].
    * T_vir sets the minimum source mass through sigma_min^2 = sigma_cell^2 + Delta^2,
      with Delta = Delta0 (T_vir / 1e4 K)^(-alpha): hotter halos are rarer.
    * Unflagged pixels are partially ionized by zeta * f_coll at the cell scale.
    * delta T_b = 27 mK * x_HI * (1 + delta).

    This is a toy: it is not 21cmFAST. It produces bubble morphology whose
    information is not fully captured by the power spectrum, which is what the
    pilot needs.
    """

    def __init__(self, N=64, L=128.0, sig_cell=0.5, delta0=0.6, alpha=0.15,
                 delta_c=1.686, n_filters=12, R_max=40.0, noise_mK=0.0, device="cuda"):
        self.N, self.L, self.dx = N, L, L / N
        self.sig_cell, self.delta0, self.alpha, self.delta_c = sig_cell, delta0, alpha, delta_c
        self.noise_mK = noise_mK
        self.device = device
        k1 = torch.fft.fftfreq(N, d=self.dx) * 2 * math.pi
        KX, KY = torch.meshgrid(k1, k1, indexing="ij")
        self.K = torch.sqrt(KX ** 2 + KY ** 2).to(device)
        k = self.K.clamp(min=1e-6)
        P = k ** -1.6 * torch.exp(-(k * 1.5) ** 2)
        P[0, 0] = 0.0
        self.sqrtP = torch.sqrt(P)
        self.Rs = torch.logspace(math.log10(R_max), math.log10(self.dx), n_filters).tolist()
        self.W = [self._tophat(self.K * R) for R in self.Rs]
        # variance of the smoothed field relative to the cell variance
        self.sR2 = [float(sig_cell ** 2 * (P * W ** 2).sum() / P.sum()) for W in self.W]
        # normalisation so that the unsmoothed field has unit pixel variance
        g = torch.Generator(device=device).manual_seed(12345)
        self._norm = 1.0
        self._norm = float(self._gauss(512, g).std())

    @staticmethod
    def _tophat(kR):
        x = kR.clamp(min=1e-6)
        return 2 * torch.special.bessel_j1(x) / x

    def _gauss(self, B, g):
        w = torch.randn(B, self.N, self.N, device=self.device, generator=g)
        return torch.fft.ifft2(torch.fft.fft2(w) * self.sqrtP).real / self._norm

    @torch.no_grad()
    def simulate(self, theta, seed=0, batch=2048):
        """theta: (n, 2) array of (log10 zeta, log10 Tvir). Returns (maps [n,64,64] mK, x_HI [n])."""
        theta = torch.as_tensor(np.asarray(theta), dtype=torch.float32, device=self.device)
        g = torch.Generator(device=self.device).manual_seed(int(seed))
        maps, xs = [], []
        for i in range(0, len(theta), batch):
            T, x = self._sim(theta[i:i + batch], g)
            maps.append(T.cpu())
            xs.append(x.cpu())
        return torch.cat(maps).numpy(), torch.cat(xs).numpy()

    def _sim(self, theta, g):
        B = theta.shape[0]
        zeta = (10 ** theta[:, 0])[:, None, None]
        Delta = self.delta0 * (10 ** (theta[:, 1] - 4)) ** (-self.alpha)
        smin2 = (self.sig_cell ** 2 + Delta ** 2)[:, None, None]
        d = self._gauss(B, g) * self.sig_cell
        dk = torch.fft.fft2(d)
        ion = torch.zeros(B, self.N, self.N, dtype=torch.bool, device=self.device)
        for W, sR2 in zip(self.W, self.sR2):
            dR = torch.fft.ifft2(dk * W).real
            fcoll = torch.special.erfc((self.delta_c - dR) / torch.sqrt(2 * (smin2 - sR2)))
            ion |= zeta * fcoll >= 1
        fc = torch.special.erfc((self.delta_c - d) / torch.sqrt(2 * (smin2 - 0.999 * self.sig_cell ** 2)))
        xHI = torch.where(ion, torch.zeros_like(d), (1 - zeta * fc).clamp(0, 1))
        T = 27.0 * xHI * (1 + d).clamp(min=0)
        if self.noise_mK > 0:
            T = T + self.noise_mK * torch.randn(T.shape, device=self.device, generator=g)
        return T, xHI.mean(dim=(1, 2))


def sample_prior(n, rng):
    return PRIOR_LOW + (PRIOR_HIGH - PRIOR_LOW) * rng.random((n, 2))


def theta_to_unit(theta):
    """Map prior box to [-1, 1]^2 (prior volume 4 in these units)."""
    return 2 * (theta - PRIOR_LOW) / (PRIOR_HIGH - PRIOR_LOW) - 1


def unit_to_theta(u):
    return PRIOR_LOW + (u + 1) / 2 * (PRIOR_HIGH - PRIOR_LOW)


LOG_PRIOR_VOL_UNIT = math.log(4.0)  # differential entropy of the uniform prior in unit coords


# ----------------------------------------------------------------------------
# 2. Power spectrum
# ----------------------------------------------------------------------------
def power_spectrum(maps, n_bins=11, L=128.0):
    """Azimuthally averaged 2D power spectrum in n_bins log-spaced k bins.
    Returns log10(P + eps), shape (n, n_bins)."""
    x = torch.as_tensor(maps, dtype=torch.float32)
    n, N, _ = x.shape
    dx = L / N
    k1 = torch.fft.fftfreq(N, d=dx) * 2 * math.pi
    KX, KY = torch.meshgrid(k1, k1, indexing="ij")
    K = torch.sqrt(KX ** 2 + KY ** 2).flatten()
    edges = torch.logspace(math.log10(2 * math.pi / L), math.log10(K.max() * 1.0001), n_bins + 1)
    idx = torch.bucketize(K, edges) - 1
    valid = (idx >= 0) & (idx < n_bins)
    counts = torch.bincount(idx[valid], minlength=n_bins).float()
    out = []
    for i in range(0, n, 4096):
        xb = x[i:i + 4096]
        xb = xb - xb.mean(dim=(1, 2), keepdim=True)
        p = (torch.fft.fft2(xb).abs() ** 2).flatten(1)[:, valid] * dx ** 2 / N ** 2
        pk = torch.zeros(len(xb), n_bins).index_add_(1, idx[valid], p) / counts
        out.append(torch.log10(pk + 1e-3))
    return torch.cat(out).numpy()


# ----------------------------------------------------------------------------
# 3. LeJEPA (Balestriero & LeCun 2025, arXiv:2511.08544), official SIGReg from ../lejepa
# ----------------------------------------------------------------------------
LEJEPA_DIR = "/data/ascaffid/sbiJEPA/lejepa"


def _import_lejepa():
    import sys
    if LEJEPA_DIR not in sys.path:
        sys.path.insert(0, LEJEPA_DIR)
    import lejepa
    return lejepa


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, x):
        h = self.n1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


def sincos_pos_embed(dim, gh, gw):
    """Fixed 2D sin/cos positional embedding for a gh x gw patch grid, shape (gh*gw, dim)."""
    def one_d(d, pos):
        omega = 1.0 / 10000 ** (torch.arange(d // 2, dtype=torch.float32) / (d / 2))
        out = pos[:, None] * omega[None]
        return torch.cat([torch.sin(out), torch.cos(out)], dim=1)
    ys, xs = torch.meshgrid(torch.arange(gh, dtype=torch.float32), torch.arange(gw, dtype=torch.float32), indexing="ij")
    return torch.cat([one_d(dim // 2, ys.flatten()), one_d(dim // 2, xs.flatten())], dim=1)


class ViTBackbone(nn.Module):
    """Small ViT (patch 8) that accepts any input size divisible by the patch size.
    Output: mean-pooled token embedding (no CLS token)."""

    def __init__(self, patch=8, in_ch=1, dim=192, depth=6, heads=6):
        super().__init__()
        self.patch, self.dim = patch, dim
        self.patch_embed = nn.Conv2d(in_ch, dim, patch, stride=patch)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self._pos = {}

    def pos(self, gh, gw, device):
        key = (gh, gw, device)
        if key not in self._pos:
            self._pos[key] = sincos_pos_embed(self.dim, gh, gw).to(device)[None]
        return self._pos[key]

    def forward(self, x):
        t = self.patch_embed(x)
        gh, gw = t.shape[-2:]
        t = t.flatten(2).transpose(1, 2) + self.pos(gh, gw, x.device)
        for b in self.blocks:
            t = b(t)
        return self.norm(t).mean(1)


class LeJEPA(nn.Module):
    """Backbone + projector, trained with the LeJEPA objective
    (1 - lambda) * invariance + lambda * SIGReg, exactly as in lejepa/MINIMAL.md."""

    def __init__(self, dim=192, depth=6, heads=6, proj_hidden=1024, proj_dim=16):
        super().__init__()
        self.backbone = ViTBackbone(8, 1, dim, depth, heads)
        self.proj = nn.Sequential(nn.Linear(dim, proj_hidden), nn.BatchNorm1d(proj_hidden), nn.ReLU(),
                                  nn.Linear(proj_hidden, proj_hidden), nn.BatchNorm1d(proj_hidden), nn.ReLU(),
                                  nn.Linear(proj_hidden, proj_dim))

    def forward(self, views):
        """views: list of V tensors (N,1,h,w) of equal size. All views go through the network
        in one batch (as x.flatten(0, 1) in MINIMAL.md). Returns projections (V, N, proj_dim)."""
        V, N = len(views), views[0].shape[0]
        return self.proj(self.backbone(torch.cat(views).contiguous())).reshape(V, N, -1)

    @torch.no_grad()
    def embed(self, x, batch=1024):
        """Backbone embedding of full maps (B,1,H,W), used as the frozen summary."""
        self.eval()
        dev = next(self.parameters()).device
        out = [self.backbone(x[i:i + batch].to(dev)).float().cpu() for i in range(0, len(x), batch)]
        return torch.cat(out).numpy()


def _d4(x):
    """Independent random element of the dihedral group D4 per sample (vectorised)."""
    B = x.shape[0]
    m = lambda p: (torch.rand(B, 1, 1, 1, device=x.device) < p)
    x = torch.where(m(0.5), x.transpose(-1, -2), x)
    x = torch.where(m(0.5), x.flip(-1), x)
    return torch.where(m(0.5), x.flip(-2), x)


def periodic_crop(x, size):
    """Random periodic crop of side `size` at native resolution, independent per sample.
    For a periodic simulation box, size = full side gives a random translation."""
    B, C, H, W = x.shape
    oy = torch.randint(0, H, (B, 1), device=x.device)
    ox = torch.randint(0, W, (B, 1), device=x.device)
    rows = (oy + torch.arange(size, device=x.device)) % H          # (B, size)
    cols = (ox + torch.arange(size, device=x.device)) % W
    bi = torch.arange(B, device=x.device)[:, None, None]
    return x[bi, :, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)


def make_views(x, n_global=2, n_local=6, local_size=32):
    """Views built only from exact symmetries of the statistically homogeneous, isotropic,
    periodic field (translations and D4), plus native-resolution sub-crops.
    No colour/amplitude jitter and no resizing: those would make the representation invariant
    to the amplitude and the bubble scale, i.e. to the parameters themselves."""
    g = [_d4(periodic_crop(x, x.shape[-1])) for _ in range(n_global)]
    l = [_d4(periodic_crop(x, local_size)) for _ in range(n_local)]
    return g, l


def train_lejepa(X, epochs=100, batch=256, lr=5e-4, wd=5e-2, lamb=0.05, proj_dim=16, n_global=2, n_local=6,
                 local_size=32, num_slices=256, device="cuda", seed=0, log_every=10):
    """Pretrain LeJEPA label-free on maps X (n,1,64,64). Returns model and per-epoch loss history."""
    lejepa = _import_lejepa()
    torch.manual_seed(seed)
    model = LeJEPA(proj_dim=proj_dim).to(device)
    sigreg = lejepa.multivariate.SlicingUnivariateTest(
        univariate_test=lejepa.univariate.EppsPulley(n_points=17), num_slices=num_slices).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n_steps = epochs * (len(X) // batch)
    warm = len(X) // batch
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, total_iters=warm),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps - warm), eta_min=lr / 1000)], milestones=[warm])
    X = X.to(device)
    hist = dict(loss=[], inv=[], sigreg=[])
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), device=device)
        tot = np.zeros(3)
        for i in range(0, len(X) - batch + 1, batch):  # drop_last, as in MINIMAL.md
            xb = X[perm[i:i + batch]]
            g, l = make_views(xb, n_global, n_local, local_size)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pg = model(g)                                   # (n_global, N, D)
                pl_ = model(l)                                  # (n_local, N, D)
                proj = torch.cat([pg, pl_]).float()
                inv = (pg.float().mean(0) - proj).square().mean()   # all views predict the global-view centre
                sig = sigreg(proj)
                loss = lamb * sig + (1 - lamb) * inv
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += [loss.item(), inv.item(), sig.item()]
        tot /= max(1, len(X) // batch)
        for k, v in zip(["loss", "inv", "sigreg"], tot):
            hist[k].append(v)
        if log_every and (ep % log_every == 0 or ep == epochs - 1):
            print(f"  LeJEPA epoch {ep:3d}  loss {tot[0]:.4f}  inv {tot[1]:.4f}  sigreg {tot[2]:.4f}", flush=True)
    return model, hist


# ----------------------------------------------------------------------------
# 4. Step 1: hybrid residual summary with the EPE (MDN) loss
# ----------------------------------------------------------------------------
def mdn_nll(pi, sigma, mu, x):
    """Numerically stable version of hybridStats.torch_codes.models.mdn_loss
    (same model: diagonal Gaussian mixture), computed in log space."""
    x = x.unsqueeze(1).expand_as(mu)
    logn = (-0.5 * ((x - mu) / sigma) ** 2 - torch.log(sigma) - 0.5 * math.log(2 * math.pi)).sum(-1)
    return -torch.logsumexp(torch.log(pi + 1e-12) + logn, dim=1).mean()


class HybridModel(nn.Module):
    """Residual compressor s(x) + MDN q(theta | [s(x), t]). t may be empty (d_t = 0)."""

    def __init__(self, compressor, mdn):
        super().__init__()
        self.compressor, self.mdn = compressor, mdn

    def forward(self, img, t, theta):
        s = self.compressor(img)
        cond = torch.cat([s, t], dim=1) if t.shape[1] > 0 else s
        return mdn_nll(*self.mdn(cond), theta)


def rot_augment(x):
    """Same augmentation as the hybridStats notebooks (random 90-degree rotation per batch)."""
    return torch.rot90(x, k=np.random.randint(4), dims=(2, 3))


def train_hybrid(X_tr, T_tr, th_tr, X_va, T_va, th_va, extra_dim, SimpleCNN, MDN,
                 epochs=500, batch=256, lr=1e-4, patience=40, device="cuda", seed=0, verbose=False):
    """Step 1 of Makinen et al.: learn residual s(x) maximising E log q(theta | [s, t]).
    Returns the best compressor (by validation loss) and the loss curves."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    comp = SimpleCNN(extra_dim)
    mdn = MDN(extra_dim + T_tr.shape[1], th_tr.shape[1], 5)
    model = HybridModel(comp, mdn).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    X_tr, T_tr, th_tr = X_tr.to(device), T_tr.to(device), th_tr.to(device)
    X_va, T_va, th_va = X_va.to(device), T_va.to(device), th_va.to(device)
    best, best_state, wait, tr_hist, va_hist = np.inf, None, 0, [], []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X_tr), device=device)
        tot = 0.0
        for i in range(0, len(X_tr), batch):
            j = perm[i:i + batch]
            loss = model(rot_augment(X_tr[j]), T_tr[j], th_tr[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(j)
        tr_hist.append(tot / len(X_tr))
        model.eval()
        with torch.no_grad():  # validation averaged over the 4 rotations
            vl = np.mean([sum(model(torch.rot90(X_va[i:i + 1024], k, dims=(2, 3)), T_va[i:i + 1024], th_va[i:i + 1024]).item()
                              * len(X_va[i:i + 1024]) for i in range(0, len(X_va), 1024)) / len(X_va) for k in range(4)])
        va_hist.append(vl)
        if vl < best - 1e-4:
            best, best_state, wait = vl, copy.deepcopy(model.compressor.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
        if verbose and ep % 25 == 0:
            print(f"    ep {ep:3d} train {tr_hist[-1]:.3f} val {vl:.3f}")
    model.compressor.load_state_dict(best_state)
    return model.compressor.eval(), dict(train=tr_hist, val=va_hist, best=best, epochs=len(va_hist))


@torch.no_grad()
def compress(comp, X, device="cuda", batch=1024):
    comp.eval().to(device)
    return torch.cat([comp(X[i:i + batch].to(device)).cpu() for i in range(0, len(X), batch)]).numpy()


# ----------------------------------------------------------------------------
# 5. Step 2: NPE (MAF) and MI lower bound
# ----------------------------------------------------------------------------
class Standardizer:
    def __init__(self, x):
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-8

    def __call__(self, x):
        return (x - self.mu) / self.sd


def train_npe(S_tr, th_tr, S_va, th_va, transforms=5, hidden=(50, 50), lr=1e-3, batch=None,
              max_epochs=2000, patience=25, device="cuda", seed=0):
    """MAF q(theta_unit | s) with zuko, early stopping on validation log-prob.
    Inputs are numpy arrays; theta in unit coordinates ([-1,1]^2).
    Default batch scales with the training set (~16 steps/epoch), since a zuko step has a
    fixed ~30 ms overhead that dominates for these tiny flows."""
    import zuko
    torch.manual_seed(seed)
    if batch is None:
        batch = int(np.clip(len(S_tr) // 16, 32, 512))
    flow = zuko.flows.MAF(features=th_tr.shape[1], context=S_tr.shape[1], transforms=transforms,
                          hidden_features=hidden).to(device)
    opt = torch.optim.Adam(flow.parameters(), lr=lr)
    f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    S_tr, th_tr, S_va, th_va = f(S_tr), f(th_tr), f(S_va), f(th_va)
    best, best_state, wait = -np.inf, None, 0
    for ep in range(max_epochs):
        flow.train()
        perm = torch.randperm(len(S_tr), device=device)
        for i in range(0, len(S_tr), batch):
            j = perm[i:i + batch]
            loss = -flow(S_tr[j]).log_prob(th_tr[j]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        flow.eval()
        with torch.no_grad():
            v = flow(S_va).log_prob(th_va).mean().item()
        if v > best + 1e-4:
            best, best_state, wait = v, copy.deepcopy(flow.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    flow.load_state_dict(best_state)
    return flow.eval()


@torch.no_grad()
def npe_logprob(flow, S, th, device="cuda"):
    f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    return flow(f(S)).log_prob(f(th)).cpu().numpy()


@torch.no_grad()
def npe_sample(flow, S, n=500, device="cuda", batch=256):
    """Samples in unit coords, shape (len(S), n, d). Samples outside the prior box are
    rejected and redrawn (truncation to the prior, as in sbi's leakage correction)."""
    out = []
    S = torch.as_tensor(S, dtype=torch.float32, device=device)
    for i in range(0, len(S), batch):
        d = flow(S[i:i + batch])
        smp = d.sample((n,))  # (n, b, dim)
        for _ in range(20):
            bad = (smp.abs() > 1).any(-1)
            if not bad.any():
                break
            smp[bad] = d.sample((n,))[bad]
        out.append(smp.clamp(-1, 1).transpose(0, 1).cpu())
    return torch.cat(out).numpy()


def mi_lower_bound(logq):
    """Barber-Agakov bound I(theta; s) >= E[log q(theta|s)] + h(theta), uniform prior, nats.
    Returns (estimate, standard error)."""
    return logq.mean() + LOG_PRIOR_VOL_UNIT, logq.std() / math.sqrt(len(logq))


def coverage_curve(samples, truth, levels=np.linspace(0.01, 0.99, 50)):
    """Per-parameter empirical coverage of central credible intervals."""
    ranks = (samples < truth[:, None, :]).mean(1)  # (n, d)
    cov = np.stack([((ranks > (1 - a) / 2) & (ranks < (1 + a) / 2)).mean(0) for a in levels])
    return levels, cov, ranks
