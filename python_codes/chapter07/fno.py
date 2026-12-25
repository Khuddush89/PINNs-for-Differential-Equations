# Program 7.15: a Fourier neural operator for the viscous Burgers equation
#   u_t + (u^2/2)_x = nu u_xx on [0, 1) (periodic), nu = 0.02, map u(., 0) -> u(., 0.5).
# Data: periodic Gaussian random fields (length scale 0.15, scaled by 0.5) solved by
# a product-filtered Fourier pseudo-spectral method with integrating-factor RK4 on 256
# points (dt = 2e-4), subsampled to 64 points.  300 training and 50 test pairs.
# FNO: lift (u0, x) -> 24 channels, 4 Fourier layers (12 modes, 1x1 bypass, GELU),
# projection 24 -> 64 -> 1; Adam (lr 1e-3, halved every 100 epochs), 300 epochs,
# batch 20, relative L2 loss.  Reduced setup for a CPU run.
import numpy as np, torch
from pinn_lib import grf, Timer

nu, T = 0.02, 0.5
def burgers(U0, dt=2e-4):                         # U0: (batch, n) on a uniform periodic grid
    n = U0.shape[1]; k = 2*np.pi*np.fft.rfftfreq(n, 1/n); E = np.exp(-nu*k**2*dt/2); E2 = E*E
    mask = np.abs(np.fft.rfftfreq(n, 1/n)) < n/3
    N = lambda v: -0.5j*k*mask*np.fft.rfft(np.fft.irfft(v, n)**2)
    v = np.fft.rfft(U0)
    for _ in range(int(round(T/dt))):
        a = N(v); b = N(E*(v + dt/2*a)); c = N(E*v + dt/2*b); e = N(E2*v + dt*E*c)
        v = E2*v + dt/6*(E2*a + 2*E*(b + c) + e)
    return np.fft.irfft(v, n)
xf = np.arange(256)/256
def make(n, ell, seed):
    U0 = 0.5*grf(n, xf, ell, seed, periodic=True)
    with Timer() as tm: UT = burgers(U0)
    return U0, UT, tm.s
U0, UT, tgen = make(350, 0.15, 0)
class SpectralConv(torch.nn.Module):
    def __init__(s, w, m):
        super().__init__(); s.m = m
        s.W = torch.nn.Parameter(torch.randn(w, w, m, dtype=torch.complex128)/(w*w))
    def forward(s, v):
        V = torch.fft.rfft(v); out = torch.zeros_like(V)
        out[..., :s.m] = torch.einsum("bim,iom->bom", V[..., :s.m], s.W)
        return torch.fft.irfft(out, v.shape[-1])
class FNO(torch.nn.Module):
    def __init__(s, w=24, m=12, L=4):
        super().__init__(); torch.manual_seed(0)
        s.lift = torch.nn.Conv1d(2, w, 1); s.spec = torch.nn.ModuleList([SpectralConv(w, m) for _ in range(L)])
        s.byp = torch.nn.ModuleList([torch.nn.Conv1d(w, w, 1) for _ in range(L)])
        s.p1, s.p2 = torch.nn.Conv1d(w, 64, 1), torch.nn.Conv1d(64, 1, 1)
    def forward(s, u):                                  # u: (batch, n)
        n = u.shape[1]; x = torch.arange(n)/n
        v = s.lift(torch.stack([u, x.expand_as(u)], 1))
        for i, (S, B) in enumerate(zip(s.spec, s.byp)):
            v = S(v) + B(v); v = torch.nn.functional.gelu(v) if i < len(s.spec) - 1 else v
        return s.p2(torch.nn.functional.gelu(s.p1(v)))[:, 0]
relerr = lambda A, B: (torch.linalg.norm(A - B, dim=1)/torch.linalg.norm(B, dim=1))
A = torch.tensor(U0[:, ::4]); Bt = torch.tensor(UT[:, ::4])          # 64-point data
model = FNO(); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.StepLR(opt, 100, 0.5); rng = np.random.default_rng(0)
with Timer() as tm:
    for ep in range(300):
        for b in rng.permutation(300).reshape(-1, 20):
            opt.zero_grad(); L = relerr(model(A[b]), Bt[b]).mean(); L.backward(); opt.step()
        sched.step()
with torch.no_grad(): L = relerr(model(A[:300]), Bt[:300]).mean()
print(f"data: 350 solves at 256 points in {tgen:.1f} s; FNO {sum(p.numel() for p in model.parameters())}"
      f" parameters,\ntrained in {tm.s:.1f} s, final training loss {L.item():.3e}")
print("test (50 samples)                          median rel. L2 error")
with torch.no_grad():
    for name, a, b in (("FNO, 64 points (training resolution)", A[300:], Bt[300:]),
                       ("FNO, 128 points (zero-shot)", torch.tensor(U0[300:, ::2]), torch.tensor(UT[300:, ::2]))):
        print(f"{name:42s} {relerr(model(a), b).median().item():.3e}")
    print(f"{'identity map u(T) = u(0), 64 points':42s} {relerr(A[300:], Bt[300:]).median().item():.3e}")
    with Timer() as tc: Uc = burgers(U0[300:, ::4])
    print(f"{'spectral solver on 64 points':42s} {relerr(torch.tensor(Uc), Bt[300:]).median().item():.3e}")
    V0, VT, _ = make(50, 0.08, 5)
    print(f"{'FNO, rougher inputs (length scale 0.08)':42s} "
          f"{relerr(model(torch.tensor(V0[:, ::4])), torch.tensor(VT[:, ::4])).median().item():.3e}")
    with Timer() as tf: P = model(A[300:])
    with Timer() as ts: burgers(U0[300:])
print(f"time for 50 test cases: FNO {tf.s:.3f} s, solver 64 points {tc.s:.3f} s, solver 256 points {ts.s:.3f} s")
with torch.no_grad():
    np.savez("../../numerical_results/chapter07/fno.npz", x=np.arange(64)/64, u0=A[300:303].numpy(),
             uT=Bt[300:303].numpy(), pred=P[:3].numpy(), v0=V0[:2, ::4], vT=VT[:2, ::4],
             vp=model(torch.tensor(V0[:2, ::4])).numpy())
