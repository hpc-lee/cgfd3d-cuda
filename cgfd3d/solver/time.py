"""Time-step resolution for the 3D solver."""

from __future__ import annotations

from ..config.models import SimulationConfig
from .inputs import SolverInputs
from ..numeric import f32
from .progress import log_detail, log_diagnostic, log_info

CFL_ESTIMATE = 1.3


def _keep_three_digits(dt: float) -> float:
    """Keep three significant digits using C %4.3e and str[4]='0'."""
    s = f"{f32(dt):.3e}"
    if len(s) > 4:
        s = s[:4] + "0" + s[5:]
    return f32(float(s))


def resolve_time(cfg: SimulationConfig, inputs: SolverInputs,
                 md, verbose: int = 1, parallel=None):
    dt = None if cfg.time.dt is None else f32(cfg.time.dt)
    t0 = f32(cfg.time.start)
    dtmax = None

    if cfg.time.check_stability:
        log_info("   estimate time step ...", verbose)
        est = md.estimate_dtmax(inputs, f32(CFL_ESTIMATE))
        log_est = {
            "dtmax": float(est["dtmax"]),
            "Vp": float(est["Vp"]),
            "L": float(est["L"]),
            # Convert local array indices to global grid-array indices.
            "i": int(est["i"]) + int(getattr(inputs, "gi0", 0)),
            "j": int(est["j"]) + int(getattr(inputs, "gj0", 0)),
            "k": int(est["k"]) + int(getattr(inputs, "gk0", 0)),
        }
        rep = log_est
        if parallel is not None and parallel.size > 1:
            global_min = parallel.allreduce_min(log_est["dtmax"])
            all_est = parallel.gather_to_root(log_est)
            dtmax = f32(global_min)
            rep = (
                min(
                    all_est,
                    key=lambda e: (e["dtmax"], e["k"], e["j"], e["i"]),
                )
                if parallel.rank == 0 else None
            )
        else:
            dtmax = f32(est["dtmax"])
        if rep is not None:
            log_info(
                "-> dtmax=%f, Vp=%f, L=%f, i=%d, j=%d, k=%d"
                % (
                    float(dtmax),
                    f32(rep["Vp"]),
                    f32(rep["L"]),
                    int(rep["i"]),
                    int(rep["j"]),
                    int(rep["k"]),
                ),
                verbose,
            )
        if dtmax <= 0.0:
            raise RuntimeError("ERROR: maximum dt <= 0, stop running")
        if dt is None:
            dt = _keep_three_digits(float(dtmax))
            q = f32(cfg.time.duration / dt)
            steps = int(q + 0.5)
            log_info(
                "-> Set dt       = %f according to maximum allowed value"
                % float(dt),
                verbose,
            )
            log_info("-> Set steps    = %d" % steps, verbose)
        else:
            steps = int(cfg.time.steps)
            if dtmax < dt:
                raise RuntimeError(
                    "Serious Error: dt=%f > dtmax=%f, stop!"
                    % (float(dt), float(dtmax))
                )
    else:
        if dt is None:
            raise RuntimeError(
                "time.dt must be specified when check_stability is false"
            )
        steps = int(cfg.time.steps)

    log_detail(
        f"time settings: dt={float(dt):g}, t0={float(t0):g}, "
        f"steps={steps}, duration={cfg.time.duration:g}",
        verbose,
    )
    dtmax_text = "n/a" if dtmax is None else f"{float(dtmax):g}"
    log_diagnostic(
        f"stability settings: check_stability={cfg.time.check_stability}, "
        f"CFL={CFL_ESTIMATE}, dtmax={dtmax_text}",
        verbose,
    )
    return dt, t0, steps
