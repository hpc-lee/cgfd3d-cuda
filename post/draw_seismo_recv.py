"""Plot station seismograms stored in a station NetCDF file."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import torch

from cgfd3d.config import load_config
from ._shared import event_name, to_plot_array
from .netcdf_io import open_netcdf


def draw_seismo_recv(parfnm: str, output_dir: str, varnm: str = "Vx",
                     startid: int = 1, endid: int | None = None,
                     flag_print: int = 0, out_dir: str = ".",
                     include_t0: bool = False, show: bool = False):
    cfg = load_config(parfnm)
    if not cfg.station_file:
        raise ValueError("configuration does not define a station file")
    recvprefix = event_name(cfg.source_file)
    fname = os.path.join(output_dir, f"{recvprefix}.stations.nc")
    with open_netcdf(fname, "draw_seismo_recv") as ds:
        raw_names = ds["station_name"][:]
        names = [
            row.tobytes().decode("utf-8").rstrip("\x00 ")
            for row in raw_names
        ]
        n_station = len(names)
        if endid is None:
            endid = n_station
        if endid > n_station or startid < 1 or startid > endid:
            raise ValueError(
                f"station output has only {n_station} stations, need "
                f"range {startid}..{endid}"
            )
        if varnm not in ds.variables:
            raise ValueError(f"station output has no variable {varnm!r}")
        time = torch.as_tensor(ds["time"][:], dtype=torch.float32)
        data = torch.as_tensor(
            ds[varnm][:, startid - 1:endid], dtype=torch.float32
        )
        coords = {
            "x": torch.as_tensor(ds["x"][:], dtype=torch.float32),
            "y": torch.as_tensor(ds["y"][:], dtype=torch.float32),
            "z": torch.as_tensor(ds["z"][:], dtype=torch.float32),
        }

    if include_t0:
        time = torch.cat((torch.tensor([cfg.time.start], dtype=time.dtype),
                          time))
        data = torch.vstack((torch.zeros((1, data.shape[1]),
                                         dtype=data.dtype), data))

    seismodata = data.clone()
    for i in range(seismodata.shape[1]):
        maxabs = torch.max(torch.abs(seismodata[:, i]))
        if maxabs > 0.0:
            seismodata[:, i] /= maxabs
    seismot = time.unsqueeze(1).repeat(1, seismodata.shape[1])

    figs = []
    for iplot, irec in enumerate(range(startid, endid + 1)):
        fig, ax = plt.subplots()
        fig.patch.set_facecolor("white")
        ax.plot(
            to_plot_array(seismot[:, iplot]),
            to_plot_array(seismodata[:, iplot]),
            "b",
            linewidth=1.0,
        )
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.set_title(f"{varnm} recv No.{irec} {names[irec - 1]}")
        if flag_print:
            os.makedirs(out_dir, exist_ok=True)
            fig.set_size_inches(800 / 72, 400 / 72)
            fig.savefig(
                os.path.join(out_dir, f"{varnm}_rec_no{irec}.png"), dpi=100
            )
        figs.append(fig)

    if show:
        plt.show()
    return figs, seismodata, seismot
