"""Interoperability: BETSE configuration files and SBML.

* :func:`read_betse_config` - build a :class:`~bioctrl.biophys.Biophysics` from a
  BETSE 1.x YAML file (ion profile, membrane diffusion constants of the default and
  "percent"/"indices"/"all" tissue profiles, voltage-gated channels, gap-junction
  settings, pump rate, capacitance, temperature, cell geometry). Features with no
  counterpart are listed in ``report.unsupported`` instead of being silently dropped.
* :func:`write_betse_config` - write those settings back into a BETSE YAML template
  so a design found here can be re-run in BETSE.
* :func:`to_sbml` - export the fast bistable tissue model as SBML Level 3 (one rate
  rule per cell) for COPASI, libRoadRunner, Tellurium, etc.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .tissue import Tissue

_BETSE_CHANNEL_MAP = {"Kir2p1": "Kir2.1", "HCN2": "HCN2", "Kv3p1": "Kv3.1", "Nav1p2": "Nav1.2", "KLeak": "K_leak"}


@dataclass
class BetseImport:
    bio: object
    profile_masks: dict
    unsupported: list = field(default_factory=list)
    raw: dict = field(default_factory=dict)


def _f(x):
    return float(x)


def read_betse_config(path, tissue: Tissue, seed: int | None = 0) -> BetseImport:
    import yaml

    from .biophys.engine import Biophysics, Geometry
    from .biophys.library import ION_PROFILES, IonProfile, _balance
    from .biophys.presets import betse_connexin

    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    N = tissue.n_cells
    rng = np.random.default_rng(seed)
    unsupported = []

    go = cfg.get("general options", {})
    prof = go.get("ion profile", "mammal")
    if prof == "custom":
        c = go["customized ion profile"]
        cell = _balance({"Na": _f(c["cytosolic Na+ concentration"]), "K": _f(c["cytosolic K+ concentration"]),
                         "Cl": _f(c["cytosolic Cl- concentration"])}, _f(c["cytosolic protein- concentration"]))
        env = _balance({"Na": _f(c["extracellular Na+ concentration"]), "K": _f(c["extracellular K+ concentration"]),
                        "Cl": _f(c["extracellular Cl- concentration"])}, _f(c["extracellular protein- concentration"]))
        profile = IonProfile("betse-custom", cell, env, f"BETSE config {path}")
    else:
        key = {"mammal": "mammal", "amphibian": "amphibian"}.get(prof)
        if key is None:
            unsupported.append(f"ion profile '{prof}' (no Cl-) mapped to 'mammal'")
            key = "mammal"
        profile = ION_PROFILES[key]

    wo = cfg.get("world options", {})
    geom = Geometry(radius=_f(wo.get("cell radius", 5e-6)), height=_f(wo.get("cell height", 10e-6)),
                    spacing=_f(wo.get("cell spacing", 26e-9)))

    tp = cfg.get("tissue profile definition", {})
    tissues = tp.get("tissue", {})
    default = tissues.get("default", {})
    Dm = {ion: np.full(N, _f(default.get("diffusion constants", {}).get(f"Dm_{ion}", 0.0)))
          for ion in ("Na", "K", "Cl", "M")}
    masks = {default.get("name", "base"): np.ones(N, bool)}
    if tp.get("profiles enabled", True):
        for pr in tissues.get("profiles", []) or []:
            tgt = pr.get("cell targets", {})
            kind = tgt.get("type", "all")
            if kind == "all":
                m = np.ones(N, bool)
            elif kind == "percent":
                m = rng.random(N) < _f(tgt.get("percent", 0)) / 100.0
            elif kind == "indices":
                m = np.zeros(N, bool)
                m[[i for i in tgt.get("indices", []) if i < N]] = True
            else:
                unsupported.append(f"tissue profile '{pr.get('name')}' targets type '{kind}' (use tissue regions)")
                continue
            masks[pr.get("name")] = m
            for ion in Dm:
                v = pr.get("diffusion constants", {}).get(f"Dm_{ion}")
                if v is not None:
                    Dm[ion][m] = _f(v)
            if pr.get("insular"):
                unsupported.append(f"insular tissue profile '{pr.get('name')}' (cut GJs with tissue.edges)")

    channels = {}
    ion_net = cfg.get("general network", {}) or {}
    for ch in (ion_net.get("channels") or []):
        typ = ch.get("channel type")
        name = _BETSE_CHANNEL_MAP.get(typ)
        if name is None:
            unsupported.append(f"channel type {typ}")
            continue
        targets = ch.get("apply to", "all")
        m = np.ones(N, bool) if targets == "all" else np.any([masks.get(t, np.zeros(N, bool)) for t in targets], axis=0)
        channels[name] = channels.get(name, np.zeros(N)) + np.where(m, _f(ch.get("max conductivity", 0)), 0.0)
    if cfg.get("general network", {}).get("implement network") is False and channels:
        unsupported.append("channels are listed but 'implement network' is False in the file; imported anyway")

    vs = cfg.get("variable settings", {})
    gj = vs.get("gap junctions", {})
    if gj.get("voltage sensitive gj", True):
        cx = betse_connexin(_f(gj.get("gj voltage threshold", 15)), _f(gj.get("gj minimum", 0.1)),
                            _f(gj.get("gj voltage window", 15)))
    else:
        cx = "ungated"
    iu = cfg.get("internal parameters", {})
    bio = Biophysics(profile=profile, Dm=Dm, channels=channels, connexin=cx,
                     gj_surface=_f(gj.get("gap junction surface area", 5e-8)),
                     alpha_NaK=_f(iu.get("alpha_NaK", 1e-7)), Cm=_f(iu.get("membrane capacitance", 0.022)),
                     T=_f(vs.get("temperature", 310)), geometry=geom)
    if vs.get("env boundary concentrations"):
        pass
    for key in ("change Na mem", "change K mem", "change Cl mem", "change Ca mem"):
        if (cfg.get(key) or {}).get("event happens"):
            unsupported.append(f"scheduled intervention '{key}' (apply with simulate_biophys windows)")
    return BetseImport(bio, masks, unsupported, cfg)


def write_betse_config(bio, template_path, out_path, default_profile_name: str | None = None):
    """Write ``bio``'s uniform settings (mean over cells) into a copy of a BETSE YAML template."""
    import yaml

    with open(template_path) as fh:
        cfg = yaml.safe_load(fh)
    go = cfg.setdefault("general options", {})
    go["ion profile"] = "custom"
    c, e = bio.profile.cell, bio.profile.env
    prot_c = c["Na"] + c["K"] - c["Cl"] - c["M"]
    prot_e = e["Na"] + e["K"] - e["Cl"] - e["M"]
    cip = go.setdefault("customized ion profile", {})
    cip.update({
        "extracellular Na+ concentration": float(e["Na"]), "extracellular K+ concentration": float(e["K"]),
        "extracellular Cl- concentration": float(e["Cl"]), "extracellular protein- concentration": float(prot_e),
        "cytosolic Na+ concentration": float(c["Na"]), "cytosolic K+ concentration": float(c["K"]),
        "cytosolic Cl- concentration": float(c["Cl"]), "cytosolic protein- concentration": float(prot_c),
    })
    cip.setdefault("extracellular Ca2+ concentration", 0.0)
    cip.setdefault("cytosolic Ca2+ concentration", 0.0)
    dflt = cfg["tissue profile definition"]["tissue"]["default"]
    for ion in ("Na", "K", "Cl", "M"):
        dflt["diffusion constants"][f"Dm_{ion}"] = float(np.mean(bio.Dm.get(ion, 0.0)))
    from .biophys.library import CONNEXINS, F, R
    cx = CONNEXINS[bio.connexin] if isinstance(bio.connexin, str) else CONNEXINS[bio.connexin[0]]
    gj = cfg["variable settings"]["gap junctions"]
    gj["gap junction surface area"] = float(np.mean(bio.gj_surface))
    gj["voltage sensitive gj"] = cx.name != "ungated"
    gj["gj voltage threshold"] = float(cx.V0)
    gj["gj minimum"] = float(cx.g_min)
    gj["gj voltage window"] = float(R * bio.T / (F * cx.z) * 1e3)
    cfg["variable settings"]["temperature"] = float(bio.T)
    cfg["internal parameters"]["alpha_NaK"] = float(np.mean(bio.alpha_NaK))
    cfg["internal parameters"]["membrane capacitance"] = float(bio.Cm)
    wo = cfg["world options"]
    wo["cell radius"], wo["cell height"], wo["cell spacing"] = bio.geometry.radius, bio.geometry.height, bio.geometry.spacing
    with open(out_path, "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    return out_path


# -------------------------------------------------------------------- SBML
def to_sbml(tissue: Tissue, params, path=None, model_id: str = "bioctrl_tissue") -> str:
    """Export the fast bistable model (single parameter set) to SBML Level 3 Version 2.

    Each cell's Vmem is a non-constant parameter with a rate rule; stimulation is
    a piecewise function of time. Returns the SBML string (and writes ``path``).
    """
    import libsbml

    p = params.broadcast(tissue.n_cells, tissue.n_edges)
    c = p.constants
    doc = libsbml.SBMLDocument(3, 2)
    m = doc.createModel()
    m.setId(model_id)
    comp = m.createCompartment()
    comp.setId("tissue")
    comp.setConstant(True)
    comp.setSize(1.0)
    comp.setSpatialDimensions(3)

    def par(pid, val, const=True):
        q = m.createParameter()
        q.setId(pid)
        q.setValue(float(val))
        q.setConstant(const)

    for k, v in dict(E_pol=c.E_pol, E_dep=c.E_dep, v_th=c.v_th, v_s=c.v_slope, gj_s=c.gj_slope,
                     E_stim=c.E_stim, Cm=c.C, t_on=float(p.stim_on[0, 0]), t_off=float(p.stim_off[0, 0])).items():
        par(k, v)
    N = tissue.n_cells
    for i in range(N):
        par(f"V{i}", -50.0, const=False)
        par(f"gpol{i}", p.g_pol[0, i])
        par(f"gdep{i}", p.g_dep[0, i])
        par(f"s{i}", p.stim_g[0, i])
    for e, (i, j) in enumerate(tissue.edges):
        par(f"ggj{e}", p.g_gj[0, e])
        par(f"v0_{e}", p.gj_v0[0, e])
    terms = {i: [] for i in range(N)}
    for e, (i, j) in enumerate(tissue.edges):
        gate = f"((1 + exp(-v0_{e}/gj_s)) / (1 + exp((abs(V{i} - V{j}) - v0_{e})/gj_s)))"
        terms[i].append(f"ggj{e}*{gate}*(V{j} - V{i})")
        terms[j].append(f"ggj{e}*{gate}*(V{i} - V{j})")
    for i in range(N):
        ion = f"-gpol{i}/(1 + exp((V{i} - v_th)/v_s))*(V{i} - E_pol) - gdep{i}*(V{i} - E_dep)"
        stim = f"- piecewise(s{i}, (time >= t_on) && (time < t_off), 0)*(V{i} - E_stim)"
        gj = (" + " + " + ".join(terms[i])) if terms[i] else ""
        rr = m.createRateRule()
        rr.setVariable(f"V{i}")
        rr.setMath(libsbml.parseL3Formula(f"({ion} {stim}{gj})/Cm"))
    doc.checkConsistency()
    errors = [doc.getError(k).getMessage() for k in range(doc.getNumErrors())
              if doc.getError(k).getSeverity() >= libsbml.LIBSBML_SEV_ERROR]
    if errors:
        raise ValueError("SBML consistency errors: " + "; ".join(errors[:3]))
    s = libsbml.writeSBMLToString(doc)
    if path:
        with open(path, "w") as fh:
            fh.write(s)
    return s
