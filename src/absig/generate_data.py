#!/usr/bin/env uv run
"""Generate a synthetic dataset resembling the antibody / post-COVID (PCS) data."""

from pathlib import Path

import numpy as np
import polars as pl

DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)


def generate_dataset_pcs(n: int = 200, seed: int = 42):
    rng = np.random.default_rng(seed)

    # Unique 8-character hex IDs
    ids = set()
    while len(ids) < n:
        ids.add(rng.bytes(4).hex())
    ids = list(ids)

    # Binary flags
    is_seropositive = rng.binomial(1, 0.9, n)
    is_vaccinated = rng.binomial(1, 0.6, n)

    # Latent factors: antibody level and disease severity
    antibody = rng.lognormal(mean=-2.2, sigma=0.7, size=n)
    antibody *= np.where(is_seropositive == 1, 1.0, 0.3)
    antibody *= np.where(is_vaccinated == 1, 1.5, 1.0)
    severity = rng.normal(0, 1, n)

    def signal(base, scale, noise):
        """Antibody signal correlated with the latent level, clipped to [0, 1]."""
        values = base * scale * rng.lognormal(0, noise, n)
        return np.clip(values, 0, 1).round(3)

    s1_01 = signal(antibody, 1.0, 0.2)
    s1_01_03 = np.clip(s1_01 * rng.lognormal(0.1, 0.3, n), 0, 1).round(3)
    s1_01_03_circular = np.clip(s1_01_03 * rng.lognormal(-0.1, 0.25, n), 0, 1).round(3)
    s2_01 = signal(antibody, 1.2, 0.3)
    s2_02 = np.clip(rng.beta(2, 4, n) + 0.3 * s2_01, 0, 1).round(3)

    # Six-minute walk test: worse with higher severity
    walk_6min = np.clip(rng.normal(420, 60, n) - 45 * severity, 150, 700).round(0)
    predicted_distance = rng.normal(
        470, 50, n
    )  # stands in for age/sex/height-based norm
    walk_6min_pct = (walk_6min / predicted_distance * 100).round(2)

    # Borg dyspnea/exertion scale (0-10)
    borg = np.clip(np.round(rng.normal(5.5, 1.5, n) + 0.8 * severity), 0, 10)

    # Blood gas pCO2 (mmHg)
    pco2 = rng.normal(36, 3, n).round(1)

    # DLCO (% predicted), mostly missing
    dlco = rng.normal(80, 15, n).round(1)
    dlco_missing = rng.random(n) < 0.7

    # Symptom count rises with severity
    pcs_symptom_count = rng.poisson(np.exp(1.6 + 0.3 * severity))

    # Other small-valued markers
    equi_01 = rng.gamma(2, 0.04, n).round(4)
    equi_02 = rng.gamma(3, 0.03, n).round(4)
    pv_01 = (rng.gamma(2, 0.04, n) + 0.2 * s1_01).round(4)

    # Cluster: 1 = better walk performance
    walk_cluster = (walk_6min_pct >= 90).astype(int)

    df = pl.DataFrame(
        {
            "id": ids,
            "S1_01": s1_01,
            "S1_01_03": s1_01_03,
            "S1_01_03_circular": s1_01_03_circular,
            "S2_01": s2_01,
            "S2_02": s2_02,
            "walk_6min": walk_6min,
            "walk_6min_pct": walk_6min_pct,
            "Borg": borg,
            "pCO2": pco2,
            "DLCo": dlco,
            "PCS_symptom_count": pcs_symptom_count,
            "equi_01": equi_01,
            "equi_02": equi_02,
            "PV_01": pv_01,
            "is_seropositive": is_seropositive,
            "is_vaccinated": is_vaccinated,
            "6min_walk_cluster": walk_cluster,
        }
    )

    # Insert nulls into DLCo
    df = df.with_columns(pl.lit(dlco_missing, dtype=pl.Boolean).alias("__dlco_missing"))
    df = df.with_columns(
        pl.when(pl.col("__dlco_missing"))
        .then(None)
        .otherwise(pl.col("DLCo"))
        .alias("DLCo")
    ).drop("__dlco_missing")
    df.write_csv(DATA_DIR / "pcs_synthetic.csv")
    print(
        f"Generated synthetic dataset with {n} rows and saved to {DATA_DIR / 'pcs_synthetic.csv'}"
    )


def generate_peptide_data(
    n_rows: int = 100,
    seed: int | None = None,
    mean_hits: float = 8.0,
    value_mean: float = 2.3,
    value_sd: float = 0.75,
    value_max: float = 4.0,
):

    peptide_str = (
        "TRTQLPPAYTNSFTR,WFHAIHVSGTNGTKR,WIFGTTLDSKTQSLL,SKTQSLLIVNNATNV,"
        "CNDPFLGVYYHKNNK,EFRVYSSANNCTFEY,EGKQGNFKNLREFVF,FVFKNIDGYFKIYSK,FKNIDGYFKIYSKHT,YFKIYSKHTPINLVR,"
        "GINITRFQTLLALHR,SGWTAGAAAYYVGYL,AYYVGYLQPRTFLLK,YVGYLQPRTFLLKYN,VQPTESIVRFPNITN,PTESIVRFPNITNLC,"
        "EVFNATRFASVYAWN,FNATRFASVYAWNRK,ATRFASVYAWNRKRI,RFASVYAWNRKRISN,ASVYAWNRKRISNCV,ASFSTFKCYGVSPTK,"
        "WNSNNLDSKVGGNYN,KVGGNYNYLYRLFRK,GGNYNYLYRLFRKSN,NYNYLYRLFRKSNLK,NYLYRLFRKSNLKPF,LYRLFRKSNLKPFER,"
        "ELLHAPATVCGPKKS,LHAPATVCGPKKSTN,APATVCGPKKSTNLV,VCGPKKSTNLVKNKC,GPKKSTNLVKNKCVN,NGLTGTGVLTESNKK,"
        "LTESNKKFLPFQQFG,ESNKKFLPFQQFGRD,NKKFLPFQQFGRDIA,KFLPFQQFGRDIADT,LPFQQFGRDIADTTD,FQQFGRDIADTTDAV,"
        "QFGRDIADTTDAVRD,GRDIADTTDAVRDPQ,DIADTTDAVRDPQTL,ADTTDAVRDPQTLEI,TTDAVRDPQTLEILD,DAVRDPQTLEILDIT,"
        "VRDPQTLEILDITPC,DPQTLEILDITPCSF,FGGVSVITPGTNTSN,GVSVITPGTNTSNQV,SVITPGTNTSNQVAV,ITPGTNTSNQVAVLY,"
        "PGTNTSNQVAVLYQD,TNTSNQVAVLYQDVN,YQDVNCTEVPVAIHA,IHADQLTPTWRVYST,TWRVYSTGSNVFQTR,YECDIPIGAGICASY,"
        "ICASYQTQTNSPRRA,ASYQTQTNSPRRARS,YQTQTNSPRRARSVA,TQTNSPRRARSVASQ,TNSPRRARSVASQSI,SPRRARSVASQSIIA,"
        "RRARSVASQSIIAYT,QSIIAYTMSLGAENS,GAENSVAYSNNSIAI,SVAYSNNSIAIPTNF,QLNRALTGIAVEQDK,NRALTGIAVEQDKNT,"
        "ALTGIAVEQDKNTQE,TGIAVEQDKNTQEVF,IAVEQDKNTQEVFAQ,KNTQEVFAQVKQIYK,QVKQIYKTPPIKDFG,PPIKDFGGFNFSQIL,"
        "IKDFGGFNFSQILPD,FNFSQILPDPSKPSK,FSQILPDPSKPSKRS,QILPDPSKPSKRSFI,SKPSKRSFIEDLLFN,PSKRSFIEDLLFNKV,"
        "KRSFIEDLLFNKVTL,SFIEDLLFNKVTLAD,IEDLLFNKVTLADAG,NSAIGKIQDSLSSTA,SSVLNDILSRLDKVE,RLQSLQTYVTQQLIR,"
        "LAATKMSECVLGQSK,ATKMSECVLGQSKRV,HLMSFPQSAPHGVVF,QRNFYEPQIITTDNT,NFYEPQIITTDNTFV,DNTFVSGNCDVVIGI,"
        "IGIVNNTVYDPLQPE,IVNNTVYDPLQPELD,NNTVYDPLQPELDSF,TVYDPLQPELDSFKE,YDPLQPELDSFKEEL,PLQPELDSFKEELDK,"
        "QPELDSFKEELDKYF,ELDSFKEELDKYFKN,DSFKEELDKYFKNHT,FKEELDKYFKNHTSP,EELDKYFKNHTSPDV,LDKYFKNHTSPDVDL,"
        "NHTSPDVDLGDISGI,TSPDVDLGDISGINA,PDVDLGDISGINASV,VDLGDISGINASVVN,DISGINASVVNIQKE,SGINASVVNIQKEID,"
        "VVNIQKEIDRLNEVA,GCCSCGSCCKFDEDD,CSCGSCCKFDEDDSE,CGSCCKFDEDDSEPV,SCCKFDEDDSEPVLK,CKFDEDDSEPVLKGV,"
        "FDEDDSEPVLKGVKL,EDDSEPVLKGVKLHY,DSEPVLKGVKLHYTG,QNGERSGARSKQRRP,SSPDDQIGYYRRATR,ASSRSSSRSRNSSRN,"
        "KKSAAEASKKPRQKR"
    )
    peptides = peptide_str.split(",")
    rng = np.random.default_rng(seed)
    n_pep = len(peptides)

    # Shared per-peptide "hotness" so certain columns light up more often across samples
    col_weights = rng.gamma(shape=0.6, scale=1.0, size=n_pep)
    col_weights /= col_weights.sum()

    values = np.zeros((n_rows, n_pep), dtype=np.float64)
    hits_per_row = rng.poisson(
        mean_hits * rng.gamma(2.0, 0.5, size=n_rows)
    )  # overdispersed

    for i, n_hits in enumerate(hits_per_row):
        if n_hits == 0:
            continue
        starts = rng.choice(n_pep, size=n_hits, p=col_weights)
        run_lens = rng.integers(1, 5, size=n_hits)
        for s, L in zip(starts, run_lens):
            idx = np.arange(s, min(s + L, n_pep))
            values[i, idx] = rng.normal(value_mean, value_sd, size=idx.size)

    values = np.clip(values, 0.0, value_max)
    values[(values > 0) & (values < 0.01)] = 0.01  # keep "hits" strictly positive

    pcs = rng.random(n_rows) < 0.5  # 50% of samples have PCS
    ctrl = (
        rng.random(n_rows) < 0.1
    )  # 10% of samples are controls, regardless of PCS status
    is_vaccinated = rng.random(n_rows) < 0.8  # 80% vaccinated by default

    data = {
        "is_vaccinated": is_vaccinated,
        "PCS": pcs,
        "is_control": ctrl,
    }
    data.update({col: values[:, j] for j, col in enumerate(peptides)})

    bool_cols = ["is_vaccinated", "PCS", "is_control"]
    schema = {c: pl.Boolean for c in bool_cols} | {c: pl.Float64 for c in peptides}
    df = pl.DataFrame(data, schema=schema)
    df.write_csv(DATA_DIR / "peptides_synthetic.csv")
    print(
        f"Generated synthetic peptide data with {n_rows} rows and saved to {DATA_DIR / 'peptides_synthetic.csv'}"
    )


def main():
    generate_dataset_pcs()
    generate_peptide_data()
