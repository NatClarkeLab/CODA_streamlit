import io
import streamlit as st
import pandas as pd

from coda_core import (
    parse_fasta_string, translate, weights_from_table, cai,
    compute_gc, compute_gc3, optimize_with_gc, DEFAULT_SITES
)

st.set_page_config(page_title="CODA — Codon usage & optimization", layout="wide")
st.title("CODA: Codon usage determination and balanced optimization")

tab1, tab2 = st.tabs(["1) Build codon usage table", "2) Optimize sequence(s)"])

with tab1:
    st.subheader("Upload transcriptome FASTA to build a host-specific codon usage table")
    st.write("(*For a rigorous build with ORF detection, use the Colab notebook and upload the TSV in Part 2. This tab is a placeholder preview.*)")
    fasta_file = st.file_uploader("FASTA (.fa/.fasta)", type=["fa","fasta","txt"])
    if fasta_file is not None:
        text = fasta_file.read().decode("utf-8")
        recs = parse_fasta_string(text)
        st.info(f"Loaded {len(recs)} records. Use the Colab builder for a full codon table; then upload the TSV below.")

with tab2:
    st.subheader("Provide a codon table (TSV) and DNA sequences to optimize")
    tbl = st.file_uploader("Codon table TSV (AA, Codon, Freq)", type=["tsv"])
    seq_file = st.file_uploader("FASTA to optimize (multi-FASTA allowed)", type=["fa","fasta","txt"])
    raw = st.text_area("Or paste a DNA/FASTA sequence here", height=150)

    st.markdown("### Options")
    colA, colB, colC = st.columns(3)
    with colA:
        strategy = st.selectbox("Codon selection", ["weighted","max"], index=0)
        enforce = st.checkbox("Enforce global GC% bounds", value=True)
        target_gc = st.number_input("Target GC%", 0.0, 100.0, 40.0)
        tol = st.number_input("Tolerance (± %GC)", 0.0, 30.0, 5.0)
        tries = st.number_input("Max resampling tries", 0, 5000, 400, step=50)
    with colB:
        use_local = st.checkbox("Enable local GC smoothing", value=True)
        window = st.number_input("Window (nt)", 0, 1000, 60, step=10)
        loc_tol = st.number_input("Local tol (± %GC)", 0.0, 50.0, 5.0)
        strength = st.number_input("Bias strength", 0.0, 20.0, 4.0)
    with colC:
        avoid = st.checkbox("Avoid restriction sites", value=False)
        st.caption("Default sites include common cutters (EcoRI, BamHI, HindIII, XhoI, NotI, NheI, XbaI, SpeI, PstI, KpnI, SacI, BglII, SalI, SphI, AgeI).")
        custom_sites = st.text_input("Custom sites (comma-separated)", value="")

    if st.button("Optimize", type="primary"):
        if tbl is None:
            st.error("Please upload a codon table TSV."); st.stop()
        df = pd.read_csv(io.StringIO(tbl.read().decode("utf-8")), sep="\t")
        if not set(["AA","Codon","Freq"]).issubset(df.columns):
            st.error("TSV must have columns: AA, Codon, Freq"); st.stop()
        table = {}
        for aa, sub in df.groupby("AA"):
            table[aa] = {row["Codon"]: float(row["Freq"]) for _, row in sub.iterrows()}
        W = weights_from_table(table)  # CAI weights

        # sequences
        if seq_file is not None:
            txt = seq_file.read().decode("utf-8")
            recs = parse_fasta_string(txt) if txt.strip().startswith(">") else [("seq_file", "".join(txt.split()).upper())]
        elif raw.strip():
            txt = raw.strip()
            recs = parse_fasta_string(txt) if txt.startswith(">") else [("seq", "".join(txt.split()).upper())]
        else:
            st.error("Provide sequences via file or paste box."); st.stop()

        tg = target_gc if enforce else None
        gt = tol if enforce else None
        loc_opts = None
        if use_local:
            loc_opts = {
                "window": int(window),
                "target_gc": target_gc/100.0,
                "tol": loc_tol/100.0,
                "strength": float(strength)
            }
        sites = None
        if avoid:
            sites = list(DEFAULT_SITES)
            if custom_sites.strip():
                sites += [s.strip().upper() for s in custom_sites.split(",") if s.strip()]

        rows=[]; fasta_out=[]
        for hdr, dna in recs:
            prot = translate(dna)
            seq = optimize_with_gc(prot, table, strategy=strategy,
                                   target_gc=(tg if tg is None else float(tg)),
                                   tol=(gt if gt is None else float(gt)),
                                   tries=int(tries),
                                   local_gc_opts=loc_opts,
                                   avoid_sites=sites)
            fasta_out.append(f">{hdr}\n" + "\n".join([seq[i:i+70] for i in range(0,len(seq),70)]))
            rows.append({
                "name": hdr,
                "len_nt": len(seq),
                "GC%": compute_gc(seq),
                "GC3%": compute_gc3(seq),
                "CAI": cai(seq, W)
            })
        res = pd.DataFrame(rows)
        st.success("Optimization complete.")
        st.dataframe(res, use_container_width=True)
        st.download_button("Download optimized FASTA", "\n".join(fasta_out).encode("utf-8"),
                           file_name="optimized_sequences.fasta", mime="text/plain")
        st.download_button("Download metrics (CSV)", res.to_csv(index=False).encode("utf-8"),
                           file_name="optimization_metrics.csv", mime="text/csv")