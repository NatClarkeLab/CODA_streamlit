from collections import Counter, defaultdict
import math, numpy as np, random

STOP = {"TAA","TAG","TGA"}
CODON2AA = {
    "TTT":"F","TTC":"F","TTA":"L","TTG":"L",
    "TCT":"S","TCC":"S","TCA":"S","TCG":"S",
    "TAT":"Y","TAC":"Y","TAA":"*","TAG":"*",
    "TGT":"C","TGC":"C","TGA":"*","TGG":"W",
    "CTT":"L","CTC":"L","CTA":"L","CTG":"L",
    "CCT":"P","CCC":"P","CCA":"P","CCG":"P",
    "CAT":"H","CAC":"H","CAA":"Q","CAG":"Q",
    "CGT":"R","CGC":"R","CGA":"R","CGG":"R",
    "ATT":"I","ATC":"I","ATA":"I","ATG":"M",
    "ACT":"T","ACC":"T","ACA":"T","ACG":"T",
    "AAT":"N","AAC":"N","AAA":"K","AAG":"K",
    "AGT":"S","AGC":"S","AGA":"R","AGG":"R",
    "GTT":"V","GTC":"V","GTA":"V","GTG":"V",
    "GCT":"A","GCC":"A","GCA":"A","GCG":"A",
    "GAT":"D","GAC":"D","GAA":"E","GAG":"E",
    "GGT":"G","GGC":"G","GGA":"G","GGG":"G"
}
AA2CODONS = defaultdict(list)
for c,a in CODON2AA.items():
    if a != "*":
        AA2CODONS[a].append(c)

def parse_fasta_string(s: str):
    s = s.strip()
    recs = []
    header=None; seq=[]
    for line in s.splitlines():
        line=line.strip()
        if not line: continue
        if line.startswith(">"):
            if header is not None:
                recs.append((header, "".join(seq).upper().replace("U","T")))
            header=line[1:].strip(); seq=[]
        else:
            seq.append(line)
    if header is not None:
        recs.append((header, "".join(seq).upper().replace("U","T")))
    return recs

def compute_gc(seq: str) -> float:
    s = seq.upper().replace("U","T")
    a=s.count("A"); c=s.count("C"); g=s.count("G"); t=s.count("T")
    denom = a+c+g+t
    return 100.0*(g+c)/denom if denom else 0.0

def compute_gc3(seq: str) -> float:
    s = seq.upper()
    L = (len(s)//3)*3
    if L==0: return 0.0
    third = s[2:L:3]
    a=third.count("A"); c=third.count("C"); g=third.count("G"); t=third.count("T")
    denom = a+c+g+t
    return 100.0*(g+c)/denom if denom else 0.0

def translate(cds: str) -> str:
    pep=[]
    for i in range(0,len(cds)-2,3):
        aa=CODON2AA.get(cds[i:i+3],"X")
        if aa=="*": break
        pep.append(aa)
    return "".join(pep)

def weights_from_table(table):
    W={}
    for aa,d in table.items():
        m = max(d.values()) if d else 1.0
        W[aa] = {cod: (p/m if m>0 else 0.0) for cod,p in d.items()}
    return W

def cai(seq, weights):
    ws=[]
    for i in range(0,len(seq)-2,3):
        cod=seq[i:i+3].upper()
        aa=CODON2AA.get(cod)
        if not aa or aa=="*": break
        w=weights.get(aa,{}).get(cod,1e-6)
        ws.append(max(w,1e-12))
    return float(np.exp(np.mean(np.log(ws)))) if ws else 0.0

# === Local GC smoothing + restriction-site avoidance ===
DEFAULT_SITES = [
    "GAATTC","GGATCC","AAGCTT","CTCGAG","GCGGCCGC","GCTAGC","TCTAGA","ACTAGT",
    "CTGCAG","GGTACC","GAGCTC","AGATCT","GTCGAC","GCATGC","ACCGGT"
]

def _gc_fraction(seq: str) -> float:
    if not seq: return 0.0
    s=seq.upper()
    denom=s.count("A")+s.count("C")+s.count("G")+s.count("T")
    return (s.count("G")+s.count("C"))/denom if denom else 0.0

def _contains_site_tail(seq_tail: str, sites) -> bool:
    s=seq_tail.upper()
    return any(site in s for site in sites)

def _local_gc_adjust(codons, probs, built_seq, window, target_gc, tol, strength=4.0, sites=None):
    # returns adjusted probability list
    if window <= 0 or target_gc is None or tol is None:
        return list(probs)
    tail = built_seq[-max(0, window-3):] if built_seq else ""
    adj=[]
    max_site_len = max((len(x) for x in sites), default=0) if sites else 0
    for c,p in zip(codons, probs):
        w = p
        new = tail + c
        gc_new = _gc_fraction(new)
        excess = max(0.0, abs(gc_new - target_gc) - tol)
        if excess>0:
            w *= math.exp(-strength*excess)
        if sites:
            check_tail = (built_seq + c)[- (max_site_len+8) : ]
            if _contains_site_tail(check_tail, sites):
                w *= 1e-6
        adj.append(w)
    s = sum(adj)
    if s==0:  # fallback
        return list(probs)
    return [x/s for x in adj]

def optimize_from_table(prot: str, table, strategy="weighted", rng=None,
                        local_gc_opts=None, avoid_sites=None) -> str:
    rng = rng or random.Random(12345)
    out=[]; built=""
    for aa in prot:
        if aa=="*": break
        d = table.get(aa, {})
        if not d:
            choices = AA2CODONS.get(aa, [])
            if not choices: continue
            pick = choices[0]
            out.append(pick); built+=pick; continue
        codons, probs = zip(*d.items())
        if local_gc_opts:
            probs = _local_gc_adjust(
                codons, probs, built_seq=built,
                window=local_gc_opts.get("window", 60),
                target_gc=local_gc_opts.get("target_gc"),
                tol=local_gc_opts.get("tol", 0.05),
                strength=local_gc_opts.get("strength", 4.0),
                sites=avoid_sites
            )
        if strategy=="max":
            idx = max(range(len(codons)), key=lambda i: probs[i])
            pick = codons[idx]
        else:
            r = rng.random()*sum(probs); acc=0.0; pick=codons[-1]
            for c,p in zip(codons, probs):
                acc += p
                if r <= acc:
                    pick = c; break
        out.append(pick); built+=pick
    return "".join(out)

def optimize_with_gc(prot: str, table, strategy="weighted",
                     target_gc=None, tol=None, tries=500,
                     local_gc_opts=None, avoid_sites=None) -> str:
    def within(gc):
        if target_gc is None or tol is None: return True
        return (target_gc - tol) <= gc <= (target_gc + tol)
    best = optimize_from_table(prot, table, strategy=strategy,
                               local_gc_opts=local_gc_opts, avoid_sites=avoid_sites)
    best_gc = compute_gc(best)
    if within(best_gc): return best
    best_seq, best_diff = best, abs(best_gc - (target_gc if target_gc is not None else best_gc))
    for seed in range(1000, 1000+tries):
        rng = random.Random(seed)
        cand = optimize_from_table(prot, table, strategy="weighted", rng=rng,
                                   local_gc_opts=local_gc_opts, avoid_sites=avoid_sites)
        gc = compute_gc(cand)
        if within(gc): return cand
        diff = abs(gc - (target_gc if target_gc is not None else gc))
        if diff < best_diff:
            best_seq, best_diff = cand, diff
    return best_seq