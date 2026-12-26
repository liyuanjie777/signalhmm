import itertools
import json
import statistics
import networkx as nx


def smooth_variances(fn_in, fn_out=None):
    """Empirical Bayes shrinkage for emission variances using median prior and p25 kappa."""
    with open(fn_in, "r", encoding="utf-8") as f:
        data = json.load(f)
    emission = data["emission"]
    vars_list, covs_list = [], []
    for info in emission.values():
        cov = float(info.get("coverage", 0.0))
        if cov > 0:
            covs_list.append(cov)
            params = info["params"]
            vars_list.extend(float(params[i]) for i in range(2, len(params), 3) if params[i] > 0)
    if not vars_list:
        raise ValueError("No k-mer with coverage > 0 found to estimate prior variance.")
    covs_list.sort()
    prior_var = statistics.median(vars_list)
    kappa = max(1.0, covs_list[len(covs_list) // 4])  # p25 coverage as pseudo-count strength
    min_var = prior_var * 0.05  # floor at 5% of prior variance
    for info in emission.values():
        cov = float(info.get("coverage", 0.0))
        params = info["params"]
        for i in range(2, len(params), 3):
            params[i] = max((cov * float(params[i]) + kappa * prior_var) / (cov + kappa), min_var)
    with open(fn_out or fn_in, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"[smooth_variances] prior_var={prior_var:.5f}, kappa={kappa:.1f}, min_var={min_var:.5f}")


def build_kmer_graph(
    fn,
    k=9,
    n_states=3,
    stay=0.5,
    fn_standard="./9mer_levels_v1.txt",
    init_variance=0.2,
    peak=1,
):
    bases = "ACGT"
    standard = {}
    if fn_standard is not None:
        with open(fn_standard, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    cols = line.split()
                    standard[cols[0].upper().replace("U", "T")[::-1]] = float(cols[1])

    G = nx.DiGraph()
    next_prob, move_prob = 1.0 - stay, (1.0 - stay) / 4.0
    mask = (1 << (2 * k)) - 1

    # Build nodes and edges (state_id = 0..n_states-1 within each k-mer)
    for group_id, tup in enumerate(itertools.product(bases, repeat=k)):
        kmer = "".join(tup)
        base_nid = group_id * n_states
        for s in range(n_states):
            nid = base_nid + s
            G.add_node(nid, kmer=kmer, group_id=group_id, state_id=s)
            G.add_edge(nid, nid, prob=stay)
            if s < n_states - 1:
                G.add_edge(nid, nid + 1, prob=next_prob)
            else:
                shifted = (group_id << 2) & mask
                for b_idx in range(4):
                    G.add_edge(nid, (shifted | b_idx) * n_states, prob=move_prob)

    # Build emissions
    emissions = {}
    for tup in itertools.product(bases, repeat=k):
        kmer = "".join(tup)
        params = []
        if fn_standard is not None:
            mean = standard[kmer]
            for i in range(peak):
                params.extend([1.0 / peak, mean + 0.2 * (i - peak / 2), init_variance])
        emissions[kmer] = {"coverage": 0, "dim": 1, "peak": peak, "frozen": False, "params": params}

    data = {
        "nodes": [{"id": n, "kmer": a["kmer"], "group_id": a["group_id"], "state_id": a["state_id"]} for n, a in G.nodes(data=True)],
        "links": [{"source": u, "target": v, "prob": a["prob"]} for u, v, a in G.edges(data=True)],
        "emission": emissions,
    }
    with open(fn, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    return G


def build_kmer_graph_with_mod(
    fn,
    k=9,
    n_states=3,
    stay=0.5,
    target_base="T",
    mod_char="S",
    mod_rate=0.2,
    mod_positions=None,
    fn_control_model=None,
    freeze_unmod=True,
    fn_standard="./9mer_levels_v1.txt",
    init_variance=0.2,
    peak=1,
):
    base4 = "ACGT"
    b2i = {b: i for i, b in enumerate(base4)}
    b2i[mod_char] = b2i[target_base]
    mod_positions = set(range(k)) if mod_positions is None else set(mod_positions)

    # Load control emissions or standard pore levels
    control_em, standard = None, {}
    if fn_control_model is not None:
        with open(fn_control_model, "r", encoding="utf-8") as f:
            control_em = json.load(f)["emission"]
    elif fn_standard is not None:
        with open(fn_standard, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    cols = line.split()
                    standard[cols[0].upper().replace("U", "T")[::-1]] = float(cols[1])

    # Build nodes (mod_char shares target_base's group_id; state_id = 0..n_states-1)
    alphabets = [base4 + mod_char if i in mod_positions else base4 for i in range(k)]
    kmer_to_node, node_id, G = {}, 0, nx.DiGraph()
    for tup in itertools.product(*alphabets):
        kmer = "".join(tup)
        group_id = 0
        for ch in kmer:
            group_id = (group_id << 2) | b2i[ch]
        kmer_to_node[kmer] = node_id
        for s in range(n_states):
            G.add_node(node_id + s, kmer=kmer, group_id=group_id, state_id=s)
        node_id += n_states

    def next_kmers(kmer, new_base):
        """Return shifted target k-mers and relative branch weights."""
        shifted = list(kmer[1:]) + [new_base]
        for i in range(k):
            if shifted[i] == mod_char and i not in mod_positions:
                shifted[i] = target_base
        entries = [
            i for i in range(k)
            if i in mod_positions and (i == k - 1 or (i + 1) not in mod_positions) and shifted[i] == target_base
        ]
        if not entries:
            return [("".join(shifted), 1.0)]
        res = [(shifted, 1.0)]
        for i in entries:
            tmp = []
            for chars, w in res:
                u, m = list(chars), list(chars)
                u[i], m[i] = target_base, mod_char
                tmp.extend([(u, w * (1.0 - mod_rate)), (m, w * mod_rate)])
            res = tmp
        return [("".join(chars), w) for chars, w in res]

    # Build edges
    next_prob, move_prob = 1.0 - stay, (1.0 - stay) / 4.0
    for kmer, start_id in kmer_to_node.items():
        for s in range(n_states):
            nid = start_id + s
            G.add_edge(nid, nid, prob=stay)
            if s < n_states - 1:
                G.add_edge(nid, nid + 1, prob=next_prob)
            else:
                for b in base4:
                    for dst, w in next_kmers(kmer, b):
                        G.add_edge(nid, kmer_to_node[dst], prob=move_prob * w)

    # Build emissions (copy from control model if given; freeze unmodified k-mers)
    emissions = {}
    for kmer in kmer_to_node:
        is_mod = mod_char in kmer
        ref = kmer.replace(mod_char, target_base)
        if control_em is not None:
            src = control_em[ref]
            emissions[kmer] = {
                "coverage": 0 if is_mod else src["coverage"],
                "dim": src["dim"],
                "peak": src["peak"],
                "frozen": False if is_mod else freeze_unmod,
                "params": list(src["params"]),
            }
        else:
            params = []
            if fn_standard is not None:
                mean = standard[ref]
                for i in range(peak):
                    params.extend([1.0 / peak, mean + 0.2 * (i - peak / 2), init_variance])
            emissions[kmer] = {"coverage": 0, "dim": 1, "peak": peak, "frozen": False, "params": params}

    data = {
        "nodes": [{"id": n, "kmer": a["kmer"], "group_id": a["group_id"], "state_id": a["state_id"]} for n, a in G.nodes(data=True)],
        "links": [{"source": u, "target": v, "prob": a["prob"]} for u, v, a in G.edges(data=True)],
        "emission": emissions,
    }
    with open(fn, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    return G


if __name__ == "__main__":
    build_kmer_graph("kmer_graph.json")
    #smooth_variances("test.json", "test_smoothed.json")
    build_kmer_graph_with_mod("kmer_graph_with_mod.json", mod_positions=[3, 4, 5])
