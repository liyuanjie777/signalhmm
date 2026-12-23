import json
import itertools
import networkx as nx
import statistics

def smooth_variances(fn_in, fn_out=None):
    """自动估计先验方差与收缩强度，对 JSON 中所有方差做经验贝叶斯收缩"""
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
        raise ValueError("没有找到 coverage > 0 的 k-mer，无法估计先验参数")
    covs_list.sort()
    prior_var = statistics.median(vars_list)
    kappa = max(1.0, covs_list[len(covs_list) // 4])  # 用 p25 覆盖度作为伪计数强度
    min_var = prior_var * 0.05                        # 自动兜底：不低于先验方差的 5%
    for info in emission.values():
        cov = float(info.get("coverage", 0.0))
        params = info["params"]
        for i in range(2, len(params), 3):
            v = (cov * float(params[i]) + kappa * prior_var) / (cov + kappa)
            params[i] = max(v, min_var)
    with open(fn_out or fn_in, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"[smooth_variances] prior_var={prior_var:.5f}, kappa={kappa:.1f}, min_var={min_var:.5f}")



def build_kmer_graph(
  fn, 
  k = 9, 
  n_states = 3, 
  stay = 0.5, 
  fn_standard = "./9mer_levels_v1.txt", 
  init_variance = 0.2, 
  peak = 1
  ):
    bases = "ACGT"
    num_kmers = 4 ** k
    standard = {}
    if fn_standard is not None:
        with open(fn_standard, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                columns = line.split()
                kmer = columns[0].upper().replace("U", "T")
                current = float(columns[1])
                key = kmer[::-1]
                standard[key] = current

    G = nx.DiGraph()
    next_prob = 1.0 - stay
    move_prob = (1.0 - stay) / 4.0
    mask = (1 << (2 * k)) - 1

    for group_id, tup in enumerate(itertools.product(bases, repeat=k)):
        kmer = "".join(tup)
        base_node_id = group_id * n_states
        for s in range(n_states):
            node_id = base_node_id + s
            G.add_node(node_id, kmer=kmer, group_id=group_id)
            G.add_edge(node_id, node_id, prob=stay)
            if s < n_states - 1:
                G.add_edge(node_id, node_id + 1, prob=next_prob)
            else:
                prefix_shifted = (group_id << 2) & mask
                for b_idx in range(4):
                    target_group_id = prefix_shifted | b_idx
                    target_node_id = target_group_id * n_states
                    G.add_edge(node_id, target_node_id, prob=move_prob)

    emissions = {}
    for tup in itertools.product(bases, repeat=k):
        kmer = "".join(tup)
        params = []
        if fn_standard is not None:
            mean = standard[kmer]
            for i in range(peak):
                params.extend([1.0 / peak, mean + 0.2 * (i - peak / 2), init_variance])
        emissions[kmer] = {
            "coverage": 0,
            "dim": 1,
            "peak": peak,
            "frozen": False,
            "params": params,
        }
    data = {
        "nodes": [
            {
                "id": node_id,
                "kmer": attrs["kmer"],
                "group_id": attrs["group_id"]
            }
            for node_id, attrs in G.nodes(data=True)
        ],
        "links": [
            {
                "source": source,
                "target": target,
                "prob": attrs["prob"],
            }
            for source, target, attrs in G.edges(data=True)
        ],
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

    # Load control emission or standard levels
    control_em = None
    standard = {}
    if fn_control_model is not None:
        with open(fn_control_model, "r", encoding="utf-8") as f:
            control_em = json.load(f)["emission"]
    elif fn_standard is not None:
        with open(fn_standard, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                cols = line.split()
                standard[cols[0].upper().replace("U", "T")[::-1]] = float(cols[1])

    # Build nodes (each kmer has n_states chain states; S shares target_base's group_id)
    alphabets = [base4 + mod_char if i in mod_positions else base4 for i in range(k)]
    kmer_to_node = {}
    node_id = 0
    G = nx.DiGraph()

    for tup in itertools.product(*alphabets):
        kmer = "".join(tup)
        group_id = 0
        for ch in kmer:
            group_id = (group_id << 2) | b2i[ch]
        kmer_to_node[kmer] = node_id
        for s in range(n_states):
            G.add_node(node_id + s, kmer=kmer, group_id=group_id)
        node_id += n_states

    # Get shifted target kmers and relative transition weights
    def next_kmers(kmer, new_base):
        shifted = list(kmer[1:]) + [new_base]
        for i in range(k):
            if shifted[i] == mod_char and i not in mod_positions:
                shifted[i] = target_base

        entries = [
            i for i in range(k)
            if i in mod_positions
            and (i == k - 1 or (i + 1) not in mod_positions)
            and shifted[i] == target_base
        ]
        if not entries:
            return [("".join(shifted), 1.0)]

        res = [(shifted, 1.0)]
        for i in entries:
            tmp = []
            for chars, w in res:
                u, m = list(chars), list(chars)
                u[i], m[i] = target_base, mod_char
                tmp.append((u, w * (1.0 - mod_rate)))
                tmp.append((m, w * mod_rate))
            res = tmp
        return [("".join(chars), w) for chars, w in res]

    # Build edges
    next_prob = 1.0 - stay
    move_prob = (1.0 - stay) / 4.0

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

    # Build emissions (copy from control model if provided, freeze unmodified kmers)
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
            emissions[kmer] = {
                "coverage": 0,
                "dim": 1,
                "peak": peak,
                "frozen": False,
                "params": params,
            }

    data = {
        "nodes": [{"id": n, "kmer": a["kmer"], "group_id": a["group_id"]} for n, a in G.nodes(data=True)],
        "links": [{"source": u, "target": v, "prob": a["prob"]} for u, v, a in G.edges(data=True)],
        "emission": emissions,
    }
    with open(fn, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)

    return G


if __name__ == "__main__":
    build_kmer_graph("kmer_graph.json")
    smooth_variances("test.json", "test_smoothed.json")
    build_kmer_graph_with_mod("kmer_graph_with_mod.json", fn_control_model="test_smoothed.json", mod_positions=[3,4,5])
