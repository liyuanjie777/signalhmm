import networkx as nx
import json
from itertools import product
from networkx.readwrite import json_graph
import matplotlib.pyplot as plt


def create_chain(seq, nkmer = 9, nexpand: list | int = 3, max_skip = 1, out_name = "./chain.json"):
    G = nx.DiGraph()
    id = 0
    seq_len = len(seq) - nkmer + 1
    if not isinstance(nexpand, list):
        nexpand = [nexpand] * seq_len
    if len(nexpand) < seq_len:
        nexpand.extend(nexpand[-1] * (seq_len - len(nexpand)))
    for i in range(seq_len):
        kmer = seq[i : i + nkmer]
        for expand in range(nexpand[i]):
            G.add_node(id + expand, kmer = kmer, group_id = i)
        id += nexpand[i]

    i = 0
    for _i in range(seq_len):
        kmer = seq[_i : _i + nkmer]
        expand = nexpand[_i]
        for _j in range(expand):
            j = _j
            G.add_edge(i + j, i + j, prob = 1.0)
            if _j < expand - 1:
                G.add_edge(i + j, i + j + 1, prob = 0.1)
        i_next = i
        i_cur = i + expand - 1
        for skip in range(max_skip):
            if _i + skip + 1 >= seq_len:
                break
            i_next += nexpand[_i + skip]
            G.add_edge(i_cur, i_next, prob = 0.1)

        i += expand
    data = json_graph.node_link_data(G)
    emission_dict = {}
    for node in G.nodes(data=True):
        kmer = node[1].get("kmer")
        id = node[0]
        if kmer not in emission_dict:
            emission_dict[kmer] = {"dim": 1, "peak": 1, "params": []}
    data["emission"] = emission_dict
    with open(out_name, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    print(f"saved json: {out_name}")
    return

def create_kmer(nkmer = 5, nexpand = 3, out_name = "./kmer.json"):
    base  = 4
    alphabet = "ACGT"
    G = nx.DiGraph()
    emission_dict = {}
    for parent_id, bases in enumerate(product(alphabet, repeat = nkmer)):
        kmer = "".join(bases)
        start = parent_id * nexpand
        for expand_id in range(nexpand):
            G.add_node(start + expand_id, kmer = kmer, group_id = parent_id)

        emission_dict[kmer] = {"dim": 1, "peak": 1, "params": []}

    num_kmers = base ** nkmer
    suffix_mod = base ** (nkmer - 1)
    for parent_id in range(num_kmers):
        start = parent_id * nexpand
        for expand_id in range(nexpand):
            node_id = start + expand_id
            G.add_edge(node_id, node_id, prob = 1.0)
            if expand_id + 1 < nexpand:
                G.add_edge(node_id, node_id + 1, prob = 0.1)

        suffix_id = parent_id % suffix_mod
        last = start + nexpand - 1
        for base_id in range(base):
            next_parent_id = suffix_id * base + base_id
            next_start = next_parent_id * nexpand
            if G.has_edge(last, next_start):
                G[last][next_start]["prob"] += 0.1
            else:
                G.add_edge(last, next_start, prob = 0.1)
    data = json_graph.node_link_data(G)
    data["emission"] = emission_dict
    with open(out_name, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    print(
        f"saved json: {out_name}, "
        f"nodes={G.number_of_nodes()}, "
        f"edges={G.number_of_edges()}"
    )
    return G


def create_kmer(nkmer = 9, out_name="./kmer_4su.json"):
    if not isinstance(nkmer, int) or nkmer < 1:
        raise ValueError("nkmer must be a positive integer")

    original_alphabet = "ACGT"
    extended_alphabet = "ACGTS"  # S = 4sU

    G = nx.DiGraph()
    kmer_to_id = {}
    emission_dict = {}
    base_id = {b: i for i, b in enumerate(original_alphabet)}
    def get_group_id(kmer):
        group_id = 0
        for b in kmer:
            group_id = group_id * 4 + base_id["T" if b == "S" else b]
        return group_id
    def add_kmer(kmer):
        node_id = len(kmer_to_id)
        kmer_to_id[kmer] = node_id
        G.add_node(node_id, kmer = kmer, group_id = get_group_id(kmer))
        emission_dict[kmer] = {"dim": 1, "peak": 1, "params": []}

    for bases in product(original_alphabet, repeat = nkmer):
        add_kmer("".join(bases))
    for bases in product(extended_alphabet, repeat = nkmer):
        if "S" in bases:
            add_kmer("".join(bases))

    for kmer, node_id in kmer_to_id.items():
        G.add_edge(node_id, node_id, prob=1.0)
        for b in extended_alphabet:
            next_kmer = kmer[1:] + b
            next_id = kmer_to_id[next_kmer]
            if G.has_edge(node_id, next_id):
                G[node_id][next_id]["prob"] += 0.1
            else:
                G.add_edge(node_id, next_id, prob=0.1)

    data = json_graph.node_link_data(G)
    data["emission"] = emission_dict

    with open(out_name, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)

    print(
        f"saved json: {out_name}, "
        f"original_nodes={4 ** nkmer}, "
        f"new_nodes={5 ** nkmer - 4 ** nkmer}, "
        f"total_nodes={G.number_of_nodes()}, "
        f"edges={G.number_of_edges()}"
    )
    return G

def read_json_model(fn_json = "./multichain_train.json"):
    import numpy as np
    with open(fn_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    nodes_data = data.get('nodes', {})

    res = {}
    sequence_length = 0
    for node in nodes_data:
        if node['seq_id'] + 1 > sequence_length:
            sequence_length = node['seq_id'] + 1
    for node in nodes_data:
        if node['label'] != "*":
            res[node['label']] = [None] * sequence_length
    if len(res) == 0:
        res[""] = [None] * sequence_length

    for node in nodes_data:
        emission_key = f"{node['kmer']}_{node['label']}"
        if node['label'] == "*":
            for key, val in res.items():
                val[node['seq_id']] = emission_key
        else:
            res[node['label']][node['seq_id']] = emission_key
    for _, val in res.items():
        y = []
        std = []
        for key in val:
            y.append(data['emission'][key]['params'][1])
            std.append(data['emission'][key]['params'][2])
        x = np.arange(len(y))
        y = np.array(y)
        std = np.sqrt(np.array(std)) * 3
        plt.step(x, y, where='mid')
        plt.fill_between(x, y - std, y + std, step='mid', color='blue', alpha=0.2, label='±1 Std Dev',)
    plt.show()
    return y, std

def sequence_to_kmer_ids(seq, nkmer = 5):
    seq = seq.upper()
    mapping = {"A": 0, "C": 1, "G": 2, "T": 3}
    suffix_mod = 4 ** (nkmer - 1)
    ids = []
    current_id = 0
    for i, base in enumerate(seq):
        if base not in mapping:
            raise ValueError(f"pos {i} not support: {base}")
        current_id = (current_id % suffix_mod) * 4 + mapping[base]
        if i >= nkmer - 1:
            ids.append(current_id)
    return ids

if __name__ == "__main__":
    import numpy as np
    seq = "GCCATTGCCATTGCCATTGCCATTGATATATACAAATATCATAAATATCTTTATACATATTTATATAAATATCATTGTTATATATACAAATATCATAATATCT"
    seq = seq[::-1]
    print(sequence_to_kmer_ids(seq))
    #y, _ = read_json_model("./chain_train.json")
    #y = y.astype(np.float32)[1:]
    #np.savetxt("./DNAtag.txt", y.reshape(-1), fmt="%.6f")
    create_kmer()