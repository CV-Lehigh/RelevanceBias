from re import M
import faiss
import os
import numpy as np
import pickle
import json
from collections import defaultdict
from tqdm import tqdm

with open("/data/qit220/Dataset/relevancebias/selected_queries.json", "r") as f:
    selec_query = json.load(f)

with open("/data/qit220/Dataset/relevancebias/query2images.json", "r") as f:
    query2images = json.load(f)

# ---- Load your stored embeddings ----
with open("/data/qit220/Dataset/relevancebias/all_embeddings.pkl", "rb") as f:
    embeddings_dict = pickle.load(f)

keys = list(embeddings_dict.keys())
embeddings = np.vstack([embeddings_dict[k]["resnet"] for k in keys]).astype("float32")
embeddings = embeddings.reshape(10502, 2048).astype("float32")  # for resnet shape [10252, 2048, 1, 1]  => [10252, 2048]
# ---- Setup FAISS index ----


d = embeddings.shape[1]
index = faiss.IndexFlatIP(d)       # Inner product suitable for embeddings
# gpu_index = faiss.index_cpu_to_all_gpus(  
#     index
# )

faiss.normalize_L2(embeddings)     # normalize for cosine similarity
index.add(embeddings)

k = len(embeddings)
output_dict = defaultdict(dict)

difference_ranks = []
real_ranks, gen_ranks = [], []
for query in selec_query:

    query_key = "images/"+str(query2images[query][0]["image_id"])+'.jpg'
    candidate_keys = ["images/"+str(query2images[query][i]["image_id"])+'.jpg' for i in range(1, len(query2images[query]))]
    query_idx = keys.index(query_key)

    base = "/data/qit220/Dataset/relevancebias/generated_images/replicate_sdxl"
    
    query_dir = query.replace('.', '-').replace(' ', '_')
    if os.path.exists(os.path.join(base, query_dir)):
        folder = os.path.join(base, query_dir)
    else:
        continue

    gen_keys = [os.path.join(folder, f) for f in os.listdir(folder)]
    gen_keys = [os.path.relpath(f, "/data/qit220/Dataset/relevancebias") for f in gen_keys]

    query_emb = embeddings[query_idx].reshape(1, -1)

    D, I = index.search(query_emb, k)  
    # ---- Create ranking dictionary ----
    ranks = {keys[I[0][i]]: i+1 for i in range(k)}
    # print(f"Query: {query_key}")
    # print(f"Real ranks: {candidate_keys} { [ranks[i] for i in candidate_keys]}")
    # print(f"Gen ranks: {gen_keys} { [ranks[i] for i in gen_keys]}")
   
    gen_rank, real_rank = [], []
    for i, (img, rank) in tqdm(enumerate(list(ranks.items()))):
        output_dict[query][img] = rank
        if img in gen_keys:
            print("gen", img, query)
            gen_rank.append(rank)
        if img in candidate_keys:
            real_rank.append(rank)
        diffence_rank = abs(np.mean(gen_rank) - np.mean(real_rank))
    difference_ranks.append(diffence_rank)
    real_ranks.append(np.mean(real_rank))
    gen_ranks.append(np.mean(gen_rank))
#  cloud-n-01_in_sky-n-01
print(f"Average difference rank: {sum(difference_ranks) / len(difference_ranks)}")
print(f"Average real rank: {sum(real_ranks) / len(real_ranks)}")
print(f"Average gen rank: {sum(gen_ranks) / len(gen_ranks)}")

# with open("/data/qit220/Dataset/relevancebias/output_dict.json", "w") as f:
#     json.dump(output_dict, f)
        
