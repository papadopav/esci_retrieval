import pickle

import pandas as pd
import numpy as np

from collections import defaultdict

from langchain_core.documents import Document

from utils import get_hits
from utils import collapse_hyps
from utils import get_reciprocal_rank


def main():

    # -----------------------------------------------
    # Load Dataset
    dataset = pd.read_parquet(
        "./data/sampled_dataset.parquet",
    )
    

    # -----------------------------------------------
    # Load Hypotheses
    f = open("hypotheses.pkl", "rb")
    hypotheses = pickle.load(f)
    f.close()


    # -----------------------------------------------
    # Reraking
    # I was thinking of using Colbertv2 through RAGatouille for reranking. However, I would need 
    # to change some of the imports of the package (AdamW has been depricated from transformers package 
    # and been incorporated in torch). Which means, that for you to execute the code, you would need to
    # make similar changes. Then, I started working on incorporating colbert through 
    # https://github.com/stanford-futuredata/ColBERT, but hit the time limit for the exercise.


    # -----------------------------------------------
    # Create ground truth
    gt = defaultdict(set)
    helper = dataset.groupby(by=["query"])
    for (query_id, rows) in helper: 
        gt[query_id[0]] = set(rows["product_id"].to_list())
    

    # -----------------------------------------------
    # get statistics
    hits_at_1, hits_at_5, hits_at_10 = 0, 0, 0
    rr = 0
    
    for hyp in hypotheses:

        # Since we chucked the documents, multiple chunks can refer to the same document
        # so we eliminate duplicates since at this poins we just check the product_ids
        current_hyp = collapse_hyps(hypotheses[hyp])
      
        # We will not calculate recall since we are interested just in hits and mrr
        hits_at_1 += get_hits(current_hyp, gt[hyp], 1)
        hits_at_5 += get_hits(current_hyp, gt[hyp], 5)
        hits_at_10 += get_hits(current_hyp, gt[hyp], 10)

        rr += get_reciprocal_rank(current_hyp, gt[hyp])


    # -----------------------------------------------
    # print results
    print(f"Hits@1 is: {hits_at_1/len(hypotheses):.2f}")
    print(f"Hits@5 is: {hits_at_5/len(hypotheses):.2f}")
    print(f"Hits@10 is: {hits_at_10/len(hypotheses):.2f}")
    print(f"MRR is: {rr/len(hypotheses):.2f}")

if __name__ == "__main__":
    
    main()