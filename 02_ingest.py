import pickle

import pandas as pd
import numpy as np

from uuid import uuid4

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from utils import simple_clean
from utils import add_docs_to_collection

def main():

    # -----------------------------------------------
    # Read Dataset
    dataset = pd.read_parquet(
        "./data/sampled_dataset.parquet",
    )


    # -----------------------------------------------
    # Prepare Documents
    
    # We will chunk the documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=200,
        length_function=len,
    )

    doc_collection = []
    for index, row in dataset.iterrows():

        # We will exploit information from different fields since in some cases
        # description is empty
        description = row["product_description"]
        bullet_points = row["product_bullet_point"]
        product_title = row["product_title"]
        product_id = row["product_id"]

        if description:
            description = simple_clean(description)
            chunks = text_splitter.split_text(description)
            add_docs_to_collection(chunks, doc_collection, product_id)

        if bullet_points:
            bullet_points = simple_clean(bullet_points)
            chunks = text_splitter.split_text(bullet_points)
            add_docs_to_collection(chunks, doc_collection, product_id)

        if product_title:
            product_title = simple_clean(product_title)
            chunks = text_splitter.split_text(product_title)
            add_docs_to_collection(chunks, doc_collection, product_id)


    # -----------------------------------------------
    # Define Embeddings

    # We will focus on semantic embeddings. We could also use sparse representations
    # and combine the results of dense and sparse representations through fusion rank.
    # However, since the focus of this exercise is semantic embeddings, we will just
    # use on dense representations. bg3-m3 is a good model with large context window
    # but slow.
    model_name = "BAAI/bge-m3"
    model_kwargs = {"device": "cpu"}
    encode_kwargs = {"normalize_embeddings": True}
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name, model_kwargs=model_kwargs, encode_kwargs=encode_kwargs
    )


    # -----------------------------------------------
    # Define Vector Store
    vector_store = Chroma(
        collection_name = "amazon",
        embedding_function = embeddings,
    )

    uuids = [str(uuid4()) for _ in range(len(doc_collection))]
    vector_store.add_documents(documents=doc_collection, ids=uuids)


    # -----------------------------------------------
    # Generate hypotheses
    queries = dataset["query"].unique().tolist()
    hypotheses = {}
    
    for q in queries:

        # MMR was not helpful
        res = vector_store.similarity_search_with_score(
            q, k = 30
        )
        res.sort(key = lambda x: -x[1])
        hypotheses.update({q:res})


    # -----------------------------------------------
    # Save hyp
    g = open("hypotheses.pkl", "wb")
    pickle.dump(hypotheses, g)
    g.close()


if __name__ == "__main__":
    main()