import pandas as pd
import numpy as np

if __name__ == "__main__":
    
    df_examples = pd.read_parquet(
        "./data/shopping_queries_dataset_examples.parquet",
    )
    df_products = pd.read_parquet(
        "data/shopping_queries_dataset_products.parquet"
    )

    quiries = df_examples[(df_examples["product_locale"] == "us")
                           & (df_examples["esci_label"] == "E")
                           & (df_examples["small_version"] == 1)]["query"]
    unique_quiries = quiries.unique()
    
    np.random.seed(42)
    sampled_quiries = np.random.choice(unique_quiries, size = 50, replace = False)

    samples = df_examples[df_examples["query"] == sampled_quiries[0]][:10]
    for i in range(1, len(sampled_quiries)):
        tmp = df_examples[df_examples["query"] == sampled_quiries[i]]
        samples = pd.concat([samples, tmp[:min(10, len(tmp))]])

    sampled_dataset = pd.merge(
        samples,
        df_products,
        how='left',
        left_on=["product_locale", "product_id" ],
        right_on=["product_locale", "product_id" ]
    )

    sampled_dataset.to_parquet("./data/sampled_dataset.parquet")
    print(len(sampled_dataset))
