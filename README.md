01_sample_dataset.py contains the steps I followed to sample the dataset per instructions. You don't need to run it (if you want to run it you would need to download the original parquet files), and have set a seed for reproducability. The sampled dataset is in the data folder.

02_ingest.py creates the hypotheses per query. Since it will download the embedding model, and create the embeddings it will take time to run but you don't need to run it since the hypotheses are saved in hypotheses.pkl file.

03_evaluate.py constructs the ground truth and evaluates the hypotheses for the desired metrics. This is a "light" script and you would just need langchain Document class. 

utils.py has some helper functions used by the above scripts.

Files have comments explaining some decisions. 

requirements.txt contains the packages I used. 