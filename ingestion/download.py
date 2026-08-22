import os
import logging
from beir import util
from beir.datasets.data_loader import GenericDataLoader

logging.basicConfig(level=logging.INFO)

def download_and_load_dataset(dataset_name="scifact", data_dir="./data/datasets"):
    """
    Downloads a BEIR dataset and loads it.
    """
    os.makedirs(data_dir, exist_ok=True)
    
    url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip".format(dataset_name)
    out_dir = os.path.join(data_dir, dataset_name)
    
    if not os.path.exists(out_dir):
        logging.info(f"Downloading {dataset_name} dataset...")
        data_path = util.download_and_unzip(url, data_dir)
    else:
        logging.info(f"Dataset {dataset_name} already exists at {out_dir}")
        data_path = out_dir
        
    logging.info("Loading dataset...")
    corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split="test")
    
    logging.info(f"Loaded {len(corpus)} documents, {len(queries)} queries, {len(qrels)} qrels")
    
    return corpus, queries, qrels

if __name__ == "__main__":
    download_and_load_dataset()
