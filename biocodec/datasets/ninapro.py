import numpy as np, torch
import hydra, os, h5py, pickle
from torch.utils.data import Dataset
from tqdm import tqdm

from biocodec.model import load_codec


class NinaproDataset(Dataset):
    """
    Ninapro EMG Datasets from EMGBench
    """

    def __init__(
        self,
        root: str = None,
        config: dict = None,
        sr: int = 1000,
        task_type: str = "DB2",  # DB2, DB3, or DB5
        normalize: bool = True,
        folds: list = [0, 1, 2, 3, 4],
        transform=None,
    ):
        super().__init__()
        self.task_type = task_type
        self.normalize = normalize
        self.transform = transform
        self.config = config
        self.root = os.path.join(
            root or config.datasets.raw_path, f"Ninapro_{task_type}"
        )
        self.sr = sr

        self.codes_path = os.path.join(self.config.datasets.codes_path, task_type[-1])
        os.makedirs(self.codes_path, exist_ok=True)

        all_data, all_labels = [], []
        for this_fold in folds:
            codes_file = f"Ninapro{self.task_type}_{this_fold}.h5"
            if not os.path.exists(os.path.join(self.codes_path, codes_file)):
                self.preprocess(
                    codes_path=os.path.join(self.codes_path, codes_file),
                    testfold=this_fold + 1,
                )

            # Load pre-processed data
            self.h5_file = h5py.File(os.path.join(self.codes_path, codes_file), "r")
            all_data.extend(self.h5_file["emg_input"][:])
            all_labels.extend(self.h5_file["emg_label"][:])
            self.h5_file.close()

        self.data = np.stack(all_data, axis=0)
        self.labels = np.array(all_labels)

    def preprocess(self, codes_path, testfold):
        print(f"Preprocessing task: {self.task_type}, fold {testfold - 1}")
        proc_path = os.path.join(self.root, f"testfold_{testfold}.pkl")

        model = load_codec(self.config, is_emg=True)

        codes_data, proc_labels = [], []
        with open(proc_path, "rb") as f:
            fold_data = pickle.load(f)

        # Extract epochs around events
        for segment in tqdm(fold_data):
            this_emg, this_lab = segment

            if self.normalize:
                mu = this_emg.mean(axis=1, keepdims=True)
                sd = this_emg.std(axis=1, keepdims=True)
                this_emg = (this_emg - mu) / (sd + 1e-8)

            # Extract codes using codec model
            with torch.no_grad():
                this_emg = torch.from_numpy(this_emg)
                inp = this_emg.unsqueeze(1).cuda()
                enc_frames = model.encode(inp.float())
                # Extract codes in shape [C, n_q, T]
                codes = torch.cat([c for c, _ in enc_frames], dim=-1)
                # Permute to [C, T, n_q] for consistency
                codes_data.append(codes.permute(0, 2, 1).cpu())

            proc_labels.append(this_lab)

        # Stack and convert to numpy
        codes_data = torch.stack(codes_data, dim=0).cpu().numpy()
        proc_labels = np.array(proc_labels)

        print(f"Processed {len(codes_data)} trials")
        print(f"Data shape: {codes_data.shape}")
        print(f"Labels distribution: {np.bincount(proc_labels)}")

        if os.path.exists(codes_path):
            os.remove(codes_path)
        with h5py.File(codes_path, "w") as h5_file:
            h5_file.create_dataset("emg_input", data=codes_data)
            h5_file.create_dataset("emg_label", data=proc_labels)

        print(f"Saved preprocessed data to {codes_path}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        emg = torch.from_numpy(self.data[idx])
        if self.transform:
            emg = self.transform(emg)

        return emg, self.labels[idx], "None"


@hydra.main(config_path="../configs", config_name="ft_config", version_base=None)
def main(config):
    torch.backends.cudnn.enabled = False

    # Test both task types
    for task_type in ["DB2", "DB3", "DB5"]:
        dataset = NinaproDataset(
            config=config,
            task_type=task_type,
            folds=[0, 1, 2, 3, 4],
            normalize=False,
        )
        print("Dataset length:", len(dataset))

        emg, label, _ = dataset[0]
        print(f"Sample shape: {emg.shape}, Label: {label}")
        print(emg[2, ::5])


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    main()
