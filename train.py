import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from torch.utils.data import DataLoader, random_split

from dataset import MetFaceProcessed
from models import AutoEncoder, VariationalAutoEncoder
from utils import show_interpolated, show_reconstructions

wandb_logger = WandbLogger(project="Metface")

dataset = MetFaceProcessed("processed")

checkpoint_cb = ModelCheckpoint(
    dirpath="checkpoints_vae/",
    filename="epoch={epoch}-val_loss={val_loss:.2f}",
    save_top_k=1,
    monitor="val_loss",
    mode="min",
)


n = len(dataset)
n_train = int(0.8 * n)
n_val = int(0.1 * n)
n_test = n - n_train - n_val
train_ds, val_ds, test_ds = random_split(dataset, [n_train, n_val, n_test])

train_dl = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4)
val_dl = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=1)
test_dl = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=4)

if __name__ == "__main__":
    # model = AutoEncoder()
    # trainer = L.Trainer(max_epochs=30, logger=wandb_logger, callbacks=[checkpoint_cb])
    # trainer.fit(model, train_dl, val_dl)

    # model = AutoEncoder.load_from_checkpoint("selected/ae.ckpt")
    # show_reconstructions(model, val_dl)

    ae = AutoEncoder.load_from_checkpoint("selected/ae.ckpt").eval()
    vae = VariationalAutoEncoder.load_from_checkpoint("selected/vae.ckpt").eval()

    show_interpolated(ae, vae, val_dl)
