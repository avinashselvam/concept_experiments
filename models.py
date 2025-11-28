import os

import lightning as L
import torch
from torch import Tensor, nn, optim, utils
from torchvision.transforms import ToTensor

LATENT_DIM = 128


class AutoEncoder(L.LightningModule):
    def __init__(self):
        super().__init__()
        encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.ReLU(),
        )
        fc1 = nn.Linear(256 * 4 * 4, LATENT_DIM)
        fc2 = nn.Linear(LATENT_DIM, 256 * 4 * 4)
        decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Sigmoid(),
        )
        self.encoder = encoder
        self.fc1 = fc1
        self.fc2 = fc2
        self.decoder = decoder

    def forward(self, x):
        return self._predict(x)

    def _predict(self, x):
        h1 = self.encoder(x).view(x.size(0), -1)
        z = self.fc1(h1)
        h2 = self.fc2(z).view(z.size(0), 256, 4, 4)
        x_hat = self.decoder(h2)
        return x_hat

    def training_step(self, batch, batch_idx):
        x = batch
        x_hat = self._predict(x)
        loss = nn.functional.mse_loss(x_hat, x)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x = batch
        x_hat = self._predict(x)
        loss = nn.functional.mse_loss(x_hat, x)
        self.log("val_loss", loss)
        return loss

    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=1e-3)
        return optimizer


class VariationalAutoEncoder(L.LightningModule):
    def __init__(self):
        super().__init__()
        encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.ReLU(),
        )
        fc_mu = nn.Linear(256 * 4 * 4, LATENT_DIM)
        fc_logvar = nn.Linear(256 * 4 * 4, LATENT_DIM)
        fc2 = nn.Linear(LATENT_DIM, 256 * 4 * 4)
        decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Sigmoid(),
        )
        self.encoder = encoder
        self.fc_mu = fc_mu
        self.fc_logvar = fc_logvar
        self.fc2 = fc2
        self.decoder = decoder
        self.beta = 0.1

    def forward(self, x):
        return self._predict(x)

    def _kl_div(self, mu, logvar):
        return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    def _predict(self, x):
        h1 = self.encoder(x).view(x.size(0), -1)
        mu = self.fc_mu(h1)
        logvar = self.fc_logvar(h1)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        h2 = self.fc2(z).view(z.size(0), 256, 4, 4)
        x_hat = self.decoder(h2)
        return x_hat, mu, logvar

    def training_step(self, batch, batch_idx):
        x = batch
        x_hat, mu, logvar = self._predict(x)
        beta = min(1.0, self.current_epoch / 50)
        recon_loss = nn.functional.mse_loss(x_hat, x)
        kl_loss = self._kl_div(mu, logvar) / (batch.size(0) * batch[0].numel())
        loss = recon_loss + beta * kl_loss
        self.log("train_loss", loss, on_epoch=True)
        self.log("recon_loss", recon_loss, on_epoch=True)
        self.log("kl_loss", kl_loss, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x = batch
        x_hat, mu, logvar = self._predict(x)
        beta = min(1.0, self.current_epoch / 50)
        recon_loss = nn.functional.mse_loss(x_hat, x)
        kl_loss = self._kl_div(mu, logvar) / (batch.size(0) * batch[0].numel())
        loss = recon_loss + beta * kl_loss
        self.log("val_loss", loss)
        return loss

    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=1e-3)
        return optimizer
