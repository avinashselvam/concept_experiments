import matplotlib.pyplot as plt
import torch
import torchvision


def show_reconstructions(model, val_dl):
    model.eval()
    device = next(model.parameters()).device

    batch = next(iter(val_dl))[:8].to(device)
    with torch.no_grad():
        recon = model(batch)

    batch_cpu = batch.cpu()
    recon_cpu = recon.cpu()

    fig, ax = plt.subplots(8, 2, figsize=(4, 16))
    for i in range(8):
        ax[i][0].imshow(batch_cpu[i].permute(1, 2, 0))
        ax[i][1].imshow(recon_cpu[i].permute(1, 2, 0))
        ax[i][0].axis("off")
        ax[i][1].axis("off")

    plt.tight_layout()
    plt.show()


def interpolate(z1, z2, steps=8):
    t = torch.linspace(0, 1, steps).unsqueeze(1).to(z1.device)
    return (1 - t) * z1 + t * z2


def show_interpolated(ae, vae, val_dl, steps=8):
    # ae = AutoEncoder.load_from_checkpoint("selected/ae.ckpt").eval()
    # vae = VariationalAutoEncoder.load_from_checkpoint("selected/vae.ckpt").eval()

    device = next(ae.parameters()).device

    batch = next(iter(val_dl)).to(device)  # full batch
    B = batch.size(0)

    all_rows = []

    with torch.no_grad():
        # AE
        h = ae.encoder(batch).view(B, -1)
        z_ae = ae.fc1(h)

        for i in range(B - 1):
            mids = interpolate(z_ae[i], z_ae[i + 1], steps)
            imgs = ae.decoder(ae.fc2(mids).view(steps, 256, 4, 4))
            all_rows.append(imgs)

        # VAE
        h = vae.encoder(batch).view(B, -1)
        mu = vae.fc_mu(h)

        for i in range(B - 1):
            mids = interpolate(mu[i], mu[i + 1], steps)
            imgs = vae.decoder(vae.fc2(mids).view(steps, 256, 4, 4))
            all_rows.append(imgs)

    # stack rows → (rows*steps, C, H, W)
    imgs = torch.cat(all_rows, dim=0).clamp(0, 1).cpu()
    grid = torchvision.utils.make_grid(imgs, nrow=steps)

    plt.imshow(grid.permute(1, 2, 0))
    plt.axis("off")
    plt.show()
