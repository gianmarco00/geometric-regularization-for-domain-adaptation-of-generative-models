# Source models

The two pretrained source VAEs that every LoRA adaptation in this repository starts from.

| Directory | Role | Training data | Trained with |
| --- | --- | --- | --- |
| `vae_mnist_lr_0.001_29_jul_1606_B_beta_1.7_LD_16` | **MNIST source model** | MNIST | `config/vae_mnist.yaml` |
| `vae_ellipsis_source_2` | **Ellipse source model** | `ellipsis_dataset` | `config/vae_ellipsis.yaml` |

Each directory holds `checkpoints/best.pt`, the checkpoint with the lowest validation loss.
The LoRA YAML files load it through `pretrained_model`.

The directory names are part of every adapted model's identity: the `pretrained_model` path is
hashed into the model ID that names each folder under `ablations/*/models`. Renaming a source
directory therefore assigns new IDs to all adapted models and stops the ablation runners from
reusing the saved results.
