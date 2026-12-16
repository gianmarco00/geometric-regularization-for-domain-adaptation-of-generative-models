from pathlib import Path
import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split, ConcatDataset, Dataset, TensorDataset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

import medmnist
from medmnist import INFO

from .utils import get_repo_root

DATASET_ALIASES = {
    "fashionmnist": "fashion_mnist",
    "fmnist": "fashion_mnist",

    "organ_amnist": "organamnist",
    "organ-amnist": "organamnist",

    "pneumonia_mnist": "pneumoniamnist",
    "pneumonia-mnist": "pneumoniamnist",

    "ellipse_dataset": "ellipsis_dataset",
}


TORCHVISION_DATASETS = {
    "mnist": datasets.MNIST,
    "fashion_mnist": datasets.FashionMNIST,
    "kmnist": datasets.KMNIST,
}


MEDMNIST_DATASETS = {
    "organamnist",
    "pneumoniamnist",
}


TRANSFORMATION_IMPLEMENTATION_VERSION = 5
TRANSFORMED_DATASET_CACHE_VERSION = 5
ELLIPSIS_DATASET_VERSION = 7
EMNIST_DATASET_VERSION = 1
UPPER_EMNIST_DATASET_VERSION = 1

EMNIST_LETTERS = ("B", "G", "I", "L", "O", "Q", "S", "T", "Y", "Z")


class CorrectEMNISTOrientation:
    def __call__(self, image):
        return image.transpose(-2, -1).contiguous()


def affine_sample(image, theta):
    is_unbatched = image.ndim == 3
    images = image.unsqueeze(0) if is_unbatched else image
    theta = images.new_tensor(theta).unsqueeze(0).expand(len(images), -1, -1)
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    transformed = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return transformed[0] if is_unbatched else transformed


def dense_sample(image, grid):
    is_unbatched = image.ndim == 3
    images = image.unsqueeze(0) if is_unbatched else image
    grid = grid.unsqueeze(0).expand(len(images), -1, -1, -1)
    transformed = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return transformed[0] if is_unbatched else transformed


def identity_grid(image):
    height, width = image.shape[-2:]
    theta = image.new_tensor([[1, 0, 0], [0, 1, 0]]).unsqueeze(0)
    return F.affine_grid(theta, (1, image.shape[-3], height, width), align_corners=False)[0]


class FixedRotation:
    def __init__(self, degrees):
        self.degrees = float(degrees)
        self.intensity = self.degrees
        self.finite_difference_step = abs(self.degrees)

    def __call__(self, image):
        if self.degrees == 0:
            return image

        return TF.rotate(
            image,
            angle=self.degrees,
            interpolation=InterpolationMode.BILINEAR,
            expand=False,
            fill=0,
        )


class FixedHorizontalTranslation:
    def __init__(self, pixels):
        self.pixels = float(pixels)
        self.intensity = self.pixels
        self.finite_difference_step = abs(self.pixels)

    def __call__(self, image):
        if self.pixels == 0:
            return image

        return affine_sample(image, [[1, 0, -2 * self.pixels / image.shape[-1]], [0, 1, 0]])


class FixedVerticalTranslation:
    def __init__(self, pixels):
        self.pixels = float(pixels)
        self.intensity = self.pixels
        self.finite_difference_step = abs(self.pixels)

    def __call__(self, image):
        if self.pixels == 0:
            return image

        return affine_sample(image, [[1, 0, 0], [0, 1, -2 * self.pixels / image.shape[-2]]])


class FixedIsotropicScale:
    def __init__(self, scale):
        self.scale = float(scale)

        if self.scale <= 0:
            raise ValueError("Scale must be positive.")

        self.intensity = self.scale
        self.finite_difference_step = abs(math.log(self.scale))

    def __call__(self, image):
        if self.scale == 1:
            return image

        return TF.affine(image, angle=0, translate=[0, 0], scale=self.scale, shear=[0.0, 0.0], interpolation=InterpolationMode.BILINEAR, fill=0)


class FixedAspectRatioDeformation:
    def __init__(self, horizontal_scale):
        self.horizontal_scale = float(horizontal_scale)

        if self.horizontal_scale <= 0:
            raise ValueError("Aspect-ratio scale must be positive.")

        self.intensity = self.horizontal_scale
        self.finite_difference_step = abs(math.log(self.horizontal_scale))

    def __call__(self, image):
        if self.horizontal_scale == 1:
            return image

        return affine_sample(image, [[1 / self.horizontal_scale, 0, 0], [0, self.horizontal_scale, 0]])


class FixedDiagonalShear:
    def __init__(self, coefficient):
        self.coefficient = float(coefficient)
        self.degrees = math.degrees(math.atan(self.coefficient))
        self.intensity = self.coefficient
        self.finite_difference_step = abs(self.coefficient)

    def __call__(self, image):
        if self.coefficient == 0:
            return image

        return TF.affine(image, angle=0, translate=[0, 0], scale=1.0, shear=[self.degrees, 0.0], interpolation=InterpolationMode.BILINEAR, fill=0)


class FixedVerticalShear:
    def __init__(self, coefficient):
        self.coefficient = float(coefficient)
        self.degrees = math.degrees(math.atan(self.coefficient))
        self.intensity = self.coefficient
        self.finite_difference_step = abs(self.coefficient)

    def __call__(self, image):
        if self.coefficient == 0:
            return image

        return TF.affine(image, angle=0, translate=[0, 0], scale=1.0, shear=[0.0, self.degrees], interpolation=InterpolationMode.BILINEAR, fill=0)


class FixedGaussianBlur:
    def __init__(self, sigma):
        self.sigma = float(sigma)

        if self.sigma < 0:
            raise ValueError("Gaussian-blur sigma must be nonnegative.")

        self.intensity = self.sigma
        self.finite_difference_step = self.sigma

    def __call__(self, image):
        if self.sigma == 0:
            return image

        max_kernel_size = 2 * min(image.shape[-2:]) - 1
        kernel_size = min(2 * math.ceil(3 * self.sigma) + 1, max_kernel_size)
        return TF.gaussian_blur(image, kernel_size=[kernel_size, kernel_size], sigma=[self.sigma, self.sigma])


class FixedContrast:
    def __init__(self, factor):
        self.factor = float(factor)

        if self.factor <= 0:
            raise ValueError("Contrast factor must be positive.")

        self.intensity = self.factor
        self.finite_difference_step = abs(math.log(self.factor))

    def __call__(self, image):
        if self.factor == 1:
            return image

        return TF.adjust_contrast(image, self.factor)


class FixedGammaCorrection:
    def __init__(self, gamma):
        self.gamma = float(gamma)

        if self.gamma <= 0:
            raise ValueError("Gamma must be positive.")

        self.intensity = self.gamma
        self.finite_difference_step = abs(math.log(self.gamma))

    def __call__(self, image):
        if self.gamma == 1:
            return image

        return image.clamp_min(0).pow(self.gamma)


class FixedBlendTransformation:
    def __init__(self, intensity):
        self.intensity = float(intensity)

        if not 0 <= self.intensity <= 1:
            raise ValueError("Blend intensity must be in [0, 1].")

        self.finite_difference_step = self.intensity

    def endpoint(self, image):
        raise NotImplementedError

    def __call__(self, image):
        if self.intensity == 0:
            return image

        return torch.lerp(image, self.endpoint(image), self.intensity)


class FixedBinarization(FixedBlendTransformation):
    def endpoint(self, image):
        return (image >= 0.5).to(image.dtype)


class FixedSharpen(FixedBlendTransformation):
    def endpoint(self, image):
        blurred = F.avg_pool2d(F.pad(image, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
        return (2 * image - blurred).clamp(0, 1)


class FixedVignette(FixedBlendTransformation):
    def endpoint(self, image):
        grid = identity_grid(image)
        radius = torch.sqrt(grid[..., 0].square() + grid[..., 1].square())
        return image * (1 - radius / radius.max()).clamp_min(0)


class FixedWave:
    def __init__(self, amplitude, vertical=False):
        self.amplitude = float(amplitude)
        self.vertical = vertical
        self.intensity = self.amplitude
        self.finite_difference_step = abs(self.amplitude)

    def __call__(self, image):
        if self.amplitude == 0:
            return image

        height, width = image.shape[-2:]
        grid = identity_grid(image)

        if self.vertical:
            grid[..., 1] -= 2 * self.amplitude * torch.sin(math.pi * grid[..., 0]) / height
        else:
            grid[..., 0] -= 2 * self.amplitude * torch.sin(math.pi * grid[..., 1]) / width

        return dense_sample(image, grid)


class FixedPerspective:
    def __init__(self, coefficient, vertical=False):
        self.coefficient = float(coefficient)
        self.vertical = vertical

        if abs(self.coefficient) >= 1:
            raise ValueError("Perspective coefficient must be in (-1, 1).")

        self.intensity = self.coefficient
        self.finite_difference_step = abs(self.coefficient)

    def __call__(self, image):
        if self.coefficient == 0:
            return image

        grid = identity_grid(image)

        if self.vertical:
            grid[..., 1] /= 1 + self.coefficient * grid[..., 0]
        else:
            grid[..., 0] /= 1 + self.coefficient * grid[..., 1]

        return dense_sample(image, grid)


class FixedSwirl:
    def __init__(self, intensity):
        self.intensity = float(intensity)

        if not 0 <= self.intensity <= 1:
            raise ValueError("Swirl intensity must be in [0, 1].")

        self.finite_difference_step = self.intensity

    def __call__(self, image):
        if self.intensity == 0:
            return image

        grid = identity_grid(image)
        x, y = grid[..., 0].clone(), grid[..., 1].clone()
        radius = torch.sqrt((x.square() + y.square()) / 2).clamp(max=1)
        angle = 2 * math.pi * self.intensity * (1 - radius)
        grid[..., 0] = torch.cos(angle) * x - torch.sin(angle) * y
        grid[..., 1] = torch.sin(angle) * x + torch.cos(angle) * y
        return dense_sample(image, grid)


class FixedRadialBulge:
    def __init__(self, intensity):
        self.intensity = float(intensity)

        if not 0 <= self.intensity <= 1:
            raise ValueError("Radial-bulge intensity must be in [0, 1].")

        self.finite_difference_step = self.intensity

    def __call__(self, image):
        if self.intensity == 0:
            return image

        grid = identity_grid(image)
        radius = torch.sqrt((grid[..., 0].square() + grid[..., 1].square()) / 2).clamp(max=1)
        grid *= (1 - self.intensity * (1 - radius)).unsqueeze(-1)
        return dense_sample(image, grid)


class FixedStrokeThickness:
    def __init__(self, intensity):
        self.intensity = float(intensity)

        if abs(self.intensity) > 1:
            raise ValueError("Stroke-thickness intensity must be in [-1, 1].")

        self.direction = 1 if self.intensity >= 0 else -1
        self.strength = abs(self.intensity)
        self.finite_difference_step = self.strength

    def __call__(self, image):
        if self.strength == 0:
            return image

        if self.direction == 1:
            modified_image = F.max_pool2d(image, kernel_size=3, stride=1, padding=1)
        else:
            padded_image = F.pad(image, (1, 1, 1, 1), value=0)
            modified_image = -F.max_pool2d(-padded_image, kernel_size=3, stride=1)

        return torch.lerp(image, modified_image, self.strength)


class FixedRandomDirectionPerturbation:
    def __init__(self, direction_index, intensity, direction_seed=0):
        self.direction_index = int(direction_index)
        self.intensity = float(intensity)
        self.direction_seed = int(direction_seed)
        self.finite_difference_step = abs(self.intensity)

    def __call__(self, image):
        if self.intensity == 0:
            return image

        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.direction_seed + self.direction_index)

        direction = torch.randn(image.shape[-3:], generator=generator)
        direction = direction / direction.square().mean().sqrt()
        direction = direction.to(device=image.device, dtype=image.dtype)

        return image + self.intensity * direction


def create_dataset_transformation(transformation_type, intensity, direction_seed=0):
    transformation_type = transformation_type.lower()

    if transformation_type.startswith("random_direction_"):
        direction_index = int(transformation_type.rsplit("_", 1)[1])
        return FixedRandomDirectionPerturbation(direction_index, intensity, direction_seed)

    if transformation_type == "horizontal_translation":
        return FixedHorizontalTranslation(pixels=intensity)

    if transformation_type == "vertical_translation":
        return FixedVerticalTranslation(pixels=intensity)

    if transformation_type == "rotation":
        return FixedRotation(degrees=intensity)

    if transformation_type == "isotropic_scale":
        return FixedIsotropicScale(scale=intensity)

    if transformation_type == "aspect_ratio_deformation":
        return FixedAspectRatioDeformation(horizontal_scale=intensity)

    if transformation_type == "diagonal_shear":
        return FixedDiagonalShear(coefficient=intensity)

    if transformation_type == "vertical_shear":
        return FixedVerticalShear(coefficient=intensity)

    if transformation_type == "gaussian_blur":
        return FixedGaussianBlur(sigma=intensity)

    if transformation_type == "contrast":
        return FixedContrast(factor=intensity)

    if transformation_type == "gamma_correction":
        return FixedGammaCorrection(gamma=intensity)

    if transformation_type == "stroke_thickness":
        return FixedStrokeThickness(intensity=intensity)

    if transformation_type == "binarization":
        return FixedBinarization(intensity=intensity)

    if transformation_type == "sharpen":
        return FixedSharpen(intensity=intensity)

    if transformation_type == "vignette":
        return FixedVignette(intensity=intensity)

    if transformation_type == "horizontal_wave":
        return FixedWave(amplitude=intensity)

    if transformation_type == "vertical_wave":
        return FixedWave(amplitude=intensity, vertical=True)

    if transformation_type == "perspective":
        return FixedPerspective(coefficient=intensity)

    if transformation_type == "vertical_perspective":
        return FixedPerspective(coefficient=intensity, vertical=True)

    if transformation_type == "swirl":
        return FixedSwirl(intensity=intensity)

    if transformation_type == "radial_bulge":
        return FixedRadialBulge(intensity=intensity)

    raise ValueError(
        f"Unsupported dataset transformation: {transformation_type}"
    )


def create_dataset(config, dataset_name, train):
    dataset_name = dataset_name.lower()
    dataset_name = DATASET_ALIASES.get(
        dataset_name,
        dataset_name,
    )

    dataset_dir = config["paths"]["dataset_dir"]
    repo_root = get_repo_root()
    dataset_dir = Path(repo_root / dataset_dir)

    expected_shape = tuple(
        config["dataset"]["shape"]
    )

    if dataset_name in TORCHVISION_DATASETS:
        dataset = create_torchvision_dataset(
            dataset_class=TORCHVISION_DATASETS[dataset_name],
            dataset_dir=dataset_dir,
            train=train,
            transform=create_transform(dataset_name),
        )

    elif dataset_name in {"emnist", "upper_emnist"}:
        dataset = create_emnist_dataset(
            dataset_dir=dataset_dir,
            train=train,
            transform=create_transform(dataset_name),
            uppercase_only=dataset_name == "upper_emnist",
        )

    elif dataset_name in MEDMNIST_DATASETS:
        dataset = create_medmnist_dataset(
            dataset_name=dataset_name,
            dataset_dir=dataset_dir,
            train=train,
            transform=create_transform(dataset_name),
        )

    elif dataset_name == "ellipsis_dataset":
        dataset = create_ellipsis_dataset(
            train=train,
            seed=config["seed"],
        )

    else:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}"
        )

    if config["model"]["name"] == "vae" and config["loss"]["log_prob_function"].lower() == "continuous_bernoulli":
        dequantization_seed = config["seed"] + (0 if train else 1_000_000)
        dataset = UniformDequantizedDataset(dataset=dataset, seed=dequantization_seed)

    actual_shape = tuple(dataset[0][0].shape)

    if actual_shape != expected_shape:
        raise ValueError(
            f"Config file contains wrong data shape. "
            f"Expected {expected_shape}, got {actual_shape}."
        )

    return dataset


def create_train_validation_datasets(config, dataset_name):
    dataset = create_dataset(
        config=config,
        dataset_name=dataset_name,
        train=True,
    )

    train_split = config["dataset"]["train_split"]
    train_size = int(train_split * len(dataset))
    validation_size = len(dataset) - train_size

    generator = torch.Generator().manual_seed(config["seed"])

    train_dataset, validation_dataset = random_split(
        dataset,
        [train_size, validation_size],
        generator=generator,
    )

    return train_dataset, validation_dataset


def resolve_target_dataset(config, target_config):
    source_name = config["dataset"]["name"].lower()
    if target_config is None:
        return config, source_name, None

    target_name = target_config.get("name", "").lower()
    target_name = DATASET_ALIASES.get(target_name, target_name)
    supported_datasets = set(TORCHVISION_DATASETS) | MEDMNIST_DATASETS | {
        "emnist", "upper_emnist", "ellipsis_dataset",
    }
    if target_name in supported_datasets:
        dataset_config = {**config["dataset"], "name": target_name}
        dataset_config.update({
            key: target_config[key]
            for key in ("train", "train_split", "shape") if key in target_config
        })
        if tuple(dataset_config["shape"]) != tuple(config["dataset"]["shape"]):
            raise ValueError("The target dataset shape must match the source model's input shape.")
        return {**config, "dataset": dataset_config}, target_name, None

    if "type" not in target_config or "intensity" not in target_config:
        raise ValueError(
            f"Unknown target dataset: {target_name!r}. Select a supported dataset "
            "or supply type and intensity for a transformed source dataset."
        )
    return config, source_name, target_config


def create_training_dataloaders(config, transformation_config=None):
    dataset_config, dataset_name, transformation_config = resolve_target_dataset(
        config, transformation_config,
    )

    if transformation_config is None:
        train_dataset, validation_dataset = create_train_validation_datasets(
            config=dataset_config,
            dataset_name=dataset_name,
        )
    else:
        train_dataset, validation_dataset = create_transformed_datasets(
            config=dataset_config,
            dataset_name=dataset_name,
            transformation_config=transformation_config,
        )

    dataloader_config = config["dataloader"]

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=dataloader_config["batch_size"],
        shuffle=dataloader_config["shuffle_train"],
        num_workers=dataloader_config["num_workers"],
    )

    validation_dataloader = DataLoader(
        validation_dataset,
        batch_size=dataloader_config["batch_size"],
        shuffle=dataloader_config["shuffle_validation"],
        num_workers=dataloader_config["num_workers"],
    )

    return train_dataloader, validation_dataloader


def create_testing_dataloaders(config, transformation_config=None):
    dataset_config, dataset_name, transformation_config = resolve_target_dataset(
        config, transformation_config,
    )

    if transformation_config is None:
        test_dataset = create_dataset(
            config=dataset_config,
            dataset_name=dataset_name,
            train=False,
        )
    else:
        test_dataset = create_transformed_datasets(
            config=dataset_config,
            dataset_name=dataset_name,
            transformation_config=transformation_config,
            split="test",
        )

    dataloader_config = config["scoring"]["dataloader"]
    return DataLoader(
        test_dataset,
        batch_size=dataloader_config["batch_size"],
        shuffle=False,
        num_workers=dataloader_config["num_workers"],
    )


def materialize_transformed_dataset(dataset, transformation):
    images = []
    labels = []

    with torch.no_grad():
        for image, label in dataset:
            transformed_image = transformation(image)
            images.append(transformed_image.detach().cpu())
            labels.append(torch.as_tensor(label).detach().cpu())

    if not images:
        raise ValueError("Cannot materialize an empty dataset.")

    return TensorDataset(
        torch.stack(images),
        torch.stack(labels),
    )


def create_transformed_datasets(
    config,
    dataset_name,
    transformation_config,
    split="train_validation",
):
    dataset_name = dataset_name.lower()
    dataset_name = DATASET_ALIASES.get(
        dataset_name,
        dataset_name,
    )

    transformation_type = transformation_config["type"].lower()
    intensity = float(transformation_config["intensity"])

    dataset_dir = get_repo_root() / Path(config["paths"]["dataset_dir"])
    train_split = float(config["dataset"]["train_split"])
    seed = int(config["seed"])

    cache_version = f"version_{TRANSFORMED_DATASET_CACHE_VERSION}"
    if dataset_name == "ellipsis_dataset":
        cache_version += f"_ellipsis_{ELLIPSIS_DATASET_VERSION}"
    elif dataset_name == "emnist":
        cache_version += f"_emnist_{EMNIST_DATASET_VERSION}"
    elif dataset_name == "upper_emnist":
        cache_version += f"_upper_emnist_{UPPER_EMNIST_DATASET_VERSION}"

    cache_dir = (
        dataset_dir
        / "transformed"
        / dataset_name
        / f"{transformation_type}_intensity_{intensity:g}"
        / cache_version
        / f"seed_{seed}_split_{train_split:g}"
    )

    train_path = cache_dir / "train.pt"
    validation_path = cache_dir / "validation.pt"
    test_path = cache_dir / "test.pt"

    metadata = {
        "cache_version": TRANSFORMED_DATASET_CACHE_VERSION,
        "dataset_name": dataset_name,
        "transformation_type": transformation_type,
        "intensity": intensity,
        "interpolation": "bilinear",
        "fill": 0,
        "expand": False,
        "seed": seed,
        "train_split": train_split,
    }

    train_metadata = {**metadata, "split": "train"}
    validation_metadata = {**metadata, "split": "validation"}
    test_metadata = {**metadata, "split": "test"}
    transformation = create_dataset_transformation(
        transformation_type=transformation_type,
        intensity=intensity,
    )

    if split == "test":
        if test_path.exists():
            return load_tensor_dataset(test_path, test_metadata)

        test_dataset = create_dataset(
            config=config,
            dataset_name=dataset_name,
            train=False,
        )
        transformed_test_dataset = materialize_transformed_dataset(
            dataset=test_dataset,
            transformation=transformation,
        )
        save_tensor_dataset(
            dataset=transformed_test_dataset,
            path=test_path,
            metadata=test_metadata,
        )
        return transformed_test_dataset

    if split != "train_validation":
        raise ValueError(f"Unsupported transformed dataset split: {split}")

    if train_path.exists() and validation_path.exists():
        return (
            load_tensor_dataset(train_path, train_metadata),
            load_tensor_dataset(validation_path, validation_metadata),
        )

    train_dataset, validation_dataset = create_train_validation_datasets(
        config=config,
        dataset_name=dataset_name,
    )

    transformed_train_dataset = materialize_transformed_dataset(
        dataset=train_dataset,
        transformation=transformation,
    )
    transformed_validation_dataset = materialize_transformed_dataset(
        dataset=validation_dataset,
        transformation=transformation,
    )

    save_tensor_dataset(
        dataset=transformed_train_dataset,
        path=train_path,
        metadata=train_metadata,
    )
    save_tensor_dataset(
        dataset=transformed_validation_dataset,
        path=validation_path,
        metadata=validation_metadata,
    )

    return transformed_train_dataset, transformed_validation_dataset


create_transformed_train_validation_datasets = create_transformed_datasets


def save_tensor_dataset(dataset, path, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")

    torch.save(
        {
            "images": dataset.tensors[0],
            "labels": dataset.tensors[1],
            "metadata": metadata,
        },
        temporary_path,
    )
    temporary_path.replace(path)


def load_tensor_dataset(path, expected_metadata):
    cached_dataset = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if cached_dataset["metadata"] != expected_metadata:
        raise ValueError(
            f"Cached transformed dataset metadata does not match: {path}"
        )

    return TensorDataset(
        cached_dataset["images"],
        cached_dataset["labels"],
    )


def create_transform(dataset_name):
    if dataset_name in {"emnist", "upper_emnist"}:
        return transforms.Compose([
            transforms.ToTensor(),
            CorrectEMNISTOrientation(),
        ])

    supported_datasets = (
        set(TORCHVISION_DATASETS)
        | MEDMNIST_DATASETS
    )

    if dataset_name not in supported_datasets:
        raise ValueError(
            f"Unsupported transform for dataset: {dataset_name}"
        )

    return transforms.ToTensor()

def create_ellipsis_dataset(train, seed):
    num_images = 5000 if train else 1000
    generator = torch.Generator().manual_seed(seed + (0 if train else 1_000_000))
    sizes = 0.5 + 0.6 * torch.rand(num_images, generator=generator)
    thicknesses = 0.8 + 5.2 * torch.rand(num_images, generator=generator)
    slopes = -0.05 + 0.1 * torch.rand(num_images, generator=generator)
    cosines = torch.rsqrt(1 + slopes.square())
    sines = slopes * cosines
    horizontal_radii, vertical_radii = 10 * sizes, 5 * sizes

    half_widths = torch.sqrt((horizontal_radii * cosines).square() + (vertical_radii * sines).square())
    half_heights = torch.sqrt((horizontal_radii * sines).square() + (vertical_radii * cosines).square())
    centers_x = (2 * torch.rand(num_images, generator=generator) - 1) * (13 - half_widths)
    centers_y = (2 * torch.rand(num_images, generator=generator) - 1) * (13 - half_heights)

    resolution = 8
    coordinates = (torch.arange(28 * resolution) + 0.5) / resolution - 14
    y, x = torch.meshgrid(coordinates, coordinates, indexing="ij")
    images = []
    for start in range(0, num_images, 100):
        batch = slice(start, start + 100)
        thickness = thicknesses[batch, None, None]
        horizontal_radius = horizontal_radii[batch, None, None]
        vertical_radius = vertical_radii[batch, None, None]
        dx, dy = x - centers_x[batch, None, None], y - centers_y[batch, None, None]
        cosine, sine = cosines[batch, None, None], sines[batch, None, None]
        x_squared = (cosine * dx + sine * dy).square()
        y_squared = (cosine * dy - sine * dx).square()
        outer_ellipse = x_squared / horizontal_radius.square() + y_squared / vertical_radius.square() <= 1
        inner_width = (horizontal_radius - thickness).clamp_min(1e-4)
        inner_height = (vertical_radius - thickness).clamp_min(1e-4)
        inner_ellipse = (thickness < vertical_radius) & (x_squared / inner_width.square() + y_squared / inner_height.square() < 1)
        ellipses = (outer_ellipse & ~inner_ellipse).float().unsqueeze(1)
        images.append(F.avg_pool2d(ellipses, kernel_size=resolution))

    labels = torch.zeros(num_images, dtype=torch.long)
    return TensorDataset(torch.cat(images), labels)


def create_torchvision_dataset(
    dataset_class,
    dataset_dir,
    train,
    transform,
):
    processed_dir = (
        dataset_dir
        / dataset_class.__name__
        / "processed"
    )

    download_needed = not (
        (processed_dir / "training.pt").exists()
        and (processed_dir / "test.pt").exists()
    )

    return dataset_class(
        root=dataset_dir,
        train=train,
        download=download_needed,
        transform=transform,
    )


def create_emnist_dataset(dataset_dir, train, transform, uppercase_only=False):
    dataset = datasets.EMNIST(
        root=dataset_dir,
        split="byclass" if uppercase_only else "letters",
        train=train,
        download=True,
        transform=transform,
    )

    label_map = torch.full((len(dataset.classes),), -1, dtype=torch.long)
    for label, letter in enumerate(EMNIST_LETTERS):
        source_letter = letter if uppercase_only else letter.lower()
        label_map[dataset.classes.index(source_letter)] = label
    targets = label_map[dataset.targets]
    selected = targets >= 0
    dataset.data = dataset.data[selected]
    dataset.targets = targets[selected]
    dataset.classes = list(EMNIST_LETTERS)
    return dataset


def create_medmnist_dataset(
    dataset_name,
    dataset_dir,
    train,
    transform,
):
    dataset_class = getattr(
        medmnist,
        INFO[dataset_name]["python_class"],
    )

    if train:
        train_dataset = dataset_class(
            split="train",
            root=dataset_dir,
            download=True,
            transform=transform,
        )

        validation_dataset = dataset_class(
            split="val",
            root=dataset_dir,
            download=True,
            transform=transform,
        )

        return ConcatDataset([
            train_dataset,
            validation_dataset,
        ])

    return dataset_class(
        split="test",
        root=dataset_dir,
        download=True,
        transform=transform,
    )


class UniformDequantizedDataset(Dataset):
    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.seed = seed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        image = sample[0]

        generator = torch.Generator()
        generator.manual_seed(self.seed + index)

        noise = torch.rand(
            image.shape,
            generator=generator,
            dtype=image.dtype,
        )

        noise = noise.clamp_min(torch.finfo(image.dtype).eps)

        image = (image * 255.0 + noise) / 256.0

        return (image, *sample[1:])
