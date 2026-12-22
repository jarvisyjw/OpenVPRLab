# ----------------------------------------------------------------------------
# Copyright (c) 2024 Amar Ali-bey
#
# OpenVPRLab: https://github.com/amaralibey/OpenVPRLab
#
# Licensed under the MIT License. See LICENSE file in the project root.
# ----------------------------------------------------------------------------

import torch
import lightning as L
from torch.utils.data.dataloader import DataLoader
from torchvision.transforms import v2  as T2

from src.dataloaders.train.gsv_cities import GSVCitiesDataset
# from src.utils import config_manager
from src.utils import config_manager
from src.dataloaders.valid.mapillary_sls import MapillarySLSDataset
from src.dataloaders.valid.msls_challenge import MSLSChallengeDataset
from src.dataloaders.valid.pittsburgh import PittsburghDataset
from src.dataloaders.valid.utm_folder import UTMFolderDataset, is_utm_folder
from src.dataloaders.inference import ImagePathDataset

# Match radius in metres of the UTM-folder test sets; 25 m unless listed here.
# Baidu Mall is indoors and uses 10 m, as in AnyLoc.
POSITIVE_DISTANCE = {"baidu": 10.0}

class VPRDataModule(L.LightningDataModule):
    """
    A DataModule for Visual Place Recognition (VPR) tasks.

    This Pytorch Lightning DataModule implementation encapsulates the dataset preparation
    and data-loading code for VPR tasks. It supports GSV-cities and several validation datasets.

    Attributes:
        batch_size: Number of places per batch.
        img_per_place: Number of images per place.
        shuffle_all: If True, shuffles all the data, else shuffle in-city only.
        train_image_size: Tuple indicating the size of training images (height, width).
        val_image_size: Tuple indicating the size of validation images (height, width). Default is None. meaning use the same as train_image_size. 
        num_workers: Number of worker processes for data loading.
        cities: List of cities to be included in the training dataset (specific to GSV-Cities).
        mean_std: Dictionary indicating the mean and standard deviation of the dataset for normalization.
        batch_sampler: A custom sampler for drawing batches of data.
        random_sample_from_each_place: If True, randomly samples images from each place.
        val_set_names: List of names of validation sets to use.
    """

    def __init__(
        self,
        train_set_name="gsv-cities",
        cities=["Osaka"],
        train_image_size=(224, 224),
        batch_size=60,
        img_per_place=4,
        shuffle_all=False,
        random_sample_from_each_place=True,
        val_set_names=["pitts30k_val", "msls_val"],
        val_image_size=None,
        num_workers=4,
        batch_sampler=None,
        mean_std={"mean":[0.485, 0.456, 0.406], "std":[0.229, 0.224, 0.225]},
        inference_input=None,
        inference_recursive=True,
    ):
        super().__init__()
        self.train_set_name = train_set_name
        self.batch_size = batch_size
        self.img_per_place = img_per_place
        self.shuffle_all = shuffle_all
        self.train_image_size = train_image_size
        self.val_image_size = val_image_size if val_image_size is not None else train_image_size
        self.num_workers = num_workers
        self.batch_sampler = batch_sampler
        self.cities = cities
        self.mean_std = mean_std
        self.random_sample_from_each_place = random_sample_from_each_place
        self.val_set_names = val_set_names
        self.inference_input = inference_input
        self.inference_recursive = inference_recursive

        # Paths are resolved lazily so inference does not require training data.
        self.train_set_path = None
        self.val_set_paths = {}
        
        # Define the train transformations
        self.train_transform = T2.Compose([
            T2.ToImage(),  # Convert to tensor, only needed if you had a PIL image
            T2.Resize(size=self.train_image_size, interpolation=T2.InterpolationMode.BICUBIC, antialias=True),
            T2.RandAugment(num_ops=3, magnitude=15, interpolation=T2.InterpolationMode.BILINEAR),
            T2.ToDtype(torch.float32, scale=True),
        ])

        # Define the validation transformations
        self.val_transform = T2.Compose([
            T2.ToImage(),
            T2.Resize(size=self.val_image_size, interpolation=T2.InterpolationMode.BICUBIC, antialias=True),
            T2.ToDtype(torch.float32, scale=True),
        ])

        self.train_dataset = None
        self.val_datasets = None
        self.predict_dataset = None
        
    def setup(self, stage=None):
        if stage in (None, "fit"):
            self.train_dataset = self._get_train_dataset()
            self.val_datasets = [self._get_val_dataset(ds_name) for ds_name in self.val_set_names]
        if stage in ("validate", "test"):
            self.val_datasets = [self._get_val_dataset(ds_name) for ds_name in self.val_set_names]
        if stage == "predict":
            if self.inference_input is None:
                raise ValueError("inference_input is required for predict mode")
            self.predict_dataset = ImagePathDataset(
                self.inference_input,
                input_transform=self.val_transform,
                recursive=self.inference_recursive,
            )
               
    def train_dataloader(self):
        # the reason we are using `_get_train_dataset` here is because
        # sometimes we want to shuffle the data (in-city only) at each epoch
        # which can only be done when loading the dataset's dataframes
        self.train_dataset = self._get_train_dataset()
        
        if self.batch_sampler is not None:
            return DataLoader(
                dataset=self.train_dataset,
                num_workers=self.num_workers,
                batch_sampler=self.batch_sampler,
                pin_memory=True,
            )
        return DataLoader(
            dataset=self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            drop_last=False,
            pin_memory=True,
            shuffle=self.shuffle_all,
        )

    def val_dataloader(self):
        val_dataloaders = []
        for i,dataset in enumerate(self.val_datasets):
            dl = DataLoader(
                    dataset=dataset,
                    batch_size=self.batch_size,
                    # batch_size=1,
                    num_workers=self.num_workers,
                    drop_last=False,
                    pin_memory=True,
                    shuffle=False
                )
            val_dataloaders.append(dl)
        return val_dataloaders

    def test_dataloader(self):
        return self.val_dataloader()

    def predict_dataloader(self):
        if self.predict_dataset is None:
            raise RuntimeError("Call setup('predict') before predict_dataloader()")
        return DataLoader(
            dataset=self.predict_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            drop_last=False,
            pin_memory=True,
            shuffle=False,
        )
    
    def _get_train_dataset(self):
        if self.train_set_path is None:
            self.train_set_path = config_manager.get_dataset_path(
                dataset_name=self.train_set_name,
                dataset_type="train",
            )
        hard_mining = False
        if self.batch_sampler is not None:
            hard_mining = True

        return GSVCitiesDataset(
            dataset_path=self.train_set_path,
            cities=self.cities,
            img_per_place=self.img_per_place,
            random_sample_from_each_place=self.random_sample_from_each_place,
            transform=self.train_transform,
            hard_mining=hard_mining,
        )
    
    def _get_val_dataset(self, ds_name):  
        if ds_name not in self.val_set_paths:
            # Test sets may be listed under either `val` or `test` in config/data/config.yaml.
            try:
                self.val_set_paths[ds_name] = config_manager.get_dataset_path(
                    dataset_name=ds_name,
                    dataset_type="val",
                )
            except ValueError:
                self.val_set_paths[ds_name] = config_manager.get_dataset_path(
                    dataset_name=ds_name,
                    dataset_type="test",
                )
        if is_utm_folder(self.val_set_paths[ds_name]):
            return UTMFolderDataset(
                    dataset_path=self.val_set_paths[ds_name],
                    dataset_name=ds_name,
                    input_transform=self.val_transform,
                    positive_distance=POSITIVE_DISTANCE.get(ds_name, 25.0),
            )
        if ds_name == "msls-challenge":
            return MSLSChallengeDataset(
                    dataset_path=self.val_set_paths[ds_name],
                    input_transform=self.val_transform
            )
        elif "msls" in ds_name.lower():
            return MapillarySLSDataset(
                    dataset_path=self.val_set_paths[ds_name],
                    input_transform=self.val_transform
            )
        elif "pitts" in ds_name.lower():
            return PittsburghDataset(
                    dataset_path=self.val_set_paths[ds_name],
                    input_transform=self.val_transform
            )
        # elif "nordland" in ds_name.lower():
            # return NordlandDataset(input_transform=self.val_transform)
        # elif "sped" in ds_name.lower():
            # return SPEDDataset(input_transform=self.val_transform)
        else:
            raise ValueError(f"Unknown dataset name: {ds_name}")
