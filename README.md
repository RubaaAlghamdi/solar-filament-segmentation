# Solar Filament Segmentation

Upload a full-disk H-alpha solar image and select **Detect filaments** to view the original image, the predicted mask, and a red overlay. The app uses the Residual U-Net checkpoint from epoch 43. It resizes grayscale inputs to 512 × 512, averages predictions across eight rotated and flipped views, and applies a threshold of 0.55.

## Streamlit Community Cloud

Put the files from this folder at the root of a GitHub repository. In Streamlit Community Cloud, choose the repository and its branch, set the main file to `app.py`, and select Python 3.12 in Advanced settings. Test the deployed app with a PNG or JPEG.


## Dataset

The U-Net model was trained for a non-commercial educational capstone
in Samsung Innovation Campus / Misk using data from the
[Solar Filament Segmentation Challenge 2026](https://www.kaggle.com/competitions/filament-segmentation-2026/data),
organized by the Earth-Space AI Research (ESAIR) Lab and collaborators.
The dataset is listed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
We converted the original polygon annotations into binary masks for training.
