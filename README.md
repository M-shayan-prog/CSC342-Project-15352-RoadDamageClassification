# Road Damage Classification with MobileNetV2

**Live app: https://road-damage-15352.streamlit.app/**

| | |
|---|---|
| Student | Muhammad Shayan |
| Registration number | 15352 |
| Course | CSC-342(L) Artificial Neural Networks and Deep Learning |
| University | City University of Science and Information Technology, Peshawar |
| Project | TL-05, Road Damage Classification |

## Description

Upload a road photo and the app predicts the type of damage: longitudinal crack, transverse crack, alligator crack or pothole. The model is MobileNetV2, pretrained on ImageNet and fine-tuned on road images from four countries.

![The live application](screenshots/application.png)

## Problem statement

Inspecting roads by eye is slow and expensive. Sorting road photos by damage type automatically can help to plan repairs faster.

- **Input:** a photo of a damaged area of road
- **Output:** a probability for each of the four damage types

## Dataset

[RDD2022](https://doi.org/10.6084/m9.figshare.21431547) by Arya et al., from the [RoadDamageDetector](https://github.com/sekilab/RoadDamageDetector) project. This project uses the images from China (motorbike), the Czech Republic, India and the United States.

The annotated regions were cropped into 10,000 images, 2,500 per class, and split 70/15/15 into training, validation and test sets. Images are split in blocks of 20 consecutive numbers, so crops from one photo never end up in two splits. See [dataset_information.txt](dataset/dataset_information.txt) for details.

![Sample crops](results/sample_crops.png)

## Model architecture

1. Input image, 160 x 160 x 3, scaled to the range -1 to 1
2. MobileNetV2 with ImageNet weights, without its original classification head
3. Global average pooling and dropout (0.3)
4. Dense layer with 128 neurons and ReLU, then dropout (0.3)
5. Dense output layer with 4 neurons and softmax

The new layers were trained first with MobileNetV2 frozen (feature extraction, learning rate 0.001). The layers from `block_13_expand` onwards were then unfrozen, except batch normalization, and trained with a lower learning rate (fine-tuning, 0.00005).

## Results

All models were evaluated on the same 1,502 unseen test crops.

| Model | Accuracy | Precision | Recall | F1-score | Loss | Training time |
|---|---|---|---|---|---|---|
| Custom CNN | 61.9% | 63.7% | 61.9% | 60.6% | 0.897 | 24.5 min |
| MobileNetV2, frozen | 74.0% | 73.9% | 74.0% | 73.8% | 0.688 | 16.3 min |
| **MobileNetV2, fine-tuned** | **80.8%** | **80.8%** | **80.8%** | **80.8%** | **0.548** | 13.1 min more |

![Confusion matrices](results/confusion_matrix.png)
![Accuracy](results/accuracy.png)
![Loss](results/loss.png)

**Limitations:** the model has no "undamaged road" class, so it always predicts one of the four damage types. Most potholes in the dataset come from India, and accuracy differs between countries (69% to 92%).

## Technologies

Python 3.11, TensorFlow / Keras, Streamlit, scikit-learn, pandas, NumPy, Pillow, Matplotlib

## Run the app

```
git clone https://github.com/M-shayan-prog/CSC342-Project-15352-RoadDamageClassification.git
cd CSC342-Project-15352-RoadDamageClassification
pip install -r requirements.txt
streamlit run app.py
```

## Train the models again

```
pip install -r requirements-train.txt
python src/download_data.py --out data/raw
python src/prepare_data.py --raw data/raw --out data/crops
python src/train.py --data data/crops
python src/analyze_countries.py --data data/crops
```

The download is about 1.4 GB. The submitted fine-tuned model was trained with a limit of 13 minutes (`--stage finetune --max-minutes 13`).

## Files

| Path | Content |
|---|---|
| `app.py` | Streamlit application |
| `src/` | Download, preprocessing, training and evaluation code |
| `models/` | The three trained models (the app uses `finetune.keras`) |
| `results/` | Graphs, metrics and training histories |
| `samples/` | Test crops for the demonstration |
| `Project_Report.pdf` | Full project report |

## Acknowledgements

Dataset: D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal and Y. Sekimoto, "RDD2022: A multi-national image dataset for automatic road damage detection", Geoscience Data Journal, 2024. Pretrained weights: MobileNetV2 on ImageNet, from Keras Applications. An AI assistant (Claude, by Anthropic) helped to write the code and draft the documentation.

This is a student project for learning. It does not replace a professional road inspection.
