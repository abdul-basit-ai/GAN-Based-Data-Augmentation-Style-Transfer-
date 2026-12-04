<div align="center">

# GAN Augmentation & Style Transfer

**A machine vision study on cow and horse image classification**

[Results](#what-the-notebooks-record) · [Experiments](#experiment-map) · [Run the notebooks](#run-the-notebooks) · [Project report](Paper_Report_Vision.pdf)

</div>

> **Problem.** When labeled images are scarce, can synthetic images improve a cow-versus-horse classifier?
>
> **Answer.** The effect varied across classifiers and evaluation runs. One pretrained ResNet-50 run rose from **78.05% to 89.02%** test accuracy, while the mean over four folds for randomly initialized ResNet-50 fell from **64.11% to 63.31%**. The saved runs show higher scores for some configurations and lower scores for others.

<p align="center">
  <img src="https://github.com/user-attachments/assets/afc028c6-9fda-46d8-b5ff-09b020ffeb0f" width="820" alt="Four qualitative outputs from the CycleGAN horse-to-cow and cow-to-horse experiments">
  <br>
  <sub>Saved CycleGAN outputs in both directions. These images illustrate the translation experiment.</sub>
</p>

## What the notebooks record

| Classifier and evaluation | Original images | Augmented images | Change |
| --- | ---: | ---: | ---: |
| Pretrained ResNet-50 · configured test folders | 78.05% | 89.02% | **+10.97 pp** |
| Randomly initialized VGG16 · configured test folders | 42.68% | 64.63% | **+21.95 pp** |
| Pretrained VGG16 · configured test folders | 81.71% | 70.73% | −10.98 pp |
| Pretrained VGG19 · configured test folders | 68.29% | 62.20% | −6.09 pp |
| Randomly initialized ResNet-50 · four-fold mean | 64.11% | 63.31% | −0.80 pp |
| Pretrained ResNet-50 · four-fold mean | 98.39% | 98.70% | +0.31 pp |

The figures come from the saved [original-data](Task_1_cnn-classifier.ipynb) and [augmented-data](Task_4_Improved%20_CNN_Classifier.ipynb) notebook outputs. The four-fold means give equal weight to the four printed scores. Data paths differ between the original and augmented runs, and the cross-validation cells pool each run's train and test directories before splitting. The repository has no split manifests to verify identical evaluation images or keep related originals and generated samples together. These figures describe the recorded runs. A controlled comparison would require the same untouched test set and a documented split.

## Experiment map

```mermaid
flowchart LR
    A["Cow and horse image folders"] --> B["Train baseline classifiers"]
    A --> C["Train GAN variants"]
    C --> D["Generate synthetic images"]
    A --> E["Prepare augmented image folders"]
    D -.-> E
    E --> F["Train classifiers on augmented data"]
    A --> G["Train CycleGAN"]
    G --> H["Inspect translations in both directions"]
    classDef model fill:#deedfb,stroke:#426b8d,color:#142f46
    classDef output fill:#e9e5fa,stroke:#725a95,color:#33204d
    class B,C,F,G model
    class D,H output
```

The dashed arrow shows the handoff between generation and classifier training. The classifier notebook reads separately prepared augmented folders.

| Stage | What to open |
| --- | --- |
| **Baseline classifiers** | [Task 1 notebook](Task_1_cnn-classifier.ipynb) for ResNet-50 and VGG experiments, saved learning curves, and confusion matrices. |
| **Image synthesis** | [DCGAN](Task_2%28a%29_GAN.ipynb), [soft labels](Task_2%28b%29_GAN_soft_labels.ipynb), and [class-conditioned GAN](Task_2%28c%29C_GAN.ipynb) for generated samples and training traces. |
| **Progressive growing** | [Task 2d](Task_2%28d%29C_GAN_Progressive_growing.ipynb) and [Task 2e](Task_2%28e%29C_GAN_Progressive_growing.ipynb) explore staged resolutions from 64 to 256 pixels. |
| **Unpaired translation** | [CycleGAN notebook](Task_3_CycleGAN.ipynb) for two ResNet generators, patch discriminators, cycle-consistency training, and sample outputs. |
| **Augmented classifiers** | [Task 4 notebook](Task_4_Improved%20_CNN_Classifier.ipynb) for the corresponding ResNet and VGG runs on augmented folders. |

## Run the notebooks

Start with the individual task notebooks to inspect their saved outputs. The [combined notebook](MAIN__SINGLE_CODE_FILE.ipynb) collects the experiment code.

For a new run, use a Jupyter environment with PyTorch, torchvision, NumPy, scikit-learn, Matplotlib, seaborn, and Pillow. Provide the original and augmented image folders and update the notebooks' Kaggle-specific paths. The original classification folders follow torchvision `ImageFolder` conventions, with one subfolder per class under each split. The repository includes notebook outputs, a report, and slides. A fresh run requires the image dataset and, for pretrained runs, the torchvision weights.

**Abdul Basit** · [Project report](Paper_Report_Vision.pdf) · [Presentation](Machine%20Vision%20Project.pptx) · [MIT license](LICENSE)
