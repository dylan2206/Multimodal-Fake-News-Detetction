# Fake News Detection Using Multimodal Deep Learning

**Project Group 8 -- IS794 Deep Learning**\
**Research title:** *Fake News Detection Using Multimodal Deep Learning
through Caption--Image Analysis with a Hybrid IndoBERT and ResNet-18
Model*\
**Study Program:** Information Systems, Universitas Multimedia Nusantara
(UMN)\
**Semester:** Odd Semester 2026/2027\
**Class:** C

**Authors** - Florencia Priskila Budhi - Dylan Valentino Kurniawan -
Pingkan Nonie Umboh - Friska Aurelia - Gabriel Yohanes

------------------------------------------------------------------------

## 📋 Overview

Fake news on social media is increasingly distributed through images
containing embedded text, such as screenshots and posters. Text-only
detection models may overlook visual characteristics, while image-only
models cannot fully interpret the meaning of written information.

This project develops a multimodal deep learning approach for
classifying Indonesian news into **Hoax** and **Non-Hoax** categories.
The proposed model combines **IndoBERT** for textual feature extraction
and **ResNet-18** for visual feature extraction. The two feature
representations are integrated using feature-level fusion
(concatenation) and passed to a fully connected classifier.

The research follows the **Cross-Industry Standard Process for Data
Mining (CRISP-DM)** framework. The dataset contains 2,758 news samples
collected from seven Indonesian online sources through web scraping and
OCR processing.

### Key Features

-   **Indonesian Fake News Classification:** Classifies news into Hoax
    and Non-Hoax categories.
-   **OCR Text Extraction:** Uses EasyOCR to extract text embedded in
    news images.
-   **Text Feature Extraction:** Uses IndoBERT to generate
    768-dimensional contextual text representations.
-   **Image Feature Extraction:** Uses ResNet-18 to generate
    512-dimensional visual representations.
-   **Feature-Level Fusion:** Concatenates text and image
    representations into a 1,280-dimensional feature vector.
-   **Model Comparison:** Compares text-based, image-based, and
    multimodal model configurations.
-   **Streamlit Application:** Provides an interface to upload a news
    image, review extracted OCR text, and compare model predictions.

------------------------------------------------------------------------

## 🎯 Key Contributions

1.  **Multimodal Architecture:** Develops a hybrid model that combines
    IndoBERT and ResNet-18 for Indonesian fake news detection.
2.  **Feature-Level Fusion:** Integrates textual and visual features
    through concatenation.
3.  **Experimental Evaluation:** Compares unimodal and multimodal
    approaches using a held-out test dataset.
4.  **Primary Dataset Collection:** Collects Indonesian news image and
    text data from seven online sources using web scraping and OCR.
5.  **Application Prototype:** Implements the model configurations in a
    Streamlit application for interactive news-image analysis.

------------------------------------------------------------------------

## Project Architecture / Research Workflow

The research follows six CRISP-DM stages:

1.  **Business Understanding:** Identifies the challenge of detecting
    misleading news that combines text and images.
2.  **Data Understanding:** Collects and explores Indonesian news
    samples from seven online sources.
3.  **Data Preparation:** Cleans OCR text, checks empty values, encodes
    labels, removes duplicate records and images, splits the dataset,
    and preprocesses images.
4.  **Modeling:** Develops text-only, image-only, and multimodal model
    configurations.
5.  **Evaluation:** Evaluates model performance using accuracy,
    precision, recall, F1-score, and confusion matrices.
6.  **Deployment:** Implements the model configurations in a Streamlit
    web application.

### Model Architecture

``` text
News Image
    |
    +------------------------------+
    |                              |
    v                              v
 EasyOCR                       ResNet-18
    |                              |
 OCR Text                    512 Image Features
    |
 IndoBERT
    |
 768 Text Features
    |
    +-------------+
                  |
          Concatenation
                  |
       1,280-Dimensional Vector
                  |
      Fully Connected Classifier
                  |
          Hoax / Non-Hoax
```

**Feature dimensions** - IndoBERT: 768 textual features. - ResNet-18:
512 visual features. - Concatenated representation: 1,280 features.

------------------------------------------------------------------------

## 🚀 Installation

### Requirements

The research notebook uses Python libraries and frameworks including:

-   Python 3
-   PyTorch and torchvision
-   TensorFlow / Keras
-   EasyOCR
-   Scikit-learn
-   Pandas and NumPy
-   Matplotlib
-   Streamlit (for the application)
-   Playwright and BeautifulSoup (for data collection)

### Setup

1.  Clone this repository:

``` bash
git clone <GITHUB_REPOSITORY_URL>
cd <REPOSITORY_FOLDER>
```

2.  (Recommended) Create and activate a virtual environment:

``` bash
python -m venv venv
```

Windows:

``` bash
venv\Scripts\activate
```

macOS / Linux:

``` bash
source venv/bin/activate
```

3.  Install the dependencies:

``` bash
pip install -r requirements.txt
```

4.  Run the research notebook:

``` bash
jupyter notebook
```

5.  Run the Streamlit application:

``` bash
streamlit run <STREAMLIT_APP_FILENAME>.py
```

------------------------------------------------------------------------

## 📊 Dataset Preparation

### Dataset Name

**Indonesian Multimodal Fake News Dataset**

### Dataset Sources

The dataset was collected from seven publicly accessible Indonesian
online sources:

1.  TurnBackHoax
2.  CNN Indonesia
3.  Detikcom
4.  IDN Times
5.  Kompas.com
6.  Liputan6
7.  Tribunnews

BeautifulSoup was used to collect hoax-news data from TurnBackHoax,
while Playwright was used to collect non-hoax news from the other six
publishers. EasyOCR was used to extract text embedded in the collected
news images.

### Dataset Overview

The final research dataset contains **2,758 samples**:

  Label         Number of Samples   Percentage
  ----------- ------------------- ------------
  Hoax                      1,422       51.56%
  Non-Hoax                  1,336       48.44%
  **Total**             **2,758**     **100%**

### Dataset Split

The dataset was divided using stratified sampling:

  Subset         Number of Samples   Percentage
  ------------ ------------------- ------------
  Training                   1,764          64%
  Validation                   442          16%
  Testing                      552          20%
  **Total**              **2,758**     **100%**

### Data Structure

The dataset is organized with the following fields:

  Column         Description
  -------------- ----------------------------------------------
  `image_file`   Name of the associated news image file
  `image_path`   File path of the news image
  `text`         News caption or associated textual content
  `label`        Target category: hoax or non-hoax
  `ocr_text`     Text extracted from the news image using OCR

### Dataset Access and Usage

The dataset was collected by the project team through primary data
collection (web scraping and OCR), rather than downloaded from a
secondary dataset repository.

**Dataset link:** `https://drive.google.com/drive/folders/1icc5Hpbmt4wZjBAM2Q5_gEyiWm5uc7kU?usp=drive_link`

------------------------------------------------------------------------

## 🏋️ Training

The project investigates text-only, image-only, and multimodal
approaches.

### Model Configurations

**1. IndoBERT-only** - Input: OCR-extracted text. - Feature extractor:
IndoBERT. - Text representation: 768 dimensions. - Classification: Fully
connected neural network.

**2. ResNet-18-only** - Input: News image. - Feature extractor:
ResNet-18 pretrained with ImageNet weights. - Visual representation: 512
dimensions. - Classification: Fully connected neural network.

**3. Multimodal IndoBERT + ResNet-18** - Combines 768-dimensional text
features and 512-dimensional image features. - Uses concatenation to
form a 1,280-dimensional feature vector. - Passes the fused
representation to a fully connected classifier.

### Training Configuration

The research article reports the following configuration for the
classifier:

  Parameter                 Configuration
  ------------------------- ------------------------------------------
  Optimizer                 Adam
  Learning rate             0.001
  Loss function             Binary Cross-Entropy
  Hidden layers             128 and 64 neurons
  Hidden-layer activation   ReLU
  Output activation         Sigmoid
  Dropout                   0.3
  Early stopping            Used to retain the selected best weights

The image preprocessing pipeline resizes images to 224 × 224 pixels and
normalizes them using ImageNet mean and standard deviation. IndoBERT
processes tokenized OCR text.

### Training and Evaluation Code

The research workflow and experiments are documented in:

-   `Fake News Detection.ipynb` --- data preparation, EDA, model
    development, and evaluation.

------------------------------------------------------------------------

## 📊 Results

### Model Evaluation

The research article reports the following accuracy comparison:

  Model                               Reported Accuracy
  --------------------------------- -------------------
  IndoBERT-only baseline                         83.70%
  Multimodal IndoBERT + ResNet-18                98.91%

The article reports an improvement of approximately **15.21 percentage
points** for the multimodal model compared with the IndoBERT-only
baseline.

**Important result-verification note:** The article also reports a
multimodal confusion matrix with 543 correct predictions out of 552 test
samples, equivalent to 98.37%. The notebook contains a separate
comparison result (CountVectorizer baseline: 84.42%; multimodal:
98.73%). These reported values are not identical. The final evaluation
output and manuscript should be reconciled before treating one accuracy
value as the definitive result.

### Streamlit Application

The project also implements a Streamlit application for interactive
news-image analysis. The application workflow includes:

1.  Uploading and previewing a news image.
2.  Checking the uploaded image quality.
3.  Extracting embedded text using EasyOCR.
4.  Reviewing and editing the OCR-extracted text.
5.  Running the available model configurations.
6.  Comparing prediction labels and confidence scores from
    IndoBERT-only, ResNet-18-only, and the multimodal model.

### Application Screenshots

Add the actual screenshots to the repository and update the paths below:

**News Image Preview and Quality Assessment**

``` text
screenshots/image_preview.png
```

**OCR Text Extraction and Review**

``` text
screenshots/ocr_review.png
```

**Model Classification Comparison**

``` text
screenshots/model_results.png
```

### Research Limitation

All hoax samples in the final dataset originated from TurnBackHoax,
while non-hoax samples came from six other publishers. This creates a
potential **source-label confounding** issue: a model may learn
publisher-specific visual styles, logos, layouts, or writing patterns
instead of relying only on the relationship between the news text and
image.

Therefore, the reported performance should be interpreted cautiously.
Evaluation using more diverse sources and previously unseen publishers
is needed to assess generalization.

------------------------------------------------------------------------

## 🏗️ Project Structure

The following is a suggested structure for organizing the GitHub
repository. Update it to match the actual files uploaded by the group.

```
Fake-News-Detection-Project/
│
├── app.py
├── requirements.txt
│
├── dataset_with_ocr.csv
├── dataset_with_ocr_cleaned.csv
│
├── Images/
│
├── models/
│   ├── indobert_model/
│   ├── indobert_tokenizer/
│   ├── baseline_model.keras
│   ├── image_scaler.pkl
│   ├── indobert_classifier.keras
│   ├── multimodal_model.keras
│   ├── resnet_classifier.keras
│   ├── resnet_model.pth
│   ├── text_scaler.pkl
│   └── vectorizer.pkl
│
├── deployment_models/
│   ├── indobert/
│   ├── indobert_tokenizer/
│   ├── evaluation_results.json
│   ├── indobert_classifier.keras
│   ├── multimodal_model.keras
│   ├── resnet_classifier.keras
│   └── resnet18.pth
│
├── deployment.ipynb
└── fake_news_detection_part_2.ipynb
```

------------------------------------------------------------------------

## 📝 Citation

If you use or refer to this research, please cite the project paper:

Florencia Priskila Budhi, Dylan Valentino Kurniawan, Pingkan Nonie
Umboh, Friska Aurelia, Gabriel Yohanes, and Dinar Ajeng Kristiyanti,
"Fake News Detection Using Multimodal Deep Learning through
Caption--Image Analysis with a Hybrid IndoBERT and ResNet-18 Model,"
2026.

------------------------------------------------------------------------

## 🙏 Acknowledgments

The authors would like to express their gratitude to:

-   **Big Data Lab**, Information Systems Study Program, Universitas
    Multimedia Nusantara (UMN).
-   **Information Systems Study Program**, Universitas Multimedia
    Nusantara.
-   The online news sources used for academic data collection in this
    research.

------------------------------------------------------------------------

## 📧 Contact

For questions, feedback, or issues related to this project:

-   Open an issue in this GitHub repository.
-   Contact the project authors through their university email
    addresses.

**Repository:** `<INSERT_GITHUB_REPOSITORY_URL>`

------------------------------------------------------------------------

## 📜 License

No specific open-source license has been confirmed for this project.

If the project owner chooses to distribute the code under an open-source
license, add the corresponding `LICENSE` file and update this section.
Do not claim an MIT License or another license unless it has actually
been selected and included.
