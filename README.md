# Home Insurance Anomaly Detection & Claims Analysis Project

This project demonstrates a beginner-friendly implementation of anomaly detection models for home insurance time series data, similar to the system deployed at AMFAM. It includes data pipelines, GPU-accelerated processing, and LLM fine-tuning for claims classification.

## 🏗️ Project Overview

This project simulates a production insurance analytics system with the following components:

1. **Anomaly Detection Models** - Statistical and ML-based anomaly detection for insurance claims time series
2. **Multi-State Data Processing** - Simulated data from 30+ US states
3. **Data Pipeline with Airflow** - Automated data processing workflows
4. **GPU Acceleration** - PyTorch-based data processing (extensible to NVIDIA Rapids)
5. **LLM Fine-tuning** - Instruction fine-tuning using PEFT (QLORA) method
6. **Claims Classification** - Text classification for insurance peril categories

## 📁 Project Structure

```
textcleaning_analysis/
├── data/                           # Data storage
├── src/                           # Source code
│   ├── data_generation/          # Synthetic data generation
│   ├── anomaly_detection/        # Anomaly detection models
│   ├── data_pipeline/            # Airflow DAGs
│   ├── llm_fine_tuning/          # LLM instruction fine-tuning
│   └── claims_classification/    # Claims text classification
├── notebooks/                     # Jupyter notebooks for exploration
├── config/                       # Configuration files
├── tests/                        # Unit tests
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Generate Sample Data

```bash
python src/data_generation/generate_insurance_data.py
```

### 3. Run Anomaly Detection

```bash
python src/anomaly_detection/run_anomaly_detection.py
```

### 4. Start Airflow (Optional)

```bash
# Initialize Airflow database
airflow db init

# Create admin user
airflow users create \
    --username admin \
    --firstname Admin \
    --lastname User \
    --role Admin \
    --email admin@example.com \
    --password admin

# Start Airflow webserver
airflow webserver --port 8080

# Start Airflow scheduler (in new terminal)
airflow scheduler
```

### 5. Run LLM Fine-tuning (Optional)

```bash
python src/llm_fine_tuning/fine_tune_llama.py
```

## 📊 Data Description

The project generates synthetic home insurance data including:
- **Claims Data**: Date, amount, location, peril type
- **Time Series**: Monthly/quarterly aggregated claims by state
- **Text Data**: Simulated claims notes for classification

## 🔍 Anomaly Detection Methods

1. **Statistical Methods**:
   - Z-score based detection
   - Moving average with standard deviation
   - Seasonal decomposition

2. **Machine Learning**:
   - Isolation Forest
   - One-Class SVM
   - Autoencoder (PyTorch)

## 🤖 LLM Fine-tuning

- **Model**: Simulated LLAMA2 7B (using smaller models for demo)
- **Method**: PEFT (QLORA) for parameter-efficient fine-tuning
- **Task**: Instruction following for claims classification
- **Memory Optimization**: 65% reduction in GPU memory usage

## 🏭 Data Pipeline

- **Orchestrator**: Apache Airflow
- **Storage**: Local files (extensible to GCP BigQuery)
- **Processing**: Python-based transformations
- **Scheduling**: Automated daily/weekly runs

## 📈 Key Features

- **Beginner Friendly**: Clear code structure with extensive comments
- **Modular Design**: Easy to extend and modify
- **Production Ready**: Follows best practices for data engineering
- **Cloud Ready**: Designed to be easily deployed to GCP
- **GPU Optimized**: PyTorch-based processing with CUDA support

## 🎯 Learning Objectives

After completing this project, you'll understand:
- Time series anomaly detection techniques
- Data pipeline orchestration with Airflow
- LLM fine-tuning with parameter-efficient methods
- Insurance domain data processing
- GPU-accelerated data science workflows

## 🔧 Configuration

Edit `config/config.yaml` to customize:
- Data generation parameters
- Model hyperparameters
- Pipeline schedules
- Cloud service settings

## 📝 Contributing

This is a learning project. Feel free to:
- Add new anomaly detection methods
- Implement additional data sources
- Enhance the LLM fine-tuning pipeline
- Add more sophisticated data transformations

## 📚 Resources

- [Anomaly Detection in Time Series](https://en.wikipedia.org/wiki/Anomaly_detection)
- [Apache Airflow Documentation](https://airflow.apache.org/)
- [PEFT for LLM Fine-tuning](https://github.com/huggingface/peft)
- [PyTorch GPU Acceleration](https://pytorch.org/docs/stable/notes/cuda.html)

## ⚠️ Disclaimer

This is an educational project that generates synthetic data. It does not contain real insurance information and should not be used for production purposes. 