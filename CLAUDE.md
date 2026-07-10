# Project Brief: Modular Tree DNA Analysis Pipeline (Kotlin & K8s)


## 1.Project OverviewThe objective is to build an end-to-end, production-ready system capable of processing high-volume tree DNA sequences (FASTA/FASTQ) to determine two distinct target outputs:
### * Species Identification (Categorical Classification)
### * Geographic Provenance / Origin (Spatial Regression to GPS coordinates or micro-regions)
### The architecture must be decoupled, cloud-native, and optimized for scalability on AWS EKS using Kotlin for the application layer and backend execution.


## 2.Target System Architecture

┌───────────────────────────────────────────────┐
│           API GATEWAY / USER INTERFACE        │
│   (Ingest FASTA/FASTQ, Poll Job Progress)     │
└───────────────────────┬───────────────────────┘
                        │
                        ▼
┌───────────────────────────────────────────────┐
│                 NATS JETSTREAM                │
│   (Durable Work Queues & Key-Value Status)    │
└───────┬───────────────────────────────┬───────┘
        │                               │
        ▼ Pull Tasks                    ▼ Read/Write
┌───────────────────────┐       ┌───────────────────────┐
│  K8s Worker Pods      │       │  NATS Key-Value Store │
│  (Kotlin Engine)      │       │  (State Cache)        │
└───────────┬───────────┘       └───────────────────────┘
            │
            ▼ Load Model File (.onnx)
┌───────────────────────┐
│  ONNX Runtime (C++)   │
│  (Embedded in Kotlin) │
└───────────────────────┘

## Technical Stack Components:
### * Backend Framework: Kotlin with Ktor (Coroutine-native asynchronous processing).
### * Messaging & Work Queues: NATS JetStream (Replaces the need for SQS/Redis by providing unified work queues, pub/sub streams, and an ephemeral Key-Value store for job progress).
### * Orchestration & Autoscaling: AWS EKS (Kubernetes) combined with KEDA (Kubernetes Event-Driven Autoscaling) targeting NATS consumer lag to scale compute worker pods from 0 to $N$ dynamically.
### * Storage & DB: AWS S3 for raw genomic files, and PostgreSQL + PostGIS for storing spatial coordinates and geographic metadata boundaries.


## 3.Data Processing & Machine Learning Execution

### To maintain linguistic and structural purity in production, the system splits training and inference environments:
### Training Phase (Python Offline):
### Models are developed in Python using standard libraries (PyTorch for deep structural sequence alignment, or Scikit-Learn/LightGBM for genomic markers) and compiled directly to the ONNX (Open Neural Network Exchange) format.
### Inference Phase (Kotlin Production):
### The Kotlin execution workers load .onnx model files directly and execute inferences natively using the ONNX Runtime Java API via fast, low-level C++ bindings.
### Step-by-Step Data Pipeline:
#### Ingestion & QC: Validate text files, discard low-quality bases, and normalize sequence directionality.
#### Feature Engineering: Convert raw nucleotide text strings into fixed-length numeric vectors using sliding-window $k$-mer tokenization or dense genomic embeddings (e.g., DNABERT).
#### Dual Prediction Workflows:
* Path A (Species Classifier): Executes categorization over regional markers (e.g., chloroplast genes rbcL, matK, or nuclear ITS).
* Path B (Provenance Locator): Resolves subtle individual nuclear Single Nucleotide Polymorphisms (SNPs) to project spatial coordinates.


## 4.Reference Implementation Strategy
### Your first concrete objective is to establish the baseline implementation of the modular sequence reader and ONNX execution wrapper. Ensure your implementation abstracts the feature extraction and tracking processes.


## 5. Coding Agent Objectives & Next Steps
### When writing code for this architecture, prioritize the following modular milestones:
### Define Strong Interfaces:
#### Create decoupling contracts for FeatureExtractor and SpatialPredictor classes so algorithms can be swapped out transparently.
#### Build Ktor API Integration: Implement file chunking routes for incoming DNA string sequences.
#### Setup NATS Pull Consumers: Write non-blocking loop functions utilizing Kotlin Coroutines to consume incoming analysis tokens out of NATS JetStream cleanly.