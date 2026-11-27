# qml-ddos
Code related to the research work:
## “Is it time to use quantum machine learning for DDoS attack detection? A controlled comparison with classical models”  
**Ricardo S. Alonso, Guillermo Rivas, Rodrigo Gil-Merino, Diego Valdeolmillos, Javier Prieto**

(First submitted as “Benchmarking quantum machine learning for detecting DDoS cyber-attacks: a NISQ-era evaluation”.)

## Contents
- `r1/`: code, job scripts and results of the revised version (see `r1/README.md` and `CHANGES.md`).
- `dev/`: Jupyter notebooks of the first version, kept unchanged.

## Abstract
Quantum machine learning (QML) has been proposed for detecting cyber-attacks, but quantum and classical models are often compared under different conditions. This work asks whether it is time to use QML for detecting Distributed Denial of Service (DDoS) attacks on the `CICDDoS2019` dataset. We compare ten classical models (including random forest, XGBoost, CNN and LSTM) with quantum support vector machines (QSVMs) and quantum neural networks (QNNs) built from four feature maps. All models are trained on the same samples of up to 80,000 flows (8,000 for the QSVMs), tuned on the training data and tested on the same flows from another capture day, and the comparisons are paired over ten repetitions. The quantum models are also run with shot noise, with device noise and on an IBM Heron processor. The best QSVMs come within about one point of the best classical models (macro F1-score of about 0.98 for SYN floods and 0.95 for multi-class detection) without exceeding them, and the shallow QNNs remain well below. Classical SVMs with surrogates of the angle and entangling ZZ kernels agree with the QSVMs on more than 99% of the test flows on average. On the processor, finite sampling and readout errors brought a QSVM with a small bandwidth, whose kernel entries differed by only a few thousandths, down to near chance level; with a larger bandwidth the same QSVM kept its accuracy. Training the models with 8,000 flows would take from one to more than three months of quantum processing time. For DDoS detection on this dataset, it is not yet time to use QML. We discuss what a quantum benefit would require and propose checks for future QML benchmarks.
## Keywords
*Distributed Denial of Service*, *quantum machine learning*, *quantum kernels*, *quantum support vector machines*, *quantum neural networks*, *NISQ*, *benchmarking*  
## Main references related to data, methodology and code used in this work
Combarro, E. F., González-Castillo, S., & Di Meglio, A. (2023). *A Practical Guide to Quantum Machine Learning and Quantum Optimization: Hands-on Approach to Modern Quantum Algorithms*. Packt Publishing Ltd.

Dasari, K. B., & Devarakonda, N. (2022). Detection of TCP-based DDoS attacks with SVM classification with different kernel functions using common uncorrelated feature subsets. *International Journal of Safety and Security Engineering, 12*(2), 239-249.

Sharafaldin, I., Lashkari, A. H., Hakak, S., & Ghorbani, A. A. (2019). Developing realistic distributed denial of service (DDoS) attack dataset and taxonomy. In *2019 International Carnahan Conference on Security Technology (ICCST)* (pp. 1-8). IEEE.
## Dataset
The `CICDDoS2019` dataset (Sharafaldin et al., 2019) used in this work can be obtained through the following URL address where it is described and can be downloaded:  
[https://www.unb.ca/cic/datasets/ddos-2019.html](https://www.unb.ca/cic/datasets/ddos-2019.html)
## Note on Master's Thesis
This work is originally based on the Master’s Thesis:  
  
**“Quantum Machine Learning for detection of DDoS cyberattacks”**  
**Master’s Degree in Quantum Computing, International University of La Rioja (UNIR), Spain**  
**presented by** Dr. Ricardo S. Alonso Rincón  
**supervised by** Dr. Rodrigo Gil-Merino y Rubio  
**co-supervised by** Dr. Javier Prieto Tejedor  
