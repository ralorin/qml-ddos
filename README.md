# qml-ddos
Code related to the research work:
## “Is it time to use quantum machine learning for DDoS attack detection? A controlled comparison with classical models”  
**Ricardo S. Alonso, Guillermo Rivas, Rodrigo Gil-Merino, Diego Valdeolmillos, Javier Prieto**

(First submitted as “Benchmarking quantum machine learning for detecting DDoS cyber-attacks: a NISQ-era evaluation”.)

## Contents
- `r1/`: code, job scripts and results of the revised version (see `r1/README.md` and `CHANGES.md`).
- `dev/`: Jupyter notebooks of the first version, kept unchanged.

## Abstract
Quantum machine learning (QML) has been proposed for detecting cyber-attacks, but quantum and classical models are often compared under different conditions. This work asks whether it is time to use QML for detecting Distributed Denial of Service (DDoS) attacks on the `CICDDoS2019` dataset. Ten classical models, including random forest, XGBoost, CNN and LSTM, quantum support vector machines with four kernels (QSVMs) and quantum neural networks with three feature maps and three variational forms (QNNs) are trained on the same samples of 80 to 80,000 flows, tuned on the training data, tested on the same flows from another capture day and compared over ten repetitions with paired tests. The quantum models are also evaluated with shot noise, with device noise and on an IBM Heron processor. The QSVMs come within about one point of the best classical models (macro F1-score of about 0.98 for SYN floods and 0.95 for multi-class detection) without exceeding them, and the shallow QNNs remain well below. Classical SVMs with surrogates of the angle and entangling ZZ kernels make the same predictions as the QSVMs on more than 99% of the test flows. On hardware, noise removed the accuracy of a QSVM whose kernel entries differed by a few thousandths, but not with a larger bandwidth, and training the models with 8,000 flows would take one to three months of quantum processing time. For this task, the answer is negative. We discuss what a quantum benefit would require and propose checks for future QML benchmarks.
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
