# qml-ddos
Code related to the research work:
## “Is it time to use quantum machine learning for DDoS attack detection? A controlled comparison with classical models”  
**Ricardo S. Alonso, Guillermo Rivas, Rodrigo Gil-Merino, Diego Valdeolmillos, Javier Prieto**

(First submitted as “Benchmarking quantum machine learning for detecting DDoS cyber-attacks: a NISQ-era evaluation”.)

## Contents
- `r1/`: code, job scripts and results of the revised version (see `r1/README.md` and `CHANGES.md`).
- `dev/`: Jupyter notebooks of the first version, kept unchanged.

## Abstract
Quantum machine learning (QML) has been proposed for detecting cyber-attacks, but quantum and classical models are often compared under different conditions. This work asks whether it is time to use QML for detecting Distributed Denial of Service (DDoS) attacks, using the `CICDDoS2019` dataset. Ten classical models, including random forest, XGBoost, CNN and LSTM, and two families of quantum models, support vector machines with four quantum kernels (QSVMs) and quantum neural networks with three feature maps and three variational forms (QNNs), are trained on the same samples of 80 to 80,000 flows, tuned on the training data only, tested on the same flows from a different capture day and compared over ten repetitions with paired statistical tests. The quantum models are also evaluated with shot noise, with the noise model of an IBM Heron processor and on the processor itself. The QSVMs reach the accuracy of the best classical models but do not exceed it, and the QNNs remain well below. The best QSVMs use kernels that have closed classical expressions or bandwidths at which quantum kernels behave like smooth classical kernels, and the results of the QNNs depend on whether the informative inputs reach the measured qubit. On hardware, noise destroyed the QSVM that performed best in simulation, and training any of the models on current processors would take weeks to months of quantum processing time.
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
