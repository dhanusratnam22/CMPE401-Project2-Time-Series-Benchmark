# CMPE 401 Instructor-Defined Project 2

## Time Series Modelling with Deep Learning: Classification Using Transformer and Forecasting Using LSTM

**Course:** CMPE 401 — Deep Learning for Engineers  
**Project:** Instructor-Defined Project 2

## 1. Project Overview

This project explores two different approaches to time-series modelling using official Keras examples. The first task is to use a Transformer for time-series classification on the FordA automotive sensor dataset. The second task uses an LSTM for weather forecasting on the Jena Climate dataset.

The first part of the project was to reproduce both baseline models successfully and understand their datasets, inputs, outputs, training process, and evaluation criteria's. I then selected the Transformer model and performed three controlled experiments by changing one model setting at a time.

The three modifications tested were:

1. Increasing the number of attention heads from 4 to 8.
2. Increasing the number of Transformer blocks from 4 to 6.
3. Reducing Transformer dropout from 0.25 to 0.15.

The purpose of these experiments was to see how individual architecture and regularization changes affected classification performance.

---

## 2. Transformer Classification — FordA Dataset

The Transformer model is used for a time-series classification task. The FordA dataset contains automotive engine sensor measurements. Each input sample contains a sequence of 500 time steps with one feature.

The goal is to classify each time series into one of two classes.

### Baseline Configuration

- Attention heads: 4
- Transformer blocks: 4
- Head size: 256
- Feed-forward dimension: 4
- Dropout: 0.25
- MLP dropout: 0.4
- MLP units: 128
- Learning rate: 0.0001
- Batch size: 64
- Maximum epochs: 150

### Baseline Results

- Test loss: **0.3424**
- Test accuracy: **85.61%**
- Final training accuracy: **96.35%**
- Final validation accuracy: **85.30%**

### Baseline Observation

The Transformer successfully classified the FordA time-series data and achieved a test accuracy of 85.61%. The final training accuracy was higher than the validation accuracy, which suggests that the model showed some overfitting. However, its test accuracy was still close to its validation performance, so the baseline provided a useful starting point for the controlled experiments.

---

## 3. LSTM Forecasting — Jena Climate Dataset

The LSTM model is used for a time-series forecasting task rather than classification. The Jena Climate dataset contains weather measurements such as temperature, pressure, humidity, density, and wind information.

The model uses 120 sampled time steps and 7 weather features as input and predicts a future temperature value. In the provided example, the model predicts temperature approximately 12 hours into the future.

### Baseline Configuration

- LSTM units: 32
- Input sequence length: 120 time steps
- Input features: 7
- Output layer: Dense(1)
- Loss function: Mean Squared Error (MSE)
- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 256
- Epochs: 10
- Trainable parameters: 5,153

### Baseline Results

- Final training MSE: **0.1001**
- Final validation MSE: **0.1210**
- Best validation loss: approximately **0.12095**

### Baseline Observation

The LSTM successfully learned to forecast future temperature values from previous weather measurements. Validation loss decreased during training and reached approximately 0.1210 by the final epoch. Training loss was lower than validation loss, which is expected because the model is optimized using the training data. The prediction plots also showed that the model was generally able to follow the direction of the actual future temperature.

The LSTM result should not be directly compared numerically with the Transformer accuracy because the two models solve different tasks and use different evaluation metrics.

---

## 4. Transformer Improvement Experiments

Three controlled experiments were performed on the Transformer baseline. For each experiment, only one main setting was changed while the other baseline settings were kept the same.

### Experiment 1 — Increasing Attention Heads

The number of attention heads was increased from 4 to 8.

- Attention heads: 8
- Transformer blocks: 4
- Dropout: 0.25
- Test loss: **0.3425**
- Test accuracy: **84.24%**

Increasing the number of attention heads did not improve performance. Test accuracy decreased from 85.61% to 84.24%, while the test loss remained almost unchanged. This showed that adding more attention heads does not automatically produce better results.

### Experiment 2 — Increasing Transformer Blocks

The number of Transformer blocks was increased from 4 to 6.

- Attention heads: 4
- Transformer blocks: 6
- Dropout: 0.25
- Test loss: **0.3372**
- Test accuracy: **86.52%**

This experiment produced the highest test accuracy. Increasing the depth of the Transformer allowed the model to achieve 86.52% accuracy compared with 85.61% for the baseline.

### Experiment 3 — Reducing Dropout

The Transformer dropout rate was reduced from 0.25 to 0.15.

- Attention heads: 4
- Transformer blocks: 4
- Dropout: 0.15
- Test loss: **0.3293**
- Test accuracy: **86.14%**

Reducing dropout also improved performance compared with the baseline. The experiment achieved 86.14% test accuracy and produced the lowest test loss of all four Transformer runs.

---

## 5. Benchmark Comparison

| Model / Experiment | Attention Heads | Transformer Blocks | Dropout | Test Accuracy | Test Loss |
|---|---:|---:|---:|---:|---:|
| Transformer Baseline | 4 | 4 | 0.25 | **85.61%** | 0.3424 |
| Experiment 1 — 8 Heads | 8 | 4 | 0.25 | **84.24%** | 0.3425 |
| Experiment 2 — 6 Blocks | 4 | 6 | 0.25 | **86.52%** | 0.3372 |
| Experiment 3 — Dropout 0.15 | 4 | 4 | 0.15 | **86.14%** | **0.3293** |

### LSTM Baseline

| Metric | Result |
|---|---:|
| Final Training MSE | 0.1001 |
| Final Validation MSE | **0.1210** |

---

## 6. Benchmark Discussion

The experiments showed that changing Transformer architecture settings can affect performance differently.

Experiment 1 showed that increasing the number of attention heads from 4 to 8 was not useful for this dataset. Accuracy decreased by about 1.37 percentage points compared with the baseline.

Experiment 2 produced the best classification accuracy. Increasing the number of Transformer blocks from 4 to 6 improved test accuracy from 85.61% to 86.52%, an improvement of approximately 0.91 percentage points.

Experiment 3 also improved on the baseline. Reducing dropout from 0.25 to 0.15 increased accuracy to 86.14% and produced the lowest test loss of 0.3293.

Based on test accuracy, Experiment 2 was the best model in this benchmark. Based on test loss, Experiment 3 performed best. Overall, the experiments showed that increasing model complexity does not always improve performance and that controlled testing is important when selecting model settings.

---

## 7. Difference Between the Two Tasks

The Transformer and LSTM examples both use time-series data, but they solve different problems.

The Transformer performs **classification**. It receives an entire sensor sequence and predicts which class the sequence belongs to. Accuracy is therefore an important evaluation metric.

The LSTM performs **forecasting**. It receives previous weather measurements and predicts a future numerical temperature value. Because the output is continuous rather than a class label, Mean Squared Error is used to measure prediction error.

The two results therefore cannot be directly compared using the same numerical metric.

---

## 8. Project Questions

### Which model did you find easier to understand and why?

I found the LSTM model easier to understand. Its structure was more straightforward because the sequence passes through one LSTM layer and then a Dense output layer to generate the temperature prediction. The transformer required me to understand more components, including multi-head attention, multiple transformer blocks, residual connections, layer normalization, and dropout. After working through the transformer experiments, I understood its structure better, but the LSTM was easier for me to follow initially.

### What improvement did you try, and what did you learn from it?

I tested three changes to the transformer: increasing the number of attention heads, increasing the number of Transformer blocks, and reducing dropout. The most successful change for accuracy was increasing the number of transformer blocks from 4 to 6, which improved test accuracy from 85.61% to 86.52%.

I also learned that making a model larger does not automatically make it better. Increasing the number of attention heads from 4 to 8 actually reduced accuracy to 84.24%. Reducing dropout to 0.15 produced a smaller accuracy improvement but achieved the lowest test loss. These experiments showed me why it is useful to change one setting at a time and compare the results instead of assuming that a more complex model will perform better.

---

## 9. Conclusion

This project provided practical experience with two different deep learning approaches for time-series data.

The Transformer baseline achieved 85.61% classification accuracy on the FordA dataset. After three controlled experiments, the 6-block Transformer achieved the highest accuracy of 86.52%, while the lower-dropout model achieved the lowest test loss of 0.3293.

The LSTM baseline successfully performed temperature forecasting on the Jena Climate dataset and achieved a final validation MSE of approximately 0.1210.

The main lesson from the benchmark was that model performance depends on choosing suitable architecture and training settings. More attention heads did not improve this model, while additional Transformer blocks and lower dropout both produced improvements in this set of runs.

---

## 10. Repository Files

- `CMPE401_Project2_Transformer_Baseline.ipynb` — Transformer baseline on FordA
- `CMPE401_Project2_LSTM_Baseline.ipynb` — LSTM baseline on Jena Climate
- `CMPE401_Project2_Transformer_Exp1_8Heads.ipynb` — Experiment 1
- `CMPE401_Project2_Transformer_Exp2_6Blocks.ipynb` — Experiment 2
- `CMPE401_Project2_Transformer_Exp3_Dropout015.ipynb` — Experiment 3

---

## 11. Reproducing the Notebooks

The notebooks were run using Google Colab.

To reproduce a run:

1. Open the required notebook in Google Colab.
2. Select **Runtime → Run all**.
3. Allow the dataset loading, model training, and evaluation cells to complete.
4. Review the final training, validation, and evaluation output at the bottom of the notebook.

Training results can vary slightly between runs because neural network training contains random initialization and data shuffling.

---

## 12. Resources

Official Keras Transformer time-series classification example:  
https://keras.io/examples/timeseries/timeseries_classification_transformer/

Official Keras LSTM weather forecasting example:  
https://keras.io/examples/timeseries/timeseries_weather_forecasting/
