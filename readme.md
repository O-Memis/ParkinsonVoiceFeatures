# Parkinson Dataset with Replicated Acoustic Features
<br><br>
**Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/489/parkinson+dataset+with+replicated+acoustic+features)  
**Authors:** Naranjo et al. (2016) <br><br>

## Dataset Overview

The Parkinson Dataset contains acoustic features extracted from voice recordings of subjects, including individuals with Parkinson's Disease (PD). The dataset consists of 240 rows and 48 columns, with each row representing a recording from one of the subjects. <br><br>

### Dataset Structure

- **Rows:** 240 (80 subjects x 3 recordings per subject)
- **Columns:** 48 <br>

Each subject's phonation of the vowel sound /a/ is recorded three times. The audio recordings are processed to extract various acoustic features. <br><br>

### Important Note

Each of the 240 rows cannot be used independently. Aggregation of inputs should be employed for analysis. <br><br>

## Variable Information

The dataset includes the following columns: <br>

| Column Name                | Description                                             |
|----------------------------|---------------------------------------------------------|
| **ID**                     | Subject's identifier                                    |
| **Recording**              | Number of the recording                                 |
| **Status**                 | 0 = Healthy; 1 = PD                                    |
| **Gender**                 | 0 = Man; 1 = Woman                                     |
| **Pitch Perturbation**     | - Jitter_rel: Relative jitter                           |
|                            | - Jitter_abs: Absolute jitter                           |
|                            | - Jitter_RAP: Relative average perturbation            |
|                            | - Jitter_PPQ: Pitch perturbation quotient               |
| **Amplitude Perturbation** | - Shim_loc: Local shimmer                              |
|                            | - Shim_dB: Shimmer in dB                               |
|                            | - Shim_APQ3: 3-point amplitude perturbation quotient    |
|                            | - Shim_APQ5: 5-point amplitude perturbation quotient    |
|                            | - Shim_APQ11: 11-point amplitude perturbation quotient   |
| **Harmonic-to-Noise Ratio**| - HNR05: HNR in 0-500 Hz                              |
|                            | - HNR15: HNR in 0-1500 Hz                             |
|                            | - HNR25: HNR in 0-2500 Hz                             |
|                            | - HNR35: HNR in 0-3500 Hz                             |
|                            | - HNR38: HNR in 0-3800 Hz                             |
| **MFCCs**                 | - MFCC0 to MFCC12: Mel frequency cepstral coefficients |
| **Derivatives**           | - Delta0 to Delta12: Derivatives of MFCCs            |
| **Other Measures**         | - RPDE: Recurrence period density entropy               |
|                            | - DFA: Detrended fluctuation analysis                   |
|                            | - PPE: Pitch period entropy                              |
|                            | - GNE: Glottal-to-noise excitation ratio                | 

<br><br>

### Summary of Columns

- **44 features** + **1 label** + **1 gender** + **1 ID** + **1 recording number** = **48 columns in total**

## Data Types <br>

The dataset contains the following data types for each column:

| Column      | Non-Null Count | Dtype   |
|-------------|----------------|---------|
| ID          | 240 non-null   | object  |
| Recording   | 240 non-null   | int64   |
| Status      | 240 non-null   | int64   |
| Gender      | 240 non-null   | int64   |
| Jitter_rel  | 240 non-null   | float64 |
| Jitter_abs  | 240 non-null   | float64 |
| Jitter_RAP  | 240 non-null   | float64 |
| Jitter_PPQ  | 240 non-null   | float64 |
| Shim_loc    | 240 non-null   | float64 |
| Shim_dB     | 240 non-null   | float64 |
| Shim_APQ3   | 240 non-null   | float64 |
| Shim_APQ5   | 240 non-null   | float64 |
| Shim_APQ11  | 240 non-null   | float64 |
| HNR05       | 240 non-null   | float64 |
| HNR15       | 240 non-null   | float64 |
| HNR25       | 240 non-null   | float64 |
| HNR35       | 240 non-null   | float64 |
| HNR38       | 240 non-null   | float64 |
| RPDE        | 240 non-null   | float64 |
| DFA         | 240 non-null   | float64 |
| PPE         | 240 non-null   | float64 |
| GNE         | 240 non-null   | float64 |
| MFCC0       | 240 non-null   | float64 |
| MFCC1       | 240 non-null   | float64 |
| MFCC2       | 240 non-null   | float64 |
| MFCC3       | 240 non-null   | float64 |
| MFCC4       | 240 non-null   | float64 |
| MFCC5       | 240 non-null   | float64 |
| MFCC6       | 240 non-null   | float64 |
| MFCC7       | 240 non-null   | float64 |
| MFCC8       | 240 non-null   | float64 |
| MFCC9       | 240 non-null   | float64 |
| MFCC10      | 240 non-null   | float64 |
| MFCC11      | 240 non-null   | float64 |
| MFCC12      | 240 non-null   | float64 |
| Delta0      | 240 non-null   | float64 |
| Delta1      | 240 non-null   | float64 |
| Delta2      | 240 non-null   | float64 |
| Delta3      | 240 non-null   | float64 |
| Delta4      | 240 non-null   | float64 |
| Delta5      | 240 non-null   | float64 |
| Delta6      | 240 non-null   | float64 |
| Delta7      | 240 non-null   | float64 |
| Delta8      | 240 non-null   | float64 |
| Delta9      | 240 non-null   | float64 |
| Delta10     | 240 non-null   | float64 |
| Delta11     | 240 non-null   | float64 |
| Delta12     | 240 non-null   | float64 |

<br><br>


