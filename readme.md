# Exploring the application of AI to student essay assessment

Apply a general-purpose LLM to the scoring of open-ended student essays and see how it could be aligned with human scoring.

# Outline

Zero- and few-shot learning is compared with baseline approaches. It was found through experimentation 
that examples must be provided to the LLM, in a few-shot learning fashion, in order to better align with human scoring. Additionally, breaking up the assessment onto a few features (e.g., Clarity and consistency) was also needed to significantly improve over a strong TF-IDF baseline.

The rest of this report consists of the following sections:
- Setup: environment setup and data gathering.
- Imports: get the needed packages.
- Load and process data: load the train and test sets from the downloaded Persuade 2.0 dataset.
- Modeling: evaluate test set responses over baselines and the LLM under various prompting schemes.
- Results: compare how all the algorithms align with human assesment labels.
- Further work: possible next steps for better automated assesment using LLMs.

# Setup

To run this notebook, the following setup is needed:
- A conda environment with all needed packages.
- The gguf file for an LLM to be used with llama_cpp.
- The Persuade 2.0 dataset.

The conda environment for this notebook is specified in the "llama_cpp_environment.yml" file and can be recreated like so:

```conda env create -f llama_cpp_environment.yml```

The LLM used here was gemma-4-31B which can be downloaded from [here](https://huggingface.co/unsloth/gemma-4-31B-it-qat-GGUF/tree/main). But other LLMs can of course be used too. Replace the model path at the LLM instantiation section below.

The Persuade 2.0 dataset can be downloaded from [here](https://github.com/scrosseye/persuade_corpus_2.0). This github page 
includes links to the [training](https://drive.google.com/file/d/13phHyDzIsb0MHyJr6q-B-qIa9P2tM135/view?usp=sharing) and [test](https://drive.google.com/file/d/1K1SIJiG-2zWgMlTzxQeYOcLwOsFaVel1/view?usp=sharing). To unpack the test set file use the password: persuade_test. Then replace the file paths of the unpacked files in the train and test loading data sections below.

# Imports


```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

import matplotlib.pyplot as plt
import seaborn as sns
sns.set()

from tqdm.auto import tqdm
import os
from llama_cpp import Llama
import json
```

# Load and process the data

## train


```python
train_df_raw = pd.read_csv('/path/to/download/directory/persuade_corpus_2.0_train.csv')

# Filter to 3 prompts with clean demographic labels
target_prompts = train_df_raw["prompt_name"].value_counts().head(3).index.tolist()
train_sub_df = train_df_raw[train_df_raw["prompt_name"].isin(target_prompts)].dropna(
    subset=["full_text", "holistic_essay_score", "ell_status", "economically_disadvantaged"]
).copy()

train_sub_df["word_count"] = train_sub_df["full_text"].str.split().str.len()

# Stratified sample: 100 essays per prompt, balanced by holistic score
train_sampled_df = (
    train_sub_df.groupby(["prompt_name", "holistic_essay_score"]) #, group_keys=False)
    .apply(lambda g: g.sample(n=min(len(g), 17), random_state=42))
    .reset_index()
    .groupby("prompt_name") #, group_keys=False)
    .apply(lambda g: g.sample(n=min(len(g), 100), random_state=42))
    .reset_index() #drop=True)
)

train_df = train_sampled_df.drop(anchors.index).reset_index(drop=True)
```


```python
train_df
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>prompt_name</th>
      <th>level_1</th>
      <th>holistic_essay_score</th>
      <th>level_2</th>
      <th>essay_id</th>
      <th>essay_id_comp</th>
      <th>competition_set</th>
      <th>full_text</th>
      <th>discourse_id</th>
      <th>discourse_start</th>
      <th>...</th>
      <th>source_text</th>
      <th>assignment</th>
      <th>gender</th>
      <th>grade_level</th>
      <th>ell_status</th>
      <th>race_ethnicity</th>
      <th>economically_disadvantaged</th>
      <th>student_disability_status</th>
      <th>essay_word_count</th>
      <th>word_count</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Distance learning</td>
      <td>42</td>
      <td>3</td>
      <td>147159</td>
      <td>AAAUUP138180000092232125_OR</td>
      <td>0016926B079C</td>
      <td>train</td>
      <td>I think that students would benefit from learn...</td>
      <td>1.621080e+12</td>
      <td>891</td>
      <td>...</td>
      <td>NaN</td>
      <td>Some schools offer distance learning as an opt...</td>
      <td>M</td>
      <td>12.0</td>
      <td>Yes</td>
      <td>Black/African American</td>
      <td>Economically disadvantaged</td>
      <td>Identified as having disability</td>
      <td>264</td>
      <td>261</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Distance learning</td>
      <td>40</td>
      <td>3</td>
      <td>143431</td>
      <td>AAAXMP138200002112472125_OR</td>
      <td>26E36C5938C1</td>
      <td>train</td>
      <td>I think that students would benfit from distan...</td>
      <td>1.621480e+12</td>
      <td>436</td>
      <td>...</td>
      <td>NaN</td>
      <td>Some schools offer distance learning as an opt...</td>
      <td>M</td>
      <td>10.0</td>
      <td>No</td>
      <td>Black/African American</td>
      <td>Economically disadvantaged</td>
      <td>Not identified as having disability</td>
      <td>226</td>
      <td>227</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Distance learning</td>
      <td>90</td>
      <td>6</td>
      <td>145229</td>
      <td>AAAXMP138200001541222125_OR</td>
      <td>EDACE717C302</td>
      <td>train</td>
      <td>In the age of computers and instantaneous comm...</td>
      <td>1.621290e+12</td>
      <td>4798</td>
      <td>...</td>
      <td>NaN</td>
      <td>Some schools offer distance learning as an opt...</td>
      <td>M</td>
      <td>11.0</td>
      <td>No</td>
      <td>Asian/Pacific Islander</td>
      <td>Not economically disadvantaged</td>
      <td>Not identified as having disability</td>
      <td>937</td>
      <td>947</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Distance learning</td>
      <td>45</td>
      <td>3</td>
      <td>141561</td>
      <td>AAAUUP138180000392402125_OR</td>
      <td>2E8A8C550F8D</td>
      <td>train</td>
      <td>This essay is about some schools offer distanc...</td>
      <td>1.622140e+12</td>
      <td>232</td>
      <td>...</td>
      <td>NaN</td>
      <td>Some schools offer distance learning as an opt...</td>
      <td>F</td>
      <td>12.0</td>
      <td>Yes</td>
      <td>Hispanic/Latino</td>
      <td>Economically disadvantaged</td>
      <td>Not identified as having disability</td>
      <td>415</td>
      <td>418</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Distance learning</td>
      <td>10</td>
      <td>1</td>
      <td>140234</td>
      <td>AAAUUP138180000133542125_OR</td>
      <td>4548C04F9AC7</td>
      <td>train</td>
      <td>I think they can attend to do it at home to fi...</td>
      <td>1.621630e+12</td>
      <td>0</td>
      <td>...</td>
      <td>NaN</td>
      <td>Some schools offer distance learning as an opt...</td>
      <td>F</td>
      <td>12.0</td>
      <td>Yes</td>
      <td>Asian/Pacific Islander</td>
      <td>Not economically disadvantaged</td>
      <td>Identified as having disability</td>
      <td>952</td>
      <td>959</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>190</th>
      <td>Seeking multiple opinions</td>
      <td>162</td>
      <td>4</td>
      <td>155491</td>
      <td>AAAXMP138200001046522810_OR</td>
      <td>7E558B4E7009</td>
      <td>train</td>
      <td>Seeking multiple opinions is always better tha...</td>
      <td>1.617910e+12</td>
      <td>1981</td>
      <td>...</td>
      <td>NaN</td>
      <td>When people ask for advice, they sometimes tal...</td>
      <td>M</td>
      <td>8.0</td>
      <td>No</td>
      <td>Hispanic/Latino</td>
      <td>Not economically disadvantaged</td>
      <td>Not identified as having disability</td>
      <td>410</td>
      <td>414</td>
    </tr>
    <tr>
      <th>191</th>
      <td>Seeking multiple opinions</td>
      <td>173</td>
      <td>5</td>
      <td>160308</td>
      <td>AAAXMP138200000617372810_OR</td>
      <td>EE619355F724</td>
      <td>train</td>
      <td>You have been hit with an emotional roller coa...</td>
      <td>1.618290e+12</td>
      <td>3542</td>
      <td>...</td>
      <td>NaN</td>
      <td>When people ask for advice, they sometimes tal...</td>
      <td>F</td>
      <td>8.0</td>
      <td>No</td>
      <td>Hispanic/Latino</td>
      <td>Not economically disadvantaged</td>
      <td>Not identified as having disability</td>
      <td>1087</td>
      <td>1093</td>
    </tr>
    <tr>
      <th>192</th>
      <td>Seeking multiple opinions</td>
      <td>116</td>
      <td>2</td>
      <td>154113</td>
      <td>AAAXMP138200000481462810_OR</td>
      <td>04B9D7851CAC</td>
      <td>train</td>
      <td>I think when people show act of kindness can h...</td>
      <td>1.618080e+12</td>
      <td>800</td>
      <td>...</td>
      <td>NaN</td>
      <td>When people ask for advice, they sometimes tal...</td>
      <td>M</td>
      <td>8.0</td>
      <td>No</td>
      <td>Hispanic/Latino</td>
      <td>Economically disadvantaged</td>
      <td>Not identified as having disability</td>
      <td>727</td>
      <td>323</td>
    </tr>
    <tr>
      <th>193</th>
      <td>Seeking multiple opinions</td>
      <td>194</td>
      <td>6</td>
      <td>157227</td>
      <td>AAAXMP138200001100562810_OR</td>
      <td>588FB665A03C</td>
      <td>train</td>
      <td>Generic_Name is having a test tomorrow and nee...</td>
      <td>1.618350e+12</td>
      <td>5759</td>
      <td>...</td>
      <td>NaN</td>
      <td>When people ask for advice, they sometimes tal...</td>
      <td>M</td>
      <td>8.0</td>
      <td>No</td>
      <td>White</td>
      <td>Not economically disadvantaged</td>
      <td>Not identified as having disability</td>
      <td>1157</td>
      <td>1170</td>
    </tr>
    <tr>
      <th>194</th>
      <td>Seeking multiple opinions</td>
      <td>153</td>
      <td>4</td>
      <td>165399</td>
      <td>AAAXMP138200000780752810_OR</td>
      <td>F52B9A0882BB</td>
      <td>train</td>
      <td>When people ask for advice, they sometimes tal...</td>
      <td>1.618290e+12</td>
      <td>144</td>
      <td>...</td>
      <td>NaN</td>
      <td>When people ask for advice, they sometimes tal...</td>
      <td>M</td>
      <td>8.0</td>
      <td>No</td>
      <td>Hispanic/Latino</td>
      <td>Economically disadvantaged</td>
      <td>Not identified as having disability</td>
      <td>374</td>
      <td>378</td>
    </tr>
  </tbody>
</table>
<p>195 rows × 30 columns</p>
</div>



the relevant fields for the present analysis are "prompt_name" (topic), "assignment" (brief description of the task at hand), "holistic_essay_score" (human labels), and "full_text" (the student essay). Other fields will be used in coming follow up work to extract demographic insights and, possibly, adapt LLM prompts to particular cohorts.

## val


```python
test_df_raw = pd.read_csv('/path/to/download/directory/persuade_corpus_2.0_test.csv')

# Filter to the 3 prompts with clean demographic labels
test_sub_df = test_df_raw[test_df_raw["prompt_name"].isin(target_prompts)].dropna(
    subset=["full_text", "holistic_essay_score", "ell_status", "economically_disadvantaged"]
).copy()

test_sub_df["word_count"] = test_sub_df["full_text"].str.split().str.len()

# Stratified sample: 100 essays per prompt, balanced by holistic score
test_df = (
    test_sub_df.groupby(["prompt_name", "holistic_essay_score"]) #, group_keys=False)
    .apply(lambda g: g.sample(n=min(len(g), 17), random_state=42))
    .reset_index()
    .groupby("prompt_name") #, group_keys=False)
    .apply(lambda g: g.sample(n=min(len(g), 100), random_state=42))
    .reset_index() #drop=True)
)
```


```python
test_df
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>prompt_name</th>
      <th>level_1</th>
      <th>holistic_essay_score</th>
      <th>level_2</th>
      <th>essay_id</th>
      <th>essay_id_comp</th>
      <th>competition_set</th>
      <th>full_text</th>
      <th>discourse_id</th>
      <th>discourse_start</th>
      <th>...</th>
      <th>source_text</th>
      <th>assignment</th>
      <th>gender</th>
      <th>grade_level</th>
      <th>ell_status</th>
      <th>race_ethnicity</th>
      <th>economically_disadvantaged</th>
      <th>student_disability_status</th>
      <th>essay_word_count</th>
      <th>word_count</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Distance learning</td>
      <td>30</td>
      <td>2</td>
      <td>111185</td>
      <td>AAAXMP138200001501632125_OR</td>
      <td>90B0118A8C55</td>
      <td>test</td>
      <td>Some student no have access to schools because...</td>
      <td>1.621770e+12</td>
      <td>1199</td>
      <td>...</td>
      <td>NaN</td>
      <td>Some schools offer distance learning as an opt...</td>
      <td>M</td>
      <td>12.0</td>
      <td>Yes</td>
      <td>Hispanic/Latino</td>
      <td>Economically disadvantaged</td>
      <td>Not identified as having disability</td>
      <td>454</td>
      <td>458</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Distance learning</td>
      <td>67</td>
      <td>4</td>
      <td>106378</td>
      <td>AAAXMP138200000900642125_OR</td>
      <td>8B4E52225236</td>
      <td>test</td>
      <td>Do you think students would benefit from being...</td>
      <td>1.621430e+12</td>
      <td>1308</td>
      <td>...</td>
      <td>NaN</td>
      <td>Some schools offer distance learning as an opt...</td>
      <td>F</td>
      <td>11.0</td>
      <td>No</td>
      <td>Hispanic/Latino</td>
      <td>Not economically disadvantaged</td>
      <td>Not identified as having disability</td>
      <td>484</td>
      <td>486</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Distance learning</td>
      <td>62</td>
      <td>4</td>
      <td>110052</td>
      <td>AAAUUP138180000393272125_OR</td>
      <td>A66B93C3C8F1</td>
      <td>test</td>
      <td>Does taking online classes benefits your knowl...</td>
      <td>1.621270e+12</td>
      <td>854</td>
      <td>...</td>
      <td>NaN</td>
      <td>Some schools offer distance learning as an opt...</td>
      <td>F</td>
      <td>12.0</td>
      <td>Yes</td>
      <td>Hispanic/Latino</td>
      <td>Not economically disadvantaged</td>
      <td>Not identified as having disability</td>
      <td>784</td>
      <td>678</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Distance learning</td>
      <td>47</td>
      <td>3</td>
      <td>111975</td>
      <td>AAAXMP138200001631582125_OR</td>
      <td>2DF807DD1767</td>
      <td>test</td>
      <td>Students that take classes from home is way ea...</td>
      <td>1.621830e+12</td>
      <td>868</td>
      <td>...</td>
      <td>NaN</td>
      <td>Some schools offer distance learning as an opt...</td>
      <td>M</td>
      <td>11.0</td>
      <td>Yes</td>
      <td>Hispanic/Latino</td>
      <td>Not economically disadvantaged</td>
      <td>Not identified as having disability</td>
      <td>315</td>
      <td>319</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Distance learning</td>
      <td>42</td>
      <td>3</td>
      <td>109954</td>
      <td>AAAXMP138200000963352125_OR</td>
      <td>370E7C2794AB</td>
      <td>test</td>
      <td>Everyone has different perspective learning on...</td>
      <td>1.622130e+12</td>
      <td>472</td>
      <td>...</td>
      <td>NaN</td>
      <td>Some schools offer distance learning as an opt...</td>
      <td>F</td>
      <td>11.0</td>
      <td>No</td>
      <td>White</td>
      <td>Not economically disadvantaged</td>
      <td>Identified as having disability</td>
      <td>553</td>
      <td>561</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>144</th>
      <td>Seeking multiple opinions</td>
      <td>109</td>
      <td>3</td>
      <td>112033</td>
      <td>AAAXMP138200001471962810_OR</td>
      <td>9.92E+12</td>
      <td>test</td>
      <td>Have you every though about seeking advice for...</td>
      <td>1.617640e+12</td>
      <td>2015</td>
      <td>...</td>
      <td>NaN</td>
      <td>When people ask for advice, they sometimes tal...</td>
      <td>F</td>
      <td>8.0</td>
      <td>Yes</td>
      <td>Black/African American</td>
      <td>Not economically disadvantaged</td>
      <td>Not identified as having disability</td>
      <td>521</td>
      <td>527</td>
    </tr>
    <tr>
      <th>145</th>
      <td>Seeking multiple opinions</td>
      <td>144</td>
      <td>5</td>
      <td>112059</td>
      <td>AAAXMP138200002076182810_OR</td>
      <td>18409261F5C2</td>
      <td>test</td>
      <td>80% of Americans believe seeking multiple opin...</td>
      <td>1.617820e+12</td>
      <td>5806</td>
      <td>...</td>
      <td>NaN</td>
      <td>When people ask for advice, they sometimes tal...</td>
      <td>M</td>
      <td>8.0</td>
      <td>No</td>
      <td>Asian/Pacific Islander</td>
      <td>Economically disadvantaged</td>
      <td>Not identified as having disability</td>
      <td>1050</td>
      <td>1056</td>
    </tr>
    <tr>
      <th>146</th>
      <td>Seeking multiple opinions</td>
      <td>116</td>
      <td>3</td>
      <td>112025</td>
      <td>AAAXMP138200001471962810_OR</td>
      <td>9.92E+12</td>
      <td>test</td>
      <td>Have you every though about seeking advice for...</td>
      <td>1.617640e+12</td>
      <td>307</td>
      <td>...</td>
      <td>NaN</td>
      <td>When people ask for advice, they sometimes tal...</td>
      <td>F</td>
      <td>8.0</td>
      <td>Yes</td>
      <td>Black/African American</td>
      <td>Not economically disadvantaged</td>
      <td>Not identified as having disability</td>
      <td>521</td>
      <td>527</td>
    </tr>
    <tr>
      <th>147</th>
      <td>Seeking multiple opinions</td>
      <td>130</td>
      <td>4</td>
      <td>112063</td>
      <td>AAAXMP138200002091652810_OR</td>
      <td>D46BCB48440A</td>
      <td>test</td>
      <td>When people ask for advice,they sometimes talk...</td>
      <td>1.617920e+12</td>
      <td>215</td>
      <td>...</td>
      <td>NaN</td>
      <td>When people ask for advice, they sometimes tal...</td>
      <td>F</td>
      <td>8.0</td>
      <td>No</td>
      <td>Black/African American</td>
      <td>Economically disadvantaged</td>
      <td>Not identified as having disability</td>
      <td>373</td>
      <td>363</td>
    </tr>
    <tr>
      <th>148</th>
      <td>Seeking multiple opinions</td>
      <td>140</td>
      <td>5</td>
      <td>112050</td>
      <td>AAAXMP138200002076182810_OR</td>
      <td>18409261F5C2</td>
      <td>test</td>
      <td>80% of Americans believe seeking multiple opin...</td>
      <td>1.617820e+12</td>
      <td>891</td>
      <td>...</td>
      <td>NaN</td>
      <td>When people ask for advice, they sometimes tal...</td>
      <td>M</td>
      <td>8.0</td>
      <td>No</td>
      <td>Asian/Pacific Islander</td>
      <td>Economically disadvantaged</td>
      <td>Not identified as having disability</td>
      <td>1050</td>
      <td>1056</td>
    </tr>
  </tbody>
</table>
<p>149 rows × 30 columns</p>
</div>



## labels


```python
y_train, y_test = train_df["holistic_essay_score"].values, test_df["holistic_essay_score"].values
y_train.shape, y_test.shape
```




    ((195,), (149,))




```python

```


```python
np.unique(y_train), np.unique(y_test)
```




    (array([1, 2, 3, 4, 5, 6]), array([1, 2, 3, 4, 5, 6]))



# Modeling

## Instantiating a local LLM


```python
llm = Llama(
    model_path='/path/to/model/guff/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf',
    n_ctx=32000, #8192,  # Increased context for full anchor essays
    n_gpu_layers=-1,
    verbose=False,
)
```

    llama_kv_cache_iswa: using full-size SWA cache (ref: https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055)
    llama_kv_cache: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to 4096
    llama_kv_cache: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to 4096


## Sample LLM response

For illustration, here is a sample LLM response for a few-shot learning prompt:


```python
score_essay_few_shot(essay, topic, examples)
```




    {'analysis': 'The essay maintains a clear position but relies on repetitive, fabricated anecdotes with placeholder names that undermine the credibility of the reasoning. While the structure is organized, the content is overly formulaic and the examples are often illogical or surreal.',
     'position_and_focus': 5,
     'evidence_and_reasoning': 2,
     'organization_and_style': 3}



As will be seen below, the LLM is instructed to respond in JSON format (which eases the response parsing). The requested 
fields are an analysis and one or more numeric scores from 1 to 6. 

## Baseline 1: random preds


```python
y_test_pred_baseline1 = np.random.randint(1, 7, y_test.size)
y_test_pred_baseline1.shape
```




    (149,)




```python
accuracy_score(y_test, y_test_pred_baseline1)
```




    0.18120805369127516




```python
1 / 6
```




    0.16666666666666666



Accuracy close to random draw as expected.


```python
fig, ax = plt.subplots(1, 1)
disp = ConfusionMatrixDisplay.from_predictions(
    y_test, 
    y_test_pred_baseline1, 
    display_labels=range(1, 7),
    cmap=plt.cm.Blues,
    ax = ax,
)
ax.set_title('random')
```




    Text(0.5, 1.0, 'random')




    
![png](output_35_1.png)
    


## Baseline 2: Ridge regression + TF-IDF


```python
vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
X_train_tfidf = vec.fit_transform(train_df["full_text"])
X_test_tfidf = vec.transform(test_df["full_text"])

ridge = Ridge(alpha=1.0).fit(X_train_tfidf, y_train)
y_test_pred_baseline2 = np.clip(np.round(ridge.predict(X_test_tfidf)), 1, 6).astype(int)

accuracy_score(y_test, y_test_pred_baseline2)
```




    0.40939597315436244




```python
fig, ax = plt.subplots(1, 1)
disp = ConfusionMatrixDisplay.from_predictions(
    y_test, 
    y_test_pred_baseline2, 
    display_labels=range(1, 7),
    cmap=plt.cm.Blues,
    ax = ax,
)
ax.set_title('TF-IDF')
```




    Text(0.5, 1.0, 'TF-IDF')




    
![png](output_38_1.png)
    


## Zero shot learning


```python
def score_essay(essay_text, prompt_name, assignment):
    system_msg = (
        "You are a senior psychometric essay rater. Use the full 1-6 scale, including 1, 2, 5, and 6 "
        "when warranted. First write a concise 2-sentence critique in 'analysis', then assign each trait score."
    )
    scoring = (
        "Evaluate the student essay on a 1–6 scale:\n"
        "6 = Mastery (thorough, persuasive, cohesive, virtually error-free)\n"
        "5 = Proficient (clear claim, solid support, logical flow, minor errors)\n"
        "4 = Competent (identifiable claim, adequate/general support, basic structure)\n"
        "3 = Developing (vague/shifting claim, thin or repetitive support, weak structure)\n"
        "2 = Emerging (unclear claim, minimal/off-topic support, disorganized)\n"
        "1 = Unsatisfactory (incoherent, off-prompt, or too brief to evaluate)"
    )
    user_msg = (
        "Task: Score a student's essay for the given topic.\n\n"
        f"Topic: {prompt_name}\n{assignment}\n\n"
        f"Scoring guide:\n{scoring}\n\n"
        f"Student essay:\n{essay_text}\n\n"
    )
    output_json_schema = {
        "type": "object",
        "properties": {
            "analysis": {"type": "string"},
            "score": {"type": "integer", "minimum": 1, "maximum": 6},
        },
        "required": [
            "analysis",
            "score",
        ],
    }
    resp = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,
        max_tokens=300,
        response_format={"type": "json_object", "schema": output_json_schema},
    )
    
    return json.loads(resp["choices"][0]["message"]["content"])
    

eval_df = pd.read_parquet("data/val_df.parquet")

# Run inference
records = []

for i, row in tqdm(eval_df.iterrows(), total=len(eval_df)):
    out = score_essay(
        row["full_text"], row["prompt_name"], row['assignment'],
    )
    records.append(out)

res = pd.concat([eval_df.reset_index(drop=True), pd.DataFrame(records)], axis=1)

y_test = res['holistic_essay_score'].values
y_test_pred = res['score'].values
y_test_pred = np.clip(np.round(y_test_pred), 1, 6).astype(int)
fig, ax = plt.subplots(1, 1)
disp = ConfusionMatrixDisplay.from_predictions(
    y_test, 
    y_test_pred, 
    display_labels=range(1, 7),
    cmap=plt.cm.Blues,
    ax = ax,
)
# ax.set_title('random')
accuracy_score(y_test, y_test_pred)
```


      0%|          | 0/149 [00:00<?, ?it/s]





    0.3288590604026846




    
![png](output_40_2.png)
    



```python
y_test_pred_zero_shot = y_test_pred.copy()
```

## Zero shot learning with featured LLM scoring

Divide and conquer: break up the LLM assesment over a few relevant dimensions, then average the sub-scores.


```python
def score_essay(essay_text, prompt_name, assignment):
    system_msg = (
        "You are a senior psychometric essay rater. Use the full 1-6 scale, including 1, 2, 5, and 6 "
        "when warranted. First write a concise 2-sentence critique in 'analysis', then assign each trait score."
    )
    scoring = (
        "Evaluate the student essay on a 1–6 scale across three traits:\n"
        "1. position_and_focus: Clarity and consistency of the thesis/claim addressing the prompt.\n"
        "2. evidence_and_reasoning: Depth, relevance, and elaboration of supporting arguments and examples.\n"
        "3. organization_and_style: Logical progression, transitions, sentence variety, and clarity.\n\n"
        
        "Scale Guide:\n"
        "6 = Mastery (thorough, persuasive, cohesive, virtually error-free)\n"
        "5 = Proficient (clear claim, solid support, logical flow, minor errors)\n"
        "4 = Competent (identifiable claim, adequate/general support, basic structure)\n"
        "3 = Developing (vague/shifting claim, thin or repetitive support, weak structure)\n"
        "2 = Emerging (unclear claim, minimal/off-topic support, disorganized)\n"
        "1 = Unsatisfactory (incoherent, off-prompt, or too brief to evaluate)"
    )
    user_msg = (
        "Task: Score a student's essay for the given topic.\n\n"
        f"Topic: {prompt_name}\n{assignment}\n\n"
        f"Scoring guide:\n{scoring}\n\n"
        f"Student essay:\n{essay_text}\n\n"
    )
    output_json_schema = {
        "type": "object",
        "properties": {
            "analysis": {"type": "string"},
            "position_and_focus": {"type": "integer", "minimum": 1, "maximum": 6},
            "evidence_and_reasoning": {"type": "integer", "minimum": 1, "maximum": 6},
            "organization_and_style": {"type": "integer", "minimum": 1, "maximum": 6},
        },
        "required": [
            "analysis",
            "position_and_focus",
            "evidence_and_reasoning",
            "organization_and_style",
        ],
    }
    resp = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,
        max_tokens=300,
        response_format={"type": "json_object", "schema": output_json_schema},
    )
    
    return json.loads(resp["choices"][0]["message"]["content"])
    

eval_df = pd.read_parquet("data/val_df.parquet")

# Run inference
records = []

for i, row in tqdm(eval_df.iterrows(), total=len(eval_df)):
    out = score_essay(
        row["full_text"], row["prompt_name"], row['assignment'],
    )
    records.append(out)

res = pd.concat([eval_df.reset_index(drop=True), pd.DataFrame(records)], axis=1)
res["raw_mean_score"] = res[
    ["position_and_focus", "evidence_and_reasoning", "organization_and_style"]
].mean(axis=1)
res["raw_rounded"] = np.clip(np.round(res["raw_mean_score"]), 1, 6).astype(int)

y_test_pred = res['raw_rounded'].values
fig, ax = plt.subplots(1, 1)
disp = ConfusionMatrixDisplay.from_predictions(
    y_test, 
    y_test_pred, 
    display_labels=range(1, 7),
    cmap=plt.cm.Blues,
    ax = ax,
)
# ax.set_title('random')
accuracy_score(y_test, y_test_pred)
```


      0%|          | 0/149 [00:00<?, ?it/s]





    0.3221476510067114




    
![png](output_44_2.png)
    



```python
y_test_pred_zero_shot_feat = y_test_pred.copy()
```

## Few shot learning

Give examples of human assessments to the LLM.


```python
def score_essay(essay_text, prompt_name, assignment, examples_text):
    system_msg = (
        "You are a senior psychometric essay rater. Use the full 1-6 scale, including 1, 2, 5, and 6 "
        "when warranted. First write a concise 2-sentence critique in 'analysis', then assign each trait score."
    )
    scoring = (
        "Evaluate the student essay on a 1–6 scale:\n"
        "6 = Mastery (thorough, persuasive, cohesive, virtually error-free)\n"
        "5 = Proficient (clear claim, solid support, logical flow, minor errors)\n"
        "4 = Competent (identifiable claim, adequate/general support, basic structure)\n"
        "3 = Developing (vague/shifting claim, thin or repetitive support, weak structure)\n"
        "2 = Emerging (unclear claim, minimal/off-topic support, disorganized)\n"
        "1 = Unsatisfactory (incoherent, off-prompt, or too brief to evaluate)"
    )
    user_msg = (
        "Task: Score a student's essay for the given topic.\n\n"
        f"Topic: {prompt_name}\n{assignment}\n\n"
        f"Scoring guide:\n{scoring}\n\n"
        f"Scoring Examples for this topic:\n{examples_text}\n\n"
        f"Student Essay:\n{essay_text}\n\n"
        "Where appropriate, try to follow a scoring similar to the given examples.\n\n"
    )
    output_json_schema = {
        "type": "object",
        "properties": {
            "analysis": {"type": "string"},
            "score": {"type": "integer", "minimum": 1, "maximum": 6},
        },
        "required": [
            "analysis",
            "score",
        ],
    }
    resp = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,
        max_tokens=300,
        response_format={"type": "json_object", "schema": output_json_schema},
    )
    
    return json.loads(resp["choices"][0]["message"]["content"])
    

eval_df = pd.read_parquet("data/val_df.parquet")
train_df = pd.read_parquet("data/train_df.parquet")
examples_df = train_df.groupby("prompt_name").sample(10)
examples_dict = {}

for pname, grp in examples_df.groupby("prompt_name"):
    grp_sorted = grp.sort_values("holistic_essay_score")
    snippets = [
        f"--- Anchor (Human Score = {int(r.holistic_essay_score)}) ---\n{r.full_text}"
        for _, r in grp_sorted.iterrows()
    ]
    examples_dict[pname] = "\n\n".join(snippets)

# Run inference
records = []

for i, row in tqdm(eval_df.iterrows(), total=len(eval_df)):
    out = score_essay(
        row["full_text"], row["prompt_name"], row['assignment'], examples_dict.get(row["prompt_name"], ""),
    )
    records.append(out)

res = pd.concat([eval_df.reset_index(drop=True), pd.DataFrame(records)], axis=1)

y_test = res['holistic_essay_score'].values
y_test_pred = res['score'].values
y_test_pred = np.clip(np.round(y_test_pred), 1, 6).astype(int)

fig, ax = plt.subplots(1, 1)
disp = ConfusionMatrixDisplay.from_predictions(
    y_test, 
    y_test_pred, 
    display_labels=range(1, 7),
    cmap=plt.cm.Blues,
    ax = ax,
)
# ax.set_title('random')
accuracy_score(y_test, y_test_pred)
```


      0%|          | 0/149 [00:00<?, ?it/s]





    0.4228187919463087




    
![png](output_48_2.png)
    



```python
y_test_pred_few_shot = y_test_pred.copy()
```

## Few shot learning with featured LLM scoring


```python
def score_essay(essay_text, prompt_name, examples_text, assignment):
    system_msg = (
        "You are a senior psychometric essay rater. Use the full 1-6 scale, including 1, 2, 5, and 6 "
        "when warranted. First write a concise 2-sentence critique in 'analysis', then assign each trait score."
    )
    scoring = (
        "Evaluate the student essay on a 1–6 scale across three traits:\n"
        "1. position_and_focus: Clarity and consistency of the thesis/claim addressing the prompt.\n"
        "2. evidence_and_reasoning: Depth, relevance, and elaboration of supporting arguments and examples.\n"
        "3. organization_and_style: Logical progression, transitions, sentence variety, and clarity.\n\n"
        
        "Scale Guide:\n"
        "6 = Mastery (thorough, persuasive, cohesive, virtually error-free)\n"
        "5 = Proficient (clear claim, solid support, logical flow, minor errors)\n"
        "4 = Competent (identifiable claim, adequate/general support, basic structure)\n"
        "3 = Developing (vague/shifting claim, thin or repetitive support, weak structure)\n"
        "2 = Emerging (unclear claim, minimal/off-topic support, disorganized)\n"
        "1 = Unsatisfactory (incoherent, off-prompt, or too brief to evaluate)"
    )
    user_msg = (
        "Task: Score an student's essay for the given topic.\n\n"
        f"Topic: {prompt_name}\n{assignment}\n\n"
        f"Scoring guide:\n{scoring}\n\n"
        f"Scoring Examples for this topic:\n{examples_text}\n\n"
        f"Student Essay:\n{essay_text}\n\n"
        "Where appropriate, try to follow a scoring similar to the given examples.\n\n"
        # f"Prompt Topic: {prompt_name}\n\n{requirements}\n\n"
        # f"Calibrated Anchor Examples for this Prompt:\n{examples_text}\n\n"
        # f"Target Student Essay:\n{essay_text}"
    )
    output_json_schema = {
        "type": "object",
        "properties": {
            "analysis": {"type": "string"},
            "position_and_focus": {"type": "integer", "minimum": 1, "maximum": 6},
            "evidence_and_reasoning": {"type": "integer", "minimum": 1, "maximum": 6},
            "organization_and_style": {"type": "integer", "minimum": 1, "maximum": 6},
        },
        "required": [
            "analysis",
            "position_and_focus",
            "evidence_and_reasoning",
            "organization_and_style",
        ],
    }
    resp = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,
        max_tokens=300,
        response_format={"type": "json_object", "schema": output_json_schema},
    )
    
    return json.loads(resp["choices"][0]["message"]["content"])
    

eval_df = pd.read_parquet("data/val_df.parquet")
train_df = pd.read_parquet("data/train_df.parquet")
examples_df = train_df.groupby("prompt_name").sample(10)

examples_dict = {}

for pname, grp in examples_df.groupby("prompt_name"):
    grp_sorted = grp.sort_values("holistic_essay_score")
    snippets = [
        f"--- Anchor (Human Score = {int(r.holistic_essay_score)}) ---\n{r.full_text}"
        for _, r in grp_sorted.iterrows()
    ]
    examples_dict[pname] = "\n\n".join(snippets)

# Run inference
records = []

for i, row in tqdm(eval_df.iterrows(), total=len(eval_df)):
    out = score_essay(
        row["full_text"], row["prompt_name"], examples_dict.get(row["prompt_name"], ""), row['assignment'],
    )
    records.append(out)

res = pd.concat([eval_df.reset_index(drop=True), pd.DataFrame(records)], axis=1)
res["raw_mean_score"] = res[
    ["position_and_focus", "evidence_and_reasoning", "organization_and_style"]
].mean(axis=1)
res["raw_rounded"] = np.clip(np.round(res["raw_mean_score"]), 1, 6).astype(int)

y_test_pred = res['raw_rounded'].values
fig, ax = plt.subplots(1, 1)
disp = ConfusionMatrixDisplay.from_predictions(
    y_test, 
    y_test_pred, 
    display_labels=range(1, 7),
    cmap=plt.cm.Blues,
    ax = ax,
)
# ax.set_title('random')
accuracy_score(y_test, y_test_pred)
```


      0%|          | 0/149 [00:00<?, ?it/s]





    0.5369127516778524




    
![png](output_51_2.png)
    



```python
y_test_pred_few_shot_feat = y_test_pred.copy()
```

# Results

Confusion matrices for the various approaches are plotted below.


```python
fig, axs = plt.subplots(3, 2, figsize=(20, 20))

ax = axs[0, 0]
disp = ConfusionMatrixDisplay.from_predictions(
    y_test, 
    y_test_pred_baseline1, 
    display_labels=range(1, 7),
    cmap=plt.cm.Blues,
    ax = ax,
)
acc = accuracy_score(y_test, y_test_pred_baseline1)
ax.set_title(f'Random, Acc = {np.round(acc, 2)}', fontdict={'fontsize': 18})

ax = axs[0, 1]
disp = ConfusionMatrixDisplay.from_predictions(
    y_test, 
    y_test_pred_baseline2, 
    display_labels=range(1, 7),
    cmap=plt.cm.Blues,
    ax = ax,
)
acc = accuracy_score(y_test, y_test_pred_baseline2)
ax.set_title(f'TF-IDF, Acc = {np.round(acc, 2)}', fontdict={'fontsize': 18})

ax = axs[1, 0]
disp = ConfusionMatrixDisplay.from_predictions(
    y_test, 
    y_test_pred_zero_shot, 
    display_labels=range(1, 7),
    cmap=plt.cm.Blues,
    ax = ax,
)
acc = accuracy_score(y_test, y_test_pred_zero_shot)
ax.set_title(f'Zero shot, Acc = {np.round(acc, 2)}', fontdict={'fontsize': 18})

ax = axs[1, 1]
disp = ConfusionMatrixDisplay.from_predictions(
    y_test, 
    y_test_pred_zero_shot_feat, 
    display_labels=range(1, 7),
    cmap=plt.cm.Blues,
    ax = ax,
)
acc = accuracy_score(y_test, y_test_pred_zero_shot_feat)
ax.set_title(f'Zero shot with features, Acc = {np.round(acc, 2)}', fontdict={'fontsize': 18})

ax = axs[2, 0]
disp = ConfusionMatrixDisplay.from_predictions(
    y_test, 
    y_test_pred_few_shot, 
    display_labels=range(1, 7),
    cmap=plt.cm.Blues,
    ax = ax,
)
acc = accuracy_score(y_test, y_test_pred_few_shot)
ax.set_title(f'Few shot, Acc = {np.round(acc, 2)}', fontdict={'fontsize': 18})

ax = axs[2, 1]
disp = ConfusionMatrixDisplay.from_predictions(
    y_test, 
    y_test_pred_few_shot_feat, 
    display_labels=range(1, 7),
    cmap=plt.cm.Blues,
    ax = ax,
)
acc = accuracy_score(y_test, y_test_pred_few_shot_feat)
ax.set_title(f'Few shot with features, Acc = {np.round(acc, 2)}', fontdict={'fontsize': 18})

plt.tight_layout()
```


    
![png](output_55_0.png)
    


The term frequency - inverse document frequency (TF-IDF)-based method was a strong baseline. This underlines the importance 
of explicitly aligning with human labels here. The zero-shot learning approaches performed worse than the TD-IDF baseline. This was likely due to 
a misalignment with the particular numeric rankings of human assesors. When examples of these labels were also provided to the LLM, 
it was able to adjust and better match the labels. A divide-and-conquer approach in which the essay is evaluated along a few dimensions resulted 
on the LLM significanly improving over the strong TD-IDF baseline (see "Few shot with features" subplot) through an increase in accuracy of 32% (0.54 from a 0.41 accuracy of the baseline).

Besides the numerical accuracy reported here, all LLM assesments are better distributed along the 1 to 6 range as opposed to TD-IDF that assigned predictions almost exclusively on the 3 to 5 range. Relatedly, the few-shot learning algorithms erroneous predictions are numerically close to the true class (e.g., 4 or 2 instead of 3).

# Further work

The LLM response accuracy may be improved through the following modifications:

1. Use a form of retrieval augmented generation (RAG) to extract more relevant examples for few-shot learning. Currently the examples are randomly extracted from the training set. It may be beneficial to instead provide to the LLM examples that are semantically similar to a given essay. In addition to semantic similarity, metadata can also be extracted from the training set essays and compared to dinamically extracted metadata from each essay. This could assist semantic similarity in gathering relevant labeled examples.
2. Improve the set of featured assessments. Subject-matter experts may identify a better set of evaluation features for the LLM to divide-and-conquer and, thus, better evaluate an essay. The weights of each feature (currently all the same) may also be better determined. Optionally, the weights may also be optimized by a search algorithm sucha as a genetic algorithm (GA).
3. Finetune the LLM for the specific task of essay assesment. Since there are numeric labels with which to compare to, an LLM may be finetuned using reinforcement learning (RL). In addition, the also provided LLM essay analysis may be evaluated along with the label. The analysis provides with an explanation of the LLM's decision and can be leveraged as clues to improve it's performance. This could be achieved through judging the analyses by another LLM or by humans.


```python

```
