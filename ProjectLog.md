## Jason Olefson Project Log
### 11/13/24: 
Begin attempts to integrate DeBERTa into the project workflow
### 11/19/24
After multiple days of attempting to integrate DeBERTA, I needed to look for other ideas for this project
### 11/21/24
* I met with the professor and decided to integrate the superGLUE benchmark
* started superGLUE RTE integration
* finished superGLUE RTE experiments (200, 500, 1000) for BERT
### 11/22/24
* Started superGlue cb experiments for BERT
* Completed superGlue cb experiments for BERT (200) the dataset has a max  training size of 250, so higher values of K are not available.
* Start coding BoolQ Experiments for BERT
* Test for k=200, k=500, and k=1000 BoolQ Bert
### 11/23/24
* set up baseline BERT model
* Ran superGLUE RTE for k=200, k=500, k=1000
* modified code to test for CB with base BERT
* Tested CB with base BERT
* Modified code to test BoolQ with base BERT
### 12/2/24
* Began attempts to implement WiC (Word-in-Context) superGLUE task for BERT with GAZE module.
* It's night... I finally got WiC to work.
### 12/3/24
* Completed runs for base BERT and GAZE BERT (WiC)
* Began implementation of multirc for GAZE BERT
* It is night, I was unable to get multirc functioning and have since given up. I need time to write the research paper and finish the other final.
* Late night: decided to start going over my code to make it more readable and reproducable
* Cleaned up workspace.ipynb
### 12/4/24 - 12/8/24
* completed project write-up