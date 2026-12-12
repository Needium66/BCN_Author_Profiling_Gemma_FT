####
Exploring Author Profiling Leveraging Gemma Finetuned with BNC Dataset
####
---------
Overview:
--------- 
This project is implemented to predict age and gender of some speakers having dialogues and conversations over a period,
with millions of spoken words, several thousands of conversations, under the domains of conversation, gender, age, geographical area,
and social class. All the data reside in the untagged directory. This dataset used is British National Corpus from Lancaster University, UK. 

The premise of this project is to investigate whether the usage of fine grained age group ( 2 year-gap), with Gemma Model families
(Gemma 2, Gemma 3, Gemma 4), with different fine tuning strageties (Full finetuning, LoRA and QLoRA) all deployed on Vertex AI workbench or colab on NVIDIA A100 80GB will be able to predict more accurate age and gender than any result ever produced by other studies or investigations.

The whole multiple thousands of dataset are split into 90% for training and 10% for evaluation

Evaluation is done on accuracy, Macro F1 and confusion matrix

Results: The results produced show that age prediction is woefully low as compared with other studies that have been done. Same goes for gender prediction, but not really bad as age prediction.

The woefull performance in age prediction can be attributed to lopsidedness of the age groups, overlapping age categories and others.
Same goes for gender prediction as well.

However, it cemented the fact that all the utilized components can be used to carry out this kind of experimental research, potentially, a fully automated pipeline can be built to implement this. It also shows that the best combinations of components to consider with a QLoRA or LoRA, with Gemma 2 9B model on a Vertex AI workbench, with batch size at 4, grad_accum at 8 and epoch at 1 will be the best configurations and at least a compute of NVIDIA A100 80GB with 200 disk size or higher compute-blackwell.

Business Value for this implementation includes use in law enforcement and health sector, others will be financial institution

P.S: You can either use Vertex AI Workbench or Colab. The trade off is Vertex AI Workbench ensures you are using dedicated compute and
not sharing with it anybody. Colab is cheaper and perhaps could be backup, but you are assigned compute only when available from a pool.
==================================================================================================================================
Important Files for the implementation
---------------------------------------
- preprocessing.py
- train_data.jsonl
- bnc_profiling_utils.py
- train_fft.py
- train_lora.py
- train_qlora.py
- evaluate_profiling.py
----------------------------------------
Prerequisite
-------------------------------------------
- A billed Google Cloud account with VPC, subnets, firewalls etc
- A Hugging Face Account
- Dataset
- Required packages
- A colab consumer account for contingencies
---------------------------------------------


####
----------------------
Utilities
----------------------
1. Vertex AI Workbench
----------------------
- Create a virtual environment for your project and activate:
    -   python -m venv .venv

    -   .\.venv\Scripts\Activate

- Go to the working directory of the project and log in to your google cloud environment:
    -   gcloud auth application-default login

- Install the library for the project (pandas- for data analysis and tweaking of data):
    -   pip install pandas

- Run the script to parse (transform) the dataset:
    -   python preprocessing.py
    -   Note: It should output a file called "train_data.jsonl" to be uploaded to a cloud storage bucket

- Create a bucket in your google cloud account to upload the processed dataset to:
    -   gcloud storage buckets create gs://$bucket_name --project=$project_id --location=$region --uniform-bucket-level-access

- Upload the file to the bucket created: 
    -   gcloud storage cp .\$file_name gs://$bucket_name/
                                                                                        
- Validate for the file upload to the bucket:                                                                            
    -   gcloud storage ls -l gs://$bucket_name/$file_name

- Verify you can List and Copy files from the bucket:
    -   gcloud storage ls gs://$bucket_name

- Check the service account on the workbench to validate whether to create a new one or not:
    -   gcloud workbench instances describe YOUR_INSTANCE_NAME \
    --location=YOUR_REGION \
    --format="value(gceSetup.serviceAccounts[0].email)"

- Spin up the workbench instance for the implementation ( 3 ways to deploy it- Manually or bash script or powershell script)
    # Manually
1.	Go to GCP console and search for “Agent Platform” at the search section.
2.	Select “Workbench” from “Notebooks” from the navigation pane on the left.
3.	Select “Instances”
4.	Select “Create New” at the top.
5.	Select “Advanced Option” at the bottom and go to “Details”

    i.	Enter the name for your instance for “Name”
    a)	Select preferred “Region” and “Zone”
    b)	Disable the “Apache Spark Kernel”- (not needed for this implementation)
-------------------------------------------------------------------------------
    ii.	Select “Continue” button to go to “Environment”
-------------------------------------------------------------------------------

    a)	Use the Latest Version and leave remaining section as is.
-----------------------------------------------------------------
    iii.	Select “Continue” button to go to Machine Type
-----------------------------------------------------------------

    a)	Toggle the “Machine Type” to “GPUs”
    b)	Select “NVIDIA A100 80GB” for FFT on 9B model
    c)	Leave other section as is.
---------------------------------------------------
    iv.	Select “Continue: button to go to “Disks”
--------------------------------------------------

    a)	Increase the Disk size from 100 to 200
    b)	Leave other section as is
-----------------------------------------------
    v.	Select “Continue” to Network
-----------------------------------------------

    a)	Use “Network in this project” and select your VPC and Subnet
    b)	Leave other section as is
-------------------------------------------------
    vi.	Select “IAM and Security” and leave as is
-------------------------------------------------
    vii.	Select “System health”
-------------------------------------------------

6.	Select “Create” button at the bottom
7.	Once the Instance is provisioned, select “Open JupyterLab”
8.	Launch a terminal session inside the instance environment.
9.	Run this command to install required hugging face ecosystems library- “pip install transformers trl accelerate peft bitsandbytes datasets”
10.	Sequentially execute the prepared fine-tuning scripts (Full Fine-Tuning, LoRA, and QLoRA).
-------------------------------------------------------------------------------------------------------------------------------

#### Bash script implementation (create a file e.g create_workbench.sh in the working directory and add the below content):
#### add appropriate values to all the parameters
#### execute the script after creating the file with: "bash $file_name"
----------------------------------------------------------------------------------------------------------------------------
    #!/usr/bin/env bash
    set -euo pipefail

    INSTANCE_NAME="$instance_name"
    PROJECT_ID="YOUR_PROJECT_ID"
    REGION="us-central1"
    ZONE="us-central1-a"
    MACHINE_TYPE="a2-highgpu-1g"          # A100 80GB machine series (confirm exact A100 80GB SKU in your zone)
    ACCELERATOR_TYPE="NVIDIA_TESLA_A100"
    ACCELERATOR_COUNT="1"
    DATA_DISK_SIZE_GB="200"
    NETWORK="default"
    SUBNET="default"

    gcloud workbench instances create "${INSTANCE_NAME}" \
    --project="${PROJECT_ID}" \
    --location="${ZONE}" \
    --machine-type="${MACHINE_TYPE}" \
    --accelerator-type="${ACCELERATOR_TYPE}" \
    --accelerator-core-count="${ACCELERATOR_COUNT}" \
    --install-gpu-driver \
    --data-disk-type="PD_STANDARD" \
    --data-disk-size="${DATA_DISK_SIZE_GB}" \
    --network="projects/${PROJECT_ID}/global/networks/${NETWORK}" \
    --subnet="projects/${PROJECT_ID}/regions/${REGION}/subnetworks/${SUBNET}"
---------------------------------------------------------------------------
####    Powershell
        Create a file with the below content- e.g create_workbench.ps1
        Add appropriate values for all the parameters in the configurations
        Run the script to create the workbench-".\create_workbench.ps1"
---------------------------------------------------------------------------

        $ErrorActionPreference = "Stop"

        $InstanceName = "bnc-profiler-a100"
        $ProjectId = "YOUR_PROJECT_ID"
        $Region = "us-central1"
        $Zone = "us-central1-a"
        $MachineType = "a2-highgpu-1g"          # Confirm exact A100 80GB SKU in your zone
        $AcceleratorType = "NVIDIA_TESLA_A100"
        $AcceleratorCount = 1
        $DataDiskSizeGb = 200
        $Network = "default"
        $Subnet = "default"

        gcloud workbench instances create $InstanceName `
        --project=$ProjectId `
        --location=$Zone `
        --machine-type=$MachineType `
        --accelerator-type=$AcceleratorType `
        --accelerator-core-count=$AcceleratorCount `
        --install-gpu-driver `
        --data-disk-type="PD_STANDARD" `
        --data-disk-size=$DataDiskSizeGb `
        --network="projects/$ProjectId/global/networks/$Network" `
        --subnet="projects/$ProjectId/regions/$Region/subnetworks/$Subnet"
-----------------------------------------------------------------------------------------
#### Note: If you run into any quota increae limit error-"$instance: Quota 'NVIDIA_A100_80GB_GPUS' exceeded. Limit: 0.0 in region us-central1.: Something went wrong. Sorry about that.", follow the below steps:
- Search for IAM & Admin service
- Navigate to Quota & System in the navigation pane on the left
- Filter for "NVIDIA_A100_80GB_GPUS"
- Ensure you are in preferred region e.g us-central1
- Click the 3 dotted points on the service
- Select "Edit"
- Increase the value to 1 and follow other necessary steps.
-----------------------------------------------------------------------------
#### If it is external IP restriction error-"External IP restriction: Resolution: add the required path to the affected resource to the organization policy rule of external ip restriction, follow the below steps:
- Search for IAM & Admin service
- Go to "Organization Policy"
- Search for "External IP Restriction" and select it.
- Select "Modify"
- Follow the required steps and the add the exact path from the workbench that is throwing the error
- Overide the parent restriction
- Save
-------------------------------------------------------------------------------------------------------------------------------
#### If you have a resource restriction on a zone error-"does not have enough resources available to fulfill the request. Try a different zone, or try again later.: Something went wrong. Sorry about that, follow the below step
- Use another zone ( try zone b, c, d, e, f if "a" has a resource restriction)
--------------------------------------------------------------------------------------------------------------------------------
####
--------------------------------
Once Workbench is spun up
--------------------------------
- Run required Libraries
- Run the script to import training data into jupyterlab
    gcloud storage cp gs://$bucket_name/$file_name ./$file_name nvidia-smi
- To create read and write access for the workbench
    SA_EMAIL=$(gcloud workbench instances describe YOUR_INSTANCE_NAME \ --location=YOUR_REGION \ --format="value(gceSetup.serviceAccounts[0].email)") 
gcloud storage buckets add-iam-policy-binding gs://bnc2014-forensic-data-storage \ --member="serviceAccount:${SA_EMAIL}" \ --role="roles/storage.objectUser"
- To carry out a quick smoke test on yout training data
    check the head of the train data- “head -n 2 $file_name.jsonl”
- Add the helper file for the training to the working directory (helper script that structures out each of the training adaptation)
    Run this in your terminal to write bnc_profiling_utils.py
- Add the training files to the working directory on vertex ai workbench:
    train_fft.py
    train_lora.py
    train_qlora.py
- Check installed required libraries- 
    “python -c "import torch, transformers, peft, trl, bitsandbytes, datasets; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
- Create an an account in hugging face to pull the required models from
    Go to hugging face and create an account
    Create a token to enable access to hugging face from your workbench
- Install required packages- 
    “/opt/micromamba/bin/python -m pip install --no-deps --upgrade-strategy only-if-needed \
  transformers peft trl bitsandbytes datasets accelerate huggingface_hub”
- Verify CUDA import and authenticate with hugging face:
/opt/micromamba/bin/python -c "import torch, transformers, peft, trl, bitsandbytes, datasets; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
/opt/micromamba/bin/hf auth login
/opt/micromamba/bin/hf auth whoami
- If there is any missing dependency installed errors, e.g Let pip resolve and install all missing sub-dependencies while pinning torch==2.12.1 so your CUDA-matched PyTorch installation stays untouched:
Run: /opt/micromamba/bin/python -m pip install \
  "torch==2.12.1" \
  transformers peft trl bitsandbytes datasets accelerate huggingface_hub sentencepiece protobuf
- Run the below script one at a time to train your models:
    python train_fft.py
    python train_lora.py
    python train_qlora.py
- Scripts for evaluation of Qlora: Once ./gemma_qlora_bnc_profiler_adapters finishes training, run evaluate_profiler.py with --load-in-4bit:
    python evaluate_profiler.py \
    --model-path ./gemma_qlora_bnc_profiler_adapters \
    --base-model-id google/gemma-2-9b \
    --eval-file train_data.jsonl \
    --load-in-4bit \
    --batch-size 32 \
    --output-report eval_qlora.json

    Full finetuning evaluation: 
    python evaluate_profiler.py \
    --model-path ./gemma-2-9b-bnc-fft \
    --eval-file train_data.jsonl \
    --batch-size 32 \
    --output-report eval_fft.json

    Lora finetuning:
    python evaluate_profiler.py \
    --model-path ./gemma-2-9b-bnc-lora \
    --base-model-id google/gemma-2-9b \
    --eval-file train_data.jsonl \
    --batch-size 32 \
    --output-report eval_lora.json
------------------------------------------------------
- To check availability of gpu in an account:
    gcloud compute regions describe us-central1 \
    --flatten="quotas[]" \
    --format="csv[no-heading](quotas.metric,quotas.limit,quotas.usage)" \
    | awk -F, '$2+0 > 0 {printf "%-40s LIMIT=%-10s USAGE=%s\n", $1, $2, $3}'

free -h”
-------------------------------------------------------------------------------
Colab Implementation
-------------------------------------------------------------------------------
Install Required Packages
####

%%bash
pip install -q -U trl peft bitsandbytes accelerate datasets
python -c "import trl, peft, bitsandbytes, accelerate; print('Imports OK:', trl.__version__, peft.__version__)"
---------------------------------------------------------------------------------------------------------------
Mount the drive and Pass the Token in Colab
####
import os
from google.colab import drive, userdata

drive.mount("/content/drive")
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
print("Drive mounted and HF_TOKEN loaded.")

Result for qlora Gemma 4”
####
------------------------------------------------------------------------------
Training Script for QloRA (Map the parameters to your working directory setup)
####
!mkdir -p /content/$root_working_directory/outputs/gemma-3-4b-pt-lora
!python3 -u /content/root_working_directory/scripts/train_peft_profiling.py \
  --mode lora \
  --model-id google/gemma-3-4b-pt \
  --data-file /content/root_working_directory/data/train_split.jsonl \
  --output-dir /content/root_working_directory/outputs/gemma-3-4b-pt-lora \
  --epochs 1 \
  --batch-size 32 \
  --grad-accum 1 \
  --warmup-steps 2 \
  --max-seq-len 256 \
  --lr 2e-4 \
  --lora-r 16 \
  --lora-alpha 32 \
  --resume-from-checkpoint auto \
  2>&1 | tee -a /content/bnc_profiling/outputs/gemma-3-4b-pt-lora/train.log

---------------------------------------------------------------------------
Lessons Learnt
--------------------

--------------------
Compute Acquisition:
--------------------
- No compute in a billing account out of the gate
- Requires a quota increase that may not be approved swiftly
- Short Term Resolution: Utilize a consumer colab pro+ ( almost $50/monthly) or use Runpod AI or Lightning AI
- Long Term Resolution: Plan ahead and get approval from Google Cloud with required documentations for compute use (Takes couple of days to weeks)

----------------------
External IP Bottleneck
----------------------
- By Default, external IP use is restricted in a google cloud organization. However, you require it to pull models from Hugging Face
- Resolution: Take the path of the error produced from your workbench creation and add it as the rule in your Organization Policy with
parental override

----------------------
Hugging Face Access
----------------------
- If you don't have an hugging face account
- Resolution: You need to create one and create a token/API (read only). Add the token to your workbench/colab to communicate with it

-------------------------
Training Duration
------------------------
- If your training requires excessive time to complete e.g 8 hours and more
- Resolution: Need the combinations of increase of both batch_size and qradient_accummulation to reduce runtime. Needs a higher compute from NVIDIA A100 80GB and above. Avoid using L4 or T4

------------------------------
Out of Memory Bottleneck (OOM)
------------------------------
- Had an OOM on full finetuning training- it is expected
- Resolution: Use a larger disk size e.g 200GB or clean up some redundant files

----------------------------
QLoRA with Gemini
---------------------------
- Originally, I planned to use Gemini, because of its larger context window and superior power. However, Gemini is a closed model and
anybody not Google cannot tweak the underlying infrastructure to suit QLoRA configurations (quantization and dequantization)
- Resolution: Use Google open weight, even though it is limited and not as powerful as Gemini

-----------------------------
Model Use
-----------------------------
- Unable to seamlessly pull gemma model natively for use on workbench since Model Garden is not being utilized
- Resolution: Pull from hugging face

----------------------------------
Dataset Use
------------
- Unable to get a ready made dataset to use- not realtime dataset from DPD. Meta and Adobe's dataset are considered but require conversion from audio to text
- Resolution: Get BNC dataset from Lancaster University

