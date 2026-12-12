####
Exploring Author Profiling Leveraging Gemma Finetuned with BCN Dataset


####
----------------------
Utilities
----------------------
1. Vertex AI Workbench
----------------------
python preprocess.py
gcloud storage buckets create gs://bnc2014-forensic-data-storage --location=us-central1
gcloud storage buckets create gs:// bnc2014-forensic-data-storage --project= corded-fact-466806-e0 --location=us-central1 --uniform-bucket-level-access
Upload- train data- give read and write access to workloads on vertex ai workbench
•  Navigate to the GCP Console and locate Vertex AI (or Agent Platform) in the navigation menu.
•  Select Workbench under the Notebooks sub-section in the left navigation pane.
•  Select the Instances tab.
•  Click Create New at the top of the page.
Select “Advanced Option” at the bottom and go to “Details”
	Enter the name for your instance in “Name”
	Select preferred “Region” and “Zone”
	Disable the “Apache Spark Kernel”- we are not using Apache
Select “Continue” button to go to “Environment”
	Use the Latest Version and leave remaining sections as is.
Select “Continue” button to go to Machine Type
	Toggle the “Machine Type” to “GPUs”
	Select “NVIDIA A100 80GB” for FFT on 9B model -  $4.449 per hour/ $3,247,89 per month
	Leave other sections as is.
Select “Continue: button to go to “Disks”
	Bump the Disk size from 100 to 200
	Leave other sections as is
Select “Continue” to Network
	Use “Network in this project” and select your VPC and Subnet
	Leave other sections as is
Select “IAM and Security” and leave as is
Select “Syste health”

•  Select an Ubuntu environment configured with 1× NVIDIA A100 (80GB VRAM) under Machine Configurations.
•  Once instance provisioning completes, click Open JupyterLab.
•  Launch a terminal session inside the instance environment.
•  Execute the following command to install required Hugging Face ecosystem libraries:


pip install transformers trl accelerate peft bitsandbytes datasets


•  Section 1 (Overview & Strategy):
Change: "sliced from 16 to 25 into 5 cohorts"
To: "sliced into fine-grained 2-year age intervals across 25 distinct cohorts spanning ages 16 to 65 (16–17, 18–19, ..., 64–65)."
•  Section 6.3 (Evaluation Metrics):
Change: N=5 age classes
To: N=25 age classes
- Create a virtual environment for your project and activate
    python -m venv .venv
    .\.venv\Scripts\Activate

- Go to the working directory of the project and log in to your google cloud environment
    gcloud auth application-default login

- Install the library for the project (pandas- for data analysis and tweaking of data)
    pip install pandas

- Run the script to parse (transform) the dataset
    python preprocessing.py
    Note: It should output a file called "train_data.jsonl" to be uploaded to a cloud storage bucket

- Create a bucket in your google cloud account to upload the processed dataset to.
    gcloud storage buckets create gs://$bucket_name --project=$project_id --location=$region --uniform-bucket-level-access

- Upload the file to the bucket created: 
    gcloud storage cp .\$file_name gs://$bucket_name/
                                                                                        
- Validate for the file upload to the bucket                                                                            
    gcloud storage ls -l gs://$bucket_name/$file_name

- Verify you can List and Copy files from the bucket
    gcloud storage ls gs://$bucket_name

- Check the service account on the workbench to validte whether to create a new one or not
gcloud workbench instances describe YOUR_INSTANCE_NAME \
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
ii.	Select “Continue” button to go to “Environment”
a)	Use the Latest Version and leave remaining section as is.
iii.	Select “Continue” button to go to Machine Type
a)	Toggle the “Machine Type” to “GPUs”
b)	Select “NVIDIA A100 80GB” for FFT on 9B model
c)	Leave other section as is.
iv.	Select “Continue: button to go to “Disks”
a)	Increase the Disk size from 100 to 200
b)	Leave other section as is
v.	Select “Continue” to Network
a)	Use “Network in this project” and select your VPC and Subnet
b)	Leave other section as is
vi.	Select “IAM and Security” and leave as is
vii.	Select “System health”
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

