Dear Parikh,

please inside MWN (resp. LRZ-EDU-VPN):

ssh parikh@madeira.dbs.ifi.lmu.de        # password: <your password> 

Do not try to run the "sudo" command, you do not have permission to install packages, this command will never work.

In your HOME is a file slurmtest.sh for example.

Run it with:

sbatch slurmtest.sh

or

srun slurmtest.sh (maybe easier for debugging)

Use always this header in your slurm-environment:

#!/usr/bin/env bash

#

#SBATCH --job-name torch-test

#SBATCH --output=res.txt

#SBATCH --ntasks=1

#SBATCH --time=10:00

#SBATCH --gres=gpu:1

Please use virtual environments for Python. You can either use venv

("python3 -m venv") or install Anaconda in your home directory.

You may need to update your existing Python environments. For PyTorch,

the default pip version is for CUDA 10. You can follow the instructions

on

https://pytorch.org/get-started/locally/

to obtain a CUDA 11

compatible installation. For tensorflow, the default version seems to be

CUDA 11 (cf.

https://www.tensorflow.org/install/gpu

).

More documentation see here:

https://gitlab.lrz.de/dbs/tools/slurm

If you don't have an access to it, ask your supervisor for adding you

into the Tools/Slurm-project (state: Reporter)


⚠️⚠️⚠️ Important information ⚠️⚠️⚠️

Use the /nfs/data8 directory preferably for storing work data, since this directory has the most free storage space for use in the cluster.

Do not run jobs locally in madeira, this is just a login node and should not be used to run jobs. To do this, you must correctly declare the GPU server where your jobs should be allocated, following the slurm syntax in your script.

User mafia.dbs.ifi.lmu.de to open your VSCode as development environment. It is not allowed to use the VSCode Client directly in @madeira, since all sections are closed automatically.

If your work is executed on the login node, it will possibly crash the entire cluster and other users will not be able to perform their tasks.
As a consequence, your work will be forcibly terminated and you will have to redo it.

If you have a student account (stud), you are not authorized to use the `all` partition.

Submit your work with the following parameter: 
# sbatch -p major ScriptFile.sh

or

# sbatch -p minor ScriptFile.sh

Forbidden:

# sbatch -p all ScriptFile.sh

Please follow the QoS rules when submitting your jobs.

Wiss accounts (staff and PhD students) can run jobs freely on both partitions. 

Stud accounts (BA and MS.c students and external users) may run only one job at a time on the major partition and unrestricted jobs on the minor partition. The execution priority on the minor partition is higher for stud accounts than for wiss accounts controlled via SLURM's sshare.


⚠️ Sharing your account and password with any user other than the account owner is prohibited. Doing so may result in your account being suspended and a report being filed with your project supervisor.


In case of technical problems, do not hesitate to contact me.
