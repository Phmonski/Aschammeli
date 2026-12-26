# Run Midgard on a Linux server

Run the model in a Docker container and keep `runs/` on the server's disk. Run
Codex CLI from your server account over SSH. It can edit the checkout, launch
the container with your approval, and inspect live logs and completed forecasts.
For the first deployment, run one forecast at a time. A future web interface
can submit jobs and serve the saved forecasts separately.

## Start Codex over SSH

Use the [Codex CLI installer](https://developers.openai.com/codex/cli) from
your usual server account. If the server has no browser, enable device code
login in ChatGPT security settings or ask your workspace admin to enable it.
Open the URL printed by `codex login --device-auth` on a device with a browser
and enter the one-time code. [Headless sign-in guide](https://developers.openai.com/codex/auth#login-on-headless-devices)

```sh
ssh YOUR_USER@YOUR_SERVER
curl -fsSL https://chatgpt.com/codex/install.sh | sh
codex login --device-auth
cd ~/MidgardWeather
codex --sandbox workspace-write --ask-for-approval on-request
```

Use your actual checkout path. Transfer the working-tree 3D changes and the
generated geography when you copy the checkout. The `runs/` archives are
ignored by Git. Copy the specific reports or inputs you want Codex to read.
You can ask the new session to read this guide and `ATMOSPHERE_3D.md` before
inspecting Docker or the GPU. Keep the Codex login on the host. Access to a
rootful Docker daemon is equivalent to root access, so approve commands that
use it individually. [Codex command reference](https://developers.openai.com/codex/cli/reference) · [Docker permissions](https://docs.docker.com/engine/install/linux-postinstall/)

## Build and run the CPU reference

Install [Docker Engine](https://docs.docker.com/engine/install/) for your
server distribution. From the project root, build under your forecast account
so container output will have the same owner as the `runs/` directory. The
image builds the pinned ERF/AMReX source, installs the headless Python tools,
and includes the generated geography. The default build uses two compiler
jobs to fit a modest machine. The bind-mount examples assume standard UID
mapping with rootful Docker.

```sh
mkdir -p runs
docker build \
  --build-arg MIDGARD_UID="$(id -u)" --build-arg MIDGARD_GID="$(id -g)" \
  -t midgard-weather:cpu .

docker run --rm --init --cpus=2 --memory=6g --shm-size=256m \
  --mount "type=bind,source=$PWD/runs,target=/opt/midgard/runs" \
  midgard-weather:cpu run-3d --centre-x 0 --centre-y 0 --sounding fair \
  --width-km 16 --spacing-km 2 --levels 16 --hours 0.016666666666666666 \
  --ranks 2 --surface-interval-s 60 --volume-interval-s 60 \
  --checkpoint-interval-s 60 --output runs/server-smoke

docker run --rm \
  --mount "type=bind,source=$PWD/runs,target=/opt/midgard/runs,readonly" \
  midgard-weather:cpu query-3d runs/server-smoke --x 0 --y 0 \
  --seconds 60 --altitude-m 3000
```

Use a fresh output directory for each new forecast. For a longer job, set its
duration and output directory and replace `--rm` with `-d --name midgard-forecast`
in the simulation command. `docker logs -f midgard-forecast` follows it after you
reconnect. Once a checkpoint has been saved, use the same image and mount with
`run-3d --resume runs/YOUR_FORECAST --hours TOTAL_HOURS --ranks 2`. The hours
argument is the new total simulated duration. Keep the archive's `engine/` and
`native/` directories with the results.

The smoke test exercises the standalone 3D CLI. The regional ensemble uses
separate drivers and its recorded binaries and inputs. To compare a new build
against those cases, start from copies of the input decks and initial sounding
and surface files in fresh work directories. For example, copy `inputs` and
the `*.txt` files from `runs/erf-short-weather-calibration/benchmark-wsm6/`
into `runs/server-storm-cpu/`. Transfer just this input directory if the archive
is still on your laptop. Start the new image from time zero with a shorter stop
time for the first check.

```sh
docker run --rm --init --cpus=2 --memory=6g --shm-size=256m \
  --mount "type=bind,source=$PWD/runs,target=/opt/midgard/runs" \
  --workdir /opt/midgard/runs/server-storm-cpu --entrypoint /usr/bin/mpiexec \
  midgard-weather:cpu -n 2 /opt/midgard/build/erf/bin/erf_exec inputs stop_time=120
```

This command saves native ERF fields in `runs/server-storm-cpu/`. For timing,
repeat with a longer common duration in fresh CPU and CUDA case directories.
See the [regional experiments](ATMOSPHERE_3D.md#longer-ensemble-and-earth-observations).

## Check the GTX 1660 Ti from Docker

Install the NVIDIA Linux driver on the host, then install the NVIDIA Container
Toolkit using its instructions for your distribution. For rootful Docker on
a systemd host, configure the toolkit and restart Docker during a maintenance
window if the server is already running containers. [NVIDIA setup guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

```sh
nvidia-smi
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
docker run --rm --runtime=nvidia --gpus all ubuntu:24.04 nvidia-smi
```

Use the toolkit's rootless instructions if the server runs rootless Docker.
The sample verifies driver and device access from inside a container. [NVIDIA sample workload](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html)

The project image is currently a CPU build. CUDA validation is a separate
step. ERF and AMReX support CUDA and there are native GPU kernels for the WSM6
scheme. Midgard's land mask, thermal forcing and boundary diagnostics include
host loops that access the model's arrays. Adapt those paths before running
the Midgard configuration with GPU-resident fields. [ERF build options](https://erf.readthedocs.io/en/stable/buildingSystems.html)

For the first comparison use one GPU rank, the same double precision and
output cadence, and the same short fair and storm input decks on CPU and GPU.
Check runtime, peak RAM and GPU memory, pressure and mass budgets, rainfall,
and winds before extending the runs. Give the server Codex session the results
of both `nvidia-smi` commands and ask it to build and measure the CPU baseline
before it changes the adapter.
