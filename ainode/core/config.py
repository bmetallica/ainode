"""AINode configuration management."""

import os
import json
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional

# Registry this build pulls and updates itself from. One constant rather than a
# repo string repeated across the systemd unit renderer, the update check and
# the installer — a fork publishing its own image sets $AINODE_GHCR_REPO (or
# changes this default) in one place. Kept in sync with the same-named variable
# in scripts/install.sh.
AINODE_GHCR_REPO = os.environ.get("AINODE_GHCR_REPO") or "ghcr.io/bmetallica/ainode"
AINODE_PROJECT_URL = "https://github.com/bmetallica/ainode"

AINODE_HOME = Path(os.environ.get("AINODE_HOME", Path.home() / ".ainode"))


def host_path(container_path: str) -> str:
    """Translate a path under AINODE_HOME from this container's view to the host's.

    AINode runs inside a container that bind-mounts a host directory at
    AINODE_HOME (the systemd unit: ``-v <host>/.ainode:/root/.ainode``). When it
    then spawns an engine container it hands ``-v <source>:<target>`` to the
    SAME host daemon, which reads the source literally — so the source has to be
    the host path. Passing our own view mounts whatever happens to live at
    ``/root/.ainode`` on the host instead: root's home, not the installing
    user's, usually empty.

    The unit sets ``AINODE_HOST_HOME`` to the directory it mounted. No-op when
    unset, i.e. when AINode runs directly on the host and the two coincide.
    """
    host_home = os.environ.get("AINODE_HOST_HOME")
    if not host_home:
        return container_path
    home = str(AINODE_HOME)
    if container_path == home or container_path.startswith(home + os.sep):
        return host_home.rstrip("/") + container_path[len(home):]
    return container_path
CONFIG_FILE = AINODE_HOME / "config.json"
MODELS_DIR = AINODE_HOME / "models"
LOGS_DIR = AINODE_HOME / "logs"
# Where the engine's compile caches live. Under AINODE_HOME on purpose: the
# launcher's default is $HOME/.cache inside whatever process calls it, which
# for us resolves to the HOST's /root/.cache — root's home, invisible to the
# operator, outside every backup, and not deletable from this container. A
# stale entry there is one of the ways a launch dies, so it has to be somewhere
# we can look at and clear.
ENGINE_CACHE_DIR = AINODE_HOME / "cache"
DATASETS_DIR = AINODE_HOME / "datasets"
TRAINING_DIR = AINODE_HOME / "training"


@dataclass
class NodeConfig:
    """Configuration for this AINode instance."""

    # Identity
    node_id: Optional[str] = None
    node_name: Optional[str] = None

    # Network
    host: str = "0.0.0.0"
    api_port: int = 8000
    web_port: int = 3000
    # 5679, matching scripts/install.sh and the docs. The code default used to
    # be 5678, so a node installed by hand (no install.sh) would not see nodes
    # installed by it. Real installs always carry an explicit value in
    # config.json, so this only affects hand-rolled ones.
    discovery_port: int = 5679

    # Engine
    engine_strategy: str = "pip"  # "pip" | "docker"
    # Which Docker-engine backend to use when engine_strategy == "docker".
    #   "eugr"   — eugr/spark-vllm-docker (v0.4.x default)
    #   "nvidia" — NVIDIA's nvcr.io/nvidia/vllm (v0.5.0+, opt-in)
    engine_backend: str = "eugr"
    model: str = "meta-llama/Llama-3.2-3B-Instruct"
    models_dir: str = str(MODELS_DIR)
    # Optional API aliases for /v1/models — emitted as ``--served-model-name a b c``.
    # Lets a client/router address the model by a short name (e.g. "Aegis-14B")
    # instead of the repo-id/slug. Falls back to ``model`` when unset.
    served_model_name: Optional[List[str]] = None
    max_model_len: Optional[int] = None
    # vLLM sizes the KV cache to this fraction of the GPU regardless of model
    # size, so 0.9 made a tiny model reserve ~110 GB on a 122 GB unified-memory
    # node — starving the OS and blocking model stacking. 0.5 is a safer default
    # for GB10 (still fits a 70B / per-node MoE share); push it higher per-load
    # (gpu_memory_utilization in the load body) for big-MoE long-context runs.
    gpu_memory_utilization: float = 0.5
    # Host memory this node keeps out of reach of the engines. On GB10 the GPU
    # allocation and the operating system share one physical pool, so an engine
    # that over-allocates does not get a CUDA error — it starves the kernel and
    # the node has to be power-cycled. Two nodes were lost that way.
    #   warn:     no new model may be launched below this
    #   critical: the newest engine is killed below this
    # The defaults are the DGX Spark preset; see ainode/safety/memory_guard.py.
    # Log forwarding over MQTT. Off by default: a vLLM log is a firehose, and
    # a broker that suddenly receives megabytes a minute from three nodes
    # because someone ticked telemetry on is not a feature.
    mqtt_logs: bool = False
    #: Most lines in one message, per source. The rest are dropped and the
    #: payload says how many.
    mqtt_log_lines: int = 100
    #: Minimum level for AINode's own lines. The engine's are not levelled.
    mqtt_log_level: str = "INFO"
    # --- image generation (engine_backend="diffusers") ---------------------
    # A diffusion run has no KV cache and no context length; what bounds it is
    # the picture. Activations and the VAE decode grow with the square of the
    # edge, and the peak lands at the END of a run — so this is the knob that
    # stops one request taking the node down, the counterpart to
    # --max-model-len. A square edge, applied as a pixel budget.
    max_image_size: int = 1536
    image_steps: int = 20
    image_size: str = "1024x1024"
    image_dtype: str = "bfloat16"
    # Guidance a request gets when it sends none; 0 = the pipeline's default.
    image_guidance: float = 0.0
    # --- updating from source -----------------------------------------------
    # This cluster builds on the head rather than pulling a published image:
    # a fork's own main, a git pull, scripts/update-cluster.sh. All three need
    # to be settable, because a fork of a fork has a different repo and an
    # operator's checkout is wherever they put it.
    source_repo: str = "bmetallica/ainode"
    source_branch: str = "main"
    #: The checkout on the HOST. Empty means /opt/ainode, which is where the
    #: installer puts it.
    source_dir: str = ""
    #: SSH targets for the peers, exactly as `ssh <name>` would take them —
    #: "Spark2", "admin@10.0.0.3", whatever the operator's config resolves.
    #: Held here rather than derived from discovery because an SSH name and a
    #: fabric address are different things, and only the operator knows the
    #: mapping.
    cluster_ssh_nodes: list = field(default_factory=list)
    host_memory_guard: bool = True
    host_memory_warn_gb: float = 8.0
    host_memory_critical_gb: float = 4.0
    #: What a plan leaves free above the guard's warning line, per node, in
    #: GB. Negative: automatic (6% of the node, 1-8 GB). Set for the whole
    #: cluster from the Memory Guard page; the guard itself is unaffected.
    plan_headroom_gb: float = -1.0
    # KV-cache precision. fp8 is the GB10 design default — required for long
    # context (32k+) or vLLM OOMs sizing the cache at bf16 (see engine/AGENTS.md).
    # Set "" / "auto" to let vLLM choose if a model/quant ever rejects fp8.
    kv_cache_dtype: str = "fp8"
    # Provenance of kv_cache_dtype: True only when a caller EXPLICITLY supplied it
    # (per-load body or config). The multimodal fp8→auto safety downgrade
    # (engine/backends/nvidia.py) fires only on the DEFAULT fp8 — an explicit
    # fp8 request on a VLM is honored, giving the user a way to opt back in.
    kv_cache_dtype_explicit: bool = False
    quantization: Optional[str] = None  # awq, gptq, fp8, None
    trust_remote_code: bool = False
    # Add --reasoning-parser for a model family that thinks, when the engine
    # image registers the parser (models/reasoning_parsers.py). Off leaves the
    # thinking in the content, as before.
    auto_reasoning_parser: bool = True
    # Restart a model whose engine died while serving (engine/recovery.py).
    auto_recover: bool = True
    # The most memory models may bring this node to, in decimal GB of total
    # use (0 = no limit). Set per node from the profile wizard; planning and
    # admission hold to it, the memory guard does not (wizzard.md, E2).
    memory_limit_gb: float = 0.0
    # Extra `vllm serve` flags appended verbatim to the engine command line, e.g.
    # ["--moe-backend", "marlin", "--reasoning-parser", "qwen3"]. Models whose
    # published recipe needs flags AINode doesn't model (speculative decoding,
    # mamba/MoE backends, reasoning + tool-call parsers) launch through the
    # normal path instead of a hand-rolled container. Deliberately NOT validated
    # here — vLLM is the authority and rejects unknown flags at startup. A flag
    # supplied here WINS over the same built-in flag (see _build_vllm_serve_args).
    extra_vllm_args: List[str] = field(default_factory=list)
    # Per-instance engine container image. Empty = the backend default
    # ($NVIDIA_VLLM_IMAGE). Required when a model needs a newer vLLM than the
    # fleet default — e.g. Nemotron 3.5 Lightning and Qwen3.8 need
    # `vllm/vllm-openai:v0.27.1`, while the fleet default is a 0.17 build.
    # Setting this also disables the 0.17-era GB10 workarounds that would
    # otherwise be forced on (see NvidiaBackend._is_pinned_default_image).
    engine_image: str = ""
    # Where engine_image came from: "catalog" (a curated recipe filled it in)
    # or "caller" (someone typed it, or an API client sent it). The two are not
    # interchangeable. A recipe names an image that satisfies the model's vLLM
    # requirement on the NVIDIA backend, whose own default is a 0.17 build. The
    # eugr backend's default (`vllm-node`, built here from vLLM main) already
    # satisfies it AND is the image eugr's own recipes for these models use —
    # so on that backend a recipe's image is a suggestion, while a caller's is
    # an instruction.
    engine_image_source: str = ""
    # The image for THIS backend when the catalog supplied one. A recipe names
    # an image per engine lineage: the NVIDIA backend needs a pin because its
    # default is a 0.17 build, while the eugr backend's default is built here
    # and is usually newer — but not always sufficient. GLM 5.3 Flash runs on
    # an experimental B12X stack whose flags exist in no other image, and that
    # is a locally built image the launcher can use. So the catalog names both,
    # and each backend reads its own. Empty here means "the launcher default".
    engine_image_eugr: str = ""
    # Per-instance environment for the engine container. Some engine features
    # are selected by env var, not by a `vllm serve` flag — the b12x FP4 kernel
    # path is VLLM_NVFP4_GEMM_BACKEND + friends, with no CLI equivalent. Merged
    # OVER the computed NCCL env at launch, so a recipe can also correct an
    # autodetected NCCL value when a model needs it. Deliberately unvalidated,
    # same as extra_vllm_args: the engine is the authority on what it accepts.
    extra_env: Dict[str, str] = field(default_factory=dict)
    # Max inbound request body for the API server, in MB. aiohttp defaults to
    # 1 MB, which silently caps a 262k-context model at roughly 190k tokens of
    # prompt: the proxy 413s the request before the engine ever sees it, and the
    # caller gets "Request Entity Too Large" with nothing pointing at us. Sized
    # for a 1M-token context (~5 MB of text) plus base64 image/video parts on
    # the multimodal models, with headroom.
    max_request_mb: int = 64

    # MQTT telemetry. Off by default: publishing a node's metrics to a broker
    # is a deliberate act, and a wrong default host would have every install
    # trying to reach a machine that is not theirs. The password is NOT here —
    # it lives in the secrets store (secrets.json, obfuscated, masked in the
    # UI), because config.json is world-readable in every support thread.
    mqtt_enabled: bool = False
    mqtt_host: str = ""
    mqtt_port: int = 1883
    mqtt_username: str = ""
    mqtt_tls: bool = False
    #: Topics are published under this prefix: <prefix>/<node_id>/<group>.
    mqtt_topic_prefix: str = "ainode"
    #: Seconds between publishes. Below ~5 s the sampling cost starts to show
    #: up in the metrics themselves, which is its own kind of wrong.
    mqtt_interval: int = 30
    #: Retained messages mean a broker restart does not leave the dashboard
    #: blank until the next interval. Off by default: a retained payload from a
    #: node that has since gone away looks like a node that is still there.
    mqtt_retain: bool = False
    mqtt_qos: int = 0

    # Cluster
    cluster_enabled: bool = True
    cluster_secret: Optional[str] = None
    # Role this node should take in the cluster:
    #   "auto"   -> elected dynamically (lowest node_id among online auto nodes)
    #   "master" -> explicitly the cluster head
    #   "worker" -> never becomes master; follows whichever node is master
    cluster_role: str = "auto"
    # Shared identifier -- only nodes with the same cluster_id see each other.
    cluster_id: str = "default"
    # Optional explicit master address for workers (e.g. "10.0.0.1:3000").
    master_address: Optional[str] = None

    # Distributed inference mode:
    #   "solo"    — run a single vLLM locally. No Ray, no peers.
    #   "head"    — run vLLM sharded (TP/PP) across this node + peer_ips via
    #               eugr's launch-cluster.sh. The head additionally launches
    #               the Ray worker containers on each peer over SSH/docker
    #               socket. UI + API served here.
    #   "member"  — run AINode discovery + aiohttp API + UI on this node, but
    #               do NOT start any vLLM. Serves as a cluster member so the
    #               head's eugr launcher can place a Ray worker container
    #               directly on this box. Expected to announce itself via
    #               UDP discovery so the head's UI sees it.
    distributed_mode: str = "solo"  # "solo" | "head" | "member"
    # Coordination addresses of peer workers when distributed — what Ray, SSH
    # and the torch rendezvous use. Used only when distributed_mode="head".
    peer_ips: List[str] = field(default_factory=list)
    # Optional per-peer address for BULK TRANSFER (model weights), keyed by the
    # peer_ips entry. Resolved at launch from the peers' announced RoCE
    # addresses: where head and peer share a direct cable, the weights go over
    # it instead of the shared Ethernet. A peer missing here transfers over its
    # peer_ips address, which is what every node did before.
    peer_transfer_ips: Dict[str, str] = field(default_factory=dict)
    # How the model is split across the member nodes, resolved at launch from
    # the requested strategy and the node count (see engine/parallelism.py) and
    # snapshotted here so the backend can emit the right vLLM flags.
    #
    # All zero = "not resolved", which the backends read as tensor-parallel
    # across every node — what they computed from peer_ips before these fields
    # existed, so an old config.json or a launch path that never sets them
    # behaves exactly as it did. A 3-node launch cannot use that fallback (no
    # model supports TP=3), so it always carries an explicit plan.
    parallel_strategy: str = ""  # "" | tensor | pipeline | data
    tensor_parallel_size: int = 0
    pipeline_parallel_size: int = 0
    data_parallel_size: int = 0

    # SSH user for head-to-worker passwordless login (eugr launcher uses it).
    ssh_user: str = "ubuntu"
    #: Serve the browser UI from this node. False on a sub-node in a
    #: head-only deployment: nothing is operated there, so the pages, the
    #: polling they do and the catalog refresh behind them are work nobody
    #: asked for. The API stays up either way — discovery, the cluster
    #: dispatch that places models here, the federated proxy and /v1/* all
    #: run over it, so this is not a way to close the node off.
    web_ui_enabled: bool = True
    #: May this node fetch weights from Hugging Face?
    #:
    #: False on a sub-node in a head-only deployment. Models arrive on the
    #: head and are mirrored outward; a sub-node that cannot get a checkpoint
    #: from the head must SAY SO, not quietly download it. Measured here at
    #: 1.1 MB/s unauthenticated — five hours for a 19 GB checkpoint, during
    #: which the card reads "starting" and the operator has no idea why.
    #:
    #: A failure that is visible in one second beats a success that is
    #: indistinguishable from a hang for five hours.
    download_from_hub: bool = True
    # Interface NCCL/Ray/Gloo bind to (e.g. "enp1s0f0np0" for DGX Spark direct
    # connect, or the dedicated cluster-switch NIC).
    #
    # On a direct-attach pair or a QSFP-switched cluster this one interface is
    # both the coordination path and the RDMA path, because every node shares
    # the subnet. On a switchless 3-node mesh that is no longer true — each CX7
    # port is a private link to a different neighbour — so the two roles split
    # across the fields below. See ainode/cluster/topology.py.
    cluster_interface: str = "eno1"
    # Interface for coordination only: Ray, UDP discovery, SSH. Empty = detect
    # (mesh -> the shared 10G Ethernet; otherwise cluster_interface, i.e. the
    # current behaviour). Set it explicitly to override detection.
    coord_interface: str = ""
    # RoCE devices for NCCL_IB_HCA, e.g. ["rocep1s0f0", "roceP2p1s0f0"]. Empty =
    # detect (mesh -> all four active devices; otherwise the backend's existing
    # subnet-filtered detection). Set it explicitly to override detection.
    rdma_hcas: List[str] = field(default_factory=list)

    # Storage paths (override defaults)
    datasets_dir: Optional[str] = None
    training_dir: Optional[str] = None
    hf_cache_dir: Optional[str] = None

    # CORS
    cors_origins: Optional[str] = None  # comma-separated list

    # Training defaults
    training_default_method: str = "lora"       # lora | full | qlora
    training_default_epochs: int = 3
    training_default_batch_size: int = 4
    training_default_learning_rate: float = 2e-4

    # Onboarding
    email: Optional[str] = None
    onboarded: bool = False

    # Hugging Face credentials — needed for gated repos (e.g. Llama variants).
    # Stored in config.json; not exported to the environment by default.
    # Set via onboarding or manually: ainode config --hf-token <token>
    hf_token: Optional[str] = None

    # Telemetry (opt-in)
    telemetry: bool = False

    def save(self):
        AINODE_HOME.mkdir(parents=True, exist_ok=True)
        CONFIG_FILE.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls) -> "NodeConfig":
        """Load config from disk, or return defaults."""
        if CONFIG_FILE.exists():
            data = json.loads(CONFIG_FILE.read_text())
            return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        return cls()


def ensure_dirs():
    for d in [AINODE_HOME, MODELS_DIR, LOGS_DIR, DATASETS_DIR, TRAINING_DIR]:
        d.mkdir(parents=True, exist_ok=True)
